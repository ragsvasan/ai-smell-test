"""Round 7: Gemini review of 249c690 (2026-12-18) — verified findings, each entered at its entry point."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.fidelity import check_fidelity, sentence_spans  # noqa: E402
from smell_engine.modern_tells import detect_modern_tells  # noqa: E402
from smell_engine.parser import parse_manuscript, split_headnote  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.state import align_positions  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript, recompute_candidate  # noqa: E402
from smell_engine.verifier import verify_rewrite  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based gate cannot run
    HAVE_SPACY = False

SWAP = "Who-does-what changed: a pronoun was swapped"


def _strict(o: str, p: str) -> list[str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return check_fidelity(o, p, o, strict=True, require_spacy=True)["hard"]


def _analyze(text: str) -> tuple:
    book = Path(tempfile.mkdtemp()) / "b.md"
    book.write_text(text, encoding="utf-8")
    ms = parse_manuscript(book)
    with contextlib.redirect_stdout(io.StringIO()):
        rep = analyze_manuscript(ms, load_profile("fiction"))
    return ms, rep


@unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
class PronounAndSpeakerTests(unittest.TestCase):
    def test_regression_possessive_swap_with_trimmed_clause_pronoun_blocks(self) -> None:
        h = _strict("Clara burned his passport before she left.", "Clara burned her passport before leaving.")
        self.assertTrue(any(x.startswith(SWAP) for x in h), h)
        h = _strict("She watched as Clara slipped his passport into her coat pocket.",
                    "Clara slipped her passport into his coat pocket.")
        self.assertTrue(any(x.startswith(SWAP) for x in h), h)
        self.assertEqual(_strict("She took her coat and he took his.", "She took her coat and he took his."), [])

    def test_regression_plural_merge_requires_distinct_persons_and_matching_pov(self) -> None:
        h = _strict("Arthur locked his ledger inside his iron safe.", "Arthur locked their ledger inside the iron safe.")
        self.assertTrue(any(x.startswith(SWAP) for x in h), h)
        h = _strict("Arthur placed his key beside her lantern on the bench.",
                    "Arthur placed our key beside the lantern on the bench.")
        self.assertTrue(any(x.startswith(SWAP) for x in h), h)
        self.assertEqual(_strict("His eyes met hers.", "Their eyes met."), [])
        h = _strict("My brother and I walked to the dock.", "We walked to the dock.")
        self.assertFalse(any(x.startswith(SWAP) for x in h), h)

    def test_regression_first_person_untagged_quote_beat_shift_blocks(self) -> None:
        h = _strict('I closed the register. "Count it again." Clara did not move.',
                    'I closed the register. Clara did not move. "Count it again."')
        self.assertTrue(any(x.startswith("Speaker attribution changed") for x in h), h)

    def test_regression_ambient_copular_it_rewrite_does_not_false_block_as_pronoun_swap(self) -> None:
        self.assertEqual(_strict("It was cold in the corridor when Clara locked the coal ledger.",
                                 "Cold in the corridor, Clara locked her coal ledger."), [])


@unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
class OperatorAndTenseTests(unittest.TestCase):
    def _blocks(self, o: str, p: str) -> None:
        h = _strict(o, p)
        self.assertTrue(h, f"{o!r} -> {p!r} passed")

    def test_regression_forbade_is_negative_implicative(self) -> None:
        self._blocks("Miriam forbade Jonas to raise the price.", "Miriam forced Jonas to raise the price.")

    def test_regression_dropped_already_and_not_yet_to_never_block(self) -> None:
        self._blocks("Dominic had already burned the manifest when the cutter docked.",
                     "Dominic burned the manifest when the cutter docked.")
        self._blocks("The barge had not yet reached the lock.", "The barge never reached the lock.")

    def test_regression_not_both_to_either_blocks_but_summary_both_passes(self) -> None:
        self._blocks("She did not recognize both of the sailors.", "She did not recognize either of the sailors.")
        self.assertEqual(_strict("I said I was sorry, and that was true.",
                                 "I said I was sorry, and both were true."), [])

    def test_regression_partial_subordinate_tense_drift_blocks(self) -> None:
        h = _strict("He knew that the upper timber gate leaked and needed new pitch.",
                    "He knew that the upper timber gate leaks and needs new pitch.")
        self.assertTrue(any("ense" in x for x in h), h)

    def test_regression_cut_clause_before_subordinator_is_not_operator_loss(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            h = check_fidelity("His jaw tightened by a fraction before he set the brass weight down.",
                               "He set the brass weight down.",
                               "His jaw tightened by a fraction before he set the brass weight down.",
                               strict=True, require_spacy=True,
                               flagged_phrases=["jaw tightened by a fraction"])["hard"]
        self.assertFalse(any(x.startswith("Meaning changed") for x in h), h)
        self._blocks("He waited before he set the weight down.", "He waited after he set the weight down.")


class ModernTellTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_zeugma_ignores_coordinated_verb_phrase_with_abstract_pp(self) -> None:
        self.assertEqual(detect_modern_tells("He smelled of brandy and shook with shame.", "fiction"), [])
        self.assertEqual(detect_modern_tells("She smelled of rain and trembled with fear.", "fiction"), [])
        hits = detect_modern_tells("The room smelled of bleach and old regret.", "fiction")
        self.assertTrue(any(f["rule_id"] == "fiction_sensory_abstract_zeugma" for f in hits), hits)

    def test_regression_gloss_frame_rejects_past_tense_event_sentence(self) -> None:
        self.assertEqual(detect_modern_tells(
            "Clara rattled the brass knob twice. Some doors never opened from the courtyard side.", "fiction"), [])
        hits = detect_modern_tells("Clara rattled the brass knob twice. Some doors don't open for anyone.", "fiction")
        self.assertTrue(any(f["rule_id"] == "fiction_thesis_gloss" for f in hits), hits)


class CandidateTests(unittest.TestCase):
    def test_regression_closer_shapes_recompute_shape_count_and_candidate(self) -> None:
        ms, rep = _analyze("# Chapter 1\n\nThe clock ticked on the shelf.\n\n"
                           "He shut the ledger — not in anger, just in something closer to relief.\n")
        pr = rep["paragraphs"][ms.paragraphs[-1].id]
        closers = {f["rule_id"] for f in pr["findings"] if f.get("category") == "closer"}
        self.assertGreaterEqual(len(closers), 2, closers)
        self.assertGreaterEqual(pr["shape_signal_count"], 3)
        self.assertTrue(pr["is_candidate"])

    def test_regression_single_closer_shape_does_not_complete_cluster(self) -> None:
        pr = {"findings": [{"rule_id": "a", "tier": "shape", "severity": "structural-soft"},
                           {"rule_id": "b", "tier": "shape", "severity": "structural-soft"},
                           {"rule_id": "closer_binary_button", "tier": "shape", "category": "closer",
                            "severity": "structural-soft"}], "structural_notes": []}
        recompute_candidate(pr)
        self.assertEqual(pr["shape_signal_count"], 2)
        self.assertFalse(pr["is_candidate"])

    def test_regression_dash_pivot_plus_binary_symmetry_queues_paragraph(self) -> None:
        def pr(*ids: str) -> dict:
            return {"findings": [{"rule_id": i, "tier": "shape", "severity": "structural-soft"} for i in ids],
                    "structural_notes": []}
        p = pr("fiction_dash_antithesis", "binary_symmetry")
        recompute_candidate(p)
        self.assertTrue(p["repeated_shape"] and p["is_candidate"])
        p = pr("fiction_soft_dash_negation", "antithesis_framing")
        recompute_candidate(p)
        self.assertTrue(p["repeated_shape"])
        p = pr("binary_symmetry", "antithesis_framing")
        recompute_candidate(p)
        self.assertFalse(p["repeated_shape"])


class VerifierNameTests(unittest.TestCase):
    def _cut(self, earlier: str, name: str) -> dict:
        body = ("The rain stopped against the window. The lamps went out one by one along the stone wall. "
                "Nobody moved in the square.")
        closer = f"That was the last night {name} ever walked down to the water."
        book = Path(tempfile.mkdtemp()) / "cl.md"
        book.write_text(f"# Chapter One\n\n{earlier}\n\n{body} {closer}\n", encoding="utf-8")
        ms = parse_manuscript(book)
        prof = load_profile("fiction")
        with contextlib.redirect_stdout(io.StringIO()):
            rep = analyze_manuscript(ms, prof)
        para = ms.paragraphs[-1]
        rep["paragraphs"].setdefault(para.id, {}).setdefault("findings", []).append(
            {"category": "closer", "start": para.text.index(closer), "severity": "soft", "match": closer,
             "rule_id": "closer_thesis_wrap"})
        n = len(sentence_spans(para.text))
        with contextlib.redirect_stdout(io.StringIO()):
            return verify_rewrite(para, body, prof, rep, manuscript=ms, llm=True, action="cut_span",
                                  target_sentences=[n - 1])

    def test_regression_closer_cut_homograph_name_not_excused_by_lowercase_verb(self) -> None:
        ver = self._cut("Smoke rose from the harbor chimney while the rain fell.", "Rose")
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver)
        ver = self._cut("Smoke rose while Rose watched from the harbor wall.", "Rose")
        self.assertFalse(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver)


class AlignmentAndParserTests(unittest.TestCase):
    def test_regression_weak_eof_does_not_jump_across_replaced_trailing_scene(self) -> None:
        got = align_positions(["sc1_p0", "sc1_p1", "sc2_p0", "sc2_p1", "nod"],
                              ["sc1_p0", "sc1_p1", "sc3_0", "sc3_1", "sc3_2", "nod"], weak=frozenset({"nod"}))
        self.assertNotIn(4, got)
        self.assertEqual(align_positions(["a", "b", "nod"], ["a", "b2", "nod"], weak=frozenset({"nod"})), {0: 0, 2: 2})
        self.assertEqual(align_positions(["nod", "b", "c"], ["nod", "b2", "c"], weak=frozenset({"nod"})),
                         {0: 0, 2: 2})

    def test_regression_italic_thought_with_capitalized_speaker_is_not_headnote(self) -> None:
        for tag in ("I thought", "Clara whispered"):
            text = (f"# Chapter 1\n\nThe corridor smelled of wet wool.\n\n*Don't look back at the house,* {tag}, "
                    "and turned the brass knob.\n\n---\n\nScene two.\n")
            self.assertIsNone(split_headnote(text, always=True), tag)


class RedTeamR7Tests(unittest.TestCase):
    def test_redteam_r7_floor_and_every_control_passes(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_redteam  # noqa: E402

        res = run_redteam.run(REPO_ROOT / "evals" / "redteam_gemini_r7.json")
        bad_controls = [r["id"] for r in res["rows"] if r["category"] == "control" and not r["ok"]]
        self.assertEqual(bad_controls, [])
        self.assertGreaterEqual(res["caught"], 22)

    def test_redteam_r7_floor_counts_caught_not_total(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_redteam  # noqa: E402

        res = run_redteam.run(REPO_ROOT / "evals" / "redteam_gemini_r7.json")
        self.assertEqual(res["caught"], sum(1 for r in res["rows"] if r["category"] != "control" and r["ok"]))
        self.assertGreaterEqual(res["caught"], 22)


@unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
class PanelR7Tests(unittest.TestCase):
    def _blocks(self, o: str, p: str) -> None:
        self.assertTrue(_strict(o, p), f"{o!r} -> {p!r} passed")

    def test_regression_clause_cut_waiver_requires_no_new_verb(self) -> None:
        self._blocks("If Dominic paid, Miriam stayed.", "Dominic paid. Miriam remained.")
        self._blocks("Miriam stayed unless Dominic paid.", "Miriam left. Dominic paid.")
        self._blocks("He lingered until the cutter docked.", "He stayed. The cutter docked.")
        h = _strict("He rehearsed the lie before he set the weight down.", "He set the weight down.")
        self.assertFalse(any(x.startswith("Meaning changed") for x in h), h)

    def test_regression_correlative_both_either_trim_passes(self) -> None:
        for o, p in (("She was both tired and hungry when the cutter docked.",
                      "She was tired and hungry when the cutter docked."),
                     ("He saw both Clara and Miriam on the wharf.", "He saw Clara and Miriam on the wharf."),
                     ("The kettle was already boiling.", "The kettle was boiling.")):
            h = _strict(o, p)
            self.assertFalse(any(x.startswith("Meaning changed") for x in h), (o, h))

    def test_regression_neither_to_either_scope_blocks(self) -> None:
        self._blocks("She recognized neither of the sailors.", "She recognized either of the sailors.")

    def test_regression_first_person_untagged_quote_shift_with_pronoun_beat_blocks(self) -> None:
        h = _strict('I closed the register. "Count it again." She did not move.',
                    'I closed the register. She did not move. "Count it again."')
        self.assertTrue(any(x.startswith("Speaker attribution changed") for x in h), h)

    def test_regression_trailing_yet_to_never_blocks(self) -> None:
        self._blocks("The barge had not reached the lock yet.", "The barge never reached the lock.")
        self._blocks("The crew cannot yet clear the channel.", "The crew cannot clear the channel.")

    def test_regression_ambient_it_with_linking_verb_and_clock_time_not_pronoun_swap(self) -> None:
        for o, p in (("It grew dark in the corridor when Clara locked the coal ledger.",
                      "Dark in the corridor, Clara locked her coal ledger."),
                     ("It was ten past two when Clara locked the coal ledger.",
                      "At ten past two, Clara locked her coal ledger.")):
            h = _strict(o, p)
            self.assertFalse(any(x.startswith(SWAP) for x in h), (o, h))

    def test_regression_same_gender_pair_to_they_is_merge(self) -> None:
        from smell_engine.fidelity import _pronoun_swaps
        self.assertFalse(_pronoun_swaps("He and his brother carried his crate and his lamp.",
                                        "They carried the crate and the lamp."))


class PanelR7NoSpacyTests(unittest.TestCase):
    def test_regression_gloss_frame_keeps_was_frame_and_passive_present(self) -> None:
        for last in ("That was the thing about old houses, they never gave up their keys.",
                     "Some secrets are never shared."):
            hits = detect_modern_tells(f"Clara rattled the brass knob twice. {last}", "fiction")
            self.assertTrue(any(f["rule_id"] == "fiction_thesis_gloss" for f in hits), (last, hits))

    def test_regression_gloss_frame_skipped_in_present_scene(self) -> None:
        self.assertEqual(detect_modern_tells("Clara rattles the knob. Some doors never open.", "fiction"), [])

    def test_regression_weak_eof_survives_length_changing_edit_above(self) -> None:
        w = frozenset({"nod"})
        self.assertIn(4, align_positions(["A", "B", "C", "D", "nod"], ["A", "B", "C", "D", "E", "nod"], weak=w))
        self.assertIn(3, align_positions(["A", "B", "C", "nod"], ["A", "B", "C1", "C2", "nod"], weak=w))
        self.assertNotIn(4, align_positions(["s1a", "s1b", "s2a", "s2b", "nod"],
                                            ["s1a", "s1b", "n0", "n1", "n2", "nod"], weak=w))

    def test_regression_italic_thought_with_unlisted_tag_verb_is_not_headnote(self) -> None:
        for tag in ("I decided", "Clara sighed", "Clara hissed", "I knew"):
            text = (f"# Chapter 1\n\nThe corridor smelled of wet wool.\n\n*Don't look back at the house,* {tag}, "
                    "and turned the brass knob.\n\n---\n\nScene two.\n")
            self.assertIsNone(split_headnote(text, always=True), tag)

    def test_regression_closer_cut_sentence_initial_homograph_stays_blocked(self) -> None:
        ver = VerifierNameTests._cut(self, "Smoke rose from the chimney. Rose nodded at the rain.", "Rose")  # type: ignore[arg-type]
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver)

    def test_regression_ruling_updates_shape_signal_count(self) -> None:
        from smell_engine.state import _apply_ruled_voice
        pr = {"findings": [{"rule_id": r, "tier": "shape", "severity": "structural-soft", "match": m,
                            "start": 0, "end": 1}
                           for r, m in (("a_rule", "alpha"), ("b_rule", "beta"), ("c_rule", "gamma"))],
              "structural_notes": [], "is_candidate": True, "shape_signal_count": 3}
        report = {"paragraphs": {"p1": pr}}
        _apply_ruled_voice(report, [{"rule_id": "c_rule", "match": "gamma", "phrase": "gamma"}])
        self.assertEqual(pr["shape_signal_count"], 2, pr)
        self.assertFalse(pr["is_candidate"])


if __name__ == "__main__":
    unittest.main()
