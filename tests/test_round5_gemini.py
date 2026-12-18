"""Round 5: Gemini review of fc3a18d (2026-12-17) — verified findings, each entered at its entry point."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.fidelity import (_attribution_changed, _pronoun_swaps, _quote_attribution,  # noqa: E402
                                   check_delete, check_fidelity)
from smell_engine.nlp_utils import dialogue_spans  # noqa: E402
from smell_engine.parser import SourceAmbiguityError, parse_manuscript, resolve_sources, split_headnote  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.state import ProjectState, align_positions  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402
from smell_engine.verifier import gate_author_decision, verify_rewrite  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based gate cannot run
    HAVE_SPACY = False


def _strict(o: str, p: str, flagged: list[str] | None = None) -> list[str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return check_fidelity(o, p, o, strict=True, flagged_phrases=flagged or [])["hard"]


def _book(tmp: Path, body: str, last: bool = False) -> tuple:
    book = tmp / "b.md"
    paras = ["The bells rang until dark.", body] if last else [body, "The bells rang until dark."]
    book.write_text("# Chapter One\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")
    ms = parse_manuscript(book)
    prof = load_profile("fiction")
    with contextlib.redirect_stdout(io.StringIO()):
        rep = analyze_manuscript(ms, prof)
    para = ms.paragraphs[1 if last else 0]
    return book, ms, prof, rep, para


class VerifierCapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_noninteractive_custom_cannot_rewrite_whole_paragraph(self) -> None:
        six = ("Mara walked to the dock. The tide was low. She counted the boats. Julian waved from the pier. "
               "The gulls cried overhead. Night came slowly.")
        new = ("Mara went down to the dock. The tide sat low. She counted every boat. Julian waved at the pier. "
               "The gulls cried above. Night came on slowly.")
        book, ms, prof, rep, para = _book(self.tmp, six)
        with contextlib.redirect_stdout(io.StringIO()):
            ver = gate_author_decision(para, new, prof, rep, state=ProjectState(book), manuscript=ms,
                                       kind="custom", author_present=False)
        self.assertFalse(ver["passed"])
        self.assertTrue(any("rewrites too much" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_noninteractive_custom_cannot_gut_one_sentence_paragraph(self) -> None:
        one = ("Mara walked slowly down the long wet road toward the old harbor where the fishing boats waited "
               "quietly under the grey and heavy morning sky.")
        book, ms, prof, rep, para = _book(self.tmp, one)
        with contextlib.redirect_stdout(io.StringIO()):
            ver = gate_author_decision(para, "Mara walked toward the harbor.", prof, rep, state=ProjectState(book),
                                       manuscript=ms, kind="custom", author_present=False)
        self.assertTrue(any("one-sentence paragraph" in h for h in ver["hard_failures"]), ver["hard_failures"])
        # A present author may still make the cut.
        with contextlib.redirect_stdout(io.StringIO()):
            ver = gate_author_decision(para, "Mara walked toward the harbor.", prof, rep, state=ProjectState(book),
                                       manuscript=ms, kind="custom", author_present=True)
        self.assertFalse(any("one-sentence paragraph" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def _closer_case(self, body: str, closer: str, earlier: str) -> dict:
        book = self.tmp / "cl.md"
        book.write_text(f"# Chapter One\n\n{earlier}\n\n{body} {closer}\n", encoding="utf-8")
        ms = parse_manuscript(book)
        prof = load_profile("fiction")
        with contextlib.redirect_stdout(io.StringIO()):
            rep = analyze_manuscript(ms, prof)
        para = ms.paragraphs[-1]
        rep["paragraphs"].setdefault(para.id, {}).setdefault("findings", []).append(
            {"category": "closer", "start": para.text.index(closer), "severity": "soft", "match": closer,
             "rule_id": "closer_thesis_wrap"})
        n = len(__import__("smell_engine.fidelity", fromlist=["x"]).sentence_spans(para.text))
        with contextlib.redirect_stdout(io.StringIO()):
            return verify_rewrite(para, body, prof, rep, manuscript=ms, llm=True, action="cut_span",
                                  target_sentences=[n - 1])

    def test_regression_closer_cut_unique_name_number_stay_hard_restated_downgrade(self) -> None:
        body = ("The rain stopped against the window. The harbor lamps went out one by one along the wall. "
                "Somebody upstairs dragged a chair across the floor and then the house was quiet.")
        closer = "That was the night Clara locked the 1942 ledger away for good."
        ver = self._closer_case(body, closer, "The bells rang until dark.")
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])
        self.assertTrue(any(h.startswith("Number(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])
        ver = self._closer_case(body, closer, "Clara kept the 1942 ledger in the iron safe by the stove.")
        self.assertFalse(any(h.startswith(("Name(s) dropped", "Number(s) dropped")) for h in ver["hard_failures"]),
                         ver["hard_failures"])
        self.assertTrue(any(w.startswith("Closer cut") for w in ver["warnings"]), ver["warnings"])

    def test_regression_long_closer_cut_restated_name_downgrades(self) -> None:
        body = " ".join(["The rain stopped against the window and the lamps along the harbor wall went out."] * 5)
        closer = ("In the end that was the whole of it, the night Clara finally understood that the harbor would "
                  "never give back what it had taken from the families who waited along the wall.")
        ver = self._closer_case(body, closer, "Clara watched the boats come in.")
        self.assertFalse(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])
        self.assertTrue(any(w.startswith("Closer cut") for w in ver["warnings"]), ver["warnings"])
        ver = self._closer_case(body, closer, "The bells rang until dark.")
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_mic_drop_closer_cannot_invert_negation(self) -> None:
        book, ms, prof, rep, para = _book(self.tmp, "He never returned to the harbor after that winter.", last=True)
        rep["paragraphs"].setdefault(para.id, {}).setdefault("findings", []).append(
            {"category": "closer", "start": 0, "severity": "structural-soft", "match": para.text,
             "rule_id": "closer_mic_drop"})
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, "He stayed at the harbor after that winter.", prof, rep, manuscript=ms,
                                 llm=True, action="surgical", target_sentences=[0])
        self.assertTrue(any(h.startswith("Negation") for h in ver["hard_failures"]), ver["hard_failures"])

    def test_closer_cut_cannot_gut_paragraph_or_drop_unique_facts(self) -> None:
        text = ("The rain stopped against the window. Clara locked the 1942 ledger in the iron safe and walked out "
                "into the cold harbor night, watching the pier lamps fade into the dark.")
        book, ms, prof, rep, para = _book(self.tmp, text, last=True)
        # Force the closer flag onto sentence 1 so the closer-cut path is exercised.
        start = text.index("Clara")
        rep["paragraphs"].setdefault(para.id, {}).setdefault("findings", []).append(
            {"category": "closer", "start": start, "severity": "soft", "match": "fade into the dark",
             "rule_id": "closer_fade"})
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, "The rain stopped against the window.", prof, rep, manuscript=ms, llm=True,
                                 action="cut_span", target_sentences=[1])
        hard = ver["hard_failures"]
        self.assertTrue(any("too much" in h for h in hard), hard)
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in hard), hard)
        self.assertTrue(any(h.startswith("Number(s) dropped") for h in hard), hard)

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed for negation analysis")
    def test_shape_negation_pivot_rewrite_passes_verify_rewrite(self) -> None:
        text = "He locked the gate early — not out of fear, just habit from the harbor years. The street was dark."
        book, ms, prof, rep, para = _book(self.tmp, text)
        sevs = {f.get("severity") for f in rep["paragraphs"][para.id]["findings"]}
        self.assertIn("structural-soft", sevs)
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, "He locked the gate early out of habit from the harbor years. The street was dark.",
                                 prof, rep, manuscript=ms, llm=True, action="surgical", target_sentences=[0])
        self.assertFalse(any("Negation" in h for h in ver["hard_failures"]), ver["hard_failures"])


@unittest.skipUnless(HAVE_SPACY, "spaCy needed for pronoun roles")
class PronounTests(unittest.TestCase):
    def test_pronoun_case_shift_passes_while_trimmed_possessive_or_reflexive_swap_blocks(self) -> None:
        for o, p in [("A wave of relief washed over her.", "She exhaled."),
                     ("Cold fear gripped him on the wet pier.", "He froze in fear on the wet pier."),
                     ("She found herself smiling at the old harbor sign.", "She smiled at the old harbor sign.")]:
            self.assertFalse([h for h in _strict(o, p) if "Who-does-what" in h], (o, p))
        for o, p in [("Julian blamed himself for the wreck when he saw the pier.",
                      "Seeing the pier, Julian blamed him for the wreck."),
                     ("Clara burned his passport in the stove for them.", "Clara burned her passport in the stove."),
                     ("Clara poured her a glass of water from the pitcher.",
                      "Clara poured herself a glass of water from the pitcher.")]:
            self.assertTrue(_pronoun_swaps(o, p), (o, p))
            self.assertTrue([h for h in _strict(o, p) if "a pronoun was swapped" in h], (o, p))

    def test_regression_possessive_her_is_not_an_actor(self) -> None:
        for o, p in [("Her hands shook as Clara turned the key in the lock.",
                      "Clara turned the key in the lock, her hands shaking."),
                     ("His hands shook as Julian turned the key in the lock.",
                      "Julian turned the key in the lock, his hands shaking."),
                     ("Her breath caught as Clara stepped onto the pier.",
                      "Clara stepped onto the pier and her breath caught.")]:
            self.assertFalse([h for h in _strict(o, p) if "Who-does-what" in h], (o, p))
        self.assertTrue([h for h in _strict("She watched him leave the harbor.", "He left the harbor as she watched.")
                         if "Who-does-what" in h])

    def test_regression_plural_pronoun_merge_is_not_a_swap(self) -> None:
        self.assertFalse(_pronoun_swaps("His eyes met hers across the crowded room.",
                                        "Their eyes met across the crowded room."))
        self.assertFalse(_pronoun_swaps("My brother and I walked home along the river.",
                                        "We walked home along the river."))
        self.assertTrue(_pronoun_swaps("Clara handed him her coat at the door.", "Clara handed him his coat at the door."))


@unittest.skipUnless(HAVE_SPACY, "spaCy needed")
class SpeechAndReportTests(unittest.TestCase):
    def test_unquoted_thought_rephrasing_does_not_trip_verbatim_quote_gate(self) -> None:
        for o, p in [("She thought that the winter watch was finally over.",
                      "The winter watch was finally over, she thought."),
                     ("The bridge would hold until spring, he said, even if the river rose.",
                      "He said that the bridge would hold until spring even if the river rose.")]:
            hard = _strict(o, p)
            self.assertFalse([h for h in hard if "speech" in h.lower() or "Dialogue" in h or "Meaning" in h],
                             (o, p, hard))
        # Detection still sees unquoted tagged speech; quoted speech is still locked.
        self.assertTrue(dialogue_spans("I'm tired, he said."))
        self.assertFalse(dialogue_spans("I'm tired, he said.", include_unquoted=False))
        self.assertTrue([h for h in _strict('"Stay," Mara said.', '"Go," Mara said.') if "Dialogue" in h])

    def test_claim_to_admit_blocks_as_epistemic_shift(self) -> None:
        hard = _strict("The auditor claimed that the clerk had falsified the harbor ledger.",
                       "The auditor admitted that the clerk had falsified the harbor ledger.")
        self.assertTrue([h for h in hard if "Meaning changed" in h], hard)
        # Neutral report synonyms are not a shift.
        self.assertFalse([h for h in _strict("The clerk said that the ledger was gone by noon.",
                                             "The clerk told us that the ledger was gone by noon.")
                          if "Meaning changed" in h])

    def test_regression_repeated_short_line_first_speaker_change(self) -> None:
        known = {"clara", "julian"}
        o = '"No," Clara said. Clara shook her head. "No."'
        p = '"No," Julian said. Clara shook her head. "No."'
        # Only the first "No." changes speaker: a last-occurrence-wins key would miss it.
        self.assertTrue(_attribution_changed(o, p, known))
        self.assertFalse(_attribution_changed(o, o, known))
        self.assertEqual(set(_quote_attribution(o, known)), {("no", 1), ("no", 2)})

    def test_regression_llm_cannot_delete_unquoted_dialogue_paragraph(self) -> None:
        self.assertIn("contains dialogue", check_delete("I'm so tired of waiting here, he said."))
        self.assertIn("contains dialogue", check_delete("Where did you go? Clara asked."))


class AlignmentAndParserTests(unittest.TestCase):
    def test_regression_weak_line_at_eof_needs_a_real_neighbour(self) -> None:
        self.assertEqual(align_positions(["s1_a", "s1_b", "nod"], ["s2_x", "s2_y", "nod"], weak=frozenset({"nod"})), {})
        self.assertEqual(align_positions(["nod", "s1_a", "s1_b"], ["nod", "s2_x", "s2_y"], weak=frozenset({"nod"})), {})

    def test_regression_weak_eof_line_survives_edit_of_its_only_neighbour(self) -> None:
        self.assertEqual(align_positions(["a", "b", "nod"], ["a", "b2", "nod"], weak=frozenset({"nod"})), {0: 0, 2: 2})
        self.assertEqual(align_positions(["nod", "a", "b"], ["nod", "a2", "b"], weak=frozenset({"nod"}))[0], 0)
        self.assertEqual(align_positions(["a", "nod"], ["a", "nod"], weak=frozenset({"nod"})), {0: 0, 1: 1})
        self.assertEqual(align_positions(["nod"], ["nod"], weak=frozenset({"nod"})), {0: 0})

    def test_regression_italic_thought_with_tag_is_not_a_headnote(self) -> None:
        text = ("# Chapter 1\n\nThe corridor smelled of wet wool.\n\n*Don't look back at the house,* she thought, "
                "and turned the brass knob.\n\n---\n\nScene two.\n")
        self.assertIsNone(split_headnote(text, always=True))
        note = "# Scene 3\n\n*This scene should land the betrayal quietly and early.*\n\n---\n\nStory.\n"
        self.assertIsNotNone(split_headnote(note, always=True))

    def test_regression_folder_of_manuscript_only_projects_is_refused(self) -> None:
        root = Path(tempfile.mkdtemp())
        for b in ("book_a", "book_b"):
            (root / b / "manuscript").mkdir(parents=True)
            (root / b / "manuscript" / "ch01.md").write_text("# One\n\nText.\n", encoding="utf-8")
            (root / b / "full-manuscript.md").write_text("# One\n\nText.\n", encoding="utf-8")
        with self.assertRaises(SourceAmbiguityError):
            resolve_sources(root)


class ModernTellTests(unittest.TestCase):
    """Detector dev examples are written here, not taken from evals/recall (kept held-out)."""

    def _ids(self, text: str) -> list[str]:
        from smell_engine.modern_tells import detect_modern_tells
        return [h["rule_id"] for h in detect_modern_tells(text, "fiction")]

    def test_modern_tells_fire_on_their_family(self) -> None:
        cases = {
            "fiction_micro_fraction_beat": ["His jaw tightened by a fraction before he answered.",
                                            "Her shoulders dropped half an inch, and she looked away.",
                                            "He nodded, almost imperceptibly, at the door.",
                                            "She held his gaze a fraction of a second too long."],
            "fiction_sensory_abstract_zeugma": ["The kitchen smelled of bleach and old regret.",
                                                "The hallway smelled like wet coats and things left unsaid."],
            "fiction_therapy_speak": ['"I need to hold space for that," she said. "I just don\'t have the '
                                      'emotional bandwidth right now."'],
            "fiction_thesis_gloss": ["We walked home past the shuttered shops. Nobody spoke until the bridge. "
                                     "Grief has a way of rearranging a house."],
        }
        for rid, texts in cases.items():
            for t in texts:
                self.assertIn(rid, self._ids(t), t)

    def test_regression_modern_tells_stay_quiet_on_plain_prose(self) -> None:
        for t in ["The kitchen smelled of bleach and onions.", "He raised the window half an inch to let the smoke out.",
                  "Kannan lifts his chin at her an inch, which is all he has.", "She tasted the soup and added salt.",
                  "I need some space, she said, and left.", "We should sit with it a while before we decide.",
                  "Name it and I'll fetch it.", "She moved the dial a degree to the left.",
                  "He worked the night shift at the plant. His father had done the same. The plant is closed now."]:
            self.assertEqual(self._ids(t), [], t)

    def test_regression_therapy_speak_counts_inside_dialogue_and_queues_at_two_terms(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        text = '"I need to hold space for that," she said. "I just don\'t have the emotional bandwidth right now."'
        book, ms, prof, rep, para = _book(tmp, text)
        pr = rep["paragraphs"][para.id]
        self.assertIn("fiction_therapy_speak", [f["rule_id"] for f in pr["findings"]])
        self.assertTrue(pr["is_candidate"])
        book, ms, prof, rep, para = _book(tmp, '"Honestly, it\'s a safe space," she said, and poured the tea.')
        self.assertFalse(rep["paragraphs"][para.id]["is_candidate"])

    def test_regression_repeated_dash_pivot_queues_but_staccato_voice_does_not(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        text = ("He kept the boat — not for the fishing, just for the quiet. She kept the house — not for the "
                "memories, just for the view of the water.")
        book, ms, prof, rep, para = _book(tmp, text)
        pr = rep["paragraphs"][para.id]
        self.assertTrue(pr.get("repeated_shape"), [f["rule_id"] for f in pr["findings"]])
        self.assertTrue(pr["is_candidate"])
        staccato = ("It is not what he did in October. In October he raised his voice and I raised mine. "
                    "This was not that. This was the other one.")
        book, ms, prof, rep, para = _book(tmp, staccato)
        self.assertFalse(rep["paragraphs"][para.id].get("repeated_shape"))

    def test_recall_floor_and_control_noise(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_recall  # noqa: E402

        with contextlib.redirect_stdout(io.StringIO()):
            res = run_recall.evaluate_recall()
        self.assertGreaterEqual(res["overall"]["surfaced_as_candidate"], 50)
        self.assertEqual(res["controls"]["candidate_paragraphs"], 0)


class Panel5bTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def _sev(self, text: str, profile: str = "fiction") -> list[tuple[str, str]]:
        from smell_engine.modern_tells import detect_modern_tells
        return [(h["rule_id"], h["severity"]) for h in detect_modern_tells(text, profile)]

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_regression_therapy_speak_in_locked_quote_does_not_hard_fail_narration_edit(self) -> None:
        text = ('"I need to hold space for that," Clara said. She very slowly turned toward the window. '
                '"I just don\'t have the emotional bandwidth right now."')
        book, ms, prof, rep, para = _book(self.tmp, text)
        self.assertTrue(rep["paragraphs"][para.id]["is_candidate"])
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, text.replace("She very slowly turned", "She turned"), prof, rep, manuscript=ms,
                                 llm=True, action="surgical", target_sentences=[1])
        self.assertFalse([h for h in ver["hard_failures"] if "unresolved" in h], ver["hard_failures"])

    def test_regression_repeated_shape_survives_scene_rpt_and_unrelated_ruling(self) -> None:
        from smell_engine.state import _apply_ruled_voice
        paras = ["Marsh grass bent in the wind along the shore road.",
                 "Marsh water stood in the ruts after the rain.",
                 "Marsh birds lifted when the truck came through.",
                 "Marsh light went grey by four in the afternoon.",
                 "Marsh roads ran out — not at a gate, just at the water. The house sat — not empty, just quiet — "
                 "at the end of it, something closer to a shed than a home."]
        book = self.tmp / "rpt.md"
        book.write_text("# Chapter One\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")
        ms = parse_manuscript(book)
        with contextlib.redirect_stdout(io.StringIO()):
            rep = analyze_manuscript(ms, load_profile("fiction"))
        pr = rep["paragraphs"][ms.paragraphs[-1].id]
        self.assertIn("RPT", [n["code"] for n in pr["structural_notes"]])  # the scene recompute ran
        self.assertTrue(pr["repeated_shape"], [f["rule_id"] for f in pr["findings"]])
        self.assertTrue(pr["is_candidate"])
        vb = {"ruled_voice": [{"rule_id": "closer_binary_button", "phrase": "*"}]}
        _apply_ruled_voice(rep, vb["ruled_voice"])
        self.assertTrue(any(f.get("ruled_voice") for f in pr["findings"]))  # the ruling did apply
        self.assertTrue(pr["is_candidate"])
        piv = [f for f in pr["findings"] if f["rule_id"] == "fiction_soft_dash_negation"]
        vb["ruled_voice"].append({"rule_id": "fiction_soft_dash_negation", "phrase": piv[0]["match"].strip().lower()})
        _apply_ruled_voice(rep, vb["ruled_voice"])
        self.assertFalse(pr["repeated_shape"])

    def test_regression_therapy_speak_quiet_on_gaslight_nervous_system_and_same_stem_repeat(self) -> None:
        for t in ["The gaslight flickered on the cobbles.", "He read by gaslight and the nervous system chart.",
                  "I hear you, but the boat leaves at six.", "That's valid until Friday.",
                  "He didn't show up for her at the station.", "The gauge had no bandwidth for that signal."]:
            self.assertFalse([x for x in self._sev(t) if x[1] == "structural"], t)
        self.assertNotIn(("fiction_therapy_speak", "structural"), self._sev('"Hold space." "Holding space."'))
        self.assertIn(("fiction_therapy_speak", "structural"),
                      self._sev('"Hold space for it. I have no emotional bandwidth."'))
        self.assertNotIn(("fiction_therapy_speak", "structural"),
                         self._sev("Clinicians call it a trauma response and an attachment style.", "hybrid"))

    def test_regression_gloss_does_not_parse_ordinary_paragraphs(self) -> None:
        import smell_engine.fidelity as fid
        from smell_engine.modern_tells import detect_modern_tells
        calls = []
        real = fid._nlp
        fid._nlp = lambda: calls.append(1) or real()
        try:
            for i in range(200):
                detect_modern_tells(f"He walked to the pier at {i}. The boats waited. She closed the door behind her.")
            self.assertEqual(calls, [])
            self.assertIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(
                "We walked home past the shops. Nobody spoke. Grief has a way of rearranging a house.")])
        finally:
            fid._nlp = real

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_regression_gloss_parse_path_fires_for_non_frame_generic_sentence(self) -> None:
        import smell_engine.fidelity as fid
        from smell_engine.modern_tells import detect_modern_tells
        calls = []
        real = fid._nlp
        fid._nlp = lambda: calls.append(1) or real()
        try:
            for last in ["Grief outlasts the people who carry it.", "Old grief lingers in the walls."]:
                t = f"He walked out to the boats. His father waited on the pier and said nothing. {last}"
                self.assertIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(t)], last)
        finally:
            fid._nlp = real
        self.assertGreaterEqual(len(calls), 1)

    def test_regression_zeugma_unpunctuated_clause_and_modifier_only_lists_are_quiet(self) -> None:
        for t in ["The barn smelled of hay and she felt a fear she could not name.",
                  "The kitchen smelled of bread and the whole house was full of memories.",
                  "He smelled of grief and wore it like a coat.",
                  "The air smelled of rain and everything felt like an ending.",
                  "It smelled of lingering grief and quiet defeat.", "It smelled of cold despair and deep sorrow.",
                  "It tasted of heavy loss and silent regret.", "It smelled of old regret and long goodbyes."]:
            self.assertEqual(self._sev(t), [], t)
        for t in ["The kitchen smelled of bleach and old regret.", "The kitchen smelled of onions and failure, and of the dog."]:
            self.assertIn(("fiction_sensory_abstract_zeugma", "structural"), self._sev(t), t)

    def test_regression_zeugma_determiner_relative_and_bare_noun_cases(self) -> None:
        for x in ["The kitchen smelled of bleach and the regret of years.", "It smelled of coffee and his own despair.",
                  "It smelled of bleach and her mother's regret.",
                  "The kitchen smelled of bleach and regret that had settled into the walls.",
                  "The room smelled of lavender and a grief she could not name.",
                  "The cellar smelled of damp and regret.", "The hall smelled of cold and failure."]:
            self.assertIn(("fiction_sensory_abstract_zeugma", "structural"), self._sev(x), x)
        for x in ["The room smelled of bread and the house ached with memories.",
                  "It smelled of oil and the lamp burned with regret.", "The room smelled of damp and ancient grief."]:
            self.assertEqual(self._sev(x), [], x)

    def test_regression_split_segment_with_leading_dash_is_not_locked_speech(self) -> None:
        text = "She turned to the window and watched the rain. The rain kept falling on the roof while the lamp burned low in the hall."
        book, ms, prof, rep, para = _book(self.tmp, text)
        bad = ("She turned to the window and watched the rain.\n\n— The rain kept falling on on the roof while the "
               "lamp burned low in the hall.")
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, bad, prof, rep, manuscript=ms, llm=True, action="rewrite")
        self.assertTrue([h for h in ver["hard_failures"] if "introduced defect" in h], ver["hard_failures"])

    def test_regression_author_edit_adding_therapy_speak_inside_quote_is_introduced_defect(self) -> None:
        text = '"Go on," Clara said, and set the cup down on the table by the window.'
        book, ms, prof, rep, para = _book(self.tmp, text)
        new = ('"Go on, I can hold space for that, I have the emotional bandwidth," Clara said, and set the cup down '
               'on the table by the window.')
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, new, prof, rep, manuscript=ms, llm=False, author=True, allow_new_facts=True)
        self.assertTrue([h for h in ver["hard_failures"] if "introduced" in h], ver["hard_failures"])

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_regression_locked_quote_excuse_does_not_hide_narration_defects(self) -> None:
        text = ('"I need to hold space for that," Clara said. A shiver ran down her spine. '
                '"I just don\'t have the emotional bandwidth right now."')
        book, ms, prof, rep, para = _book(self.tmp, text)
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, text, prof, rep, manuscript=ms, llm=True, action="surgical", target_sentences=[1])
        self.assertTrue([h for h in ver["hard_failures"] if "unresolved" in h], ver["hard_failures"])
        added = text.replace("A shiver ran down her spine.", "She chose to honor that boundary.")
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(para, added, prof, rep, manuscript=ms, llm=True, action="surgical", target_sentences=[1])
        self.assertTrue([h for h in ver["hard_failures"] if "introduced" in h], ver["hard_failures"])

    def test_regression_zeugma_stops_at_clause_and_requires_concrete_word(self) -> None:
        for t in ["The barn smelled of hay, and she felt a fear she could not name.",
                  "The kitchen smelled of bread, and Clara thought of the promises she had made.",
                  "The room smelled of tobacco, and regret was on his mind.",
                  "The room smelled of sorrow and grief.", "He smelled of failure and defeat."]:
            self.assertEqual(self._sev(t), [], t)
        self.assertIn(("fiction_sensory_abstract_zeugma", "structural"),
                      self._sev("The kitchen smelled of onions and failure, and of the dog."))

    def test_regression_micro_fraction_literal_distances_are_not_defects(self) -> None:
        for t in ["Her hand rose an inch off the table and fell.", "His chin lifted an inch.",
                  "The knife flashed; his hand dipped an inch toward the table.",
                  "A fraction of a second too late, the glass hit the floor.",
                  "He had a micro-expression coding job at the lab."]:
            self.assertFalse([x for x in self._sev(t) if x[1] == "structural"], t)
        self.assertIn(("fiction_micro_fraction_beat", "structural"),
                      self._sev("His jaw tightened by a fraction before he answered."))

    def test_regression_modern_tell_rules_map_to_directives_and_soft_is_counted(self) -> None:
        from smell_engine.editorial_corpus import select_directives_for_batch
        for rid in ["fiction_micro_fraction_beat", "fiction_sensory_abstract_zeugma", "fiction_therapy_speak",
                    "fiction_thesis_gloss"]:
            ds = select_directives_for_batch("fiction", {rid})
            self.assertTrue(any(rid in d.get("triggers", []) for d in ds), rid)
        book, ms, prof, rep, para = _book(self.tmp, "We walked home past the shops. Nobody spoke. "
                                                    "Grief has a way of rearranging a house.")
        self.assertGreaterEqual(rep["paragraphs"][para.id]["metrics"]["structural_soft"], 1)

    def test_regression_weak_lines_at_both_edges_orphan_when_middle_rewritten(self) -> None:
        w = frozenset({"nod", "shrug"})
        self.assertEqual(align_positions(["nod", "a", "b", "shrug"], ["nod", "c", "d", "shrug"], weak=w), {})
        self.assertEqual(align_positions(["nod", "a", "b", "shrug"], ["nod", "a", "b2", "shrug"], weak=w),
                         {0: 0, 1: 1, 3: 3})


class Round6Tests(unittest.TestCase):
    """Gemini review of 31d1cb0 (2026-12-17)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_possessive_head_swap_blocks_and_pleonastic_it_trim_passes(self) -> None:
        for o, p in [("Clara quietly slipped his passport into her coat pocket.",
                      "Clara slipped her passport into his coat pocket."),
                     ("Clara quietly stacked my letters beside his ledger on the desk.",
                      "Clara stacked his letters beside my ledger on the desk."),
                     ("Clara burned his passport in the stove.", "Clara burned their passport in the stove.")]:
            self.assertTrue([h for h in _strict(o, p) if "a pronoun was swapped" in h], (o, p))
        self.assertFalse([h for h in _strict("It took Clara an hour to balance the coal ledger.",
                                             "Balancing her coal ledger took Clara an hour.") if "Who-does-what" in h])
        # plural merge of two people still passes
        self.assertFalse(_pronoun_swaps("His eyes met hers across the crowded room.",
                                        "Their eyes met across the crowded room."))

    def test_closer_cut_unique_spelled_number_stays_hard_failure(self) -> None:
        body = ("The rain stopped against the window. The harbor lamps went out one by one along the wall. "
                "Somebody upstairs dragged a chair across the floor and then the house was quiet.")
        closer = "That was the winter she burned the twelve ledgers for good."
        ver = VerifierCapTests._closer_case(self, body, closer, "The bells rang until dark.")
        self.assertTrue([h for h in ver["hard_failures"] if h.startswith("Number(s) dropped")], ver["hard_failures"])

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_mid_scene_gloss_with_past_thought_parenthetical_fires(self) -> None:
        from smell_engine.modern_tells import detect_modern_tells
        for t in ["Mateo uncapped his pen. Every port ledger, Nadia realized while turning the sheet, is only a polite fiction.",
                  "He set the last line of type. The shop was cold. Printers who set type by hand learn that every letter has a weight."]:
            self.assertIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(t)], t)
        for t in ["She closed the shop at six. Every evening the street emptied.",
                  "He watched the boats come in. The boats are older than the harbor."]:
            self.assertNotIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(t)], t)

    def test_mixed_dash_antithesis_and_soft_dash_negation_queues_paragraph(self) -> None:
        from smell_engine.static_analyzer import repeated_shape_signal
        f = lambda r: {"rule_id": r, "tier": "shape"}  # noqa: E731
        self.assertTrue(repeated_shape_signal([f("fiction_dash_antithesis"), f("fiction_soft_dash_negation")]))
        self.assertFalse(repeated_shape_signal([f("fiction_dash_antithesis"), f("fiction_staccato_negation")]))
        self.assertFalse(repeated_shape_signal([f("fiction_dash_antithesis")]))

    def test_regression_saved_manuscript_source_counts_as_own_source(self) -> None:
        root = Path(tempfile.mkdtemp())
        (root / "manuscript").mkdir()
        (root / "manuscript" / "ch01.md").write_text("# One\n\nText.\n", encoding="utf-8")
        child = root / "extra"
        (child / "manuscript").mkdir(parents=True)
        (child / "manuscript" / "ch01.md").write_text("# One\n\nText.\n", encoding="utf-8")
        (child / "full-manuscript.md").write_text("# One\n\nText.\n", encoding="utf-8")
        with self.assertRaises(SourceAmbiguityError):
            resolve_sources(root)
        self.assertEqual(resolve_sources(root, "manuscript").mode, "manuscript")
        (root / ".ai-smell").mkdir()
        (root / ".ai-smell" / "source.json").write_text('{"source": "manuscript"}', encoding="utf-8")
        self.assertEqual(resolve_sources(root).mode, "manuscript")  # the saved choice, no flag


class Round6PanelTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_regression_possessive_noun_elision_not_a_pronoun_swap(self) -> None:
        for o, p in [("She took her coat and he took his coat.", "She took her coat and he took his."),
                     ("Her voice was low, and his voice was lower.", "Her voice was low, and his was lower."),
                     ("She counted her coins, then he counted his coins.", "She counted her coins, then he counted his."),
                     ("I washed my hands and she washed her hands.", "I washed my hands and she washed hers."),
                     ("He took her hand in his hand.", "He took her hand in his."),
                     ("Her eyes met his eyes.", "Her eyes met his.")]:
            self.assertFalse(_pronoun_swaps(o, p), (o, p))
        for o, p in [("Clara quietly slipped his passport into her coat pocket.",
                      "Clara slipped her passport into his coat pocket."),
                     ("He quietly put her hat on his head.", "He put his hat on her head."),
                     ("Clara quietly stacked my letters beside his ledger on the desk.",
                      "Clara stacked his letters beside my ledger on the desk.")]:
            self.assertTrue(_pronoun_swaps(o, p), (o, p))

    @unittest.skipUnless(HAVE_SPACY, "spaCy needed")
    def test_regression_gloss_ignores_past_modal_and_didnt_narration(self) -> None:
        from smell_engine.modern_tells import detect_modern_tells
        for t in ["Tomas stared at the empty quay. Most men didn't stay.",
                  "He watched the crowd leave. Most people didn't look back.",
                  "She counted the faces at the funeral. Some people wouldn't meet her eyes.",
                  "Clara waited at the station. Most men would stop and stare.",
                  "She walks to the window, tired. Every window in the house is dark.",
                  "I count the hundred steps to the harbor. No boat leaves before dawn."]:
            self.assertNotIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(t)], t)
        self.assertIn("fiction_thesis_gloss", [h["rule_id"] for h in detect_modern_tells(
            "The ferry was late. Every boat leaves at nine.")])

    def test_regression_pivot_family_queues_paragraph_via_analyzer(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        mixed = ("It wasn't anger — it was fatigue, the kind that settles in the joints. She kept the house — not "
                 "for the memories, just for the view of the water.")
        book, ms, prof, rep, para = _book(tmp, mixed)
        pr = rep["paragraphs"][para.id]
        self.assertTrue(pr["repeated_shape"], [f["rule_id"] for f in pr["findings"]])
        self.assertTrue(pr["is_candidate"])
        book = tmp / "nf.md"
        book.write_text("# One\n\nThe study found that exercise helps not only the heart but also the mind. "
                        "Participants reported not just better sleep but better moods.\n\nOk.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        with contextlib.redirect_stdout(io.StringIO()):
            rep = analyze_manuscript(ms, load_profile("nonfiction"))
        self.assertFalse(rep["paragraphs"][ms.paragraphs[0].id].get("repeated_shape"))


if __name__ == "__main__":
    unittest.main()
