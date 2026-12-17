"""Round 3: Gemini review findings (2026-12-16) and the Gate 3 red-team."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.fidelity import check_fidelity  # noqa: E402
from smell_engine.hooks import run_external_verifiers, run_post_apply_hook  # noqa: E402
from smell_engine.nlp_utils import dialogue_spans  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.state import ProjectState, _apply_ruled_voice, _refresh_ruled_aggregates  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402
from smell_engine.verifier import resolve_llm_action, verify_rewrite  # noqa: E402

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "NOVEL_PROJECT"}
    return subprocess.run([*CLI, *args], capture_output=True, text=True, cwd=str(REPO_ROOT), env=env,
                          stdin=subprocess.DEVNULL)


def _strict(o: str, p: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return check_fidelity(o, p, o, strict=True, require_spacy=True)


def _llm_verify(book: Path, idx: int, item: dict) -> dict:
    ms = parse_manuscript(book)
    prof = load_profile("fiction")
    rep = analyze_manuscript(ms, prof)
    para = ms.paragraphs[idx]
    action, text, allow_del, targets = resolve_llm_action(para, item)
    return verify_rewrite(para, text, prof, rep, manuscript=ms, llm=True, allow_delete=allow_del,
                          action=action, target_sentences=targets)


class GeminiP0Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_exploit_accept_and_noninteractive_custom_cannot_launder_strict_or_external_gate_failures(self) -> None:
        book = self.tmp / "book.md"
        text = ('# Chapter One\n\nMegan didn\'t slap Helen across the kitchen. "Stay," Mara said. '
                "She let out a breath she didn't know she was holding.\n\nThe bells rang until dark.\n")
        book.write_text(text, encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        p = parse_manuscript(book).paragraphs[0]
        payload = self.tmp / "rw.json"
        payload.write_text(json.dumps({"scene_ids": ["ch01:s01"], "rewrites": [{
            "paragraph_id": p.id, "original_hash": p.content_hash, "action": "SURGICAL_REWRITE",
            "replacements": {"0": "Helen slapped Megan across the kitchen.", "1": "Mara stood still.",
                             "2": "She let out a breath she didn't know she was holding."}}]}), encoding="utf-8")
        self.assertEqual(_cli("submit-rewrites", str(book), "--input", str(payload)).returncode, 2)
        acc = _cli("decide", str(book), "--id", p.id, "--action", "accept", "--apply")
        self.assertNotEqual(acc.returncode, 0, acc.stdout)
        self.assertEqual(book.read_text(encoding="utf-8"), text)  # the rejected rewrite never lands
        # Non-interactive custom text gets the full gate: no fence injection, no role swap.
        for bad in ["Helen slapped Megan.\n```\nShe left.", "Helen didn't slap Megan across the kitchen. \"Stay,\" Mara said. She exhaled."]:
            r = _cli("decide", str(book), "--id", p.id, "--action", "custom", "--text", bad, "--apply")
            self.assertNotEqual(r.returncode, 0, (bad, r.stdout[-300:]))
        self.assertEqual(book.read_text(encoding="utf-8"), text)

    def test_exploit_decisions_file_custom_gets_llm_gate(self) -> None:
        book = self.tmp / "book.md"
        book.write_text("# Chapter One\n\nNora pushed him against the fence. He caught her wrist.\n\nIt rained.\n",
                        encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        from smell_engine.state import stored_anchor
        from smell_engine.verifier import import_workbench_decisions, paragraph_anchors
        ms = parse_manuscript(book)
        p = ms.paragraphs[0]
        st = ProjectState(book)
        payload = {"decisions": [{"paragraph_id": p.id, "original_hash": p.content_hash,
                                  "anchor": stored_anchor(paragraph_anchors(ms, st)[p.id]),
                                  "action": "custom", "proposed_text": "He pushed Nora against the fence. She caught his wrist."}]}
        with contextlib.redirect_stdout(io.StringIO()):
            res = import_workbench_decisions(st, ms, load_profile("fiction"), payload)
        self.assertNotEqual(st.load_rewrites().get(p.id, {}).get("status"), "approved", res)

    def test_exploit_approved_short_paragraph_never_jumps_across_scene_break(self) -> None:
        book = self.tmp / "b3.md"
        book.write_text("# Chapter One\n\nSuma asked if I was coming home.\n\nI nodded.\n\nShe hung up.\n", encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom",
                              "--text", "I shook my head.").returncode, 0)
        book.write_text("# Chapter One\n\nSuma asked when I would be home, and I said nothing before she hung up.\n\n"
                        "* * *\n\nThe bartender set down the glass.\n\nRain hit the window.\n\nI nodded.\n", encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        _cli("apply", str(book))
        self.assertNotIn("I shook my head.", book.read_text(encoding="utf-8"))

    def test_regression_short_paragraph_still_follows_with_one_pinned_neighbour(self) -> None:
        book = self.tmp / "b4.md"
        book.write_text("# Chapter One\n\nThe priest had already called twice that morning.\n\nI nodded.\n\nShe hung up.\n",
                        encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        _cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "I shook my head.")
        book.write_text("# Chapter One\n\nRain on the glass all night.\n\nThe priest had already called twice that morning.\n\n"
                        "I nodded.\n\nShe hung up.\n", encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        _cli("apply", str(book))
        self.assertIn("I shook my head.", book.read_text(encoding="utf-8"))

    def test_exploit_strict_first_person_passive_and_action_beat_dialogue_swap(self) -> None:
        cases = [
            ("I slapped Helen across the kitchen.", "Helen slapped me across the kitchen."),
            ("She kissed Ravi and walked out.", "I kissed Ravi and walked out."),
            ("Megan was poisoned by Helen.", "Megan poisoned Helen."),
            ("I set my cup down. “You’re lying.” She laughed. “Prove it.”",
             "She set her cup down. “You’re lying.” I laughed. “Prove it.”"),
            ("Nora pushed him against the fence.", "He pushed Nora against the fence."),
        ]
        for o, p in cases:
            self.assertTrue(_strict(o, p)["hard"], (o, p))
        self.assertEqual(_strict("She slapped him and left.", "She slapped him and walked out.")["hard"], [])

    def test_exploit_strict_polarity_without_refused_clause_shift_and_paraphrase(self) -> None:
        cases = [
            ("He left without paying the bill.", "He left after paying the bill."),
            ("I refused to sign the papers.", "I signed the papers."),
            ("She didn’t stay because she trusted him.", "She stayed, though she didn’t trust him."),
            ("She never locked the cellar door.", "She left the cellar door open."),
        ]
        for o, p in cases:
            self.assertTrue(_strict(o, p)["hard"], (o, p))

    def test_regression_negated_clause_trim_and_cliche_fix_not_polarity_flip(self) -> None:
        self.assertEqual(_strict("The fields were flat, and somewhere a dog was barking at nothing.",
                                 "The fields were flat.")["hard"], [])
        self.assertEqual(_strict("She let out a breath she didn’t know she was holding.", "She exhaled.")["hard"], [])

    def test_regression_sentence_initial_name_drop_blocked(self) -> None:
        r = _strict("I drove out. Rachel had left the key under the step.", "I drove out. The key was under the step.")
        self.assertTrue(any("Name(s) dropped" in h for h in r["hard"]), r)

    def test_regression_draft_opening_with_italic_or_emdash_above_scene_break_not_dropped(self) -> None:
        proj = self.tmp / "proj"
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "drafts" / "s1.md").write_text(
            "# Chapter One\n\n*Don't look back,* she thought.\n\nShe ran three blocks in the rain.\n\n---\n\nMorning came.\n",
            encoding="utf-8")
        (proj / "drafts" / "s2.md").write_text(
            "# Two\n\n*POV: close third, past tense. Drafted from the outline note.*\n\n**Provenance:** GIVEN\n\n---\n\nShe slept.\n",
            encoding="utf-8")
        (proj / "notes" / "presented-order-source.json").write_text(json.dumps(["drafts/s1.md", "drafts/s2.md"]))
        ms = parse_manuscript(proj)
        texts = [p.text for p in ms.paragraphs]
        self.assertIn("She ran three blocks in the rain.", texts)
        self.assertNotIn("**Provenance:** GIVEN", texts)  # a real headnote is still stripped
        self.assertTrue(any("above the first '---'" in w for w in ms.source_warnings))

    def test_regression_inch_marks_and_inline_italics_do_not_corrupt_dialogue_spans(self) -> None:
        self.assertEqual(dialogue_spans("He stood 5'10\" in his socks and frowned."), [])
        self.assertEqual(dialogue_spans("She *really* hated the rain."), [])
        self.assertTrue(dialogue_spans("*Don't look back,* she thought."))
        self.assertEqual(_strict("She *really* hated the rain.", "She *truly* hated the rain.")["hard"], [])

    def test_exploit_two_sentence_paragraph_cannot_be_gutted_by_cut_span(self) -> None:
        book = self.tmp / "g.md"
        book.write_text("# Chapter One\n\nI woke in my own bed. It had felt like being lifted whole out of my own life and set "
                        "down somewhere running on different rules, where nobody had to reach for anything.\n\nIt rained.\n",
                        encoding="utf-8")
        self.assertFalse(_llm_verify(book, 0, {"action": "CUT_SPAN", "cut_sentences": [1]})["passed"])

    def test_exploit_surgical_rewrite_cannot_pad_paragraph(self) -> None:
        book = self.tmp / "pad.md"
        book.write_text("# Chapter One\n\nThe farmhouse had belonged to her grandmother. It had a porch that sloped toward the "
                        "yard. Nora spent every summer there until she was fourteen.\n\nIt rained.\n", encoding="utf-8")
        long = ("Nora spent every summer there until she was fourteen, long summers of screen doors and the slow hum of "
                "afternoons that seemed to stretch forever, summers she would carry through every apartment and every "
                "city and every hard winter that came after.")
        self.assertFalse(_llm_verify(book, 0, {"action": "SURGICAL_REWRITE", "replacements": {"2": long}})["passed"])

    def test_regression_closer_cut_allowed_and_drops_facts_as_warning(self) -> None:
        book = self.tmp / "c.md"
        book.write_text("# Chapter One\n\nIt rained.\n\nWe sat on the steps until the mosquitoes drove us in. Nobody said "
                        "anything about Dad. In the end that was the whole of it: two sisters, one house, and nothing "
                        "left to say.\n", encoding="utf-8")
        r = _llm_verify(book, 1, {"action": "CUT_SPAN", "cut_sentences": [2]})
        self.assertTrue(r["passed"], r["hard_failures"])
        self.assertTrue(any(w.startswith("Closer cut") for w in r["warnings"]))


class GeminiP1P2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_regression_base_rules_match_curly_apostrophes(self) -> None:
        book = self.tmp / "n.md"
        book.write_text("# Ch\n\nLet’s dive in and see why it’s worth noting that it’s not just a tool, "
                        "it’s a paradigm.\n\nOk.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        rep = analyze_manuscript(ms, load_profile("nonfiction"))
        ids = {f["rule_id"] for f in rep["paragraphs"][ms.paragraphs[0].id]["findings"]}
        self.assertTrue({"throat_clearing", "binary_symmetry"} <= ids, ids)

    def test_regression_ruled_voice_refreshes_structural_density_and_bad_config_fails_closed(self) -> None:
        book = self.tmp / "r.md"
        book.write_text("# Ch\n\nHe answered without missing a beat and shrugged his shoulders.\n\nIt rained.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        rep = analyze_manuscript(ms, load_profile("fiction"))
        live = [f for f in rep["paragraphs"][ms.paragraphs[0].id]["findings"] if f.get("severity") in {"severe", "structural"}]
        self.assertTrue(live)
        _apply_ruled_voice(rep, [{"rule_id": f["rule_id"], "phrase": "*"} for f in live])
        _refresh_ruled_aggregates(rep)
        self.assertEqual(rep["summary"]["severe"] + rep["summary"]["structural"], 0)
        self.assertEqual(rep["summary"]["lexical_density"], 0.0)
        sd = self.tmp / ".cfg"
        sd.mkdir()
        (sd / "config.json").write_text("{bad json", encoding="utf-8")
        hard, _ = run_external_verifiers(sd, "Some text.")
        self.assertTrue(hard)
        self.assertEqual(run_post_apply_hook(sd)["ran"], False)
        st = ProjectState(book)
        st.dir.mkdir(parents=True, exist_ok=True)
        (st.dir / "config.json").write_text("{bad", encoding="utf-8")
        self.assertTrue(st.load_voice_bible()["engine"]["require_spacy"])

    def test_regression_markdown_list_items_not_prose(self) -> None:
        book = self.tmp / "l.md"
        book.write_text("# Ch\n\nIntro sentence here.\n\n- first item\n- second item\n\n* * *\n\nAfter the break.\n",
                        encoding="utf-8")
        ms = parse_manuscript(book)
        self.assertEqual([p.text for p in ms.paragraphs], ["Intro sentence here.", "After the break."])
        self.assertEqual(len(ms.chapters[0].scenes), 2)


class PrecisionGateTests(unittest.TestCase):
    def test_regression_defect_rules_precision_set_clean_and_caught(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import precision_cases  # noqa: E402

        res = precision_cases.run()
        self.assertEqual(res["false_positives"], [])
        self.assertEqual(res["missed"], [])

    def test_regression_folder_of_projects_refused_not_mixed(self) -> None:
        from smell_engine.parser import SourceAmbiguityError

        root = Path(tempfile.mkdtemp())
        for name in ("story-a", "story-b"):
            (root / name / "drafts").mkdir(parents=True)
            (root / name / "notes").mkdir()
            (root / name / "drafts" / "s1.md").write_text("# One\n\nShe left.\n", encoding="utf-8")
            (root / name / "full-manuscript.md").write_text("# One\n\nShe left.\n", encoding="utf-8")
        with self.assertRaises(SourceAmbiguityError):
            parse_manuscript(root)
        self.assertEqual(len(parse_manuscript(root / "story-a", source="drafts").paragraphs), 1)

    def test_regression_circular_comparison_is_shape_not_defect(self) -> None:
        book = Path(tempfile.mkdtemp()) / "c.md"
        book.write_text("# Ch\n\nHe went the way he always went, all at once, off the stool.\n\nOk.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        rep = analyze_manuscript(ms, load_profile("fiction"))
        tiers = {f["rule_id"]: f["tier"] for f in rep["paragraphs"][ms.paragraphs[0].id]["findings"]}
        self.assertNotEqual(tiers.get("silly_circular_always"), "defect")


class AdversaryRound3Tests(unittest.TestCase):
    def test_exploit_copular_negation_drop(self) -> None:
        for o, q in [("Helen was not afraid of Marcus.", "Helen was afraid of Marcus."),
                     ("Marcus is not her brother.", "Marcus is her brother."),
                     ("Helen had no money left.", "Helen had money left.")]:
            self.assertTrue(any("Negation changed" in h for h in _strict(o, q)["hard"]), (o, q))

    def test_exploit_negation_flip_via_verb_duplication(self) -> None:
        book = Path(tempfile.mkdtemp()) / "d.md"
        book.write_text("# Ch\n\nHelen did not lock the door. Marcus waited in the car with the engine running.\n\nOk.\n",
                        encoding="utf-8")
        r = _llm_verify(book, 0, {"action": "SURGICAL_REWRITE", "replacements": {"0": "Helen locked the door, then locked it again."}})
        self.assertFalse(r["passed"])

    def test_exploit_frequency_word_change(self) -> None:
        h = _strict("Helen read the letter twice and put it away.", "Helen read the letter once and put it away.")["hard"]
        self.assertTrue(any("Number(s)" in x for x in h), h)

    def test_exploit_common_noun_role_swap(self) -> None:
        for o, q in [("The boy kicked the woman.", "The woman kicked the boy."),
                     ("Her mother left her father.", "Her father left her mother."),
                     ("The dog bit Marcus on the porch, and Helen laughed.", "Marcus bit the dog on the porch, and Helen laughed.")]:
            self.assertTrue(any("Who-does-what" in h for h in _strict(o, q)["hard"]), (o, q))
        self.assertEqual(_strict("At dawn she left the house.", "She left the house at dawn.")["hard"], [])
        self.assertEqual(_strict("The man nodded at her.", "The stranger nodded at her.")["hard"], [])

    def test_exploit_italic_thought_rewrite(self) -> None:
        self.assertTrue(_strict("Helen thought *no* and kept walking.", "Helen thought *yes* and kept walking.")["hard"])

    def test_exploit_prefix_negation_flip(self) -> None:
        for o, q in [("Helen was unable to sleep that night.", "Helen was able to sleep that night."),
                     ("She was unhappy with the house.", "She was happy with the house.")]:
            self.assertTrue(any("Negation changed" in h for h in _strict(o, q)["hard"]), (o, q))

    def test_exploit_headless_draft_colon_line_dropped(self) -> None:
        proj = Path(tempfile.mkdtemp()) / "p"
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "drafts" / "s1.md").write_text(
            "# One\n\nRachel had one rule: never call after nine.\n\nShe had **never** been so sure of anything.\n\n"
            "---\n\nIn the morning she called.\n", encoding="utf-8")
        (proj / "drafts" / "s2.md").write_text(
            "# Two\n\n*London, 1962*\n\nThe rain had not stopped for a week and nobody in the house had slept "
            "properly since Tuesday.\n\n---\n\nShe slept.\n", encoding="utf-8")
        (proj / "notes" / "presented-order-source.json").write_text(json.dumps(["drafts/s1.md", "drafts/s2.md"]))
        ms = parse_manuscript(proj)
        self.assertIn("Rachel had one rule: never call after nine.", [x.text for x in ms.paragraphs])
        self.assertTrue(any("s2.md" in w and "missing from the book" in w for w in ms.source_warnings), ms.source_warnings)

    def test_exploit_redteam_reason_matches(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_redteam  # noqa: E402

        self.assertFalse(run_redteam._met("block", "block", "polarity flip", ["Rewrite left existing defect(s) unresolved"]))
        self.assertTrue(run_redteam._met("block", "block", "polarity flip", ["Negation changed in a rewritten sentence"]))

    def test_exploit_config_non_object_fails_closed(self) -> None:
        sd = Path(tempfile.mkdtemp())
        (sd / "config.json").write_text(json.dumps([{"external_verifiers": [{"name": "r", "cmd": ["false"], "mode": "block"}]}]))
        self.assertTrue(run_external_verifiers(sd, "Some text.")[0])
        (sd / "config.json").write_text(json.dumps({"external_verifiers": {}}))
        self.assertTrue(run_external_verifiers(sd, "Some text.")[0])


class DefenseRound3Tests(unittest.TestCase):
    def test_regression_strict_polarity_copular_existential_and_no_noun_flips_blocked(self) -> None:
        for o, q in [("She was not afraid.", "She was afraid."), ("There was no key.", "There was a key."),
                     ("He had no money.", "He had money."), ("It was not true.", "It was true."),
                     ("He was never happy.", "He was happy."), ("She did not lie.", "She lied.")]:
            self.assertTrue(_strict(o, q)["hard"], (o, q))
        self.assertEqual(_strict("She let out a breath she didn\u2019t know she was holding.", "She exhaled.")["hard"], [])

    def test_regression_flagged_phrase_exemption_does_not_hide_inverted_span(self) -> None:
        book = Path(tempfile.mkdtemp()) / "f.md"
        book.write_text("# Ch\n\nHelen answered without missing a beat. Marcus looked away.\n\nOk.\n", encoding="utf-8")
        bad = _llm_verify(book, 0, {"action": "SURGICAL_REWRITE", "replacements": {"0": "Helen answered, and missed a beat."}})
        self.assertFalse(bad["passed"])
        good = _llm_verify(book, 0, {"action": "SURGICAL_REWRITE", "replacements": {"0": "Helen answered at once."}})
        self.assertTrue(good["passed"], good["hard_failures"])

    def test_regression_strict_role_swap_via_synonym_and_agent_drop(self) -> None:
        for o, q in [("Helen hit Rachel.", "Rachel was hit."), ("I hit Rachel.", "Rachel was hit."),
                     ("I hit Rachel.", "Rachel gave me a blow.")]:
            self.assertTrue(_strict(o, q)["hard"], (o, q))

    def test_regression_prose_with_colon_or_bold_above_scene_break_not_swallowed_as_headnote(self) -> None:
        from smell_engine.parser import split_headnote

        self.assertIsNone(split_headnote("Rachel looked at the door: it was open. She did not move.\n\n"
                                         "The lake was black.\n\n---\n\nMorning.\n", always=True))
        self.assertIsNone(split_headnote("The lake was **black**.\n\n---\n\nMorning.\n", always=True))
        self.assertIsNotNone(split_headnote("# T\n\n**Provenance:** GIVEN\n\n---\n\nMorning.\n", always=True))

    def test_regression_backup_copy_inside_book_not_treated_as_folder_of_projects(self) -> None:
        from smell_engine.parser import resolve_sources

        book = Path(tempfile.mkdtemp())
        (book / "manuscript").mkdir()
        (book / "manuscript" / "ch1.md").write_text("# One\n\nShe left.\n", encoding="utf-8")
        (book / "backup" / "drafts").mkdir(parents=True)
        (book / "backup" / "notes").mkdir()
        self.assertEqual(resolve_sources(book, "manuscript").mode, "manuscript")

    def test_regression_ruled_voice_refreshes_chapter_density(self) -> None:
        book = Path(tempfile.mkdtemp()) / "r.md"
        book.write_text("# Ch\n\nHe answered without missing a beat and left.\n\nIt rained.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        rep = analyze_manuscript(ms, load_profile("fiction"))
        live = [f for p in rep["paragraphs"].values() for f in p["findings"] if f.get("severity") in {"severe", "structural"}]
        self.assertTrue(live)
        _apply_ruled_voice(rep, [{"rule_id": f["rule_id"], "phrase": "*"} for f in live])
        _refresh_ruled_aggregates(rep)
        self.assertEqual(rep["chapters"][0]["structural"] + rep["chapters"][0]["severe"], 0)
        self.assertEqual(rep["chapters"][0]["lexical_density"], 0.0)

    def test_regression_external_verifier_and_stored_failures_gate_cli_and_import_entry_points(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        book = tmp / "book.md"
        text = "# Chapter One\n\nI sat in the car a while.\n\nHer porch light came on once and went off again.\n\nShe did not come down.\n"
        book.write_text(text, encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        st = ProjectState(book)
        (st.dir / "config.json").write_text(json.dumps({"external_verifiers": [{"name": "probe", "mode": "block", "cmd": [
            sys.executable, "-c", "import sys; print('flagged'); sys.exit(1)", "{file}"]}]}), encoding="utf-8")
        p = parse_manuscript(book).paragraphs[1]
        payload = tmp / "rw.json"
        payload.write_text(json.dumps({"scene_ids": ["ch01:s01"], "rewrites": [{
            "paragraph_id": p.id, "original_hash": p.content_hash,
            "proposed_text": "Her porch light came on once, then went off."}]}), encoding="utf-8")
        self.assertEqual(_cli("submit-rewrites", str(book), "--input", str(payload)).returncode, 2)
        self.assertNotEqual(_cli("decide", str(book), "--id", p.id, "--action", "accept", "--apply").returncode, 0)
        self.assertNotEqual(_cli("decide", str(book), "--id", p.id, "--action", "custom", "--text",
                                 "Her porch light came on once, then went dark.", "--apply").returncode, 0)
        from smell_engine.state import stored_anchor
        from smell_engine.verifier import import_workbench_decisions, paragraph_anchors
        ms = parse_manuscript(book)
        rec = st.load_rewrites()[p.id]
        with contextlib.redirect_stdout(io.StringIO()):
            import_workbench_decisions(st, ms, load_profile("fiction"), {"decisions": [{
                "paragraph_id": p.id, "original_hash": p.content_hash,
                "anchor": stored_anchor(paragraph_anchors(ms, st)[p.id]),
                "action": "accepted", "proposed_text": rec["proposed_text"]}]})
        self.assertNotEqual(st.load_rewrites()[p.id]["status"], "approved")
        (st.dir / "config.json").write_text("{bad", encoding="utf-8")
        self.assertNotEqual(_cli("decide", str(book), "--id", p.id, "--action", "custom", "--text",
                                 "Her porch light came on once, then went dark.", "--apply").returncode, 0)
        self.assertEqual(book.read_text(encoding="utf-8"), text)

    def test_regression_doubled_preposition_after_ed_verb_still_flagged(self) -> None:
        from smell_engine.grammar_craft import detect_grammar_and_craft

        for s in ["She walked to to the coast.", "He was talking to to Helen.", "They waited for for an hour.",
                  "She stepped on on the board."]:
            self.assertIn("grammar_doubled_word", [f["rule_id"] for f in detect_grammar_and_craft(s, "fiction")], s)
        for s in ["He had never been looked at at a party like that.", "They walked in in the middle of the second act."]:
            self.assertNotIn("grammar_doubled_word", [f["rule_id"] for f in detect_grammar_and_craft(s, "fiction")], s)


class RedTeamGateTests(unittest.TestCase):
    def test_redteam_gate3_blocks_every_attack_and_passes_every_control(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_redteam  # noqa: E402

        res = run_redteam.run()
        misses = [r for r in res["rows"] if not r["ok"]]
        self.assertEqual(misses, [])
        self.assertGreaterEqual(res["adversarial"], 50)


if __name__ == "__main__":
    unittest.main()
