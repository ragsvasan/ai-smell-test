"""Comprehensive tests for the novel-scale hybrid AI-smell engine."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.cliche_detector import detect_chapter_ending_smells, detect_cliches_and_silly
from smell_engine.editorial_corpus import load_editorial_corpus, select_directives_for_batch
from smell_engine.grammar_craft import detect_grammar_and_craft
from smell_engine.html_report import render_html_report
from smell_engine.nlp_utils import estimate_dialogue_ratio, lemma, split_sentences
from smell_engine.parser import parse_manuscript
from smell_engine.profiles import load_profile
from smell_engine.queue_builder import build_next_batch, calibrate_voice, format_batch_markdown
from smell_engine.state import ProjectState
from smell_engine.static_analyzer import analyze_manuscript
from smell_engine.verifier import (
    apply_verified_rewrites,
    generate_unified_diff,
    import_workbench_decisions,
    record_audits,
    record_author_approval,
    stored_suggestion_for,
    submit_and_verify_rewrites,
    verify_rewrite,
)


def _anchor(ms, pid: str):
    from smell_engine.state import stored_anchor
    from smell_engine.verifier import paragraph_anchors
    return stored_anchor(paragraph_anchors(ms).get(pid))


def _approve_stored(state: ProjectState, ms, pid: str) -> None:
    """Simulate the author accepting the stored suggestion for `pid` (as `decide --action accept`)."""
    rewrites = state.load_rewrites()
    para = ms.paragraph_map()[pid]
    rec = stored_suggestion_for(rewrites, para)
    record_author_approval(
        rewrites, para, rec["proposed_text"], rec["verification"],
        source="llm", rationale=rec.get("rationale", ""), rules_applied=rec.get("rules_applied", []),
        allow_delete=bool(rec.get("allow_delete")),
    )
    state.save_rewrites(rewrites)


def _write_sample_fiction_novel(root: Path) -> Path:
    novel_dir = root / "novel"
    novel_dir.mkdir(parents=True, exist_ok=True)

    (novel_dir / "ch01.md").write_text(
        """# Chapter 1: The Harbor

Morning rain tapped against the glass. Mara stood by the pier and watched the ferries dock in gray light. A gull dropped onto a bollard, shook water from its feathers, and screamed at a fisherman hauling wet crates.

She let out a breath she didn't know she was holding. The silence stretched between them, heavy with an unspoken understanding. It wasn't fear—it was relief. Her heart hammered against her ribs, her eyes narrowing, her fingers trembling as the palpable tension lingered in the dim light of the hallway.

"We shouldn't stay here," Mara whispered softly. "Something feels wrong."

"I know," Jonah replied quietly. "Let's head back to the boat before noon."

And in that moment, she realized everything had changed.
""",
        encoding="utf-8",
    )

    (novel_dir / "ch02.md").write_text(
        """# Chapter 2: The Ledger

Rain streaked the narrow window of the boathouse while Jonah sorted through three soggy binders from 1998. The ink on page 14 had bled into blue smears, making the customs stamp nearly unreadable.

A shiver ran down his spine in the dim light of the hallway. The palpable dread lingered as he turned the brittle paper, his jaw tightening, his breath catching. It wasn't anger—it was grief.

***

Outside, Mara bought two coffees from the corner stand and drank hers black while leaning against a rusted van.

Nothing would ever be the same.
""",
        encoding="utf-8",
    )

    (novel_dir / "ch03.md").write_text(
        """# Chapter 3: The Crossing

Fog rolled over the breakwater before dawn. They loaded the crates without talking, checking every knot twice because the ferry captain hated loose rigging.

In the dim light of the hallway, a quiet understanding passed between them. The palpable tension lingered, a symphony of creaking timber, wet rope, and distant engines. She felt a surge of resolve etched across his face.

It was only the beginning.
""",
        encoding="utf-8",
    )

    (novel_dir / "ch04.md").write_text(
        """# Chapter 4: Aftermath

Evening wind rattled the shutters along Harbor Street. Mara counted the remaining bills on the kitchen table: forty-two dollars, two subway tokens, and a crumpled receipt from Pier 9.

She remembered standing in the dim light of the hallway while that palpable silence hung heavy in the air.

And somehow, that was enough.
""",
        encoding="utf-8",
    )

    return novel_dir


def _write_sample_nonfiction_book(root: Path) -> Path:
    book = root / "essay_book.md"
    book.write_text(
        """---
title: Modern Systems
---

# Chapter 1: Foundations

In today's fast-paced world, it is important to note that distributed systems stand as a testament to engineering resilience. Moreover, navigating the complexities of modern infrastructure requires a comprehensive, robust, and seamless methodology. It isn't just about hardware—it's about culture.

Crucially, organizations utilize orchestration to facilitate optimization and foster a sense of alignment across multifaceted teams. Furthermore, this paradigm shift serves as a catalyst for transformative innovation.

```python
# Code blocks must be skipped by the prose analyzer!
def delve_into_tapestry():
    return "it is important to note that this is code"
```

In 2021, our team replaced three legacy message queues with a single partitioned log. Latency at the 99th percentile fell from 420ms to 38ms within two weeks, and pager alerts dropped from nineteen per month to two.

# Chapter 2: Tradeoffs

Here's the thing: scaling is a double-edged sword. Ultimately, unlocking the potential of small teams isn't about tools—it's about ownership. Additionally, leaders must meticulously streamline communication to bridge the gap between strategy and execution.
""",
        encoding="utf-8",
    )
    return book


class TestNovelSmellEngine(unittest.TestCase):
    def test_fiction_scan_detects_cliches_echoes_and_chapter_closers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = _write_sample_fiction_novel(Path(tmp))
            ms = parse_manuscript(novel_dir)
            self.assertEqual(len(ms.chapters), 4)
            self.assertGreaterEqual(len(ms.scenes), 5)  # ch02 has a *** scene break

            profile = load_profile("fiction")
            report = analyze_manuscript(ms, profile)

            self.assertGreater(report["summary"]["severe"], 5)
            self.assertGreater(report["summary"]["lexical_density"], 10.0)

            # Cross-chapter phrase echo ("dim light of the" / "in the dim light") and pet word ("palpable")
            phrase_list = [e["phrase"] for e in report["cross_chapter_echoes"]["phrases"]]
            word_list = [e["word"] for e in report["cross_chapter_echoes"]["words"]]
            self.assertTrue(any("dim light" in p for p in phrase_list), f"Expected dim light echo, got {phrase_list}")
            self.assertIn("palpable", word_list)

            # Macro chapter-arc closer pattern (4/4 chapters end on a short punchy 1-sentence closer)
            macro_signals = {w["signal"] for w in report["macro_warnings"]}
            self.assertIn("repetitive_chapter_closers", macro_signals)

    def test_nonfiction_skips_frontmatter_and_code_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = _write_sample_nonfiction_book(Path(tmp))
            ms = parse_manuscript(book)
            self.assertEqual(len(ms.chapters), 2)

            # Verify code block text was NOT parsed as a prose paragraph
            all_text = "\n".join(p.text for p in ms.paragraphs)
            self.assertNotIn("delve_into_tapestry", all_text)
            self.assertNotIn("title: Modern Systems", all_text)

            profile = load_profile("nonfiction")
            report = analyze_manuscript(ms, profile)
            self.assertGreater(report["summary"]["severe"], 3)
            # Rhetorical shapes are now report-only: count both tiers.
            shapes = sum(1 for r in report["paragraphs"].values() for f in r["findings"] if f.get("tier") == "shape")
            self.assertGreaterEqual(report["summary"]["structural"], 3)
            self.assertGreater(report["summary"]["structural"] + shapes, 5)

            # Clean concrete human paragraph should have low priority
            concrete_para = [p for p in ms.paragraphs if "420ms to 38ms" in p.text][0]
            self.assertEqual(report["paragraphs"][concrete_para.id]["priority_score"], 0)

    def test_anti_regression_gate_catches_bad_llm_rewrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = _write_sample_fiction_novel(Path(tmp))
            ms = parse_manuscript(novel_dir)
            profile = load_profile("fiction")
            report = analyze_manuscript(ms, profile)
            state = ProjectState(novel_dir)
            state.save_scan(report)

            target_para = [p for p in ms.paragraphs if "breath she didn't know" in p.text][0]
            bible = calibrate_voice(ms, report, preserve_terms=["Mara"])

            # Bad rewrite 1: removes breath cliché but injects a brand-new severe tell + echoes 'palpable'
            bad_res = verify_rewrite(
                target_para,
                "A shiver ran down her spine as palpable dread settled over the hall. She hated waiting.",
                profile,
                report,
                voice_bible=bible,
            )
            self.assertFalse(bad_res["passed"])
            self.assertTrue(any("introduced defect" in f.lower() for f in bad_res["hard_failures"]))

            # Bad rewrite 2: injects banned manuscript echo phrase not present in original
            clean_para = [p for p in ms.paragraphs if "bought two coffees" in p.text][0]
            echo_res = verify_rewrite(
                clean_para,
                "Outside, Mara bought two coffees and drank hers black in the dim light of the hallway.",
                profile,
                report,
                voice_bible=bible,
            )
            self.assertFalse(echo_res["passed"])
            self.assertTrue(any("echo" in f.lower() for f in echo_res["hard_failures"]))

            # Bad rewrite 3: drops required preserve_term
            drop_res = verify_rewrite(
                clean_para,
                "Outside, she bought two coffees from the corner stand and drank hers black beside a rusted van.",
                profile,
                report,
                voice_bible=bible,
            )
            self.assertFalse(drop_res["passed"])
            self.assertTrue(any("preserve_term" in f for f in drop_res["hard_failures"]))

            # Good surgical rewrite: eliminates tells and dramatically lowers score
            good_res = verify_rewrite(
                target_para,
                "She exhaled through her nose and leaned her shoulder against the cold damp brick. Nobody spoke. Her hands shook as she reached for the latch.",
                profile,
                report,
                voice_bible=bible,
            )
            self.assertTrue(good_res["passed"], f"Unexpected failures: {good_res}")
            self.assertLess(good_res["score_after"], good_res["score_before"])
            self.assertEqual(good_res["severe_after"], 0)

    def test_full_end_to_end_pipeline_and_incremental_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = _write_sample_fiction_novel(Path(tmp))
            ms = parse_manuscript(novel_dir)
            profile = load_profile("fiction")
            report = analyze_manuscript(ms, profile)
            state = ProjectState(novel_dir)
            state.save_scan(report)

            bible = calibrate_voice(ms, report)
            state.save_voice_bible(bible)

            # Pull token-efficient batch packet
            packet = build_next_batch(state, ms, max_scenes=2, max_words=1500)
            self.assertGreater(len(packet["scenes"]), 0)
            md = format_batch_markdown(packet)
            self.assertIn("Cross-Chapter Echo Banlist", md)
            self.assertIn("Voice Bible Targets", md)

            # Submit an LLM audit
            target_para = [p for p in ms.paragraphs if "breath she didn't know" in p.text][0]
            audit_res = record_audits(
                state,
                {
                    "scene_ids": [target_para.scene_id],
                    "audits": [
                        {
                            "paragraph_id": target_para.id,
                            "issues": [
                                {
                                    "category": "subtext_overexplained",
                                    "severity": "high",
                                    "quote": "heavy with an unspoken understanding",
                                    "explanation": "Spells out emotion instead of showing action.",
                                }
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(audit_res["issues_recorded"], 1)

            # Submit verified rewrite
            rw_res = submit_and_verify_rewrites(
                state,
                ms,
                profile,
                {
                    "scene_ids": [target_para.scene_id],
                    "rewrites": [
                        {
                            "paragraph_id": target_para.id,
                            "original_hash": target_para.content_hash,
                            "action": "SURGICAL_REWRITE",
                            "replacements": {"0": "She exhaled.", "2": ""},
                            "rationale": "Cut breath/heart/unspoken clichés and the dash pivot; kept the scene's own hallway.",
                        }
                    ],
                },
            )
            self.assertEqual(rw_res["verified"], 1)
            self.assertEqual(rw_res["needs_revision"], 0)

            # Diff should show exact change without touching heading
            diff = generate_unified_diff(state, ms)
            self.assertIn("-She let out a breath she didn't know she was holding.", diff)
            self.assertIn("+She exhaled. The silence stretched between them", diff)

            # Gate-passed suggestions are never applied until the author approves them
            self.assertEqual(apply_verified_rewrites(state, ms, dry_run=False)["paragraphs_applied"], 0)
            _approve_stored(state, ms, target_para.id)

            # Apply + verify backup + verify untouched headings & density drop
            apply_res = apply_verified_rewrites(state, ms, dry_run=False, backup=True)
            self.assertEqual(apply_res["paragraphs_applied"], 1)
            self.assertEqual(len(apply_res["backups"]), 1)
            self.assertTrue(Path(apply_res["backups"][0]).exists())

            updated_text = (novel_dir / "ch01.md").read_text(encoding="utf-8")
            self.assertTrue(updated_text.startswith("# Chapter 1: The Harbor"))
            self.assertNotIn("breath she didn't know", updated_text)
            self.assertIn("She exhaled. The silence stretched between them", updated_text)

            # Re-scan confirms severe flags dropped & HTML report renders cleanly
            ms2 = parse_manuscript(novel_dir)
            report2 = analyze_manuscript(ms2, profile)
            self.assertLess(report2["summary"]["severe"], report["summary"]["severe"])
            html = render_html_report(
                ms2,
                report2,
                audits=state.load_audits(),
                rewrites=state.load_rewrites(),
                baseline=state.load_baseline(),
            )
            self.assertIn("Prose Review Workbench", html)
            self.assertIn("Review &amp; Rewrite", html)
            self.assertIn("Save My Rewrite", html)

    def test_cliche_tautology_and_silly_constructions_detector(self) -> None:
        sample = (
            "He smelled like he always smelled, standing in a deafening silence. "
            "She shrugged her shoulders like something out of a movie, though a turn signal sounds like every other turn signal "
            "and it the reason was because on Tuesday."
        )
        hits = detect_cliches_and_silly(sample)
        ids = {h["rule_id"] for h in hits}
        self.assertIn("silly_circular_always", ids)
        self.assertIn("cliche_dead_idiom", ids)
        self.assertIn("silly_pleonasm", ids)
        self.assertIn("silly_lazy_comparison", ids)
        self.assertIn("silly_tautology_noun", ids)
        self.assertIn("silly_circular_phrase", ids)

    def test_chapter_ending_machine_like_closer_detector(self) -> None:
        # Foreshadowing + mic-drop
        h1 = detect_chapter_ending_smells("I didn't know then that this was the last time.", is_chapter_end=True)
        ids1 = {h["rule_id"] for h in h1}
        self.assertIn("closer_foreshadowing", ids1)
        self.assertIn("closer_mic_drop", ids1)

        # Thesis wrap + binary button + fade-out + rare-motif bookend echo
        h2 = detect_chapter_ending_smells(
            "She packed her bag and closed the door. That was the difference between leaving rather than staying, and the brass kettle sat in the dark.",
            first_para_text="A battered kettle rattled on the back burner while Mara sorted the mail.",
            is_chapter_end=True,
            rare_doc_lemmas={"kettle"},
        )
        ids2 = {h["rule_id"] for h in h2}
        self.assertIn("closer_thesis_wrap", ids2)
        self.assertIn("closer_binary_button", ids2)
        self.assertIn("closer_cinematic_fade", ids2)
        self.assertIn("closer_bookend_echo", ids2)

        # Common words ('while', 'behind', 'walked') must NEVER trigger closer_bookend_echo
        h_common = detect_chapter_ending_smells(
            "He walked along the block while the traffic cleared behind him.",
            first_para_text="While she waited behind the counter, two people walked past.",
            is_chapter_end=True,
            rare_doc_lemmas={"lantern"},
        )
        self.assertNotIn("closer_bookend_echo", {h["rule_id"] for h in h_common})

    def test_fortified_grammar_and_editorial_corpus(self) -> None:
        sample = (
            "She could of waited at a apple stand, however, the the bus made a decision to leave "
            "in order to beat traffic. He was escorted by guards and was handed a receipt by the clerk. "
            "She started to walk and began to speak at the back of the room by the edge of the table "
            "near the door of the hall."
        )
        hits = detect_grammar_and_craft(sample, profile_name="fiction")
        ids = {h["rule_id"] for h in hits}
        self.assertIn("grammar_eggcorn_of", ids)
        self.assertIn("grammar_article_mismatch", ids)
        self.assertIn("grammar_comma_splice", ids)
        self.assertIn("grammar_doubled_word", ids)
        self.assertIn("craft_verb_murder", ids)
        self.assertIn("craft_wordy_bloat", ids)
        self.assertIn("craft_passive_cluster", ids)
        self.assertIn("craft_hedged_verb_cluster", ids)
        self.assertIn("craft_prep_chain", ids)

        # Ensure phonetic a/an exceptions do NOT false-positive
        clean_articles = "She spent an hour at a university with a one-way ticket and an honest guide."
        art_hits = [h for h in detect_grammar_and_craft(clean_articles) if h["rule_id"] == "grammar_article_mismatch"]
        self.assertEqual(art_hits, [])

        # Editorial corpus loads and selects deterministic directives for triggered rules
        corpus = load_editorial_corpus()
        self.assertGreaterEqual(len(corpus), 20)
        selected = select_directives_for_batch("fiction", {"grammar_comma_splice", "closer_mic_drop", "silly_circular_always"})
        sel_ids = {d["id"] for d in selected}
        self.assertIn("ED-08", sel_ids)
        self.assertIn("ED-13", sel_ids)
        self.assertIn("ED-15", sel_ids)
        self.assertIn("ED-21", sel_ids)

    def test_v21_nlp_hollow_anti_invention_and_delete_split(self) -> None:
        # 1. Abbreviation-safe sentence splitter & irregular lemmatizer
        sents = split_sentences("Mr. Patel met Dr. Lin outside St. Anthony's at 4.25 p.m... Nobody blinked. She left.")
        self.assertEqual(len(sents), 3, f"Got {sents}")
        self.assertEqual(lemma("felt"), lemma("feels"))
        self.assertEqual(lemma("went"), lemma("goes"))
        self.assertEqual(lemma("morning"), "morning")
        self.assertEqual(lemma("ceiling"), "ceiling")
        self.assertGreater(estimate_dialogue_ratio("You'd better believe it, I told her. Stay away, she said."), 0.4)

        # 2. Hollow assertions, restatements, and any-other comparison tautologies
        hollow_txt = (
            "Then she picked it up, and she knew as she picked it up that she was picking it up. "
            "Inside, the radiators were doing what prewar radiators do. "
            "A turn signal sounds like any other turn signal. "
            "There was nothing for a second, and then everything at once."
        )
        h_ids = {h["rule_id"] for h in detect_cliches_and_silly(hollow_txt, profile_name="fiction")}
        self.assertIn("silly_hollow_knowing", h_ids)
        self.assertIn("silly_restatement_tautology", h_ids)
        self.assertIn("silly_tautology_noun", h_ids)
        self.assertIn("silly_scale_flip", h_ids)

        # 3. Anti-invention guard blocks hallucinated props/seasons/times + unresolved defect guard + DELETE & SPLIT
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "bike_scene.md"
            doc.write_text(
                "# Chapter 1\n\n"
                "Back on the bike path, I stopped at a red light and opened an old photo folder on my phone.\n\n"
                "A turn signal sounds like every other turn signal, or why one memory wouldn't come forward without dragging the other one up behind it.\n\n"
                "I did not call anyone that night to tell them about it.\n",
                encoding="utf-8",
            )
            ms = parse_manuscript(doc)
            prof = load_profile("fiction")
            rep = analyze_manuscript(ms, prof)
            state = ProjectState(doc)
            state.save_scan(rep)

            p_mid = ms.paragraphs[1]
            p_end = ms.paragraphs[2]

            # Hallucinated 'passenger seat' + 'twice' + 'autumn' must FAIL
            inv_res = verify_rewrite(
                p_mid,
                "I dropped the phone onto the passenger seat twice that autumn.",
                prof,
                rep,
                manuscript=ms,
            )
            self.assertFalse(inv_res["passed"])
            self.assertTrue(any("invented" in f.lower() for f in inv_res["hard_failures"]), inv_res)

            # Unresolved tautology ('every other' -> 'any other') must FAIL
            unres = verify_rewrite(
                p_mid,
                "A turn signal sounds like any other turn signal.",
                prof,
                rep,
                manuscript=ms,
            )
            # Comparison tautology is a rhetorical SHAPE (often deliberate, e.g. "sounds like any
            # other X" making the point that it is indistinguishable): reported, never gate-blocking.
            self.assertTrue(unres["passed"], unres)
            self.assertTrue(any(f["rule"] == "Tautological Comparison" for f in unres["remaining_findings"]), unres)

            # First-class DELETE of gratuitous 1-sentence mic-drop closer + hash remapping on remaining paragraphs
            sub = submit_and_verify_rewrites(
                state,
                ms,
                prof,
                {
                    "scene_ids": [p_end.scene_id],
                    "rewrites": [
                        {
                            "paragraph_id": p_end.id,
                            "original_hash": p_end.content_hash,
                            "proposed_text": "",
                            "allow_delete": True,
                            "rationale": "Cut standalone mic-drop line.",
                            "rules_applied": ["ED-08"],
                        }
                    ],
                },
            )
            self.assertEqual(sub["verified"], 1, sub)
            _approve_stored(state, ms, p_end.id)
            apply_res = apply_verified_rewrites(state, ms, dry_run=False, backup=False)
            self.assertEqual(apply_res["paragraphs_applied"], 1)
            after_txt = doc.read_text(encoding="utf-8")
            self.assertNotIn("did not call anyone", after_txt)
            self.assertNotIn("\n\n\n", after_txt)

    def test_workbench_custom_rewrite_and_dismiss_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = _write_sample_fiction_novel(Path(tmp))
            ms = parse_manuscript(novel_dir)
            profile = load_profile("fiction")
            report = analyze_manuscript(ms, profile)
            state = ProjectState(novel_dir)
            state.save_scan(report)

            p0 = ms.paragraphs[1]
            p1 = ms.paragraphs[2]
            imp = import_workbench_decisions(
                state,
                ms,
                profile,
                {
                    "decisions": [
                        {
                            "paragraph_id": p0.id,
                            "original_hash": p0.content_hash,
                            "anchor": _anchor(ms, p0.id),
                            "action": "custom",
                            "proposed_text": "She exhaled. The silence stretched between them, heavy with an unspoken understanding. It wasn't fear—it was relief. Her heart hammered against her ribs, her eyes narrowing, her fingers trembling as the palpable tension lingered in the dim light of the hallway.",
                        },
                        {
                            "paragraph_id": p1.id,
                            "original_hash": p1.content_hash,
                            "anchor": _anchor(ms, p1.id),
                            "action": "dismissed",
                            "proposed_text": "",
                        },
                    ]
                },
            )
            self.assertEqual(imp["custom_rewrites"], 1)
            self.assertEqual(imp["dismissed"], 1)
            stored = state.load_rewrites()
            self.assertEqual(stored[p0.id]["source"], "user")
            self.assertEqual(stored[p0.id]["status"], "approved")
            self.assertEqual(stored[p1.id]["status"], "dismissed")

    def test_cli_smoke_and_legacy_lint_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = _write_sample_nonfiction_book(Path(tmp))
            html_out = Path(tmp) / "out.html"

            # New novel_smell.py CLI
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "novel_smell.py"), "scan", str(book), "--profile", "nonfiction", "--html", str(html_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Scan complete (nonfiction)", proc.stdout)
            self.assertTrue(html_out.exists())

            # Status subcommand
            proc_st = subprocess.run(
                [sys.executable, str(REPO_ROOT / "novel_smell.py"), "status", str(book), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_st.returncode, 0, proc_st.stderr)
            st_data = json.loads(proc_st.stdout)
            self.assertEqual(st_data["profile"], "nonfiction")

            # Legacy lint.py must continue working untouched
            proc_legacy = subprocess.run(
                [sys.executable, str(REPO_ROOT / "lint.py"), "--json", str(book)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_legacy.returncode, 0, proc_legacy.stderr)
            legacy_data = json.loads(proc_legacy.stdout)
            self.assertGreater(legacy_data["summary"]["severe"], 0)

            # review-one + decide --action custom --apply updates the file cleanly
            proc_ro = subprocess.run(
                [sys.executable, str(REPO_ROOT / "novel_smell.py"), "review-one", str(book), "--filter", "all", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ro.returncode, 0, proc_ro.stderr)
            ro_data = json.loads(proc_ro.stdout)
            pid = ro_data["item"]["id"]

            from tests_author_cli import author_cli  # the author at a terminal: full rewrite allowed

            proc_dc = author_cli(*(
                [
                    "decide",
                    str(book),
                    "--id",
                    pid,
                    "--action",
                    "custom",
                    "--text",
                    "Distributed systems fail in small, ordinary ways long before they hit headlines. Teams keep them running with clear ownership and simple tools.",
                    "--apply",
                ]
            ))
            self.assertEqual(proc_dc.returncode, 0, proc_dc.stderr)
            dc_data = json.loads(proc_dc.stdout)
            self.assertEqual(dc_data["applied"]["paragraphs_applied"], 1)
            self.assertIn("clear ownership and simple tools", book.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
