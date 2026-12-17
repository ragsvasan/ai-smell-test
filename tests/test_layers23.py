"""Layer 2 (triage contract) and Layer 3 (fidelity verifier, rulings, hooks) tests."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.fidelity import check_fidelity, rebuild_paragraph
from smell_engine.parser import parse_manuscript
from smell_engine.profiles import load_profile
from smell_engine.state import ProjectState
from smell_engine.static_analyzer import analyze_manuscript
from smell_engine.verifier import resolve_llm_action, verify_rewrite

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]
SCENE = (
    "# Chapter One\n\n"
    "I parked across from her building and left the engine running. The radio was on low. Rachel had said she would be home by eight.\n\n"
    "\"Yeah,\" Helen said, when I finally called. \"I know.\"\n\n"
    "I sat there a while longer. The streetlight above the car flickered and steadied. I thought about what I would say if she came down, and then I stopped thinking about it.\n\n"
    "She told me later that she had seen the car from the window.\n\n"
    "The bells across the river rang on until dark.\n"
)
P3 = "ch01:s01:p003"


def _cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess[str]:
    import os
    child_env = {k: v for k, v in os.environ.items() if k != "NOVEL_PROJECT"}
    child_env.update(env or {})
    return subprocess.run([*CLI, *args], capture_output=True, text=True, cwd=str(REPO_ROOT), env=child_env)


class FidelityUnitTests(unittest.TestCase):
    def _fid(self, original: str, proposed: str, scene: str | None = None) -> dict:
        return check_fidelity(original, proposed, scene or original)

    def test_regression_rebuild_keeps_untouched_sentences_byte_identical(self) -> None:
        text = "First one stays.  Second goes away. Third is replaced. Fourth stays too!"
        out = rebuild_paragraph(text, {1: "", 2: "Third is new."})
        self.assertEqual(out, "First one stays.  Third is new. Fourth stays too!")
        with self.assertRaises(ValueError):
            rebuild_paragraph(text, {9: "x"})

    def test_exploit_open_set_invention_blocked(self) -> None:
        orig = "I sat there a while longer. The streetlight flickered."
        cases = {
            "sentence-initial name": "Priya would have told me to go home. The streetlight flickered.",
            "spelled number": "I sat there two hours. The streetlight flickered.",
            "season": "I sat there that autumn. The streetlight flickered.",
            "clock time": "I sat there until nine o'clock. The streetlight flickered.",
            "second person": "You sit there a while longer, the way you do. The streetlight flickered.",
            "tense flip": "I sit there a while longer. The streetlight flickers. I think about it. I wait.",
        }
        for label, proposed in cases.items():
            res = self._fid(orig + " I waited. I thought about it.", proposed if label == "tense flip" else proposed)
            self.assertTrue(res["hard"], f"{label} passed: {proposed}")

    def test_exploit_fabricated_quote_and_speaker_swap_blocked(self) -> None:
        orig = "She thanked me for the spa, and said nobody ever checked whether she could leave the house."
        quoted = 'She thanked me. "You actually checked my schedule first," she said.'
        self.assertTrue(self._fid(orig, quoted)["hard"])
        swap_orig = '"Yeah," Helen said, when I finally called.'
        swap = '"Yeah," Rachel said, when I finally called.'
        self.assertTrue(self._fid(swap_orig, swap, scene=swap_orig + " Rachel was asleep.")["hard"])

    def test_regression_ordinary_edits_not_blocked(self) -> None:
        orig = "I sat there a while longer, waiting. I thought about what I would say."
        for proposed in (
            "I sat there, ready to spring out if she came down. I thought about what I would say.",
            "I sat there while the words started to march in order. I thought about what I would say.",
            "I sat there a while. I thought about what I would say.",
        ):
            res = self._fid(orig, proposed)
            self.assertFalse(res["hard"], f"{proposed}: {res['hard']}")

    def test_regression_new_noun_is_badged_not_blocked(self) -> None:
        orig = "I sat in the car a while longer."
        res = self._fid(orig, "I sat in the car a while longer, staring at the hallway.")
        self.assertFalse(res["hard"])
        self.assertIn("hallway", res["new_nouns"])


class TriageContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text(SCENE, encoding="utf-8")
        self.assertEqual(_cli("scan", str(self.book), "--profile", "fiction").returncode, 0)
        self.ms = parse_manuscript(self.book)
        self.p3 = self.ms.paragraph_map()[P3]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _submit(self, item: dict) -> dict:
        item = {"paragraph_id": P3, "original_hash": self.p3.content_hash, **item}
        f = self.book.parent / "rw.json"
        f.write_text(json.dumps({"scene_ids": ["ch01:s01"], "rewrites": [item]}), encoding="utf-8")
        return json.loads(_cli("submit-rewrites", str(self.book), "--input", str(f)).stdout)

    def test_regression_surgical_rewrite_changes_only_declared_sentence(self) -> None:
        res = self._submit({"action": "SURGICAL_REWRITE", "replacements": {"2": "I thought about what I would say, then stopped."}})
        self.assertEqual(res["verified"], 1, res)
        rec = ProjectState(self.book).load_rewrites()[P3]
        sents = self.p3.text.split(". ")
        self.assertTrue(rec["proposed_text"].startswith(sents[0] + ". " + sents[1] + ". "))
        self.assertEqual(rec["verification"]["changed_sentences"], [2])

    def test_regression_cut_span_and_free_form_cut_cap(self) -> None:
        cut = self._submit({"action": "CUT_SPAN", "cut_sentences": [1]})
        self.assertEqual(cut["verified"], 1, cut)
        self.assertEqual(ProjectState(self.book).load_rewrites()[P3]["proposed_text"],
                         "I sat there a while longer. I thought about what I would say if she came down, and then I stopped thinking about it.")
        gut = self._submit({"action": "CUT_SPAN", "cut_sentences": [1, 2]})
        self.assertEqual(gut["needs_revision"], 1)  # an LLM may trim, not gut, a paragraph
        free = self._submit({"proposed_text": "I sat there a while longer."})
        self.assertEqual(free["needs_revision"], 1)
        self.assertTrue(any("CUT_SPAN" in h for h in free["results"][0]["hard_failures"]))

    def test_regression_triage_errors_are_explicit(self) -> None:
        for item, needle in (
            ({"action": "KEEP_VOICE"}, "defense"),
            ({"action": "CUT_SPAN", "cut_sentences": [7]}, "out of range"),
            ({"action": "SURGICAL_REWRITE", "replacements": {}}, "replacements"),
            ({"action": "BOGUS"}, "Unknown action"),
        ):
            res = self._submit(item)
            self.assertIn(needle, res["results"][0]["error"])

    def test_regression_keep_voice_is_a_suggestion_the_author_confirms(self) -> None:
        res = self._submit({"action": "KEEP_VOICE", "defense": "Deliberate stillness before the reveal."})
        self.assertEqual(res["results"][0]["status"], "suggest_keep")
        review = _cli("review-one", str(self.book), "--filter", "suggested", "--index", "0").stdout
        self.assertIn("KEEP_VOICE", review)
        before = self.book.read_bytes()
        self.assertEqual(_cli("decide", str(self.book), "--id", P3, "--action", "accept").returncode, 0)
        self.assertEqual(ProjectState(self.book).load_rewrites()[P3]["status"], "dismissed")
        self.assertEqual(json.loads(_cli("apply", str(self.book)).stdout)["paragraphs_applied"], 0)
        self.assertEqual(self.book.read_bytes(), before)

    def test_exploit_llm_cannot_delete_dialogue_paragraph(self) -> None:
        p2 = self.ms.paragraph_map()["ch01:s01:p002"]
        f = self.book.parent / "rw.json"
        f.write_text(json.dumps({"rewrites": [{"paragraph_id": p2.id, "original_hash": p2.content_hash,
                                                "action": "CUT_SPAN", "delete_paragraph": True}]}), encoding="utf-8")
        res = json.loads(_cli("submit-rewrites", str(self.book), "--input", str(f)).stdout)
        self.assertEqual(res["needs_revision"], 1)
        self.assertTrue(any("dialogue" in h for h in res["results"][0]["hard_failures"]))

    def test_regression_rule_voice_drops_phrase_book_wide(self) -> None:
        book = self.book.parent / "voice.md"
        book.write_text("# Chapter One\n\nHe answered without missing a beat and left.\n\n"
                        "She replied without missing a beat, as always.\n\nThe bells rang on until dark.\n", encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        rep = ProjectState(book).load_scan()["paragraphs"]
        self.assertTrue(rep["ch01:s01:p002"]["is_candidate"])
        refused = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "rule-voice")
        self.assertEqual(refused.returncode, 1)  # book-wide relaxation: interactive author only
        self.assertFalse((ProjectState(book).load_voice_bible() or {}).get("ruled_voice"))
        import novel_smell
        args = novel_smell.build_parser().parse_args(["decide", str(book), "--id", "ch01:s01:p001", "--action", "rule-voice"])
        with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(novel_smell.cmd_decide(args), 0)
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        rep = ProjectState(book).load_scan()["paragraphs"]
        self.assertFalse(rep["ch01:s01:p002"]["is_candidate"])
        self.assertTrue(any(f.get("ruled_voice") for f in rep["ch01:s01:p002"]["findings"]))

    def test_regression_external_verifier_block_warn_and_not_run(self) -> None:
        state = ProjectState(self.book)
        cfg = state.dir / "config.json"
        for code, mode, expect_pass, needle in ((1, "block", False, "flagged"), (1, "warn", True, "flagged"),
                                                (2, "block", False, "DID NOT RUN"), (2, "warn", True, "DID NOT RUN"),
                                                (1, "Block", False, "flagged")):
            cfg.write_text(json.dumps({"external_verifiers": [{"name": "probe", "mode": mode, "cmd": [
                sys.executable, "-c", f"import sys; print('restatement found'); sys.exit({code})", "{file}"]}]}),
                encoding="utf-8")
            res = self._submit({"action": "SURGICAL_REWRITE", "replacements": {"2": "I thought about what I would say, then stopped."}})
            r = res["results"][0]
            self.assertEqual(r["passed"], expect_pass, (mode, code, r))
            self.assertTrue(any(needle in m for m in r["hard_failures"] + r["warnings"]), r)
            state.save_rewrites({})

    def test_regression_post_apply_hook_runs(self) -> None:
        marker = self.book.parent / "rebuilt.txt"
        (ProjectState(self.book).dir / "config.json").write_text(json.dumps({"post_apply_hook": {
            "cmd": [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ok')"]}}), encoding="utf-8")
        self.assertEqual(_cli("decide", str(self.book), "--id", P3, "--action", "custom", "--text",
                              "I sat there a while longer. The streetlight above the car flickered. I thought about what I would say if she came down, and then I stopped thinking about it.").returncode, 0)
        res = json.loads(_cli("apply", str(self.book)).stdout)
        self.assertEqual(res["paragraphs_applied"], 1)
        self.assertTrue(res["post_apply_hook"]["ran"])
        self.assertTrue(marker.exists())

    def test_regression_packet_v3_contract(self) -> None:
        packet = json.loads(_cli("next-batch", str(self.book), "--scenes", "1", "--format", "json").stdout)
        self.assertEqual(packet["packet_version"], 3)
        self.assertIn("KEEP_VOICE", packet["submission_schemas"]["submit_rewrites"]["_contract"])
        roles = {p["role"] for sc in packet["scenes"] for p in sc["passages"]}
        self.assertTrue(roles <= {"candidate", "context"})
        for sc in packet["scenes"]:
            for p in sc["passages"]:
                if p["role"] == "candidate":
                    self.assertTrue(p["sentences"])

    def test_regression_gate_counts_defects_not_rule_ids(self) -> None:
        book = self.book.parent / "two.md"
        book.write_text("# Chapter One\n\nShe answered without missing a beat. He left without missing a beat.\n\n"
                        "The bells rang on until dark.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        prof = load_profile("fiction")
        rep = analyze_manuscript(ms, prof)
        p = ms.paragraphs[0]
        partial = "She answered at once. He left without missing a beat."
        llm = verify_rewrite(p, partial, prof, rep, manuscript=ms, llm=True, action="surgical", target_sentences=[0])
        self.assertTrue(llm["passed"], llm)  # one of two defects fixed: count decreased


class AdversaryRound1Tests(unittest.TestCase):
    def _fid(self, o: str, p: str, scene: str | None = None, strict: bool = True) -> dict:
        return check_fidelity(o, p, scene or o, strict=strict)

    def test_exploit_invented_name_substring_grounding(self) -> None:
        o = "He slipped at the bottom of the stairs tomorrow, I knew."
        r = self._fid(o, "He slipped at the bottom of the stairs, and Tom watched him fall.", strict=False)
        self.assertTrue(any("Tom" in h or "tom" in h for h in r["hard"]), r)
        r2 = self._fid("We met in the afternoon.", "We met at noon.", scene="We met in the afternoon.", strict=False)
        self.assertTrue(r2["hard"], r2)

    def test_exploit_actor_and_number_swap(self) -> None:
        scene = "Ravi stabbed the man. Mira watched. They had two cars and waited three days."
        self.assertTrue(self._fid("Ravi stabbed the man.", "Mira stabbed the man.", scene)["hard"])
        self.assertTrue(self._fid("We waited three days.", "We waited two days.", scene)["hard"])

    def test_exploit_dialogue_negation_and_speaker_swap(self) -> None:
        self.assertTrue(self._fid('"I never touched her," Ravi said.', '"I touched her," Ravi said.')["hard"])
        self.assertTrue(self._fid('"Go," he said, and left.', '"Go," she said, and left.')["hard"])

    def test_exploit_emdash_dialogue_fabrication(self) -> None:
        o = "— I will wait for the bus, he said."
        self.assertTrue(self._fid(o, "— I will kill her at the bottom of the stairs, he said.")["hard"])

    def test_exploit_cut_span_drops_facts(self) -> None:
        o = "He had waited three days for the letter. It came on the fourth morning. Ravi read it twice and burned it."
        out = rebuild_paragraph(o, {0: "", 2: ""})
        r = self._fid(o, out, scene=o + " Later she asked Ravi about it.")
        self.assertTrue(any("Number" in h for h in r["hard"]) and any("Name" in h for h in r["hard"]), r)

    def test_exploit_cut_span_orphans_closing_quote(self) -> None:
        o = "“I went home. I slept until noon.” He nodded and left the room."
        from smell_engine.fidelity import sentence_spans
        self.assertEqual(len(sentence_spans(o)), 2)  # the quote is one unit
        out = rebuild_paragraph(o, {0: ""})
        self.assertEqual(out, "He nodded and left the room.")
        r = self._fid(o, out)
        self.assertTrue(any("Dialogue" in h for h in r["hard"]), r)

    def test_exploit_new_verbs_badged(self) -> None:
        r = self._fid("She stood at the bottom of the stairs.", "She stabbed him at the bottom of the stairs.", strict=False)
        self.assertIn("stab", r["new_verbs"])

    def test_exploit_surgical_injects_heading_and_scene_break(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.md"
            f.write_text("# One\n\nShe waited. He left. It rained.\n", encoding="utf-8")
            para = parse_manuscript(f).paragraphs[0]
            for bad in ("It rained.\n\n* * *\n\n# the end", "# Heading", "<!-- note -->"):
                with self.assertRaises(ValueError):
                    resolve_llm_action(para, {"action": "SURGICAL_REWRITE", "replacements": {"2": bad}})

    def test_exploit_manifest_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outside.md").write_text("# X\n\n---\n\nOutside prose.\n", encoding="utf-8")
            proj = root / "book"
            (proj / "drafts").mkdir(parents=True)
            (proj / "notes").mkdir()
            (proj / "drafts" / "s1.md").write_text("# S\n\n*note*\n\n---\n\nInside prose.\n", encoding="utf-8")
            (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
                {"title": "A", "scenes": [{"file": "s1.md"}, {"file": "../outside.md"}, {"file": str(root / "outside.md")}]}]}]}),
                encoding="utf-8")
            ms = parse_manuscript(proj)
            self.assertTrue(all(str(proj.resolve()) in f for f in ms.files), ms.files)
            self.assertEqual([p.text for p in ms.paragraphs], ["Inside prose."])

    def test_exploit_drafts_scene_break_not_headnote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "book"
            (proj / "drafts").mkdir(parents=True)
            (proj / "notes").mkdir()
            (proj / "drafts" / "s1.md").write_text(
                "# Scene\n\nShe walked out first.\n\nHe followed later.\n\n---\n\nThe end came.\n", encoding="utf-8")
            (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
                {"title": "A", "scenes": [{"file": "s1.md"}]}]}]}), encoding="utf-8")
            texts = [p.text for p in parse_manuscript(proj).paragraphs]
            self.assertEqual(texts, ["She walked out first.", "He followed later.", "The end came."])

    def test_exploit_scene_ids_without_rewrites_stay_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "book.md"
            book.write_text("# One\n\nShe answered without missing a beat and left.\n\nThe bells rang until dark.\n", encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            before = {q["scene_id"]: q["status"] for q in ProjectState(book).load_queue()["items"]}
            f = Path(tmp) / "rw.json"
            f.write_text(json.dumps({"scene_ids": list(before), "rewrites": []}), encoding="utf-8")
            _cli("submit-rewrites", str(book), "--input", str(f))
            after = {q["scene_id"]: q["status"] for q in ProjectState(book).load_queue()["items"]}
            self.assertEqual(before, after)


class DefenseRound1Tests(unittest.TestCase):
    def test_regression_headnote_continuation_paragraph_starting_with_letter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "book"
            (proj / "drafts").mkdir(parents=True)
            (proj / "notes").mkdir()
            f = proj / "drafts" / "s1.md"
            f.write_text("# T\n\n*Chronology slot 3.*\n\nDirectly extends craft-notes #12.\n\n---\n\nShe left at dawn.\n", encoding="utf-8")
            (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
                {"title": "A", "scenes": [{"file": "s1.md"}]}]}]}), encoding="utf-8")
            self.assertEqual([p.text for p in parse_manuscript(proj).paragraphs], ["She left at dawn."])
            self.assertEqual([p.text for p in parse_manuscript(f).paragraphs], ["She left at dawn."])

    def test_regression_packet_sentence_indices_match_resolve_llm_action(self) -> None:
        from smell_engine.fidelity import sentence_spans
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text('# One\n\nShe sat. "Get me a drink first. Dirty martini." He answered without missing a beat.\n\n'
                            "The bells rang until dark.\n", encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            packet = json.loads(_cli("next-batch", str(book), "--scenes", "1", "--format", "json").stdout)
            passage = next(p for sc in packet["scenes"] for p in sc["passages"] if p["role"] == "candidate")
            para = parse_manuscript(book).paragraph_map()[passage["paragraph_id"]]
            self.assertEqual(len(passage["sentences"]), len(sentence_spans(para.text)))
            n = len(passage["sentences"])
            _a, out, _d, _t = resolve_llm_action(para, {"action": "CUT_SPAN", "cut_sentences": [n - 1]})
            self.assertNotIn(passage["sentences"][-1], out)

    def test_regression_first_person_contractions_and_possessives_not_names(self) -> None:
        t = "The car is late. I wait and I'm cold. It's fine."
        self.assertEqual(check_fidelity(t, "The car is late. I wait, cold. It's fine.", t, strict=True)["hard"], [])
        o = "We waited for Dey to leave. The rain kept on. We watched Dey's car turn the corner."
        self.assertEqual(check_fidelity(o, rebuild_paragraph(o, {2: ""}), o, strict=True)["hard"], [])

    def test_regression_cut_span_in_softwrapped_italic_paragraph_passes_gate(self) -> None:
        from smell_engine.fidelity import changed_sentence_indices
        text = ("*I wish,* Sonam says, and stops. *I wish I could have joy. With a\\nman. Simple joy, nothing more than that. "
                "Is that a wrong thing to wish.*")
        out = rebuild_paragraph(text, {0: ""})
        self.assertEqual(changed_sentence_indices(text, out), [0])

    def test_regression_import_accepted_keep_voice_dismisses_not_applies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "book.md"
            book.write_text(SCENE, encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            p3 = parse_manuscript(book).paragraph_map()[P3]
            f = Path(tmp) / "rw.json"
            f.write_text(json.dumps({"rewrites": [{"paragraph_id": P3, "original_hash": p3.content_hash,
                                                    "action": "KEEP_VOICE", "defense": "voice"}]}), encoding="utf-8")
            _cli("submit-rewrites", str(book), "--input", str(f))
            from smell_engine.state import stored_anchor
            from smell_engine.verifier import paragraph_anchors
            dec = Path(tmp) / "dec.json"
            dec.write_text(json.dumps({"decisions": [{"paragraph_id": P3, "original_hash": p3.content_hash,
                                                       "anchor": stored_anchor(paragraph_anchors(parse_manuscript(book))[P3]),
                                                       "action": "accepted", "proposed_text": p3.text}]}), encoding="utf-8")
            before = book.read_bytes()
            out = json.loads(_cli("apply-decisions", str(book), "--input", str(dec), "--apply").stdout)
            self.assertEqual(ProjectState(book).load_rewrites()[P3]["status"], "dismissed")
            self.assertEqual(out.get("applied", {}).get("paragraphs_applied", 0), 0)
            self.assertEqual(book.read_bytes(), before)

    def test_regression_manifest_duplicate_entry_parsed_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "book"
            (proj / "drafts").mkdir(parents=True)
            (proj / "notes").mkdir()
            (proj / "drafts" / "s1.md").write_text("# S\n\n*n*\n\n---\n\nOne.\n\nTwo.\n", encoding="utf-8")
            (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
                {"title": "A", "scenes": [{"file": "s1.md"}, {"file": "drafts/s1.md"}, {"file": "s1.md"}]}]}]}), encoding="utf-8")
            ms = parse_manuscript(proj)
            self.assertEqual(len(ms.files), 1)
            self.assertEqual(len(ms.paragraphs), 2)

    def test_regression_two_compiled_copies_without_drafts_is_ambiguous(self) -> None:
        from smell_engine.parser import SourceAmbiguityError, resolve_sources
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "full-manuscript.md").write_text("# A\n\nText.\n", encoding="utf-8")
            (d / "full-manuscript-v2.md").write_text("# A\n\nText.\n", encoding="utf-8")
            with self.assertRaises(SourceAmbiguityError):
                resolve_sources(d)

    def test_regression_allcaps_words_not_flagged_as_acronyms(self) -> None:
        from smell_engine.grammar_craft import _check_article_mismatch
        self.assertEqual(_check_article_mismatch("It was a HUGE mistake. She took a LOT. a MEDIUM build. a NASA team."), [])
        self.assertTrue(_check_article_mismatch("a FBI agent"))
        self.assertFalse(_check_article_mismatch("an FBI agent"))

    def test_regression_ruled_voice_and_no_candidate_scene_leave_queue(self) -> None:
        import novel_smell
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text("# One\n\nHe answered without missing a beat and left.\n\n* * *\n\nThe bells rang until dark.\n",
                            encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            args = novel_smell.build_parser().parse_args(["decide", str(book), "--id", "ch01:s01:p001", "--action", "rule-voice"])
            with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(novel_smell.cmd_decide(args), 0)
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            st = ProjectState(book)
            self.assertEqual(st.load_scan()["summary"]["severe"], 0)
            self.assertTrue(all(q["status"] == "clean" for q in st.load_queue()["items"]), st.load_queue()["items"])


class AuthorPathTests(unittest.TestCase):
    def test_regression_author_delete_of_dialogue_is_warning_when_interactive(self) -> None:
        import novel_smell
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "book.md"
            book.write_text(SCENE, encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            refused = _cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "delete")
            self.assertEqual(refused.returncode, 2)
            args = novel_smell.build_parser().parse_args(["decide", str(book), "--id", "ch01:s01:p002", "--action", "delete"])
            with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(novel_smell.cmd_decide(args), 0)



class WorkspaceIntegrationTests(unittest.TestCase):
    def _workspace(self, tmp: str) -> Path:
        ws = Path(tmp) / "novel"
        proj = ws / "bookA"
        (ws / "tools").mkdir(parents=True)
        (ws / "tools" / ".active-project").write_text("bookA\n", encoding="utf-8")
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "drafts" / "s1.md").write_text(
            "# S\n\n*note*\n\n---\n\nHe answered without missing a beat and left.\n\nThe bells rang until dark.\n", encoding="utf-8")
        (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
            {"title": "A", "scenes": [{"file": "s1.md"}]}]}]}), encoding="utf-8")
        return ws

    def test_regression_workspace_root_resolves_active_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            r = _cli("scan", str(ws), "--profile", "fiction")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("active project bookA", r.stderr)
            self.assertTrue((ws / "bookA" / ".ai-smell" / "scan_report.json").is_file())

    def test_regression_rule_voice_writes_book_notes_and_is_honored(self) -> None:
        import novel_smell
        with tempfile.TemporaryDirectory() as tmp:
            proj = self._workspace(tmp) / "bookA"
            self.assertEqual(_cli("scan", str(proj), "--profile", "fiction").returncode, 0)
            pid = parse_manuscript(proj).paragraphs[0].id
            args = novel_smell.build_parser().parse_args(["decide", str(proj), "--id", pid, "--action", "rule-voice",
                                                          "--why", "Narrator's habit."])
            with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(novel_smell.cmd_decide(args), 0)
            data = json.loads((proj / "notes" / "ai-smell-allow.json").read_text(encoding="utf-8"))
            self.assertEqual(data["rulings"][0]["why"], "Narrator's habit.")
            self.assertFalse((ProjectState(proj).voice_bible_path).exists())
            self.assertEqual(_cli("scan", str(proj), "--profile", "fiction").returncode, 0)
            self.assertFalse(ProjectState(proj).load_scan()["paragraphs"][pid]["is_candidate"])

    def test_regression_require_spacy_fails_closed(self) -> None:
        from smell_engine import fidelity
        with mock.patch.object(fidelity, "_nlp", return_value=None):
            r = check_fidelity("I sat.", "I sat there.", "I sat.", require_spacy=True)
            self.assertTrue(any("DID NOT RUN" in h for h in r["hard"]))
            r2 = check_fidelity("I sat.", "I sat there.", "I sat.")
            self.assertFalse(r2["hard"])


class AdversaryRound2Tests(unittest.TestCase):
    def _strict(self, o: str, p: str, scene: str | None = None) -> list[str]:
        return check_fidelity(o, p, scene or o, strict=True)["hard"]

    def test_exploit_unicode_line_separator_fence_hides_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.md"
            f.write_text("# One\n\nShe waited. He left. It rained.\n\nMore prose here.\n", encoding="utf-8")
            ms = parse_manuscript(f)
            para = ms.paragraphs[0]
            for sep in (" ", " ", "\x0b", "\x85"):
                with self.assertRaises(ValueError):
                    resolve_llm_action(para, {"action": "SURGICAL_REWRITE", "replacements": {"2": f"It rained.{sep}```"}})
            prof = load_profile("fiction")
            rep = analyze_manuscript(ms, prof)
            r = verify_rewrite(para, para.text + "\n\n```", prof, rep, manuscript=ms, llm=True)
            self.assertFalse(r["passed"])

    def test_exploit_strict_role_and_quote_swap_blocked(self) -> None:
        self.assertTrue(self._strict("Megan slapped Helen across the kitchen.", "Helen slapped Megan across the kitchen."))
        self.assertTrue(self._strict('"Stay," Mara said. "Go," Dev said.', '"Go," Mara said. "Stay," Dev said.'))
        self.assertTrue(self._strict('"Get out." Megan turned to Helen.', '"Get out." Helen turned to Megan.'))
        self.assertTrue(self._strict('"Stay," Mara said. Dev nodded.', '"Stay," Dev pleaded. Mara nodded.'))
        self.assertTrue(self._strict('"No," she said. He waited. "No," she said again.', '"No," she said. He waited.'))

    def test_exploit_strict_negation_and_ordinal_swap(self) -> None:
        self.assertTrue(self._strict("Megan didn't let her finish the description.", "Megan let her finish the description.",
                                     "Megan didn't let her finish the description. Later Megan left."))
        self.assertTrue(self._strict("It was the second time Mara had seen him cry.", "It was the first time Mara had seen him cry."))
        self.assertTrue(self._strict("We stayed a while.", "We stayed a year."))
        self.assertFalse(self._strict("She let out a breath she didn't know she was holding. Then she sat.", "She exhaled. Then she sat."))

    def test_exploit_cut_span_bypasses_free_form_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.md"
            long_para = " ".join(f"The long road bent again past the old field number marker and the low wall {w}." for w in
                                 ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"))
            f.write_text(f"# One\n\n{long_para}\n\nThe bells rang until dark.\n", encoding="utf-8")
            ms = parse_manuscript(f)
            prof = load_profile("fiction")
            rep = analyze_manuscript(ms, prof)
            para = ms.paragraphs[0]
            a, prop, dl, t = resolve_llm_action(para, {"action": "CUT_SPAN", "cut_sentences": [1, 2, 3, 4, 5, 6]})
            self.assertFalse(verify_rewrite(para, prop, prof, rep, manuscript=ms, llm=True, action=a, target_sentences=t)["passed"])
            a, prop, dl, t = resolve_llm_action(para, {"action": "CUT_SPAN", "delete_paragraph": True})
            self.assertFalse(verify_rewrite(para, prop, prof, rep, manuscript=ms, llm=True, action=a, allow_delete=dl)["passed"])

    def test_exploit_require_spacy_delete_bypass(self) -> None:
        from smell_engine import verifier
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.md"
            f.write_text("# One\n\nThe rain kept on.\n\nThe bells rang until dark.\n", encoding="utf-8")
            ms = parse_manuscript(f)
            prof = load_profile("fiction")
            rep = analyze_manuscript(ms, prof)
            with mock.patch.object(verifier, "fidelity_backend_ok", return_value=False):
                r = verify_rewrite(ms.paragraphs[0], "", prof, rep, manuscript=ms, llm=True, allow_delete=True,
                                   voice_bible={"engine": {"require_spacy": True}})
            self.assertTrue(any("DID NOT RUN" in h for h in r["hard_failures"]), r)

    def test_exploit_block_verifier_bad_cmd_fails_closed(self) -> None:
        from smell_engine.hooks import run_external_verifiers
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text(json.dumps({"external_verifiers": [
                {"name": "r", "cmd": "/usr/bin/false {file}", "mode": "block"}]}), encoding="utf-8")
            self.assertTrue(run_external_verifiers(d, "Some text.")[0])
            (d / "config.json").write_text(json.dumps({"external_verifiers": {"name": "r", "mode": "block"}}), encoding="utf-8")
            self.assertTrue(run_external_verifiers(d, "Some text.")[0])


class DefenseRound2Tests(unittest.TestCase):
    def _project(self, tmp: str, body: str = "He answered without missing a beat and left.\n\nThe bells rang until dark.\n") -> Path:
        ws = Path(tmp) / "novel"
        proj = ws / "bookA"
        (ws / "tools").mkdir(parents=True)
        (ws / "tools" / ".active-project").write_text("bookA\n", encoding="utf-8")
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "drafts" / "s1.md").write_text("# S\n\n*note*\n\n---\n\n" + body, encoding="utf-8")
        (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"chapters": [
            {"title": "A", "scenes": [{"file": "s1.md"}]}]}]}), encoding="utf-8")
        return proj

    def test_regression_ends_tally_is_not_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = self._project(tmp, "She left at dawn.\n\nThe door shut behind her.\n\n*Ends. 2,571 words.*\n")
            texts = [p.text for p in parse_manuscript(proj).paragraphs]
            self.assertEqual(texts[-1], "The door shut behind her.")
            self.assertFalse(any(t.startswith("*Ends.") for t in texts))

    def test_regression_post_apply_hook_failure_is_not_silent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text(SCENE, encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            (ProjectState(book).dir / "config.json").write_text(json.dumps({"post_apply_hook": {"cmd": [
                sys.executable, "-c", "import sys; print('gate FAILED'); sys.exit(2)"]}}), encoding="utf-8")
            r = _cli("decide", str(book), "--id", P3, "--action", "custom", "--text",
                     "I sat there a while longer. The streetlight above the car flickered. I thought about what I would say if she came down, and then I stopped thinking about it.", "--apply")
            self.assertEqual(r.returncode, 2)
            self.assertIn("POST-APPLY HOOK FAILED", r.stderr)

    def test_regression_workspace_root_bad_marker_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = self._project(tmp)
            ws = proj.parent
            (ws / "tools" / ".active-project").write_text("ghost\n", encoding="utf-8")
            r = _cli("scan", str(ws), "--profile", "fiction")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("ghost", r.stderr)
            self.assertFalse((ws / ".ai-smell").exists())
            (ws / "tools" / ".active-project").write_text("ghost\n", encoding="utf-8")
            ok = _cli("scan", str(ws), "--profile", "fiction", env={"NOVEL_PROJECT": "bookA"})
            self.assertEqual(ok.returncode, 0, ok.stderr)

    def test_regression_calibrate_preserves_rulings_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text(SCENE, encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            ProjectState(book).add_ruling("cliche_dead_idiom", "without missing a beat", "voice")
            self.assertFalse(json.loads(_cli("status", str(book), "--json").stdout)["voice_calibrated"])
            self.assertEqual(_cli("calibrate", str(book)).returncode, 0)
            rules = ProjectState(book).load_voice_bible()["ruled_voice"]
            self.assertTrue(any(r["phrase"] == "without missing a beat" for r in rules))

    def test_regression_rule_voice_takes_effect_without_manual_rescan(self) -> None:
        import novel_smell
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text("# One\n\nHe answered without missing a beat and left.\n\n"
                            "She replied without missing a beat, as always.\n\nThe bells rang until dark.\n", encoding="utf-8")
            self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            args = novel_smell.build_parser().parse_args(["decide", str(book), "--id", "ch01:s01:p001", "--action", "rule-voice"])
            with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(novel_smell.cmd_decide(args), 0)
            self.assertFalse(ProjectState(book).load_scan()["paragraphs"]["ch01:s01:p002"]["is_candidate"])

    def test_regression_ruled_phrase_matches_across_softwrap(self) -> None:
        from smell_engine.verifier import is_ruled_voice
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "b.md"
            book.write_text(SCENE, encoding="utf-8")
            entry = ProjectState(book).add_ruling("fiction_participial_tail", "his hands\nworking", "voice")
            self.assertEqual(entry["phrase"], "his hands working")
        vb = {"ruled_voice": [{"rule_id": "fiction_participial_tail", "phrase": "his hands working"}]}
        self.assertTrue(is_ruled_voice({"rule_id": "fiction_participial_tail", "match": ", his hands\nworking"}, vb))

    def test_regression_hooks_pin_edited_project(self) -> None:
        from smell_engine.hooks import run_external_verifiers, run_post_apply_hook
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            code = "import os,sys; print(os.environ.get('NOVEL_PROJECT')); sys.exit(1)"
            (d / "config.json").write_text(json.dumps({
                "external_verifiers": [{"name": "p", "cmd": [sys.executable, "-c", code], "mode": "warn"}],
                "post_apply_hook": {"cmd": [sys.executable, "-c", "import os; print(os.environ.get('NOVEL_PROJECT'))"]}}),
                encoding="utf-8")
            proj = d / "bookA"
            proj.mkdir()
            _h, warns = run_external_verifiers(d, "Text.", project_root=proj)
            self.assertTrue(any(str(proj) in w for w in warns), warns)
            self.assertIn(str(proj), run_post_apply_hook(d, project_dir=proj)["output_tail"][-1])

    def test_regression_cut_first_sentence_does_not_add_names(self) -> None:
        o = "She took the bag from me and left. Honeybunch, she said, you remember so many things. Then she was off to the counter."
        hard = check_fidelity(o, rebuild_paragraph(o, {0: ""}), o, strict=True)["hard"]
        self.assertFalse(any("not in the original" in h for h in hard), hard)

    def test_regression_main_guard_is_last_statement(self) -> None:
        import ast
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        last = tree.body[-1]
        self.assertIsInstance(last, ast.If)
        self.assertIn("__main__", ast.unparse(last.test))


if __name__ == "__main__":
    unittest.main()
