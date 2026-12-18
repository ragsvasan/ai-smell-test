"""The full editor: copyedit, line craft, developmental cards/letter, and the `edit` front door."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine import copyedit, craft, devedit, editor  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.state import ProjectState  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based checks cannot run
    HAVE_SPACY = False

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]
BOOK = (
    "# Chapter One\n\n"
    "Rachel carried the basket down to the dock and set it on the boards. The ferryman looked at it and said "
    "nothing. She watched as the gulls wheeled over the pilings, and she began to count the coins teh way her "
    "mother had.\n\n"
    "\"Teh tide could of turned,\" he said softly.\n\n"
    "Rachel paid him and waited. The tide came in grey and slow, and the the gulls settled on the posts.\n\n"
    "# Chapter Two\n\n"
    "Rachael walked home along the sea-wall. Rachel had always liked the seawall at dusk, and Rachel liked the "
    "seawall best when it rained, and the seawall was hers.\n\n"
    "Rachel set the basket by the stove. Rachel would of told her mother, but Rachel said nothing at all.\n"
)


def _run(*a: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))


class _Book(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text(BOOK, encoding="utf-8")
        self.assertEqual(_run("scan", str(self.book), "--profile", "fiction").returncode, 0)
        self.ms = parse_manuscript(self.book)
        self.state = ProjectState(self.book)

    def tearDown(self) -> None:
        self._tmp.cleanup()


class CopyeditTests(_Book):
    def test_fixes_are_exact_and_never_touch_speech(self) -> None:
        sheet = copyedit.build_style_sheet(self.state, self.ms)
        fixes = {(f["kind"], f["before"], f["after"]) for p in self.ms.paragraphs for f in copyedit.find_fixes(p, sheet)}
        self.assertIn(("typo", "teh", "the"), fixes)
        self.assertIn(("doubled_word", "the the", "the"), fixes)
        self.assertIn(("grammar", "would of", "would have"), fixes)
        self.assertIn(("hyphenation", "sea-wall", "seawall"), fixes)
        self.assertNotIn(("typo", "Teh", "The"), fixes)            # inside the quotation: voice
        self.assertNotIn(("grammar", "could of", "could have"), fixes)

    def test_regression_name_variant_is_a_question_until_the_author_answers(self) -> None:
        sheet = copyedit.build_style_sheet(self.state, self.ms)
        self.assertEqual([q["variant"] for q in sheet["questions"]], ["Rachael"])
        self.assertFalse(any(f["kind"] == "name" for p in self.ms.paragraphs for f in copyedit.find_fixes(p, sheet)))
        copyedit.answer_name(self.state, "Rachael", "Rachel")
        sheet = copyedit.build_style_sheet(self.state, self.ms)
        self.assertEqual(sheet["questions"], [])
        self.assertTrue(any(f["kind"] == "name" for p in self.ms.paragraphs for f in copyedit.find_fixes(p, sheet)))
        copyedit.answer_name(self.state, "Rachael", "distinct")
        sheet = copyedit.build_style_sheet(self.state, self.ms)
        self.assertEqual(sheet["questions"], [])
        self.assertFalse(any(f["kind"] == "name" for p in self.ms.paragraphs for f in copyedit.find_fixes(p, sheet)))

    def test_regression_book_spelling_convention_is_enforced_with_keep_list(self) -> None:
        proj = Path(self._tmp.name) / "proj"
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "notes" / "project.json").write_text("{}")
        (proj / "notes" / "spelling.json").write_text(json.dumps({
            "convention": "American", "pairs": [["realis(e|ed|es|ing)", "realiz\\1"], ["colour", "color"]],
            "keep_regardless": ["colour"]}))
        (proj / "drafts" / "s01.md").write_text("# One\n\nShe realised the colour had gone.\n", encoding="utf-8")
        ms = parse_manuscript(proj, source="drafts")
        st = ProjectState(proj)
        sheet = copyedit.build_style_sheet(st, ms)
        fixes = [(f["before"], f["after"]) for p in ms.paragraphs for f in copyedit.find_fixes(p, sheet)]
        self.assertIn(("realised", "realized"), fixes)
        self.assertNotIn(("colour", "color"), fixes)

    def test_regression_book_majority_conventions(self) -> None:
        text = "# One\n\n" + "\n\n".join(
            ["He waited… and counted to twenty, then to thirty, then forty, then fifty, then sixty."] * 3
            + ["She waited... and counted 12 of them."]) + "\n"
        book = Path(self._tmp.name) / "conv.md"
        book.write_text(text, encoding="utf-8")
        ms = parse_manuscript(book)
        st = ProjectState(book)
        sheet = copyedit.build_style_sheet(st, ms)
        self.assertEqual(sheet["conventions"].get("ellipsis"), "…")
        self.assertEqual(sheet["conventions"].get("numbers_under_100"), "words")
        fixes = {(f["kind"], f["before"], f["after"]) for p in ms.paragraphs for f in copyedit.find_fixes(p, sheet)}
        self.assertIn(("ellipsis", "...", "…"), fixes)
        self.assertIn(("number", "12", "twelve"), fixes)

    def test_regression_accept_applies_keep_dismisses_and_all_like(self) -> None:
        copyedit.build_queue(self.state, self.ms)
        q = copyedit.load_queue(self.state)
        typo = next(f for f in q["fixes"] if f["kind"] == "typo")
        out = _run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("the way her mother", self.book.read_text())
        self.assertIn("\"Teh tide", self.book.read_text())
        rec = ProjectState(self.book).load_rewrites()[typo["paragraph_id"]]
        self.assertEqual(rec["source"], "copyedit")
        self.assertEqual(rec["decided_by"], "noninteractive")
        q = copyedit.load_queue(self.state)
        dbl = next(f for f in q["fixes"] if f["kind"] == "doubled_word")
        self.assertEqual(_run("copyedit-decide", str(self.book), "--id", dbl["id"], "--action", "keep").returncode, 0)
        copyedit.build_queue(self.state, parse_manuscript(self.book))
        self.assertFalse(any(f["id"] == dbl["id"] for f in copyedit.load_queue(self.state)["fixes"]))
        hy = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "hyphenation")
        self.assertEqual(len(copyedit.select(self.state, hy["id"], all_like=True)), 1)

    def test_regression_open_line_edit_blocks_copyedit_on_that_paragraph(self) -> None:
        copyedit.build_queue(self.state, self.ms)
        typo = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "typo")
        para = self.ms.paragraph_map()[typo["paragraph_id"]]
        self.state.save_rewrites({para.id: {"status": "verified", "original_hash": para.content_hash,
                                            "proposed_text": "x", "source": "llm"}})
        out = json.loads(_run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept").stdout)
        self.assertEqual(out["approved_paragraphs"], [])
        self.assertIn("line-edit decision", out["skipped"][0]["reason"])
        self.assertIn("teh way", self.book.read_text())


class CraftTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_detectors_and_speech_exclusion(self) -> None:
        t = ("She watched as the gulls wheeled over the pilings. He began to count. \"Quickly, quietly, finally "
             "go,\" he said softly, and she retorted. It was very just quite rather cold.")
        ids = {h["rule_id"] for h in craft.detect_craft(t)}
        self.assertTrue({"craft_filter_verb", "craft_began_to", "craft_tag_adverb", "craft_ornate_tag",
                         "craft_hedge_density"} <= ids, ids)
        self.assertNotIn("craft_adverb_pileup", ids)  # the -ly pile-up is inside the quotation
        self.assertEqual({h["rule_id"] for h in craft.detect_craft(t, {"watch"})} & {"craft_filter_verb"}, set())

    def test_rhythm_signals(self) -> None:
        wall = " ".join(["The tide came in and the boats rose against the pilings"] * 25) + "."
        self.assertIn("craft_wall_of_text", {h["rule_id"] for h in craft.detect_craft(wall)})
        semi = "He waited; she counted; the tide turned; the gulls left."
        self.assertIn("craft_semicolon_heavy", {h["rule_id"] for h in craft.detect_craft(semi)})


class DevelopTests(_Book):
    def _card(self, **kw: object) -> dict:
        sc = self.ms.scenes[0]
        base = {"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc), "purpose": "Rachel pays",
                "change": {"what": "she has paid", "quote": "Rachel paid him and waited"}, "stakes": "the crossing",
                "threads_opened": [{"thread": "the mother", "quote": "way her mother had"}]}
        base.update(kw)
        return base

    def test_regression_cards_keep_only_verbatim_quotes(self) -> None:
        res = devedit.record_cards(self.state, self.ms, {"cards": [self._card(
            plot_holes=[{"problem": "x", "quote": "she burned the letter", "severity": "high"},
                        {"problem": "y", "quote": "said nothing. She watched", "severity": "BAD"}])]})
        card = devedit.load_cards(self.state)[self.ms.scenes[0].id]
        self.assertEqual(len(card["plot_holes"]), 1)
        self.assertEqual(card["plot_holes"][0]["severity"], "medium")
        self.assertTrue(res["rejected"])

    def test_regression_stale_card_and_forward_repeat_rejected(self) -> None:
        res = devedit.record_cards(self.state, self.ms, {"cards": [self._card(scene_hash="stale")]})
        self.assertIn("stale", res["rejected"][0]["reason"])
        sc2 = self.ms.scenes[1]
        res = devedit.record_cards(self.state, self.ms, {"cards": [self._card(repeats=[
            {"earlier_scene": sc2.id, "beat": "x", "quote": "Rachel paid him and waited",
             "earlier_quote": "Rachel set the basket"}])]})
        self.assertTrue(any("earlier_scene" in r["reason"] for r in res["rejected"]))

    def test_regression_letter_lists_open_threads_and_ranks_by_severity(self) -> None:
        devedit.record_cards(self.state, self.ms, {"cards": [self._card(
            plot_holes=[{"problem": "low one", "quote": "said nothing. She watched", "severity": "low"},
                        {"problem": "high one", "quote": "Rachel paid him and waited", "severity": "high"}])]})
        letter = devedit.build_letter(self.state, self.ms)
        self.assertEqual([r["problem"] for r in letter["plot_holes"]], ["high one", "low one"])
        self.assertEqual([t["thread"] for t in letter["open_threads"]], ["the mother"])
        md = devedit.letter_markdown(letter)
        self.assertIn("Threads opened and not paid off", md)
        self.assertIn("Partial read", md)


class EditorFlowTests(_Book):
    def test_regression_next_step_order_and_skip(self) -> None:
        step = editor.next_step(self.state, self.ms)
        self.assertEqual(step["action"], "read_scenes")
        editor.set_skip(self.state, "develop", True)
        step = editor.next_step(self.state, self.ms)
        self.assertIn(step["pass"], {"line", "craft", "copy"})
        for p in ("line", "craft"):
            editor.set_skip(self.state, p, True)
        step = editor.next_step(self.state, self.ms)
        self.assertEqual(step["pass"], "copy")
        self.assertEqual(step["action"], "style_question")

    def test_regression_author_decisions_come_first(self) -> None:
        p = self.ms.paragraphs[0]
        self.state.save_rewrites({p.id: {"status": "verified", "original_hash": p.content_hash, "proposed_text": "x"}})
        step = editor.next_step(self.state, self.ms)
        self.assertEqual(step["action"], "review_one")

    def test_regression_letter_written_when_all_cards_in(self) -> None:
        for sc in self.ms.scenes:
            devedit.record_cards(self.state, self.ms, {"cards": [{"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc),
                                                                 "purpose": "p", "change": {"what": ""}}]})
        step = editor.next_step(self.state, self.ms)
        self.assertEqual(step["action"], "letter_ready")
        self.assertTrue(Path(step["letter_path"]).is_file())
        self.assertNotEqual(editor.next_step(self.state, self.ms)["action"], "letter_ready")

    def test_regression_cli_edit_rescans_after_text_change(self) -> None:
        self.book.write_text(BOOK.replace("grey and slow", "grey and slow and cold"), encoding="utf-8")
        out = _run("edit", str(self.book))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("rescanned", out.stderr)
        self.assertIn("Editor — next:", out.stdout)

    def test_craft_packet_skips_triaged_paragraphs(self) -> None:
        pk = editor.craft_packet(self.state, self.ms)
        cands = [p["paragraph_id"] for p in pk["passages"] if p["role"] == "candidate"]
        if not cands:
            self.skipTest("no craft candidates without spaCy")
        p = self.ms.paragraph_map()[cands[0]]
        self.state.save_rewrites({p.id: {"status": "suggest_keep", "original_hash": p.content_hash}})
        pk2 = editor.craft_packet(self.state, self.ms)
        self.assertNotIn(p.id, [x["paragraph_id"] for x in pk2["passages"] if x["role"] == "candidate"])


class PanelEditorTests(_Book):
    def _fx(self, text: str, sheet: dict | None = None) -> set:
        from smell_engine.parser import Paragraph
        p = Paragraph(id="x", chapter_id="c", scene_id="s", index_in_scene=0, index_global=0, file_path="f",
                      char_start=0, char_end=len(text), line_start=1, line_end=1, text=text,
                      word_count=len(text.split()), content_hash="h")
        sh = sheet or {"conventions": {"numbers_under_100": "words"}}
        return {(f["kind"], f["before"], f["after"]) for f in copyedit.find_fixes(p, sh)}

    def test_regression_copyedit_no_false_fixes(self) -> None:
        for t in ("On May 3 she left.", "Read Chapters 3 and 4.", "They met at Pier 9.", "In the summer of '98 it rained.",
                  "He was 5'10 and thin.", "A note[^1] here.", "It ended at 7 PM sharp.", "She was 12-year-old Ann.",
                  "We met on 12 June at noon.", "He walked 2 1/2 miles."):
            self.assertFalse(any(k == "number" for k, _b, _a in self._fx(t)), t)
        self.assertIn(("number", "12", "Twelve"), self._fx("He came back. 12 men came down the road."))
        self.assertFalse(any(k == "grammar" for k, _b, _a in self._fx("She would of course say no.")))
        self.assertFalse(any(k == "doubled_word" for k, _b, _a in self._fx("The tap went drip drip drip all night.")))
        self.assertFalse(any(k == "doubled_word" for k, _b, _a in self._fx("They flew to Bora Bora in May.")))
        sheet = {"spelling": {"pairs": [["colou?r|flavour", "color"]], "keep": []}}
        self.assertFalse(any(b == "flavour" for _k, b, _a in self._fx("The unflavour was odd.", sheet)))
        proj = Path(self._tmp.name) / "sp"
        (proj / "drafts").mkdir(parents=True)
        (proj / "notes").mkdir()
        (proj / "notes" / "project.json").write_text("{}")
        (proj / "notes" / "spelling.json").write_text(json.dumps({"pairs": [["colou(r)", "color\\2"], ["grey", "gray"]]}))
        (proj / "drafts" / "s01.md").write_text("# One\n\nThe grey colour faded.\n", encoding="utf-8")
        ms = parse_manuscript(proj, source="drafts")
        st = ProjectState(proj)
        q = copyedit.build_queue(st, ms)  # the broken pair is dropped, not a crash
        self.assertEqual([(f["before"], f["after"]) for f in q["fixes"]], [("grey", "gray")])

    def test_regression_dash_respects_book_spacing(self) -> None:
        fx = self._fx("He left -- slowly -- and came back.", {"conventions": {"dash": "—", "em_dash_spacing": "closed"}})
        self.assertTrue(all(a == "—" for k, _b, a in fx if k == "dash"), fx)

    def test_regression_single_quoted_speech_not_edited(self) -> None:
        sheet = {"conventions": {"numbers_under_100": "words", "quotes": "single"}}
        fx = self._fx("'I could of gone at 5 to the shop,' she said. 'Teh bus was late.' He waited teh whole day.", sheet)
        self.assertEqual({b for _k, b, _a in fx}, {"teh"})

    def test_regression_all_like_requires_matching_count_and_safe_kind(self) -> None:
        self.book.write_text(BOOK.replace("set the basket by the stove", "set teh basket by the stove"), encoding="utf-8")
        _run("scan", str(self.book), "--profile", "fiction")
        ms = parse_manuscript(self.book)
        copyedit.build_queue(self.state, ms)
        typo = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "typo")
        n = len(copyedit.select(self.state, typo["id"], all_like=True))
        self.assertEqual(n, 2)
        out = _run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept", "--all-like")
        self.assertEqual(out.returncode, 2)
        self.assertEqual(self.book.read_text().count("teh"), 2)
        out = _run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept", "--all-like", "--expect", "2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn(" teh ", self.book.read_text())
        dbl = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "doubled_word")
        out = _run("copyedit-decide", str(self.book), "--id", dbl["id"], "--action", "accept", "--all-like", "--expect", "1")
        self.assertEqual(out.returncode, 2)  # doubled words are decided one at a time off a terminal

    def test_regression_copy_queue_rebuilt_after_text_change(self) -> None:
        copyedit.build_queue(self.state, self.ms)
        self.book.write_text(BOOK.replace("teh way", "the way").replace("Rachel paid", "Rachel then paid"), encoding="utf-8")
        ms = parse_manuscript(self.book)
        editor.set_skip(self.state, "develop", True)
        step = editor.next_step(self.state, ms, only="copy")
        live = {p.id: p.content_hash for p in ms.paragraphs}
        if step["action"] == "copy_fix":
            self.assertEqual(step["fix"]["content_hash"], live[step["fix"]["paragraph_id"]])

    def test_regression_kept_fix_stays_dismissed_after_sibling_accept(self) -> None:
        copyedit.build_queue(self.state, self.ms)
        q = copyedit.load_queue(self.state)
        dbl = next(f for f in q["fixes"] if f["kind"] == "doubled_word")
        copyedit.dismiss(self.state, [dbl["id"]])
        text = BOOK.replace("came in grey and slow", "came in gray and slow")  # a sibling edit in that paragraph
        self.book.write_text(text, encoding="utf-8")
        copyedit.build_queue(self.state, parse_manuscript(self.book))
        self.assertFalse(any(f["kind"] == "doubled_word" and f["before"] == "the the"
                             for f in copyedit.load_queue(self.state)["fixes"]))

    def test_regression_copyedit_respects_preserve_terms_and_external_verifier(self) -> None:
        self.state.dir.mkdir(parents=True, exist_ok=True)
        (self.state.dir / "voice_bible.json").write_text(json.dumps({"preserve_terms": ["sea-wall"]}))
        copyedit.build_queue(self.state, self.ms)
        self.assertFalse(any(f["before"] == "sea-wall" for f in copyedit.load_queue(self.state)["fixes"]))
        (self.state.dir / "config.json").write_text(json.dumps({"external_verifiers": [
            {"name": "block", "cmd": [sys.executable, "-c", "import sys; sys.exit(1)"], "mode": "block"}]}))
        typo = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "typo")
        out = json.loads(_run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept").stdout)
        self.assertEqual(out["approved_paragraphs"], [])
        self.assertIn("teh way", self.book.read_text())

    def test_regression_edits_do_not_reopen_develop(self) -> None:
        for sc in self.ms.scenes:
            devedit.record_cards(self.state, self.ms, {"cards": [{"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc),
                                                                 "purpose": "p", "change": {"what": ""}}]})
        self.assertEqual(editor.next_step(self.state, self.ms)["action"], "letter_ready")
        copyedit.build_queue(self.state, self.ms)
        typo = next(f for f in copyedit.load_queue(self.state)["fixes"] if f["kind"] == "typo")
        self.assertEqual(_run("copyedit-decide", str(self.book), "--id", typo["id"], "--action", "accept").returncode, 0)
        ms = parse_manuscript(self.book)
        self.assertNotEqual(editor.next_step(self.state, ms)["pass"], "develop")
        sc = ms.scenes[0]
        devedit.record_cards(self.state, ms, {"cards": [{"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc),
                                                         "purpose": "re-read", "change": {"what": ""}}]})
        self.assertEqual(editor.next_step(self.state, ms)["action"], "letter_ready")  # same count, newer card

    def test_regression_letter_never_clobbers_authors_file(self) -> None:
        self.state.dir.mkdir(parents=True, exist_ok=True)
        own = self.state.dir / "editorial-letter.md"
        own.write_text("MY NOTES", encoding="utf-8")
        path = editor.write_letter(self.state, self.ms)
        self.assertEqual(own.read_text(), "MY NOTES")
        self.assertTrue(path.endswith("editorial-letter.generated.md"))
        self.assertEqual(editor.write_letter(self.state, self.ms), path)

    def test_regression_card_validation(self) -> None:
        sc = self.ms.scenes[0]
        h = devedit._scene_hash(sc)
        res = devedit.record_cards(self.state, self.ms, {"cards": [{"scene_id": sc.id, "scene_hash": h, "purpose": "p"}]})
        self.assertIn("change", res["rejected"][0]["reason"])
        devedit.record_cards(self.state, self.ms, {"cards": [{"scene_id": sc.id, "scene_hash": h, "purpose": "p",
                                                             "change": {"what": "x", "quote": "not in the text at all"},
                                                             "threads_opened": [{"quote": "way her mother had"}]}]})
        card = devedit.load_cards(self.state)[sc.id]
        self.assertIsNone(card["change"])
        self.assertGreater(card["rejected_n"], 0)
        self.assertEqual(devedit.build_letter(self.state, self.ms)["no_change"], [])
        pk = devedit.build_packet(self.state, self.ms)
        self.assertEqual(pk["scenes"][0]["scene_id"], sc.id)  # re-served until clean

    def test_regression_unknown_or_early_thread_payoff_rejected(self) -> None:
        sc1, sc2 = self.ms.scenes
        res = devedit.record_cards(self.state, self.ms, {"cards": [{
            "scene_id": sc2.id, "scene_hash": devedit._scene_hash(sc2), "purpose": "p", "change": {"what": ""},
            "threads_paid": [{"thread": "the mother", "quote": "Rachel set the basket"}]}]})
        self.assertTrue(any("no earlier scene opened" in r["reason"] for r in res["rejected"]))
        devedit.record_cards(self.state, self.ms, {"cards": [{
            "scene_id": sc1.id, "scene_hash": devedit._scene_hash(sc1), "purpose": "p", "change": {"what": ""},
            "threads_opened": [{"thread": "the mother", "quote": "way her mother had"}]}]})
        pk = devedit.build_packet(self.state, self.ms)
        self.assertIn("the mother", [t["thread"] for t in pk["open_threads"]])

    def test_regression_truncated_scene_card_flagged_partial(self) -> None:
        big = "# One\n\n" + "\n\n".join(f"Para {i} " + "word " * 700 + "end." for i in range(10)) + "\n"
        book = Path(self._tmp.name) / "big.md"
        book.write_text(big, encoding="utf-8")
        ms = parse_manuscript(book)
        st = ProjectState(book)
        sc = ms.scenes[0]
        self.assertTrue(devedit.build_packet(st, ms)["scenes"][0]["truncated"])
        devedit.record_cards(st, ms, {"cards": [{"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc), "purpose": "p",
                                                 "change": {"what": ""}}]})
        self.assertEqual(devedit.build_letter(st, ms)["coverage"]["partial"], [sc.id])

    def test_regression_craft_name_ending_ly_is_not_tag_adverb(self) -> None:
        for t in ("Emily said nothing.", "\"Go,\" said Emily.", "\"Go,\" asked Emily.", "Ashley told him."):
            self.assertNotIn("craft_tag_adverb", {h["rule_id"] for h in craft.detect_craft(t)}, t)
        self.assertIn("craft_tag_adverb", {h["rule_id"] for h in craft.detect_craft("\"Go,\" she said softly.")})

    def test_regression_craft_cache_not_poisoned_when_nlp_unavailable(self) -> None:
        from unittest import mock
        from smell_engine import fidelity
        with mock.patch.object(fidelity, "_nlp", lambda: None):
            craft.craft_report(self.state, self.ms)
        self.assertFalse((self.state.dir / "craft_cache.json").exists())

    def test_regression_craft_skipped_for_nonfiction(self) -> None:
        t = "We know that the results hold. She said softly that they began to fail."
        self.assertEqual({h["rule_id"] for h in craft.detect_craft(t, profile="nonfiction")}, set())

    def _h(self, sc) -> str:  # noqa: ANN001
        return devedit._scene_hash(sc)

    def test_regression_unverified_change_not_reported_as_no_change(self) -> None:
        sc = self.ms.scenes[0]
        devedit.record_cards(self.state, self.ms, {"cards": [{"scene_id": sc.id, "scene_hash": self._h(sc), "purpose": "p",
                                                             "change": {"what": "x", "quote": "typo'd quote not in text"}}]})
        self.assertIsNone(devedit.load_cards(self.state)[sc.id]["change"])
        self.assertNotIn(sc.id, [r["scene_id"] for r in devedit.build_letter(self.state, self.ms)["no_change"]])

    def test_regression_card_missing_thread_key_rejected_not_crash(self) -> None:
        sc = self.ms.scenes[0]
        res = devedit.record_cards(self.state, self.ms, {"cards": [{
            "scene_id": sc.id, "scene_hash": self._h(sc), "purpose": "p", "change": {"what": ""},
            "threads_opened": [{"quote": "way her mother had"}]}]})
        self.assertTrue(any("missing thread" in r["reason"] for r in res["rejected"]))
        devedit.build_packet(self.state, self.ms)
        devedit.build_letter(self.state, self.ms)  # neither raises

    def test_regression_card_with_rejections_is_reserved(self) -> None:
        sc = self.ms.scenes[0]
        devedit.record_cards(self.state, self.ms, {"cards": [{
            "scene_id": sc.id, "scene_hash": self._h(sc), "purpose": "p", "change": {"what": ""},
            "plot_holes": [{"problem": "invented", "quote": "she burned the letter", "severity": "high"}]}]})
        self.assertEqual(devedit.build_packet(self.state, self.ms)["scenes"][0]["scene_id"], sc.id)
        devedit.record_cards(self.state, self.ms, {"cards": [{
            "scene_id": sc.id, "scene_hash": self._h(sc), "purpose": "p", "change": {"what": ""}}]})
        self.assertNotEqual(devedit.build_packet(self.state, self.ms)["scenes"][0]["scene_id"], sc.id)

    def test_regression_packet_lists_all_open_threads_beyond_60_cards(self) -> None:
        text = "# One\n\n" + "\n\n".join(f"# Scene {i}\n\nThread number {i} begins here with a word." for i in range(70)) + "\n"
        book = Path(self._tmp.name) / "many.md"
        book.write_text(text, encoding="utf-8")
        ms = parse_manuscript(book)
        st = ProjectState(book)
        scenes = [sc for sc in ms.scenes if sc.paragraphs]
        cards = [{"scene_id": sc.id, "scene_hash": devedit._scene_hash(sc), "purpose": "p", "change": {"what": ""},
                  "threads_opened": [{"thread": f"t{i}", "quote": f"Thread number {i} begins"}]}
                 for i, sc in enumerate(scenes[:-1])]
        devedit.record_cards(st, ms, {"cards": cards})
        pk = devedit.build_packet(st, ms)
        self.assertLessEqual(len(pk["book_so_far"]), 60)
        self.assertIn("t0", [t["thread"] for t in pk["open_threads"]])
        self.assertEqual(len(pk["open_threads"]), len(scenes) - 1)

    def test_stdlib_craft_rules(self) -> None:
        ids = {h["rule_id"] for h in craft.detect_craft("\"No,\" she retorted. He began to walk.")}
        self.assertTrue({"craft_ornate_tag", "craft_began_to"} <= ids, ids)


if __name__ == "__main__":
    unittest.main()
