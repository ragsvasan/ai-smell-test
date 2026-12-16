"""Layer 0 (canonical source, headnotes, typed spans) and Layer 1 (defect/shape tiers) tests."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.grammar_craft import _check_article_mismatch
from smell_engine.parser import SourceAmbiguityError, parse_manuscript
from smell_engine.profiles import load_profile
from smell_engine.queue_builder import _is_candidate
from smell_engine.static_analyzer import analyze_manuscript, analyze_paragraph
from smell_engine.verifier import verify_rewrite

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]
HEADNOTE = "# Scene 1 — The Pier\n\n*Craft note: POV is close third; never name the brother.*\n\n---\n\n"


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*CLI, *args], capture_output=True, text=True, cwd=str(REPO_ROOT))


def _analyze(text: str, profile: str = "fiction") -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "c.md"
        f.write_text("# Chapter One\n\n" + text + "\n\nThe end came later that evening.\n", encoding="utf-8")
        ms = parse_manuscript(f)
        return analyze_paragraph(ms.paragraphs[0], load_profile(profile))


class Layer0SourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _project(self, manifest: bool) -> Path:
        proj = self.root / "book"
        (proj / "drafts").mkdir(parents=True)
        (proj / "manuscript").mkdir()
        (proj / "notes").mkdir()
        (proj / "drafts" / "scene-2-b.md").write_text(HEADNOTE + "Second scene prose goes here.\n", encoding="utf-8")
        (proj / "drafts" / "scene-1-a.md").write_text(HEADNOTE + "First scene prose goes here.\n", encoding="utf-8")
        (proj / "manuscript" / "chapter-01.md").write_text("# Chapter One\n\nFirst scene prose goes here.\n", encoding="utf-8")
        (proj / "full-manuscript.md").write_text("# Chapter One\n\nFirst scene prose goes here.\n", encoding="utf-8")
        if manifest:
            (proj / "notes" / "presented-order-source.json").write_text(json.dumps({"parts": [{"title": "", "chapters": [
                {"title": "Arrivals", "scenes": [{"file": "scene-2-b.md"}, {"file": "scene-1-a.md"}]},
            ]}]}), encoding="utf-8")
        return proj

    def test_regression_multiple_copies_without_manifest_refused(self) -> None:
        proj = self._project(manifest=False)
        with self.assertRaises(SourceAmbiguityError):
            parse_manuscript(proj)
        proc = _cli("scan", str(proj), "--profile", "fiction")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--source", proc.stderr)

    def test_regression_source_choice_is_saved_for_later_commands(self) -> None:
        proj = self._project(manifest=False)
        self.assertEqual(_cli("scan", str(proj), "--profile", "fiction", "--source", "manuscript").returncode, 0)
        ms = parse_manuscript(proj)  # no explicit source: uses the saved choice
        self.assertEqual(ms.source_mode, "manuscript")
        self.assertTrue(all("/manuscript/" in f for f in ms.files))
        self.assertEqual(_cli("status", str(proj), "--json").returncode, 0)

    def test_regression_manifest_orders_drafts_and_strips_headnotes(self) -> None:
        proj = self._project(manifest=True)
        ms = parse_manuscript(proj)
        self.assertEqual(ms.source_mode, "drafts")
        self.assertEqual([p.text for p in ms.paragraphs], ["Second scene prose goes here.", "First scene prose goes here."])
        self.assertEqual(len(ms.chapters), 1)
        self.assertEqual(ms.chapters[0].title, "Arrivals")
        self.assertIn("never name the brother", ms.scenes[0].craft_notes)
        self.assertFalse(any("Craft note" in p.text for p in ms.paragraphs))

    def test_regression_apply_refuses_compiled_target_without_flag(self) -> None:
        proj = self._project(manifest=False)
        full = proj / "full-manuscript.md"
        self.assertEqual(_cli("scan", str(full), "--profile", "fiction").returncode, 0)
        pid = parse_manuscript(full).paragraphs[0].id
        self.assertEqual(_cli("decide", str(full), "--id", pid, "--action", "custom", "--text", "First scene prose sits here.").returncode, 0)
        before = full.read_bytes()
        refused = _cli("apply", str(full))
        self.assertEqual(refused.returncode, 2)
        self.assertIn("generated", refused.stderr)
        self.assertEqual(full.read_bytes(), before)
        ok = _cli("apply", str(full), "--allow-compiled")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("sits here", full.read_text(encoding="utf-8"))

    def test_regression_dash_scene_break_in_plain_book_is_not_a_headnote(self) -> None:
        f = self.root / "plain.md"
        f.write_text("# Chapter One\n\nShe walked to the pier at dusk.\n\n---\n\nHe was already there.\n", encoding="utf-8")
        texts = [p.text for p in parse_manuscript(f).paragraphs]
        self.assertEqual(texts, ["She walked to the pier at dusk.", "He was already there."])

    def test_regression_tables_blockquotes_footnotes_are_not_prose(self) -> None:
        f = self.root / "nf.md"
        f.write_text(
            "# Chapter 1\n\nMost teams stop at p50.[^1]\n\n> \"The tail is where users live.\" — Someone\n\n"
            "| Metric | Value |\n|---|---|\n| p99 | 840ms |\n\n[^1]: See the tail-at-scale paper.\n",
            encoding="utf-8",
        )
        texts = [p.text for p in parse_manuscript(f).paragraphs]
        self.assertEqual(texts, ["Most teams stop at p50.[^1]"])


class Layer1TierTests(unittest.TestCase):
    def test_regression_narrator_rules_skip_dialogue(self) -> None:
        said = _analyze('"Without missing a beat, I said yes," she told me.')
        self.assertFalse(any(f["rule_id"] == "cliche_dead_idiom" for f in said["findings"]))
        narrated = _analyze("She answered without missing a beat and left the room.")
        self.assertTrue(any(f["rule_id"] == "cliche_dead_idiom" and f["tier"] == "defect" for f in narrated["findings"]))
        italic = _analyze("*Without missing a beat, I said yes,* she writes.")
        self.assertFalse(any(f["rule_id"] == "cliche_dead_idiom" for f in italic["findings"]))

    def test_regression_voice_shapes_are_report_only(self) -> None:
        r = _analyze("I did nothing to meet her. I want to be honest about that, since it is easy to call it restraint.")
        meta = [f for f in r["findings"] if f["rule_id"] == "fiction_meta_honesty"]
        self.assertTrue(meta)
        self.assertEqual(meta[0]["tier"], "shape")
        self.assertFalse(r["has_defect"])
        self.assertFalse(r["is_candidate"])

    def test_regression_gate_never_forces_removal_of_a_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.md"
            f.write_text("# Chapter One\n\nI did nothing to meet her. I want to be honest about that, since it is easy to call it restraint.\n\n"
                         "The end came later that evening.\n", encoding="utf-8")
            ms = parse_manuscript(f)
            prof = load_profile("fiction")
            rep = analyze_manuscript(ms, prof)
            p = ms.paragraphs[0]
            keeps_voice = "I did nothing to meet her. I want to be honest about that, since it is so easy to call it restraint."
            self.assertTrue(verify_rewrite(p, keeps_voice, prof, rep, manuscript=ms)["passed"])

    def test_regression_repeated_opener_ignores_pronouns_until_four(self) -> None:
        three = _analyze("I went in. I sat down. I waited for her.")
        self.assertFalse(any(n["code"] == "RPT" for n in three["structural_notes"]))
        four = _analyze("I went in. I sat down. I waited. I left.")
        self.assertTrue(any(n["code"] == "RPT" for n in four["structural_notes"]))
        contraction = _analyze("She'd gone. She'd come back. She'd stayed.")
        self.assertFalse(any(n["code"] == "RPT" for n in contraction["structural_notes"]))
        content = _analyze("Suddenly the door opened. Suddenly he was there.")
        self.assertTrue(any(n["code"] == "RPT" for n in content["structural_notes"]))

    def test_regression_single_shape_is_not_a_queue_candidate(self) -> None:
        r = _analyze("It was something closer to relief than triumph, and we both knew it.")
        self.assertFalse(r["has_defect"])
        self.assertFalse(_is_candidate(r))

    def test_regression_article_numbers_and_interjections(self) -> None:
        def bad(t: str) -> bool:
            return bool(_check_article_mismatch(t))
        self.assertTrue(bad("a 8-hour shift"))
        self.assertFalse(bad("an 11-year-old"))
        self.assertFalse(bad("an 18th birthday"))
        self.assertFalse(bad("a 180-degree turn"))
        self.assertFalse(bad("her reply was an mhm"))
        self.assertTrue(bad("a apple"))

    def test_regression_legitimate_doubled_words_not_flagged(self) -> None:
        r = _analyze("He tells her her hair sounds beautiful and leaves.")
        self.assertFalse(any(f["rule_id"] == "grammar_doubled_word" for f in r["findings"]))
        r2 = _analyze("He walked to the the station before dawn.")
        self.assertTrue(any(f["rule_id"] == "grammar_doubled_word" for f in r2["findings"]))

    def test_regression_no_book_data_in_engine(self) -> None:
        # NO BOOK'S DATA LIVES HERE: names and sentences from any manuscript must not appear in rules.
        banned = re.compile(r"\b(Suma|Helen|Rachel Mariam|Janaki|Raj)\b|turn signal|near the near edge|happened to actually occur")
        for rel in ["editorial_corpus.json", "profiles/fiction.json", "profiles/nonfiction.json",
                    "smell_engine/cliche_detector.py", "smell_engine/grammar_craft.py", "smell_engine/static_analyzer.py"]:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(banned.search(text), f"book-specific text in {rel}: {banned.search(text)}")


if __name__ == "__main__":
    unittest.main()
