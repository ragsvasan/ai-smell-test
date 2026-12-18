"""v4 Phase 4c: author decision memory fed back into review packets (read-only over project state)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.author_memory import collect_decisions, format_examples, select_examples  # noqa: E402
from smell_engine.state import ProjectState  # noqa: E402

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]


class AuthorMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text("# One\n\nHe closed the ledger.\n", encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], capture_output=True, cwd=str(REPO_ROOT))
        self.state = ProjectState(self.book)
        self.state.save_rewrites({
            "ch01:s01:p001": {"status": "approved", "source": "user", "action": "surgical", "decided_by": "terminal",
                              "triggered_rules": ["fiction_soft_dash_negation", "closer_mic_drop"],
                              "original_text": "He closed the ledger—not in anger, but in quiet acceptance.",
                              "proposed_text": "He closed the ledger and blew out the lamp.",
                              "superseded_suggestion": {"proposed_text": "He closed the ledger with quiet acceptance."}},
            "ch01:s01:p002": {"status": "dismissed", "source": "llm", "action": "cut_span", "decided_by": "workbench",
                              "triggered_rules": ["fiction_soft_dash_negation"],
                              "original_text": "She kept the house — not for the memories.", "proposed_text": "She kept the house."},
            "ch01:s01:p003": {"status": "applied", "source": "llm", "action": "trim_clause", "decided_by": "terminal",
                              "triggered_rules": ["fiction_micro_fraction_beat"],
                              "original_text": "His jaw tightened by a fraction.", "proposed_text": "He waited."},
            "ch01:s01:p004": {"status": "verified", "source": "llm", "triggered_rules": ["fiction_soft_dash_negation"],
                              "original_text": "x", "proposed_text": "y"},
        })

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_collects_only_decided_records(self) -> None:
        kinds = sorted(d["kind"] for d in collect_decisions(self.state))
        self.assertEqual(kinds, ["accept", "custom", "keep"])

    def test_regression_select_ranks_overrides_for_matching_rules(self) -> None:
        ex = select_examples(self.state, {"fiction_soft_dash_negation"})
        self.assertEqual([e["kind"] for e in ex], ["keep", "custom"])
        self.assertEqual(select_examples(self.state, {"kobak_corpus"}), [])
        text = "\n".join(format_examples(ex))
        self.assertIn("REWROTE", text)
        self.assertIn("He closed the ledger and blew out the lamp.", text)
        self.assertIn("KEPT the original", text)

    def test_regression_memory_reaches_next_batch_packet(self) -> None:
        book = Path(self._tmp.name) / "b2.md"
        book.write_text("# One\n\nThe bells rang until dark.\n\nIt wasn't anger — it was fatigue, the kind that "
                        "settles in. She kept the house — not for the memories, just for the view.\n\nThe lamps went out.\n",
                        encoding="utf-8")
        run = lambda *a: subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))  # noqa: E731
        run("scan", str(book), "--profile", "fiction")
        st = ProjectState(book)
        st.save_rewrites({"ch01:s01:p009": {"status": "dismissed", "source": "llm", "action": "cut_span",
                                            "decided_by": "terminal",
                                            "triggered_rules": ["fiction_soft_dash_negation"],
                                            "original_text": "Kept — not for show.", "proposed_text": "Kept."}})
        pk = json.loads(run("next-batch", str(book), "--format", "json").stdout)
        self.assertTrue(pk["author_memory"], pk.get("author_memory"))
        md = run("next-batch", str(book), "--format", "md").stdout
        self.assertIn("Author's Decisions on This Book", md)


if __name__ == "__main__":
    unittest.main()
