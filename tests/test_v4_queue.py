"""Queue regression: a scene whose only CANDIDATE scores low must still be served by next-batch."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]


class QueueTests(unittest.TestCase):
    def test_regression_low_priority_candidate_scene_is_pending_and_served(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            book = Path(d) / "b.md"
            book.write_text("# One\n\nThe bells rang until dark.\n\nIt wasn't anger — it was fatigue, the kind that "
                            "settles in. She kept the house — not for the memories, just for the view.\n\n"
                            "The lamps went out.\n", encoding="utf-8")
            run = lambda *a: subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))  # noqa: E731
            self.assertEqual(run("scan", str(book), "--profile", "fiction").returncode, 0)
            sys.path.insert(0, str(REPO_ROOT))
            from smell_engine.state import ProjectState
            item = ProjectState(book).load_queue()["items"][0]
            self.assertEqual(item["status"], "pending", item)
            pk = json.loads(run("next-batch", str(book), "--format", "json").stdout)
            roles = {p["paragraph_id"]: p["role"] for s in pk["scenes"] for p in s["passages"]}
            self.assertEqual(roles.get("ch01:s01:p002"), "candidate", roles)


if __name__ == "__main__":
    unittest.main()
