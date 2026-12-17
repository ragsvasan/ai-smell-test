"""Test helper: run the CLI in-process as the author at an interactive terminal.

Non-interactive decisions get the full LLM gate; tests that exercise the author's own path
(record placement, post-apply hooks) patch the TTY check, which is what an author has.
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def author_cli(*args: str) -> subprocess.CompletedProcess[str]:
    import novel_smell

    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "argv", ["novel_smell.py", *args]), \
            mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = novel_smell.main()
        except SystemExit as exc:  # argparse errors
            rc = exc.code if isinstance(exc.code, int) else 1
    return subprocess.CompletedProcess(list(args), rc, out.getvalue(), err.getvalue())
