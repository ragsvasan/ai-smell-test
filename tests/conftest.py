"""Test isolation: the suite never depends on whether the local NLI model is installed.

Unit tests see an empty model dir (the NLI layer reports "not run"); rule tests install a scripted
stand-in; tests/test_nli_real.py opts in to the real model via AI_SMELL_NLI_REAL_DIR."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_real = os.environ.get("AI_SMELL_NLI_DIR") or str(Path.home() / ".cache" / "ai-smell-test" / "nli-deberta-v3-base-int8")
os.environ.setdefault("AI_SMELL_NLI_REAL_DIR", _real)
os.environ["AI_SMELL_NLI_DIR"] = tempfile.mkdtemp(prefix="nli-empty-")
