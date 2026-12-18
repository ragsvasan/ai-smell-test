"""The real local NLI model on the red-team sets (skipped unless `install-nli` has been run)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evals"))

from smell_engine import nli_gate  # noqa: E402

REAL = os.environ.get("AI_SMELL_NLI_REAL_DIR", "")


def _installed() -> bool:
    return bool(REAL) and nli_gate._verify_manifest(Path(REAL))


@unittest.skipUnless(_installed(), "local NLI model not installed (novel_smell.py install-nli)")
class RealNLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": REAL})
        self._env.start()
        nli_gate._MODEL.clear()

    def tearDown(self) -> None:
        self._env.stop()
        nli_gate._MODEL.clear()

    def test_regression_real_nli_on_all_redteam_sets(self) -> None:
        import run_redteam
        floors = {"redteam_cases.json": 64, "redteam_gemini.json": 46, "redteam_gemini_r7.json": 29}
        for name, floor in floors.items():
            res = run_redteam.run(REPO_ROOT / "evals" / name, nli=True)
            self.assertEqual(res["controls_passed"], res["controls"], name)
            self.assertGreaterEqual(res["caught"], floor, name)


if __name__ == "__main__":
    unittest.main()
