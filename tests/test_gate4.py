"""v4 Upgrade 5: Gate 4 blind author trial."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine import gate4  # noqa: E402
from smell_engine.state import ProjectState  # noqa: E402

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]
CLEAN = ("The ferry came in late that evening and the men on the dock caught the ropes and made them fast to "
         "the iron rings while the gulls argued over the scraps by the fish sheds and the rain thinned.")
FLAGGED = ("It wasn't anger — it was fatigue, the kind that settles into the joints after a long winter of "
           "waiting. She kept the house — not for the memories, just for the view of the water and the boats.")


def _run(*a: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))


class Gate4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "b.md"
        paras = []
        for i in range(6):
            paras += [CLEAN.replace("evening", f"evening {i}"), FLAGGED.replace("winter", f"winter {i}")]
        self.book.write_text("# One\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")
        self.assertEqual(_run("scan", str(self.book), "--profile", "fiction").returncode, 0)
        self.state = ProjectState(self.book)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_regression_sample_is_blind_stratified_and_reported(self) -> None:
        out = _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        self.assertEqual(out.returncode, 0, out.stderr)
        trial = gate4.load_trial(self.state)
        tiers = {i["tier"] for i in trial["items"]}
        self.assertTrue({"candidate", "control"} <= tiers, tiers)
        shown = _run("gate4-sample", str(self.book), "--show", "1").stdout
        self.assertNotIn("candidate", shown)
        self.assertNotIn("tier", shown)
        for item in trial["items"]:
            lab = "F" if item["tier"] == "candidate" else "V"
            self.assertEqual(_run("gate4-mark", str(self.book), "--n", str(item["n"]), "--label", lab,
                                  "--relayed-from-author", "--tag", item["content_hash"][:6]).returncode, 0)
        rep = json.loads(_run("gate4-report", str(self.book)).stdout)
        self.assertIsNone(rep["cohens_kappa"])  # nothing typed at a terminal: no verified metrics
        rel = rep["including_relayed"]
        self.assertEqual(rel["queue_precision"], 1.0)
        self.assertEqual(rel["control_miss_rate"], 0.0)
        self.assertEqual(rel["cohens_kappa"], 1.0)
        self.assertEqual(rel["label_sources"], ["chat"])
        self.assertEqual(rep["relayed_unverified"], len(trial["items"]))
        self.assertEqual(rel["triage_outcomes_on_fix"]["undecided"], rel["by_tier"]["candidate"]["author_fix"])

    def test_regression_trial_in_progress_is_not_silently_resampled(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        t = gate4.load_trial(self.state)
        _run("gate4-mark", str(self.book), "--n", "1", "--label", "V", "--relayed-from-author",
             "--tag", t["items"][0]["content_hash"][:6])
        with self.assertRaises(ValueError):
            gate4.build_sample(self.state, __import__("smell_engine.parser", fromlist=["x"]).parse_manuscript(self.book))
        self.assertEqual(_run("gate4-mark", str(self.book), "--n", "99", "--label", "V",
                              "--relayed-from-author").returncode, 2)

    def test_regression_gate4_mark_noninteractive_requires_flag(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        before = (self.state.dir / "gate4_trial.json").read_text()
        self.assertEqual(_run("gate4-mark", str(self.book), "--n", "1", "--label", "F").returncode, 2)
        self.assertEqual((self.state.dir / "gate4_trial.json").read_text(), before)

    def test_regression_gate4_chat_labels_excluded_from_metrics(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        trial = gate4.load_trial(self.state)
        for item in trial["items"]:
            gate4.mark(self.state, item["n"], "F", "chat", tag=item["content_hash"][:6])
        rep = gate4.report(self.state)
        self.assertEqual(rep["labelled"], 0)
        self.assertIsNone(rep["by_tier"]["control"]["fix_rate"])
        self.assertEqual(rep["including_relayed"]["by_tier"]["control"]["fix_rate"], 1.0)
        gate4.mark(self.state, 1, "V", "terminal")
        with self.assertRaises(ValueError):
            gate4.mark(self.state, 1, "F", "chat", tag=trial["items"][0]["content_hash"][:6])

    def test_regression_gate4_restart_needs_tty_and_archives(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        t = gate4.load_trial(self.state)
        _run("gate4-mark", str(self.book), "--n", "1", "--label", "V", "--relayed-from-author",
             "--tag", t["items"][0]["content_hash"][:6])
        before = (self.state.dir / "gate4_trial.json").read_text()
        self.assertEqual(_run("gate4-sample", str(self.book), "--restart").returncode, 2)
        self.assertEqual((self.state.dir / "gate4_trial.json").read_text(), before)
        archived = gate4.archive_trial(self.state)
        self.assertEqual(Path(archived).read_text(), before)

    def test_regression_gate4_sample_does_not_redraw_before_first_label(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        first = gate4.load_trial(self.state)["items"]
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "4")
        self.assertEqual(gate4.load_trial(self.state)["items"], first)

    def test_regression_gate4_mark_rejects_wrong_passage_tag(self) -> None:
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        out = _run("gate4-mark", str(self.book), "--n", "1", "--label", "F", "--relayed-from-author", "--tag", "zzzzzz")
        self.assertEqual(out.returncode, 2)
        self.assertIn("Tag", out.stderr)

    def test_regression_gate4_verified_audit_paragraph_is_candidate_tier(self) -> None:
        from smell_engine.parser import parse_manuscript
        ms = parse_manuscript(self.book)
        clean = next(p for p in ms.paragraphs if "ferry" in p.text)
        self.state.save_audits({clean.id: {"content_hash": clean.content_hash,
                                           "issues": [{"category": "paraphrased_subtext", "verified": True, "quote": "q"}]}})
        trial = gate4.build_sample(self.state, ms, count=30, seed=1)
        tiers = {i["paragraph_id"]: i["tier"] for i in trial["items"]}
        self.assertEqual(tiers[clean.id], "candidate")  # pools are small: every candidate is drawn

    def test_regression_memory_and_gate4_ignore_noninteractive_decisions(self) -> None:
        from smell_engine.author_memory import collect_decisions
        _run("gate4-sample", str(self.book), "--count", "6", "--seed", "3")
        trial = gate4.load_trial(self.state)
        cand = next(i for i in trial["items"] if i["tier"] == "candidate")
        self.state.save_rewrites({cand["paragraph_id"]: {
            "status": "dismissed", "source": "llm", "action": "cut_span", "original_hash": cand["content_hash"],
            "triggered_rules": ["fiction_soft_dash_negation"], "original_text": "x", "proposed_text": "y",
            "decided_by": "noninteractive"}})
        self.assertEqual(collect_decisions(self.state), [])
        gate4.mark(self.state, cand["n"], "F", "terminal")
        out = gate4.report(self.state)["triage_outcomes_on_fix"]
        self.assertEqual(out["kept_original"], 0)
        self.assertEqual(out["undecided"], 1)

    def test_kappa(self) -> None:
        self.assertEqual(gate4._kappa([(True, True), (False, False)]), 1.0)
        self.assertEqual(gate4._kappa([(True, False), (False, True)]), -1.0)


if __name__ == "__main__":
    unittest.main()
