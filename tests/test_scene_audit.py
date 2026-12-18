"""v4 Phase 4a: read-only Scene Reader — packets, deterministic audit validation, gate hand-off."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.scene_audit import build_scene_audit_packet  # noqa: E402
from smell_engine.state import ProjectState  # noqa: E402
from smell_engine.verifier import record_audits  # noqa: E402

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]
BOOK = (
    "# Chapter One\n\n"
    "Clara unhooked the brass latchkey from her ring and laid it beside his saucer. Arthur did not look up.\n\n"
    "\"You'll want this back,\" she said.\n\n"
    "The rain kept on against the glass while the kettle ticked on the stove. "
    "Leaving the key beside his saucer was her quiet way of returning the house to him, Clara thought.\n\n"
    "Arthur folded the newspaper twice, set it by the lamp, and went up the narrow stairs to bed.\n\n"
    "# Chapter Two\n\nThe ferry came in late and nobody met it.\n"
)


def _cli(*a: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))


class SceneAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text(BOOK, encoding="utf-8")
        self.assertEqual(_cli("scan", str(self.book), "--profile", "fiction").returncode, 0)
        self.ms = parse_manuscript(self.book)
        self.state = ProjectState(self.book)
        self.p = {p.id: p for p in self.ms.paragraphs}
        self.ids = [p.id for p in self.ms.paragraphs]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _issue(self, **kw: object) -> dict:
        base = {"category": "narrated_restatement", "severity": "high",
                "quote": "Leaving the key beside his saucer was her quiet way of returning the house to him",
                "target_sentence": 1, "evidence_pid": self.ids[0],
                "evidence_quote": "laid it beside his saucer", "recommended_action": "CUT_SPAN"}
        base.update(kw)
        return base

    def _read(self, scene_id: str) -> list[dict]:
        pk = build_scene_audit_packet(self.state, self.ms, max_scenes=9, full_sweep=True)
        return [{"scene_id": s["scene_id"], "scene_hash": s["scene_hash"], "read_through": s["read_through"]}
                for s in pk["scenes"] if s["scene_id"] == scene_id]

    def _submit(self, issue: dict, pid_idx: int = 2, content_hash: str | None = None) -> dict:
        pid = self.ids[pid_idx]
        sid = self.p[pid].scene_id
        return record_audits(self.state, {"mode": "scene-audit", "scene_ids": [sid],
                                          "scenes_read": self._read(sid), "audits": [
            {"paragraph_id": pid, "content_hash": content_hash if content_hash is not None else self.p[pid].content_hash,
             "issues": [issue]}]}, manuscript=self.ms)

    def test_full_sweep_packet_has_whole_scenes_and_marks_them_read(self) -> None:
        pk = build_scene_audit_packet(self.state, self.ms, max_scenes=5, full_sweep=True)
        self.assertEqual(pk["mode"], "scene-audit")
        first = pk["scenes"][0]
        self.assertEqual([x["paragraph_id"] for x in first["passages"]], self.ids[:4])
        self._submit(self._issue())
        pk2 = build_scene_audit_packet(self.state, self.ms, max_scenes=5, full_sweep=True)
        self.assertNotIn(first["scene_id"], [s["scene_id"] for s in pk2["scenes"]])

    def test_regression_verified_restatement_is_recorded_and_queues_paragraph(self) -> None:
        res = self._submit(self._issue())
        self.assertEqual(res["rejected"], [])
        entry = self.state.load_audits()[self.ids[2]]
        self.assertTrue(entry["issues"][0]["verified"])

    def test_exploit_hallucinated_audit_quotes_are_rejected(self) -> None:
        cases = [
            (self._issue(quote="the house was hers to give away and she knew it"), "not verbatim"),
            (self._issue(quote="You'll want this back"), "5+ words"),
            (self._issue(evidence_quote="she gave him the key gently"), "evidence_quote"),
            (self._issue(evidence_pid=self.ids[4]), "same scene"),
            (self._issue(evidence_pid=self.ids[2]), "earlier"),
        ]
        for issue, needle in cases:
            res = self._submit(issue)
            self.assertTrue(res["rejected"] and needle in res["rejected"][0]["reason"], (needle, res))
        self.assertNotIn(self.ids[2], self.state.load_audits())

    def test_exploit_audit_quote_inside_dialogue_is_rejected(self) -> None:
        pid = self.ids[1]
        para = self.p[pid]
        res = record_audits(self.state, {"audits": [{"paragraph_id": pid, "content_hash": para.content_hash, "issues": [
            {"category": "paraphrased_subtext", "quote": "\"You'll want this back,\" she said"}]}]}, manuscript=self.ms)
        self.assertTrue(res["rejected"], res)

    def test_exploit_stale_or_missing_hash_rejects_semantic_issue(self) -> None:
        self.assertIn("content_hash", self._submit(self._issue(), content_hash="deadbeef")["rejected"][0]["reason"])
        self.assertIn("content_hash", self._submit(self._issue(), content_hash="")["rejected"][0]["reason"])

    def test_regression_cli_submit_audit_exits_2_on_rejection(self) -> None:
        pid = self.ids[2]
        f = Path(self._tmp.name) / "a.json"
        f.write_text(json.dumps({"audits": [{"paragraph_id": pid, "content_hash": self.p[pid].content_hash,
                                             "issues": [self._issue(quote="nothing like this is in the text at all")]}]}))
        self.assertEqual(_cli("submit-audit", str(self.book), "--input", str(f)).returncode, 2)
        out = _cli("next-batch", str(self.book), "--mode", "scene-audit", "--full-sweep", "--format", "md")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Scene Reader", out.stdout)

    def test_regression_verified_restatement_cut_downgrades_dropped_name(self) -> None:
        """Cutting the audited restatement sentence drops 'Clara', named in the evidence paragraph:
        a warning, as for a closer cut. Without the audit it stays a hard block."""
        pid = self.ids[2]
        f = Path(self._tmp.name) / "rw.json"
        item = {"paragraph_id": pid, "original_hash": self.p[pid].content_hash, "action": "CUT_SPAN", "cut_sentences": [1]}
        f.write_text(json.dumps({"scene_ids": [self.p[pid].scene_id], "rewrites": [item]}))
        before = json.loads(_cli("submit-rewrites", str(self.book), "--input", str(f)).stdout)
        hard = before["results"][0].get("hard_failures", [])
        self.assertTrue(any(h.startswith("Name(s) dropped") for h in hard), before)
        self._submit(self._issue())
        after = json.loads(_cli("submit-rewrites", str(self.book), "--input", str(f)).stdout)
        hard = after["results"][0].get("hard_failures", [])
        self.assertFalse(any(h.startswith("Name(s) dropped") for h in hard), after)


    def test_exploit_restatement_evidence_unrelated_to_quote_rejected(self) -> None:
        book2 = Path(self._tmp.name) / "b2.md"
        book2.write_text("# One\n\nThe gulls wheeled over the pilings and the tide came in grey.\n\n"
                         "Leaving the key beside his saucer was her quiet way of returning the house to him.\n",
                         encoding="utf-8")
        _cli("scan", str(book2), "--profile", "fiction")
        ms2 = parse_manuscript(book2)
        st2 = ProjectState(book2)
        a, b = ms2.paragraphs
        res = record_audits(st2, {"audits": [{"paragraph_id": b.id, "content_hash": b.content_hash, "issues": [
            {"category": "narrated_restatement", "quote": "Leaving the key beside his saucer was her quiet way",
             "evidence_pid": a.id, "evidence_quote": "The gulls wheeled over the pilings"}]}]}, manuscript=ms2)
        self.assertIn("shares too little", res["rejected"][0]["reason"])

    def test_exploit_evidence_quote_in_dialogue_rejected(self) -> None:
        res = self._submit(self._issue(evidence_pid=self.ids[1], evidence_quote="You'll want this back"))
        self.assertTrue(res["rejected"], res)

    def test_exploit_forged_verified_on_legacy_category_is_stripped(self) -> None:
        pid = self.ids[2]
        record_audits(self.state, {"audits": [{"paragraph_id": pid, "content_hash": self.p[pid].content_hash, "issues": [
            {"category": "tidy_epiphany", "verified": True, "evidence_hash": "x", "explanation": "e"}]}]}, manuscript=self.ms)
        issue = self.state.load_audits()[pid]["issues"][0]
        self.assertNotIn("verified", issue)
        self.assertNotIn("evidence_hash", issue)
        res = record_audits(self.state, {"audits": [{"paragraph_id": pid, "content_hash": self.p[pid].content_hash,
                                                     "issues": [{**self._issue(), "category": "Narrated_Restatement",
                                                                 "quote": "not in the text at all here no"}]}]},
                            manuscript=self.ms)
        self.assertTrue(res["rejected"])  # case games do not dodge validation

    def test_exploit_unhashable_category_is_rejected_not_crash(self) -> None:
        res = self._submit(self._issue(category=["narrated_restatement"], evidence_pid=[self.ids[0]]))
        self.assertIsInstance(res, dict)

    def test_regression_audit_cut_downgrade_lapses_when_evidence_paragraph_changes(self) -> None:
        from smell_engine.scene_audit import cuttable_audit_quotes
        self._submit(self._issue())
        entry = self.state.load_audits()[self.ids[2]]
        pmap = dict(self.p)
        self.assertTrue(cuttable_audit_quotes(entry, self.p[self.ids[2]].content_hash, pmap))
        self.assertEqual(cuttable_audit_quotes(entry, "other-hash", pmap), [])
        changed = type(self.p[self.ids[0]])(**{**self.p[self.ids[0]].__dict__, "content_hash": "edited"})
        pmap[self.ids[0]] = changed
        self.assertEqual(cuttable_audit_quotes(entry, self.p[self.ids[2]].content_hash, pmap), [])
        para_entry = {"content_hash": "h", "issues": [{"category": "paraphrased_subtext", "verified": True, "quote": "q"}]}
        self.assertEqual(cuttable_audit_quotes(para_entry, "h", pmap), [])  # subtext is not a cuttable restatement

    def test_regression_restatement_evidence_must_be_earlier_and_long_enough(self) -> None:
        self.assertIn("earlier", self._submit(self._issue(evidence_pid=self.ids[3]))["rejected"][0]["reason"])
        self.assertTrue(self._submit(self._issue(evidence_quote="beside his saucer"))["rejected"])

    def test_regression_scene_read_requires_matching_packet_hash_and_full_coverage(self) -> None:
        from smell_engine.scene_audit import MAX_SCENE_WORDS, load_scene_log
        sid = self.p[self.ids[0]].scene_id
        record_audits(self.state, {"mode": "scene-audit", "scene_ids": [sid], "audits": [],
                                   "scenes_read": [{"scene_id": sid, "scene_hash": "wrong", "read_through": self.ids[3]}]},
                      manuscript=self.ms)
        self.assertEqual(load_scene_log(self.state), {})
        record_audits(self.state, {"mode": "scene-audit", "scene_ids": [sid], "audits": []}, manuscript=self.ms)
        self.assertEqual(load_scene_log(self.state), {})
        long = "\n\n".join(f"Paragraph {i} " + "word " * 400 + "end." for i in range(12))
        book = Path(self._tmp.name) / "long.md"
        book.write_text("# One\n\n" + long + "\n", encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        ms = parse_manuscript(book)
        st = ProjectState(book)
        pk = build_scene_audit_packet(st, ms, full_sweep=True)
        sc = pk["scenes"][0]
        self.assertTrue(sc["truncated"])
        self.assertLessEqual(sum(len(p["text"].split()) for p in sc["passages"]), MAX_SCENE_WORDS + 450)
        record_audits(st, {"mode": "scene-audit", "scene_ids": [sc["scene_id"]], "audits": [], "scenes_read": [
            {"scene_id": sc["scene_id"], "scene_hash": sc["scene_hash"], "read_through": sc["read_through"]}]}, manuscript=ms)
        pk2 = build_scene_audit_packet(st, ms, full_sweep=True)
        self.assertEqual(pk2["scenes"][0]["scene_id"], sc["scene_id"])
        served = [p["paragraph_id"] for p in pk2["scenes"][0]["passages"]]
        self.assertIn(ms.paragraphs[-1].id, served)

    def test_regression_scene_audit_submit_keeps_static_candidate_scene_pending(self) -> None:
        book = Path(self._tmp.name) / "c.md"
        book.write_text("# One\n\nThe bells rang until dark.\n\nIt wasn't anger — it was fatigue, the kind that "
                        "settles in. She kept the house — not for the memories, just for the view.\n\nThe lamps went out.\n",
                        encoding="utf-8")
        _cli("scan", str(book), "--profile", "fiction")
        ms, st = parse_manuscript(book), ProjectState(book)
        sid = ms.paragraphs[0].scene_id
        record_audits(st, {"mode": "scene-audit", "scene_ids": [sid], "audits": []}, manuscript=ms)
        self.assertEqual(st.load_queue()["items"][0]["status"], "pending")

    def test_regression_verified_audit_reopens_clean_or_rewritten_scene_without_rescan(self) -> None:
        q = self.state.load_queue()
        for it in q["items"]:
            it["status"] = "rewritten"
        self.state.save_queue(q)
        self._submit(self._issue())
        item = next(i for i in self.state.load_queue()["items"] if self.ids[2] in i["paragraph_ids"])
        self.assertEqual(item["status"], "pending")
        out = json.loads(_cli("next-batch", str(self.book), "--format", "json").stdout)
        roles = {p["paragraph_id"]: p["role"] for s in out["scenes"] for p in s["passages"]}
        self.assertEqual(roles.get(self.ids[2]), "candidate")

    def test_regression_audit_only_scene_leaves_queue_after_triage(self) -> None:
        self._submit(self._issue())
        self.assertEqual(_cli("scan", str(self.book), "--profile", "fiction").returncode, 0)
        pid = self.ids[2]
        f = Path(self._tmp.name) / "kv.json"
        f.write_text(json.dumps({"scene_ids": [self.p[pid].scene_id], "rewrites": [
            {"paragraph_id": pid, "original_hash": self.p[pid].content_hash, "action": "KEEP_VOICE",
             "defense": "the author's own aside"}]}))
        _cli("submit-rewrites", str(self.book), "--input", str(f))
        item = next(i for i in self.state.load_queue()["items"] if pid in i["paragraph_ids"])
        self.assertEqual(item["status"], "rewritten", item)

    def test_regression_queue_reopens_clean_scene_that_gained_work(self) -> None:
        q = self.state.load_queue()
        for it in q["items"]:
            it["status"] = "clean"
        self.state.save_queue(q)
        self._submit(self._issue())
        self.assertEqual(_cli("scan", str(self.book), "--profile", "fiction").returncode, 0)
        item = next(i for i in self.state.load_queue()["items"] if self.ids[2] in i["paragraph_ids"])
        self.assertEqual(item["status"], "pending")


if __name__ == "__main__":
    unittest.main()
