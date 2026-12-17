"""Regression tests for the apply path: only author-approved rewrites ever reach disk.

Each test enters at a public entry point (CLI subprocess, live HTTP server, or the
import/submit functions the CLI calls) and asserts on the manuscript file itself.
"""
from __future__ import annotations

import http.client
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.html_report import render_html_report
from smell_engine.parser import parse_manuscript
from smell_engine.profiles import load_profile
from tests_author_cli import author_cli as _author_cli
from smell_engine.server import TOKEN_HEADER, allowed_hosts_for, make_handler
from smell_engine.state import ARCHIVE_PREFIX, ProjectState
from smell_engine.verifier import import_workbench_decisions, record_audits, submit_and_verify_rewrites

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]

YEAH_BOOK = (
    "# Chapter One — Remap\n\n"
    "\"Yeah.\"\n\n"
    "I sat in the car and watched the window, the light upstairs going on and off.\n\n"
    "\"Yeah.\"\n\n"
    "She did not come down, and I drove home the long way past the dark bakery.\n"
)
TWO_NO = (
    "# Chapter One\n\nRain on the glass.\n\n\"No.\"\n\nShe rinsed the cup at the sink.\n\n\"No.\"\n\n"
    "The priest had already called twice.\n"
)
PLAIN_BOOK = (
    "# Chapter One\n\n"
    "I sat in the car and watched the window, the light going on and off.\n\n"
    "Her porch light came on once and went off again.\n\n"
    "She did not come down.\n"
)
INVENTED = "I sat in the car with the steering wheel cold under my hands and a nightstand clock reading nine."


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*CLI, *args], capture_output=True, text=True, cwd=str(REPO_ROOT))




def _anchor_for(book: Path, pid: str):
    from smell_engine.state import stored_anchor
    from smell_engine.verifier import paragraph_anchors
    return stored_anchor(paragraph_anchors(parse_manuscript(book)).get(pid))


def _submit(book: Path, rewrites: list[dict]) -> dict:
    p_map = parse_manuscript(book).paragraph_map()
    rewrites = [
        {**r, "original_hash": p_map[r["paragraph_id"]].content_hash} if "original_hash" not in r and r["paragraph_id"] in p_map else r
        for r in rewrites
    ]
    payload = Path(book.parent / "rw.json")
    payload.write_text(json.dumps({"scene_ids": ["ch01:s01"], "rewrites": rewrites}), encoding="utf-8")
    proc = _cli("submit-rewrites", str(book), "--input", str(payload))
    return json.loads(proc.stdout)


JS_STUB = r"""
const mk = () => new Proxy(function(){}, {get:(t,k)=>{ if(k==='value'||k==='textContent'||k==='innerHTML'||k==='className') return ''; if(k==='dataset') return {}; if(k==='length') return 0; if(k===Symbol.iterator) return function*(){}; if(k===Symbol.toPrimitive) return ()=>''; if(k==='then') return undefined; return mk(); }, apply:()=>mk(), set:()=>true});
globalThis.document = mk(); globalThis.window = mk(); globalThis.location = mk(); globalThis.navigator = mk();
globalThis.confirm = () => false; globalThis.prompt = () => ''; globalThis.setTimeout = () => 0;
const _ls = __LS__; globalThis.localStorage = {getItem:k=>_ls[k]||null, setItem:(k,v)=>{_ls[k]=v}};
globalThis.fetch = () => Promise.reject(new Error('server down'));
"""


def _page_script(book: Path, live: bool) -> str:
    import re
    st = ProjectState(book)
    html = render_html_report(parse_manuscript(book), st.load_scan(), audits=st.load_audits(),
                              rewrites=st.load_rewrites(), live_mode=live, api_token="t" if live else "")
    return re.findall(r"<script>(.*?)</script>", html, re.S)[-1]


def _run_page_js(book: Path, live: bool, test_js: str, local_storage: dict | None = None) -> str:
    import shutil
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node not installed")
    src = JS_STUB.replace("__LS__", json.dumps(local_storage or {})) + _page_script(book, live) + test_js
    f = book.parent / "page_test.js"
    f.write_text(src, encoding="utf-8")
    proc = subprocess.run([node, str(f)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr)
    return proc.stdout.strip().splitlines()[-1]


class ApplyPathCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _book(self, text: str) -> Path:
        book = self.root / "book.md"
        book.write_text(text, encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        return book

    def test_regression_decide_accept_refuses_gate_failed(self) -> None:
        book = self._book(PLAIN_BOOK)
        sub = _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        self.assertEqual(sub["needs_revision"], 1)
        before = book.read_text(encoding="utf-8")

        refused = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "accept", "--apply")
        self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
        self.assertEqual(json.loads(refused.stdout)["status"], "refused")
        self.assertEqual(book.read_text(encoding="utf-8"), before)

        no_reason = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "accept", "--force", "--apply")
        self.assertEqual(no_reason.returncode, 1)
        self.assertEqual(book.read_text(encoding="utf-8"), before)

        # Non-interactive (agent/script) runs can never force past the gate.
        forced = _cli(
            "decide", str(book), "--id", "ch01:s01:p001", "--action", "accept",
            "--force", "--reason", "author keeps the clock", "--apply",
        )
        self.assertEqual(forced.returncode, 1)
        self.assertIn("interactive terminal", forced.stderr)
        self.assertEqual(book.read_text(encoding="utf-8"), before)

    def test_exploit_cli_custom_cannot_bypass_invention_gate_non_interactive(self) -> None:
        book = self._book(PLAIN_BOOK)
        before = book.read_bytes()
        custom = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "custom", "--text", INVENTED, "--apply")
        self.assertEqual(custom.returncode, 2, custom.stdout + custom.stderr)
        self.assertTrue(any("not in the original" in h or "Invented" in h
                            for h in json.loads(custom.stdout)["verification"]["hard_failures"]))
        self.assertEqual(book.read_bytes(), before)

    def _shift_ids(self, book: Path) -> None:
        """Delete p002 so old p003 becomes p002."""
        res = _author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "delete", "--apply")
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_exploit_apply_decisions_force_flag_ignored(self) -> None:
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        p1 = parse_manuscript(book).paragraph_map()["ch01:s01:p001"]
        crafted = book.parent / "decisions.json"
        crafted.write_text(json.dumps({"decisions": [
            {"paragraph_id": p1.id, "original_hash": p1.content_hash, "action": "accepted", "force": True, "force_reason": "x"},
        ]}), encoding="utf-8")
        before = book.read_bytes()
        _cli("apply-decisions", str(book), "--input", str(crafted), "--apply")
        self.assertEqual(book.read_bytes(), before)
        self.assertNotEqual(ProjectState(book).load_rewrites()[p1.id]["status"], "approved")

    def test_exploit_missing_hash_after_id_shift_rejected(self) -> None:
        book = self._book(PLAIN_BOOK)
        self._shift_ids(book)
        crafted = book.parent / "decisions.json"
        crafted.write_text(json.dumps({"decisions": [
            {"paragraph_id": "ch01:s01:p002", "action": "delete"},
            {"paragraph_id": "ch01:s01:p002", "action": "custom", "proposed_text": "Something else entirely."},
        ]}), encoding="utf-8")
        before = book.read_bytes()
        _cli("apply-decisions", str(book), "--input", str(crafted), "--apply")
        self.assertEqual(book.read_bytes(), before)
        self.assertIn("She did not come down.", book.read_text(encoding="utf-8"))

    def test_exploit_stale_dismiss_does_not_clobber_shifted_approval(self) -> None:
        book = self._book(PLAIN_BOOK)
        stale = parse_manuscript(book).paragraph_map()["ch01:s01:p001"].content_hash
        res = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "delete", "--apply")
        self.assertEqual(res.returncode, 0, res.stderr)  # old p002 (porch light) is now p001
        ok = _author_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "custom", "--text", "Her porch light came on once, then went off.")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        crafted = book.parent / "decisions.json"
        crafted.write_text(json.dumps({"decisions": [
            {"paragraph_id": "ch01:s01:p001", "original_hash": stale, "action": "dismissed"},
            {"paragraph_id": "ch01:s01:p001", "action": "dismissed"},
        ]}), encoding="utf-8")
        _cli("apply-decisions", str(book), "--input", str(crafted))
        rec = ProjectState(book).load_rewrites()["ch01:s01:p001"]
        self.assertEqual(rec["status"], "approved")
        self.assertEqual(rec["proposed_text"], "Her porch light came on once, then went off.")
        self.assertEqual(rec["original_hash"], parse_manuscript(book).paragraph_map()["ch01:s01:p001"].content_hash)

    def test_regression_stale_rewrite_never_rebinds_after_delete(self) -> None:
        book = self._book(YEAH_BOOK)
        p3 = parse_manuscript(book).paragraph_map()["ch01:s01:p003"]
        sub = _submit(book, [{"paragraph_id": p3.id, "original_hash": p3.content_hash,
                              "action": "KEEP_VOICE", "defense": "Deliberate echo of the first line."}])
        self.assertEqual(sub["results"][0]["status"], "suggest_keep", sub)
        deleted = _cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "delete", "--apply")
        self.assertEqual(deleted.returncode, 0, deleted.stderr)
        rewrites = ProjectState(book).load_rewrites()
        # The second "Yeah." lost its unique neighbour: the record is archived, never re-bound.
        self.assertNotIn("ch01:s01:p003", rewrites)
        self.assertNotIn("ch01:s01:p002", rewrites)
        orphan = [r for k, r in rewrites.items() if k.startswith(ARCHIVE_PREFIX) and r.get("action") == "keep_voice"]
        self.assertEqual(len(orphan), 1)
        self.assertEqual(orphan[0]["status"], "orphaned")
        accept = _cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "accept", "--apply")
        self.assertEqual(accept.returncode, 1)
        self.assertIn("She did not come down, and I drove home", book.read_text(encoding="utf-8"))

    def test_regression_apply_only_writes_approved(self) -> None:
        book = self._book(PLAIN_BOOK)
        sub = _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light came on once, then went off again."}])
        self.assertEqual(sub["verified"], 1)
        before = book.read_text(encoding="utf-8")
        res = json.loads(_cli("apply", str(book)).stdout)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(book.read_text(encoding="utf-8"), before)

    def test_regression_llm_cannot_self_grant_allow_new_facts(self) -> None:
        book = self._book(PLAIN_BOOK)
        sub = _submit(book, [{
            "paragraph_id": "ch01:s01:p001",
            "proposed_text": INVENTED,
            "allow_new_facts": True,
            "allow_length_change": True,
        }])
        self.assertEqual(sub["needs_revision"], 1)
        self.assertTrue(any("Ignored author-only flag" in w for w in sub["results"][0]["warnings"]))

    def test_regression_remap_never_rebinds_approval_to_duplicate_survivor(self) -> None:
        book = self._book(YEAH_BOOK)
        ok = _author_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "custom", "--text", "\"Yeah, yeah.\"")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        # Author removes the first "Yeah." by hand, then rescans: the remaining "Yeah." is now unique.
        book.write_text(YEAH_BOOK.replace('"Yeah."\n\n', "", 1), encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        before = book.read_bytes()
        self.assertEqual(json.loads(_cli("apply", str(book)).stdout)["paragraphs_applied"], 0)
        self.assertEqual(book.read_bytes(), before)
        rewrites = ProjectState(book).load_rewrites()
        self.assertFalse(any(not k.startswith(ARCHIVE_PREFIX) and r.get("status") == "approved" for k, r in rewrites.items()))
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r["status"] == "orphaned" for k, r in rewrites.items()))

    def test_regression_remap_duplicate_records_follow_their_own_copy(self) -> None:
        book = self._book(YEAH_BOOK)
        _submit(book, [
            {"paragraph_id": "ch01:s01:p001", "proposed_text": "\"Yes, yes, yes.\""},
            {"paragraph_id": "ch01:s01:p003", "proposed_text": "\"Yeah, yeah, yeah.\""},
        ])
        book.write_text(YEAH_BOOK.replace('"Yeah."\n\n', "", 1), encoding="utf-8")  # first copy removed
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        survivor = next(pid for pid, p in parse_manuscript(book).paragraph_map().items() if p.text == '"Yeah."')
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites[survivor]["proposed_text"], "\"Yeah, yeah, yeah.\"")
        orphans = [r for k, r in rewrites.items() if k.startswith(ARCHIVE_PREFIX)]
        self.assertEqual([r["proposed_text"] for r in orphans], ["\"Yes, yes, yes.\""])

    def test_regression_stale_record_not_laundered_by_keep(self) -> None:
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light came on once, then went off again."}])
        # Insert a paragraph above it by hand with no rescan: p002 now holds different text.
        book.write_text(PLAIN_BOOK.replace("# Chapter One\n\n", "# Chapter One\n\nThe street was empty.\n\n", 1), encoding="utf-8")
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "keep").returncode, 0)
        rec = ProjectState(book).load_rewrites()["ch01:s01:p002"]
        self.assertEqual(rec["status"], "dismissed")
        self.assertNotIn("proposed_text", rec)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "accept").returncode, 1)

    def test_regression_llm_submit_cannot_displace_approval(self) -> None:
        book = self._book(PLAIN_BOOK)
        mine = "Her porch light came on once, then went off."
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", mine).returncode, 0)
        sub = _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch lamp flickered."}])
        self.assertEqual(sub["needs_revision"], 1)
        self.assertIn("Author already decided", sub["results"][0]["error"])
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites["ch01:s01:p002"]["status"], "approved")
        self.assertFalse(any(k.startswith(ARCHIVE_PREFIX) for k in rewrites))
        self.assertEqual(json.loads(_cli("apply", str(book)).stdout)["paragraphs_applied"], 1)
        self.assertIn(mine, book.read_text(encoding="utf-8"))

    def test_regression_llm_submit_cannot_displace_dismissal(self) -> None:
        book = self._book(PLAIN_BOOK)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "keep").returncode, 0)
        sub = _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch lamp flickered."}])
        self.assertIn("Author already decided", sub["results"][0]["error"])
        self.assertEqual(ProjectState(book).load_rewrites()["ch01:s01:p002"]["status"], "dismissed")

    def test_regression_applied_history_survives_keep_and_reapproval(self) -> None:
        book = self._book(PLAIN_BOOK)
        first = "Her porch light came on once, then went off."
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", first, "--apply").returncode, 0)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "keep").returncode, 0)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "Her porch light blinked.").returncode, 0)
        rewrites = ProjectState(book).load_rewrites()
        hist = [r for k, r in rewrites.items() if k.startswith(ARCHIVE_PREFIX) and r["status"] == "applied"]
        self.assertEqual([r["proposed_text"] for r in hist], [first])

    def test_regression_submit_requires_original_hash(self) -> None:
        book = self._book(PLAIN_BOOK)
        sub = _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light blinked.", "original_hash": ""}])
        self.assertIn("original_hash required", sub["results"][0]["error"])
        self.assertNotIn("ch01:s01:p002", ProjectState(book).load_rewrites())

    def test_regression_apply_reports_skipped_unapproved(self) -> None:
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light came on once, then went off again."}])
        proc = _cli("apply", str(book))
        res = json.loads(proc.stdout)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(res["skipped_unapproved"], 1)
        self.assertIn("await author approval", proc.stderr)

    def test_regression_status_excludes_archived(self) -> None:
        book = self._book(YEAH_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p003", "proposed_text": "\"Yeah, yeah.\""}])
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "delete", "--apply").returncode, 0)
        st = json.loads(_cli("status", str(book), "--json").stdout)
        self.assertNotIn("orphaned", st["rewrite_statuses"])
        self.assertNotIn("applied", st["rewrite_statuses"])
        self.assertEqual(st["archived_rewrites"], 2)  # orphaned suggestion + applied-delete history

    def test_regression_decide_accept_apply_writes_stored_suggestion(self) -> None:
        book = self._book(PLAIN_BOOK)
        text = "Her porch light came on once, then went off again."
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": text}])
        res = _cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "accept", "--apply")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["applied"]["paragraphs_applied"], 1)
        self.assertIn(text, book.read_text(encoding="utf-8"))

    def test_regression_apply_decisions_accepted_writes_file(self) -> None:
        book = self._book(PLAIN_BOOK)
        text = "Her porch light came on once, then went off again."
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": text}])
        p2 = parse_manuscript(book).paragraph_map()["ch01:s01:p002"]
        dec = book.parent / "decisions.json"
        dec.write_text(json.dumps({"decisions": [
            {"paragraph_id": p2.id, "original_hash": p2.content_hash, "anchor": _anchor_for(book, p2.id),
             "action": "accepted", "proposed_text": text},
        ]}), encoding="utf-8")
        _cli("apply-decisions", str(book), "--input", str(dec), "--apply")
        self.assertIn(text, book.read_text(encoding="utf-8"))

    def test_regression_review_one_flags_gate_failure_and_hides_stale(self) -> None:
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        out = _cli("review-one", str(book), "--filter", "suggested", "--index", "0").stdout
        self.assertIn("FAILED THE VERIFICATION GATE", out)
        book.write_text(PLAIN_BOOK.replace("# Chapter One\n\n", "# Chapter One\n\nThe street was empty.\n\n", 1), encoding="utf-8")
        out2 = _cli("review-one", str(book), "--filter", "suggested", "--index", "0").stdout
        self.assertNotIn("nightstand", out2)

    def test_regression_resubmit_after_apply_archives_applied(self) -> None:
        book = self._book(PLAIN_BOOK)
        first = "Her porch light came on once, then went off."
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": first}])
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "accept", "--apply").returncode, 0)
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light blinked once, then went off."}])
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites["ch01:s01:p002"]["status"], "verified")
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r["status"] == "applied" and r["proposed_text"] == first
                            for k, r in rewrites.items()))

    def test_exploit_duplicate_line_approval_not_rebound_after_multi_delete_shift(self) -> None:
        text = ("# Chapter One\n\nRain on the glass.\n\nWould he go to the funeral?\n\n\"No.\"\n\n"
                "She rinsed the cup at the sink.\n\n\"No.\"\n\nThe priest had already called twice.\n")
        book = self._book(text)
        mine = "\"No, no.\""
        ok = _author_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "custom", "--text", mine)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        for pid in ("ch01:s01:p001", "ch01:s01:p002"):
            self.assertEqual(_cli("decide", str(book), "--id", pid, "--action", "delete").returncode, 0)
        first = json.loads(_cli("apply", str(book), "--ids", "ch01:s01:p001,ch01:s01:p002").stdout)
        res = json.loads(_cli("apply", str(book)).stdout)
        body = book.read_text(encoding="utf-8")
        # Its unique neighbour was deleted: position unprovable, so it is reported, never moved
        # onto the second "No.".
        self.assertEqual(body.count('"No."'), 2)
        self.assertNotIn(mine, body)
        self.assertEqual(first["orphaned_approvals"] + res["orphaned_approvals"], 1)

    def test_exploit_accept_rejects_whitespace_variant_split(self) -> None:
        book = self._book(PLAIN_BOOK)
        a = "Her porch light came on once, then went off again."
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": a}])
        _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light came on.\n\nIt went off again."}])
        p2 = parse_manuscript(book).paragraph_map()["ch01:s01:p002"]
        dec = book.parent / "decisions.json"
        dec.write_text(json.dumps({"decisions": [
            {"paragraph_id": p2.id, "original_hash": p2.content_hash, "action": "accepted", "proposed_text": a},
        ]}), encoding="utf-8")
        before = book.read_bytes()
        _cli("apply-decisions", str(book), "--input", str(dec), "--apply")
        self.assertEqual(book.read_bytes(), before)
        self.assertNotEqual(ProjectState(book).load_rewrites()[p2.id]["status"], "approved")

    def test_regression_workbench_script_parses(self) -> None:
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        for live in (True, False):
            f = book.parent / f"check_{live}.js"
            f.write_text(_page_script(book, live), encoding="utf-8")
            proc = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_regression_save_decision_rolls_back_on_network_error(self) -> None:
        book = self._book(PLAIN_BOOK)
        out = _run_page_js(book, True, r"""
;(async () => {
  const id = DATA.items[0].id;
  const prev = {action:'custom', text:'earlier', hash: DATA.items[0].content_hash};
  state.decisions[id] = {action:'accepted', text:'x'};
  const ok = await saveDecisionRemote(id, 'accepted', 'x', prev);
  console.log(JSON.stringify({ok, restored: state.decisions[id]}));
})().catch(e => console.log('UNHANDLED ' + e));
""")
        self.assertNotIn("UNHANDLED", out)
        res = json.loads(out)
        self.assertIs(res["ok"], False)
        self.assertEqual(res["restored"]["text"], "earlier")

    def test_regression_offline_page_drops_stale_local_decisions(self) -> None:
        book = self._book(PLAIN_BOOK)
        ms = parse_manuscript(book)
        items_js = _run_page_js(book, False, "\nconsole.log(JSON.stringify({root: DATA.manuscript_root, ids: DATA.items.map(i => [i.id, i.content_hash])}));")
        meta = json.loads(items_js)
        if not meta["ids"]:
            self.skipTest("no workbench items for fixture")
        pid, chash = meta["ids"][0]
        key = "ai_smell_workbench_v1_" + meta["root"]
        stale = {pid: {"action": "custom", "text": "Old text from a previous page.", "hash": "0000stale0000"}}
        out = _run_page_js(book, False, "\nconsole.log(JSON.stringify(buildExportPayload().decisions));", {key: json.dumps(stale)})
        self.assertEqual(json.loads(out), [])
        fresh = r"""
state.decisions['%s'] = {action:'custom', text:'Made on this page.'};
persistLocal();
console.log(JSON.stringify(buildExportPayload().decisions));
""" % pid
        out2 = json.loads(_run_page_js(book, False, fresh))
        self.assertEqual(out2[0]["original_hash"], chash)
        self.assertIsNotNone(ms)

    def test_regression_apply_reports_orphaned_approvals(self) -> None:
        book = self._book(PLAIN_BOOK)
        ok = _author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "Her porch light blinked.")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        # A delete above does NOT orphan it (alignment carries it to p001) ...
        d = _cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "delete", "--apply")
        self.assertEqual(d.returncode, 0, d.stderr)
        self.assertEqual(ProjectState(book).load_rewrites()["ch01:s01:p001"]["status"], "approved")
        # ... but editing the approved paragraph's own text does, and loudly.
        book.write_text(book.read_text(encoding="utf-8").replace("came on once", "came on twice"), encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        before = book.read_bytes()
        res = _cli("apply", str(book))
        out = json.loads(res.stdout)
        self.assertEqual(out["paragraphs_applied"], 0)
        self.assertEqual(out["orphaned_approvals"], 1)
        self.assertTrue(res.stderr.strip())
        self.assertEqual(book.read_bytes(), before)
        self.assertEqual(json.loads(_cli("status", str(book), "--json").stdout)["orphaned_approvals"], 1)

    def test_regression_duplicate_suggestion_beside_rewritten_neighbour_is_archived_not_rebound(self) -> None:
        book = self._book(YEAH_BOOK)
        _submit(book, [
            {"paragraph_id": "ch01:s01:p002", "proposed_text": "I sat in the car and watched the upstairs window, its light going on and off."},
            {"paragraph_id": "ch01:s01:p003", "proposed_text": "\"Yeah, yeah.\""},
        ])
        a = _cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "accept", "--apply")
        self.assertEqual(a.returncode, 0, a.stdout + a.stderr)
        # A rewritten neighbour no longer pins the repeated line: the suggestion is archived
        # (regenerate it), never re-bound to the first "Yeah.".
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "accept").returncode, 1)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "accept").returncode, 1)

    def test_exploit_duplicate_line_with_repeating_neighbours_not_rebound_after_delete_shift(self) -> None:
        text = ("# Chapter One\n\nRain on the glass.\n\nWould he go to the funeral?\n\n\"Yeah.\"\n\n\"No.\"\n\n"
                "\"Yeah.\"\n\n\"No.\"\n\n\"Yeah.\"\n\nThe priest had already called twice.\n")
        mine = "\"No, no.\""
        for via_cli in (True, False):
            book = self._book(text)
            ProjectState(book).save_rewrites({})
            ok = _author_cli("decide", str(book), "--id", "ch01:s01:p004", "--action", "custom", "--text", mine)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            reported = 0
            if via_cli:
                for pid in ("ch01:s01:p001", "ch01:s01:p002"):
                    self.assertEqual(_cli("decide", str(book), "--id", pid, "--action", "delete").returncode, 0)
                reported += json.loads(_cli("apply", str(book), "--ids", "ch01:s01:p001,ch01:s01:p002").stdout)["orphaned_approvals"]
            else:
                book.write_text(text.replace("Rain on the glass.\n\nWould he go to the funeral?\n\n", ""), encoding="utf-8")
                self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            reported += json.loads(_cli("apply", str(book)).stdout)["orphaned_approvals"]
            body = book.read_text(encoding="utf-8")
            self.assertEqual(body.count('"No."'), 2, via_cli)
            self.assertNotIn(mine, body, via_cli)
            self.assertEqual(reported, 1, via_cli)

    def test_exploit_imported_custom_decision_on_duplicate_text_not_rebound_after_shift(self) -> None:
        text = ("# Chapter One\n\nRain on the glass.\n\nWould he go to the funeral?\n\n\"No.\"\n\n"
                "She rinsed the cup at the sink.\n\n\"No.\"\n\nThe priest had already called twice.\n")
        book = self._book(text)
        p3 = parse_manuscript(book).paragraph_map()["ch01:s01:p003"]
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": [{
            "paragraph_id": "ch01:s01:p003", "original_hash": p3.content_hash,
            "action": "custom", "proposed_text": "\"No, no.\"",
        }]}), encoding="utf-8")
        book.write_text(text.replace("Rain on the glass.\n\nWould he go to the funeral?\n\n", ""), encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        before = book.read_bytes()
        out = json.loads(_cli("apply-decisions", str(book), "--input", str(dec), "--apply").stdout)
        self.assertEqual(out["imported"]["custom_rewrites"], 0)
        self.assertTrue(out["imported"]["verification_notes"][0]["hard_failures"])
        self.assertEqual(book.read_bytes(), before)

    def test_exploit_refresh_does_not_rebind_suggestion_to_adjacent_duplicate_after_multi_delete(self) -> None:
        fill = "".join(f"Filler paragraph number {w} sits here quietly.\n\n" for w in ("one", "two", "three", "four", "five"))
        dels = "".join(f"Paragraph {w} is going to be cut.\n\n" for w in ("alpha", "beta", "gamma"))
        book = self._book("# Chapter One\n\n" + fill + dels + "\"Yes.\"\n\n\"Yes.\"\n\nThe end came later that night.\n")
        _submit(book, [{"paragraph_id": "ch01:s01:p009", "proposed_text": "\"Yes, yes.\""}])
        for pid in ("ch01:s01:p006", "ch01:s01:p007", "ch01:s01:p008"):
            self.assertEqual(_cli("decide", str(book), "--id", pid, "--action", "delete").returncode, 0)
        self.assertEqual(json.loads(_cli("apply", str(book)).stdout)["paragraphs_applied"], 3)
        rewrites = ProjectState(book).load_rewrites()
        live = [k for k, r in rewrites.items() if not k.startswith(ARCHIVE_PREFIX) and r.get("proposed_text") == "\"Yes, yes.\""]
        self.assertEqual(live, [])  # not pinned by unique neighbours: archived, never on the wrong "Yes."
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p007", "--action", "accept").returncode, 1)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p006", "--action", "accept").returncode, 1)

    def test_regression_stale_prior_archived_not_overwritten_or_carried_forward(self) -> None:
        four = "# Chapter One\n\nI sat in the car a while.\n\nHer porch light came on once and went off again.\n\nA dog barked twice somewhere down the block.\n\nShe did not come down.\n"
        inserted = four.replace("# Chapter One\n\n", "# Chapter One\n\nThe street was empty.\n\n", 1)
        for via in ("decide", "submit"):
            book = self._book(four)
            ProjectState(book).save_rewrites({})
            self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "Her porch light blinked.").returncode, 0)
            book.write_text(inserted, encoding="utf-8")  # no rescan: p002 now holds other text
            if via == "decide":
                _author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "I sat in the car for a while.")
            else:
                _submit(book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "I sat in the car for a while."}])
            rewrites = ProjectState(book).load_rewrites()
            self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r.get("orphaned_from_status") == "approved"
                                for k, r in rewrites.items()), via)
            self.assertEqual(json.loads(_cli("status", str(book), "--json").stdout)["orphaned_approvals"], 1, via)

    def test_regression_apply_skips_stale_approval_and_applies_the_rest(self) -> None:
        four = "# Chapter One\n\nI sat in the car a while.\n\nHer porch light came on once and went off again.\n\nA dog barked twice somewhere down the block.\n\nShe did not come down.\n"
        book = self._book(four)
        for pid, txt in (("ch01:s01:p001", "I sat in the car for a while."), ("ch01:s01:p003", "A dog barked down the block.")):
            self.assertEqual(_author_cli("decide", str(book), "--id", pid, "--action", "custom", "--text", txt).returncode, 0)
        book.write_text(four.replace("I sat in the car a while.\n\n", "I sat in the car a while.\n\nThe street was empty.\n\n"), encoding="utf-8")
        proc = _cli("apply", str(book))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["paragraphs_applied"], 1)
        self.assertEqual(res["unplaceable_approvals"], 1)
        self.assertIn("I sat in the car for a while.", book.read_text(encoding="utf-8"))

    def test_regression_import_gate_failed_custom_on_duplicate_text_keeps_draft(self) -> None:
        book = self._book(YEAH_BOOK)
        ms = parse_manuscript(book)
        from smell_engine.verifier import paragraph_anchors
        from smell_engine.state import stored_anchor
        p3 = ms.paragraph_map()["ch01:s01:p003"]
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": [{
            "paragraph_id": p3.id, "original_hash": p3.content_hash, "anchor": stored_anchor(paragraph_anchors(ms)[p3.id]),
            "action": "custom", "proposed_text": "\"Yeah,\" she said, checking the nightstand clock at nine.",
        }]}), encoding="utf-8")
        _cli("apply-decisions", str(book), "--input", str(dec))
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites[p3.id]["status"], "needs_revision")
        self.assertFalse(any(k.startswith(ARCHIVE_PREFIX) for k in rewrites))

    def test_regression_apply_decisions_reports_orphaned_approvals(self) -> None:
        book = self._book(PLAIN_BOOK)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "Her porch light blinked.").returncode, 0)
        # The approved paragraph itself is edited by hand: the approval cannot be honoured.
        book.write_text(PLAIN_BOOK.replace("came on once", "came on twice"), encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": []}), encoding="utf-8")
        proc = _cli("apply-decisions", str(book), "--input", str(dec), "--apply")
        self.assertEqual(json.loads(proc.stdout)["applied"]["orphaned_approvals"], 1)
        self.assertTrue(proc.stderr.strip())

    def test_regression_apply_reports_unplaceable_approval_without_rescan(self) -> None:
        book = self._book(YEAH_BOOK)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "custom", "--text", "\"Yeah, yeah.\"").returncode, 0)
        book.write_text(YEAH_BOOK.replace("I sat in the car", "I sat alone in the car"), encoding="utf-8")
        # Hash of p003 unchanged, but its neighbour changed: position no longer provable.
        proc = _cli("apply", str(book))
        res = json.loads(proc.stdout)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(res["unplaceable_approvals"], 1)
        self.assertIn("could not be placed", proc.stderr)
        self.assertNotIn("Yeah, yeah.", book.read_text(encoding="utf-8"))

    def test_regression_refresh_moves_approved_record_after_split_apply(self) -> None:
        four = "# Chapter One\n\nI sat in the car a while.\n\nHer porch light came on once and went off again.\n\nA dog barked twice somewhere down the block.\n\nShe did not come down.\n"
        book = self._book(four)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "custom", "--text", "A dog barked down the block.").returncode, 0)
        split = _author_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "custom", "--text", "I sat in the car.\n\nI stayed a while.", "--apply")
        self.assertEqual(split.returncode, 0, split.stdout + split.stderr)
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites["ch01:s01:p004"]["status"], "approved")
        self.assertEqual(json.loads(_cli("apply", str(book)).stdout)["paragraphs_applied"], 1)
        body = book.read_text(encoding="utf-8")
        self.assertIn("A dog barked down the block.", body)
        self.assertIn("Her porch light came on once and went off again.", body)

    def test_regression_page_round_trips_anchor_for_duplicate_text(self) -> None:
        book = self._book(YEAH_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p003", "proposed_text": "\"Yeah. Yeah.\""}])
        meta = json.loads(_run_page_js(book, False, "\nconsole.log(JSON.stringify({root: DATA.manuscript_root, items: DATA.items.map(i => [i.id, i.content_hash, i.anchor])}));"))
        item = next((i for i in meta["items"] if i[0] == "ch01:s01:p003"), None)
        if item is None:
            self.skipTest("duplicate paragraph not surfaced as a workbench item")
        pid, chash, anchor = item
        self.assertIsNotNone(anchor)
        out = json.loads(_run_page_js(book, False, r"""
state.decisions['%s'] = {action:'custom', text:'"Yeah, yeah."'};
persistLocal();
console.log(JSON.stringify(buildExportPayload().decisions));
""" % pid))
        self.assertEqual(out[0]["anchor"], anchor)
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": out}), encoding="utf-8")
        before = book.read_text(encoding="utf-8")
        _cli("apply-decisions", str(book), "--input", str(dec), "--apply")
        # A decisions file gets the full LLM gate: rewording a quoted line is refused (the author
        # does that in the live workbench or an interactive `decide`), and the anchor still matched.
        self.assertEqual(book.read_text(encoding="utf-8"), before)
        rec = ProjectState(book).load_rewrites().get(pid, {})
        self.assertNotEqual(rec.get("status"), "approved")
        # Same hash, mismatched anchor on repeated text: dropped on restore.
        key = "ai_smell_workbench_v1_" + meta["root"]
        bad = {pid: {"action": "custom", "text": "x", "hash": chash, "anchor": {**anchor, "ord": 99}}}
        book2 = self._book(YEAH_BOOK)
        _submit(book2, [{"paragraph_id": "ch01:s01:p003", "proposed_text": "\"Yeah. Yeah.\""}])
        out2 = json.loads(_run_page_js(book2, False, "\nconsole.log(JSON.stringify(buildExportPayload().decisions));", {key: json.dumps(bad)}))
        self.assertEqual(out2, [])

    def test_regression_offline_page_keeps_local_decision_when_only_neighbour_changed(self) -> None:
        book = self._book(PLAIN_BOOK)
        meta = json.loads(_run_page_js(book, False, "\nconsole.log(JSON.stringify({root: DATA.manuscript_root, ids: DATA.items.map(i => [i.id, i.content_hash, i.anchor])}));"))
        if not meta["ids"]:
            self.skipTest("no workbench items for fixture")
        pid, chash, anchor = meta["ids"][0]
        self.assertFalse(anchor["dup"])  # unique text: the hash alone identifies it
        key = "ai_smell_workbench_v1_" + meta["root"]
        saved = {pid: {"action": "custom", "text": "Kept.", "hash": chash, "anchor": {"prev": "zz", "next": "yy", "ord": 0}}}
        out = json.loads(_run_page_js(book, False, "\nconsole.log(JSON.stringify(buildExportPayload().decisions));", {key: json.dumps(saved)}))
        self.assertEqual(len(out), 1)

    def test_regression_apply_button_surfaces_hint_and_zero_apply(self) -> None:
        book = self._book(PLAIN_BOOK)
        out = json.loads(_run_page_js(book, True, "\nconsole.log(JSON.stringify([applyResultUi({paragraphs_applied: 0, hint: ''}), applyResultUi({paragraphs_applied: 1, hint: 'X'})]));"))
        self.assertTrue(out[0]["msg"])
        self.assertEqual(out[0]["reloadMs"], 0)
        self.assertGreaterEqual(out[1]["reloadMs"], 4000)
        self.assertIn("X", out[1]["msg"])

    def test_exploit_approval_on_duplicate_not_rebound_when_text_becomes_unique(self) -> None:
        text = "# Chapter One\n\n\"No.\"\n\nLine one goes here.\n\n\"No.\"\n\nLine two goes here.\n"
        book = self._book(text)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "custom", "--text", "\"No, no.\"").returncode, 0)
        # Author removes that second "No." by hand and adds two paragraphs at the top.
        edited = "# Chapter One\n\nTop one.\n\nTop two.\n\n\"No.\"\n\nLine one goes here.\n\nLine two goes here.\n"
        book.write_text(edited, encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        res = json.loads(_cli("apply", str(book)).stdout)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(book.read_text(encoding="utf-8"), edited)
        self.assertEqual(res["orphaned_approvals"], 1)

    def test_exploit_approval_not_rebound_to_inserted_identical_exchange_above(self) -> None:
        text = "# Chapter One\n\nA1 Marta asked about the funeral.\n\n\"Yeah.\"\n\n\"No.\"\n\n\"Yeah.\"\n"
        book = self._book(text)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "custom", "--text", "\"No, no.\"").returncode, 0)
        a0 = "A0 Dad asked about the car.\n\n\"Yeah.\"\n\n\"No.\"\n\n\"Yeah.\"\n\n"
        edited = text.replace("# Chapter One\n\n", "# Chapter One\n\n" + a0, 1)
        book.write_text(edited, encoding="utf-8")
        self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
        res = json.loads(_cli("apply", str(book)).stdout)
        # "No." between two "Yeah." lines cannot be pinned by content: never guess, report instead.
        self.assertEqual(book.read_text(encoding="utf-8"), edited)
        self.assertEqual(res["orphaned_approvals"], 1)

    def test_exploit_approval_on_duplicate_not_rebound_to_sole_survivor(self) -> None:
        text = TWO_NO
        survivor_text = text.replace("Rain on the glass.\n\n\"No.\"\n\n", "")
        for rescan in (False, True):
            book = self._book(text)
            ProjectState(book).save_rewrites({})
            self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "\"No. No.\"").returncode, 0)
            book.write_text(survivor_text, encoding="utf-8")
            if rescan:
                self.assertEqual(_cli("scan", str(book), "--profile", "fiction").returncode, 0)
            res = json.loads(_cli("apply", str(book)).stdout)
            self.assertEqual(res["paragraphs_applied"], 0, rescan)
            self.assertEqual(book.read_text(encoding="utf-8"), survivor_text, rescan)
            self.assertGreaterEqual(res.get("orphaned_approvals", 0) + res.get("unplaceable_approvals", 0), 1, rescan)

    def test_regression_apply_reports_approved_record_whose_paragraph_vanished(self) -> None:
        book = self._book(PLAIN_BOOK)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p003", "--action", "delete").returncode, 0)
        truncated = "# Chapter One\n\nI sat in the car and watched the window, the light going on and off.\n\nHer porch light came on once and went off again.\n"
        book.write_text(truncated, encoding="utf-8")
        proc = _cli("apply", str(book))
        res = json.loads(proc.stdout)
        self.assertEqual(res["unplaceable_approvals"], 1)
        self.assertIn("could not be placed", proc.stderr)
        self.assertEqual(book.read_text(encoding="utf-8"), truncated)

    def test_regression_malformed_anchor_import_is_skipped_not_crash(self) -> None:
        book = self._book(TWO_NO)
        ms = parse_manuscript(book)
        p2, p3 = ms.paragraph_map()["ch01:s01:p002"], ms.paragraph_map()["ch01:s01:p003"]
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": [
            {"paragraph_id": p2.id, "original_hash": p2.content_hash, "anchor": "oops", "action": "delete"},
            {"paragraph_id": p3.id, "original_hash": p3.content_hash, "anchor": _anchor_for(book, p3.id),
             "action": "custom", "proposed_text": "She rinsed the cup."},
        ]}), encoding="utf-8")
        proc = _cli("apply-decisions", str(book), "--input", str(dec))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)["imported"]
        self.assertEqual(out["custom_rewrites"], 1)
        self.assertTrue(any(n["paragraph_id"] == p2.id and n["hard_failures"] for n in out["verification_notes"]))

    def test_exploit_decide_accept_refuses_suggestion_when_only_anchor_mismatches(self) -> None:
        text = "# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n\nThe priest.\n\n\"No.\"\n"
        book = self._book(text)
        _submit(book, [{"paragraph_id": "ch01:s01:p006", "proposed_text": "\"No, no, no.\""}])
        edited = "# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n\nThe priest.\n\n\"No.\"\n\nCoda.\n"
        book.write_text(edited, encoding="utf-8")  # same hash at p006, but the file changed: position unproven
        r = _cli("decide", str(book), "--id", "ch01:s01:p006", "--action", "accept", "--apply")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(book.read_text(encoding="utf-8"), edited)

    def test_exploit_stale_record_not_relaundered_after_unrelated_apply(self) -> None:
        text = "# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n\nThe priest.\n\n\"No.\"\n\nThe bells rang on until dark.\n"
        book = self._book(text)
        r = _author_cli("decide", str(book), "--id", "ch01:s01:p006", "--action", "custom", "--text", "\"No, no, no.\"")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Hand edit (no rescan): the approved third "No." is removed, a new one appears after a coda.
        book.write_text("# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n\nThe priest.\n\nCoda.\n\n\"No.\"\n\n"
                        "The bells rang on until dark.\n", encoding="utf-8")
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "delete", "--apply").returncode, 0)
        _cli("apply", str(book))
        self.assertNotIn("no, no", book.read_text(encoding="utf-8"))

    def test_regression_decide_custom_on_duplicate_text_applies_that_copy(self) -> None:
        book = self._book(TWO_NO)
        r = _author_cli("decide", str(book), "--id", "ch01:s01:p004", "--action", "custom", "--text", "\"No. No.\"", "--apply")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(json.loads(r.stdout)["applied"]["paragraphs_applied"], 1)
        self.assertEqual(book.read_text(encoding="utf-8"), TWO_NO.replace("sink.\n\n\"No.\"", "sink.\n\n\"No. No.\""))

    def test_regression_import_refused_custom_archives_stale_approved_prior(self) -> None:
        four = "# Chapter One\n\nI sat in the car a while.\n\nHer porch light came on once and went off again.\n\nA dog barked twice somewhere down the block.\n\nShe did not come down.\n"
        book = self._book(four)
        self.assertEqual(_author_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "custom", "--text", "Her porch light blinked.").returncode, 0)
        book.write_text(four.replace("# Chapter One\n\n", "# Chapter One\n\nThe street was empty.\n\n", 1), encoding="utf-8")
        p2 = parse_manuscript(book).paragraph_map()["ch01:s01:p002"]
        dec = book.parent / "dec.json"
        dec.write_text(json.dumps({"decisions": [{
            "paragraph_id": p2.id, "original_hash": p2.content_hash, "anchor": _anchor_for(book, p2.id), "action": "custom",
            "proposed_text": "I sat in the car with the steering wheel cold and the nightstand clock at nine.",
        }]}), encoding="utf-8")
        _cli("apply-decisions", str(book), "--input", str(dec))
        rewrites = ProjectState(book).load_rewrites()
        self.assertEqual(rewrites[p2.id]["status"], "needs_revision")
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r.get("orphaned_from_status") == "approved" for k, r in rewrites.items()))

    def test_regression_workbench_payload_hides_anchor_mismatched_suggestion(self) -> None:
        from smell_engine.html_report import _build_workbench_payload
        text = "# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n"
        book = self._book(text)
        _submit(book, [{"paragraph_id": "ch01:s01:p004", "proposed_text": "\"No, no, no.\""}])
        book.write_text(text + "\nCoda.\n", encoding="utf-8")  # same hash at p004, file changed, no rescan
        st = ProjectState(book)
        payload = _build_workbench_payload(parse_manuscript(book), st.load_scan(), rewrites=st.load_rewrites())
        item = next((i for i in payload["items"] if i["id"] == "ch01:s01:p004"), None)
        if item is not None:
            self.assertEqual(item["suggested_text"], "")
            self.assertEqual(item["rw_status"], "")

    def test_regression_apply_click_keeps_orphan_notice_visible(self) -> None:
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        book = self._book(PLAIN_BOOK)
        harness = r"""
const listeners = {}; const timers = []; let tid = 0; const toastEl = {textContent: '', cls: new Set()};
toastEl.classList = {add: c => toastEl.cls.add(c), remove: c => toastEl.cls.delete(c), toggle(){}, contains: c => toastEl.cls.has(c)};
const baseGet = document.getElementById;
globalThis.document = new Proxy(document, {get: (t, k) => k === 'getElementById' ? (id => {
  if (id === 'toast') return toastEl;
  const el = mk();
  return new Proxy(el, {get: (t2, k2) => k2 === 'addEventListener' ? ((ev, fn) => { listeners[id] = fn; }) : el[k2]});
}) : t[k]});
globalThis.setTimeout = (fn, ms) => { timers.push({id: ++tid, fn, ms}); return tid; };
globalThis.clearTimeout = id => { const i = timers.findIndex(t => t.id === id); if (i >= 0) timers.splice(i, 1); };
globalThis.confirm = () => true;
globalThis.fetch = async () => ({status: 200, json: async () => ({paragraphs_applied: 1, hint: '1 approved rewrite(s) were orphaned'})});
"""
        script = JS_STUB.replace("__LS__", "{}") + harness + _page_script(book, True) + r"""
;(async () => {
  toast('quick one');
  await listeners['btnApplyLive']();
  const short = timers.find(t => t.ms === 2600);
  if (short) short.fn();
  const reload = timers.find(t => t.ms >= 4000 && t.fn.toString().includes('reload'));
  console.log(JSON.stringify({shown: toastEl.cls.has('show'), text: toastEl.textContent, reloadMs: reload ? reload.ms : 0}));
})().catch(e => console.log('ERR ' + e));
"""
        f = book.parent / "click.js"
        f.write_text(script, encoding="utf-8")
        proc = subprocess.run([node, str(f)], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["shown"])
        self.assertIn("orphaned", out["text"])
        self.assertGreaterEqual(out["reloadMs"], 4000)

    def test_regression_live_page_posts_anchor_for_duplicate_text(self) -> None:
        book = self._book(TWO_NO)
        _submit(book, [{"paragraph_id": "ch01:s01:p004", "proposed_text": "\"No. No.\""}])
        out = _run_page_js(book, True, r"""
;(async () => {
  let sent = null;
  globalThis.fetch = async (url, opts) => { sent = JSON.parse(opts.body); return {status: 200, json: async () => ({ok: true})}; };
  const it = DATA.items.find(i => i.id === 'ch01:s01:p004');
  await saveDecisionRemote(it.id, 'accepted', it.suggested_text, undefined);
  console.log(JSON.stringify({sent: sent.anchor, item: it.anchor}));
})().catch(e => console.log('ERR ' + e));
""")
        res = json.loads(out)
        self.assertIsNotNone(res["item"])
        self.assertTrue(res["item"]["dup"])
        self.assertEqual(res["sent"], res["item"])

    def test_exploit_approval_not_applied_to_other_file_after_chapter_renumber(self) -> None:
        d = self.root / "bookdir"
        d.mkdir()
        f1, f2 = d / "01-arrival.md", d / "02-market.md"
        f1.write_text("# Arrival\n\nThe train pulled in late.\n\n\"Yeah.\"\n\nShe found the hotel.\n", encoding="utf-8")
        f2.write_text("# Market\n\nThe stalls opened at dawn.\n\n\"Yeah.\"\n\nHe bought two oranges.\n", encoding="utf-8")
        self.assertEqual(_cli("scan", str(d), "--profile", "fiction").returncode, 0)
        ids = {p.text: p.id for p in parse_manuscript(d).paragraphs if p.file_path.endswith("02-market.md")}
        r = _author_cli("decide", str(d), "--id", ids['"Yeah."'], "--action", "custom", "--text", "\"Yeah, yeah, yeah.\"")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (d / "00-prologue.md").write_text("# Prologue\n\nBefore all of it, the sea.\n", encoding="utf-8")
        b1, b2 = f1.read_bytes(), f2.read_bytes()
        res = json.loads(_cli("apply", str(d)).stdout)
        self.assertEqual(f1.read_bytes(), b1)
        self.assertEqual(f2.read_bytes(), b2)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(res["unplaceable_approvals"], 1)

    def _two_file_book(self) -> Path:
        d = self.root / "twofile"
        d.mkdir(exist_ok=True)
        (d / "01-a.md").write_text("# A\n\nThe train pulled in late that night.\n", encoding="utf-8")
        (d / "02-b.md").write_text("# B\n\nThe stalls opened at dawn by the river.\n", encoding="utf-8")
        self.assertEqual(_cli("scan", str(d), "--profile", "fiction").returncode, 0)
        return d

    def test_regression_audit_follows_paragraph_when_file_added_before_it(self) -> None:
        d = self._two_file_book()
        state = ProjectState(d)
        ms = parse_manuscript(d)
        pid = next(p.id for p in ms.paragraphs if p.file_path.endswith("02-b.md"))
        record_audits(state, {"scene_ids": [], "audits": [{"paragraph_id": pid, "issues": [
            {"category": "craft", "severity": "medium", "quote": "dawn", "explanation": "probe"}]}]}, manuscript=ms)
        (d / "00-prologue.md").write_text("# Prologue\n\nBefore all of it, the sea.\n", encoding="utf-8")
        self.assertEqual(_cli("scan", str(d), "--profile", "fiction").returncode, 0)
        new_pid = next(p.id for p in parse_manuscript(d).paragraphs if p.file_path.endswith("02-b.md"))
        audits = state.load_audits()
        self.assertIn(new_pid, audits)
        self.assertFalse(audits[new_pid].get("orphaned"))

    def test_exploit_import_and_server_reject_empty_anchor_dict(self) -> None:
        d = self._two_file_book()
        old = {p.id: p for p in parse_manuscript(d).paragraphs}
        a_pid = next(k for k, p in old.items() if p.file_path.endswith("01-a.md"))
        (d / "01-a.md").unlink()
        self.assertEqual(_cli("scan", str(d), "--profile", "fiction").returncode, 0)
        dec = self.root / "dec.json"
        dec.write_text(json.dumps({"decisions": [{
            "paragraph_id": a_pid, "original_hash": old[a_pid].content_hash, "anchor": {},
            "action": "custom", "proposed_text": "Something else entirely here.",
        }]}), encoding="utf-8")
        out = json.loads(_cli("apply-decisions", str(d), "--input", str(dec)).stdout)["imported"]
        self.assertEqual(out["custom_rewrites"], 0)
        self.assertNotIn(a_pid, ProjectState(d).load_rewrites())
        # Server: same empty anchor is refused.
        from smell_engine.server import make_handler, allowed_hosts_for
        srv = HTTPServer(("127.0.0.1", 0), make_handler(d.resolve(), ProjectState(d), "tok", set()))
        port = srv.server_address[1]
        srv.RequestHandlerClass = make_handler(d.resolve(), ProjectState(d), "tok", allowed_hosts_for("127.0.0.1", port))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            live = parse_manuscript(d).paragraph_map()[a_pid] if a_pid in parse_manuscript(d).paragraph_map() else None
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps({"paragraph_id": a_pid, "original_hash": live.content_hash if live else "x", "anchor": {},
                               "action": "custom", "proposed_text": "Something else entirely here."})
            conn.request("POST", "/api/decision", body=body, headers={
                "Host": f"127.0.0.1:{port}", "Content-Type": "application/json", TOKEN_HEADER: "tok"})
            status = conn.getresponse().status
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertIn(status, (404, 409))
        self.assertNotIn(a_pid, ProjectState(d).load_rewrites())

    def test_regression_offline_page_drops_local_decision_from_other_file(self) -> None:
        book = self._book(PLAIN_BOOK)
        meta = json.loads(_run_page_js(book, False, "\nconsole.log(JSON.stringify({root: DATA.manuscript_root, ids: DATA.items.map(i => [i.id, i.content_hash, i.anchor])}));"))
        if not meta["ids"]:
            self.skipTest("no workbench items for fixture")
        pid, chash, anchor = meta["ids"][0]
        key = "ai_smell_workbench_v1_" + meta["root"]
        saved = {pid: {"action": "custom", "text": "x", "hash": chash, "anchor": {**anchor, "file": "/elsewhere/01-a.md"}}}
        out = json.loads(_run_page_js(book, False, "\nconsole.log(JSON.stringify([buildExportPayload().decisions, Object.keys(state.decisions)]));", {key: json.dumps(saved)}))
        self.assertEqual(out[0], [])
        self.assertNotIn(pid, out[1])

    def test_regression_decide_force_interactive_records_reason(self) -> None:
        import novel_smell
        from unittest import mock
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        args = novel_smell.build_parser().parse_args([
            "decide", str(book), "--id", "ch01:s01:p001", "--action", "accept",
            "--force", "--reason", "author keeps the clock", "--apply",
        ])
        with mock.patch.object(novel_smell, "_human_at_terminal", return_value=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(novel_smell.cmd_decide(args), 0)
        rec = next(r for r in ProjectState(book).load_rewrites().values() if r.get("proposed_text") == INVENTED)
        self.assertIs(rec["forced"], True)
        self.assertEqual(rec["force_reason"], "author keeps the clock")
        self.assertIn(INVENTED, book.read_text(encoding="utf-8"))

    def test_regression_audit_on_unpinnable_duplicate_is_archived(self) -> None:
        book = self._book(YEAH_BOOK)
        state = ProjectState(book)
        ms = parse_manuscript(book)
        record_audits(state, {"scene_ids": [], "audits": [{
            "paragraph_id": "ch01:s01:p003",
            "issues": [{"category": "craft", "severity": "medium", "quote": "Yeah.", "explanation": "probe"}],
        }]}, manuscript=ms)
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p002", "--action", "delete", "--apply").returncode, 0)
        audits = state.load_audits()
        self.assertNotIn("ch01:s01:p001", audits)
        self.assertNotIn("ch01:s01:p002", audits)
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and v.get("orphaned") for k, v in audits.items()))

    def test_regression_audit_follows_pinned_duplicate_line(self) -> None:
        text = "# Chapter One\n\nRain on the glass.\n\nWould he go?\n\n\"Yeah.\"\n\nShe set the cup down.\n\n\"Yeah.\"\n\nThe priest called.\n"
        book = self._book(text)
        state = ProjectState(book)
        record_audits(state, {"scene_ids": [], "audits": [{
            "paragraph_id": "ch01:s01:p005",
            "issues": [{"category": "craft", "severity": "medium", "quote": "Yeah.", "explanation": "probe"}],
        }]}, manuscript=parse_manuscript(book))
        self.assertEqual(_cli("decide", str(book), "--id", "ch01:s01:p001", "--action", "delete", "--apply").returncode, 0)
        audits = state.load_audits()
        self.assertIn("ch01:s01:p004", audits)  # pinned by unique neighbours on both sides: it follows

    def test_regression_import_refuses_gate_failed_decisions(self) -> None:
        book = self._book(PLAIN_BOOK)
        _submit(book, [{"paragraph_id": "ch01:s01:p001", "proposed_text": INVENTED}])
        state = ProjectState(book)
        ms = parse_manuscript(book)
        p1 = ms.paragraph_map()["ch01:s01:p001"]
        imp = import_workbench_decisions(state, ms, load_profile("fiction"), {"decisions": [
            {"paragraph_id": p1.id, "original_hash": p1.content_hash, "action": "accepted", "proposed_text": "ignored"},
        ]})
        self.assertEqual(imp["accepted"], 0)
        self.assertEqual(state.load_rewrites()[p1.id]["status"], "needs_revision")
        before = book.read_text(encoding="utf-8")
        self.assertEqual(json.loads(_cli("apply", str(book)).stdout)["paragraphs_applied"], 0)
        self.assertEqual(book.read_text(encoding="utf-8"), before)


class WorkbenchServerTests(unittest.TestCase):
    TOKEN = "test-token-not-secret"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text(PLAIN_BOOK, encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        self.server = HTTPServer(("127.0.0.1", 0), make_handler(self.book, ProjectState(self.book), "placeholder", set()))
        self.port = self.server.server_address[1]
        self.server.RequestHandlerClass = make_handler(
            self.book.resolve(), ProjectState(self.book), self.TOKEN, allowed_hosts_for("127.0.0.1", self.port)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json", TOKEN_HEADER: self.TOKEN}
        hdrs.update(headers or {})
        hdrs = {k: v for k, v in hdrs.items() if v is not None}
        if method == "POST" and path == "/api/decision" and body and "original_hash" not in body:
            para = parse_manuscript(self.book).paragraph_map().get(body.get("paragraph_id", ""))
            body = {**body, "original_hash": para.content_hash if para else ""}
        if method == "POST" and path == "/api/decision" and body and "anchor" not in body:
            from smell_engine.state import stored_anchor
            from smell_engine.verifier import paragraph_anchors
            body = {**body, "anchor": stored_anchor(paragraph_anchors(parse_manuscript(self.book)).get(body.get("paragraph_id", "")))}
        if method == "POST" and path == "/api/decision" and body and body.get("action") == "accepted" and "proposed_text" not in body:
            rec = ProjectState(self.book).load_rewrites().get(body["paragraph_id"], {})
            body = {**body, "proposed_text": rec.get("proposed_text", "")}
        data = json.dumps(body or {}).encode() if method == "POST" else None
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw.decode("utf-8", "replace")

    def _submit_suggestion(self, pid: str, text: str) -> None:
        state = ProjectState(self.book)
        ms = parse_manuscript(self.book)
        submit_and_verify_rewrites(state, ms, load_profile("fiction"), {
            "scene_ids": ["ch01:s01"], "rewrites": [{
                "paragraph_id": pid, "proposed_text": text, "original_hash": ms.paragraph_map()[pid].content_hash,
            }],
        })

    def test_regression_server_rejects_cross_site_writes(self) -> None:
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on once, then went off again.")
        approve = {"paragraph_id": "ch01:s01:p002", "action": "accepted"}
        before = self.book.read_text(encoding="utf-8")

        self.assertEqual(self._req("POST", "/api/decision", approve, {TOKEN_HEADER: None})[0], 403)
        self.assertEqual(self._req("POST", "/api/decision", approve, {TOKEN_HEADER: "wrong"})[0], 403)
        self.assertEqual(self._req("POST", "/api/decision", approve, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self._req("POST", "/api/decision", approve, {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self._req("POST", "/api/apply", {}, {"Host": "evil.example"})[0], 403)
        self.assertEqual(self._req("GET", "/", None, {"Host": f"rebind.example:{self.port}"})[0], 403)
        self.assertEqual(self.book.read_text(encoding="utf-8"), before)
        self.assertNotEqual(ProjectState(self.book).load_rewrites()["ch01:s01:p002"]["status"], "approved")

    def test_regression_server_refuses_empty_token_and_non_loopback(self) -> None:
        from smell_engine.server import serve_workbench
        with self.assertRaises(ValueError):
            make_handler(self.book, ProjectState(self.book), "", set())
        with self.assertRaises(SystemExit):
            serve_workbench(self.book, port=0, host="0.0.0.0")

    def test_exploit_server_requires_hash_for_mutations(self) -> None:
        before = self.book.read_bytes()
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "delete", "original_hash": None})
        self.assertEqual(status, 400)
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "delete", "original_hash": "deadbeef"})
        self.assertEqual(status, 409)
        self.assertEqual(self._req("POST", "/api/apply", {})[1]["paragraphs_applied"], 0)
        self.assertEqual(self.book.read_bytes(), before)

    def test_regression_live_page_does_not_restore_local_decisions(self) -> None:
        status, page = self._req("GET", "/")
        self.assertEqual(status, 200)
        guard = page.index("if (!DATA.live_mode) {")
        self.assertLess(guard, page.index("localStorage.getItem(STORAGE_KEY)"))

    def test_exploit_server_accept_rejects_whitespace_variant_split(self) -> None:
        a = "Her porch light came on once, then went off again."
        self._submit_suggestion("ch01:s01:p002", a)
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on.\n\nIt went off again.")
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "accepted", "proposed_text": a})
        self.assertEqual(status, 409)

    def test_regression_undo_after_resaved_custom_restores_suggestion(self) -> None:
        sug = "Her porch light came on once, then went off again."
        for first in ("custom", "accepted", "dismissed"):
            self.book.write_text(PLAIN_BOOK, encoding="utf-8")
            subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
            ProjectState(self.book).save_rewrites({})
            self._submit_suggestion("ch01:s01:p002", sug)
            body = {"paragraph_id": "ch01:s01:p002", "action": first}
            if first == "custom":
                body["proposed_text"] = "Her porch light blinked."
            self.assertEqual(self._req("POST", "/api/decision", body)[0], 200, first)
            self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "custom", "proposed_text": "Her porch light winked out."})[0], 200)
            self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "undo"})[0], 200)
            rec = ProjectState(self.book).load_rewrites().get("ch01:s01:p002")
            self.assertIsNotNone(rec, first)
            self.assertEqual(rec["status"], "verified", first)
            self.assertEqual(rec["proposed_text"], sug, first)

    def test_regression_server_stale_record_not_laundered_by_dismiss_or_undo(self) -> None:
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on once, then went off again.")
        self.book.write_text(PLAIN_BOOK.replace("# Chapter One\n\n", "# Chapter One\n\nThe street was empty.\n\n", 1), encoding="utf-8")
        self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "dismissed"})[0], 200)
        self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "undo"})[0], 200)
        rewrites = ProjectState(self.book).load_rewrites()
        live = rewrites.get("ch01:s01:p002", {})
        self.assertNotIn("proposed_text", live)
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r["status"] == "orphaned"
                            and r.get("proposed_text") == "Her porch light came on once, then went off again."
                            for k, r in rewrites.items()))
        self.assertEqual(self._req("POST", "/api/apply", {})[1]["paragraphs_applied"], 0)

    def test_exploit_server_custom_on_duplicate_text_rejected_after_shift(self) -> None:
        text = ("# Chapter One\n\nRain on the glass.\n\nWould he go to the funeral?\n\n\"No.\"\n\n"
                "She rinsed the cup at the sink.\n\n\"No.\"\n\nThe priest had already called twice.\n")
        self.book.write_text(text, encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        status, page = self._req("GET", "/")
        import re
        data = json.loads(re.search(r"const DATA = (\{.*?\});\n", page, re.S).group(1))
        stale = next((i for i in data["items"] if i["id"] == "ch01:s01:p003"), None)
        p3 = parse_manuscript(self.book).paragraph_map()["ch01:s01:p003"]
        stale_anchor = stale["anchor"] if stale else {"prev": "", "next": "", "ord": 0}
        self.book.write_text(text.replace("Rain on the glass.\n\nWould he go to the funeral?\n\n", ""), encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        before = self.book.read_bytes()
        status, _ = self._req("POST", "/api/decision", {
            "paragraph_id": "ch01:s01:p003", "original_hash": p3.content_hash, "anchor": stale_anchor,
            "action": "custom", "proposed_text": "\"No, no.\"",
        })
        self.assertEqual(status, 409)
        self.assertEqual(self._req("POST", "/api/apply", {})[1]["paragraphs_applied"], 0)
        self.assertEqual(self.book.read_bytes(), before)

    def test_regression_server_apply_reports_orphaned_approvals_once(self) -> None:
        self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "custom", "proposed_text": "Her porch light blinked."})[0], 200)
        self.book.write_text(PLAIN_BOOK.replace("came on once", "came on twice"), encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        first = self._req("POST", "/api/apply", {})[1]
        self.assertEqual(first["orphaned_approvals"], 1)
        self.assertTrue(first["hint"])
        second = self._req("POST", "/api/apply", {})[1]
        self.assertEqual(second["orphaned_approvals"], 0)
        self.assertFalse(second["hint"])

    def test_regression_server_custom_undo_after_shift_restores_no_foreign_suggestion(self) -> None:
        text = ("# Chapter One\n\nRain on the glass.\n\n\"No.\"\n\nShe rinsed the cup at the sink.\n\n\"No.\"\n\nThe priest called.\n")
        self.book.write_text(text, encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        self._submit_suggestion("ch01:s01:p004", "\"No. No. No.\"")
        # Two paragraphs inserted above by hand, no rescan: the FIRST "No." now holds p004.
        self.book.write_text(text.replace("# Chapter One\n\n", "# Chapter One\n\nA.\n\nB.\n\n", 1), encoding="utf-8")
        from smell_engine.verifier import paragraph_anchors
        from smell_engine.state import stored_anchor
        ms = parse_manuscript(self.book)
        cur = stored_anchor(paragraph_anchors(ms)["ch01:s01:p004"])
        self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p004", "anchor": cur, "action": "custom", "proposed_text": "\"No, no.\""})
        self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p004", "anchor": cur, "action": "undo"})
        live = ProjectState(self.book).load_rewrites().get("ch01:s01:p004", {})
        self.assertNotEqual(live.get("proposed_text"), "\"No. No. No.\"")

    def test_regression_server_duplicate_text_decision_needs_matching_anchor(self) -> None:
        self.book.write_text(TWO_NO, encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        from smell_engine.verifier import paragraph_anchors
        from smell_engine.state import stored_anchor
        anchor = stored_anchor(paragraph_anchors(parse_manuscript(self.book))["ch01:s01:p004"])
        base = {"paragraph_id": "ch01:s01:p004", "action": "custom", "proposed_text": "\"No. No.\""}
        self.assertEqual(self._req("POST", "/api/decision", {**base, "anchor": None})[0], 409)  # no anchor
        self.assertEqual(self._req("POST", "/api/decision", {**base, "anchor": "oops"})[0], 409)
        self.assertEqual(self._req("POST", "/api/decision", {**base, "anchor": anchor})[0], 200)

    def test_regression_server_undo_archives_anchor_stale_record(self) -> None:
        text = "# Chapter One\n\nRain.\n\n\"No.\"\n\nWould he go?\n\n\"No.\"\n"
        self.book.write_text(text, encoding="utf-8")
        subprocess.run([*CLI, "scan", str(self.book), "--profile", "fiction"], check=True, capture_output=True)
        self._submit_suggestion("ch01:s01:p004", "\"No, no, no.\"")
        self.book.write_text(text + "\nCoda.\n", encoding="utf-8")  # file changed, no rescan
        from smell_engine.verifier import paragraph_anchors
        from smell_engine.state import stored_anchor
        cur = stored_anchor(paragraph_anchors(parse_manuscript(self.book))["ch01:s01:p004"])
        self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p004", "anchor": cur, "action": "undo"})[0], 200)
        rewrites = ProjectState(self.book).load_rewrites()
        self.assertNotIn("proposed_text", rewrites.get("ch01:s01:p004", {}))
        self.assertTrue(any(k.startswith(ARCHIVE_PREFIX) and r["status"] == "orphaned" for k, r in rewrites.items()))

    def test_regression_server_undo_custom_restores_suggestion(self) -> None:
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on once, then went off again.")
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "custom", "proposed_text": "Her porch light blinked."})
        self.assertEqual(status, 200)
        self.assertEqual(self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "undo"})[0], 200)
        rec = ProjectState(self.book).load_rewrites()["ch01:s01:p002"]
        self.assertEqual(rec["status"], "verified")
        self.assertEqual(rec["proposed_text"], "Her porch light came on once, then went off again.")

    def test_regression_server_token_only_in_live_page(self) -> None:
        status, page = self._req("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(self.TOKEN, page)
        offline = render_html_report(parse_manuscript(self.book), ProjectState(self.book).load_scan(), live_mode=False, api_token=self.TOKEN)
        self.assertNotIn(self.TOKEN, offline)

    def test_regression_server_gate_and_approved_only_apply(self) -> None:
        self._submit_suggestion("ch01:s01:p001", INVENTED)  # fails the gate
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on once, then went off again.")  # passes, unreviewed
        before = self.book.read_text(encoding="utf-8")

        status, res = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p001", "action": "accepted"})
        self.assertEqual(status, 422)
        self.assertTrue(res["gate_failed"])
        status, res = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p001", "action": "accepted", "force": True, "force_reason": "  "})
        self.assertEqual(status, 422)

        status, res = self._req("POST", "/api/apply", {})
        self.assertEqual(status, 200)
        self.assertEqual(res["paragraphs_applied"], 0)
        self.assertEqual(self.book.read_text(encoding="utf-8"), before)

        status, res = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p001", "action": "accepted", "force": True, "force_reason": "author's call"})
        self.assertEqual(status, 200, res)
        rec = ProjectState(self.book).load_rewrites()["ch01:s01:p001"]
        self.assertIs(rec["forced"], True)
        self.assertEqual(rec["force_reason"], "author's call")
        status, res = self._req("POST", "/api/apply", {})
        self.assertEqual(res["paragraphs_applied"], 1)
        after = self.book.read_text(encoding="utf-8")
        self.assertIn(INVENTED, after)
        self.assertIn("Her porch light came on once and went off again.", after)  # unreviewed suggestion untouched

    def test_regression_server_accept_uses_stored_text_and_undo_unapproves(self) -> None:
        self._submit_suggestion("ch01:s01:p002", "Her porch light came on once, then went off again.")
        status, _ = self._req("POST", "/api/decision", {
            "paragraph_id": "ch01:s01:p002", "action": "accepted", "proposed_text": "INJECTED TEXT",
        })
        self.assertEqual(status, 409)
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "accepted"})
        self.assertEqual(status, 200)
        self.assertEqual(ProjectState(self.book).load_rewrites()["ch01:s01:p002"]["proposed_text"],
                         "Her porch light came on once, then went off again.")
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "undo"})
        self.assertEqual(status, 200)
        self.assertEqual(ProjectState(self.book).load_rewrites()["ch01:s01:p002"]["status"], "verified")
        self.assertEqual(self._req("POST", "/api/apply", {})[1]["paragraphs_applied"], 0)

    def test_regression_external_verifier_and_stored_failures_gate_server_entry_and_preview(self) -> None:
        cfg = ProjectState(self.book).dir / "config.json"
        cfg.write_text(json.dumps({"external_verifiers": [{"name": "probe", "mode": "block", "cmd": [
            sys.executable, "-c", "import sys; print('flagged'); sys.exit(1)", "{file}"]}]}), encoding="utf-8")
        sub = _submit(self.book, [{"paragraph_id": "ch01:s01:p002", "proposed_text": "Her porch light came on once, then went off."}])
        self.assertEqual(sub["needs_revision"], 1)
        before = self.book.read_text(encoding="utf-8")
        status, _body = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "accepted"})
        self.assertEqual(status, 422)
        status, prev = self._req("POST", "/api/check-rewrite", {"paragraph_id": "ch01:s01:p002",
                                                                "proposed_text": "Her porch light came on once."})
        self.assertFalse(prev["passed"])  # preview runs the same gate as the decision
        self.assertEqual(self.book.read_text(encoding="utf-8"), before)
        status, _ = self._req("POST", "/api/decision", {"paragraph_id": "ch01:s01:p002", "action": "accepted",
                                                        "force": True, "force_reason": "author override"})
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
