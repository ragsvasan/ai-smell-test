"""Local-only interactive Review Workbench server (stdlib http.server).

Serves the exact same intuitive Review Workbench on http://127.0.0.1:<port>
with live Python endpoints:
  - POST /api/check-rewrite  -> live anti-regression + cliché + tautology check
  - POST /api/decision       -> record an AUTHOR approval (accept / custom / delete) or keep
  - POST /api/apply          -> atomic patch of author-approved rewrites + backup + re-scan

Request hardening (the server can rewrite manuscript files, so a web page in another tab
must not be able to drive it):
  - every request must carry a Host header naming this server (blocks DNS rebinding);
  - POSTs with an Origin header must come from this server's own origin;
  - POSTs must be `application/json` and carry the per-process `X-Workbench-Token`
    that is embedded only in the page this server serves.
"""
from __future__ import annotations

import hmac
import json
import secrets
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from .html_report import render_html_report
from .parser import parse_manuscript
from .profiles import load_profile
from .state import ProjectState, anchor_matches, archive_rewrite_record, valid_decision_anchor
from .static_analyzer import analyze_manuscript
from .verifier import (
    STATUS_APPLIED,
    STATUS_NEEDS_REVISION,
    STATUS_VERIFIED,
    ApprovalRefused,
    apply_verified_rewrites,
    paragraph_anchors,
    record_author_approval,
    record_dismissal,
    stored_suggestion_for,
    suggestion_text_matches,
    verify_rewrite,
)

MAX_BODY_BYTES = 2 * 1024 * 1024
TOKEN_HEADER = "X-Workbench-Token"


class RequestRejected(Exception):
    def __init__(self, code: int, message: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.extra = extra or {}


def allowed_hosts_for(host: str, port: int) -> set[str]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"{host}:{port}"}
    return {h.lower() for h in hosts}


def make_handler(
    target: Path,
    state: ProjectState,
    api_token: str,
    allowed_hosts: set[str],
    allow_compiled: bool = False,
) -> type[BaseHTTPRequestHandler]:
    if not api_token:
        raise ValueError("Workbench server requires a non-empty api_token")
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _check_host(self) -> None:
            if (self.headers.get("Host") or "").strip().lower() not in allowed_hosts:
                raise RequestRejected(403, "Forbidden host")

        def _check_post_guards(self) -> None:
            self._check_host()
            origin = self.headers.get("Origin")
            if origin is not None and origin.strip().lower() not in allowed_origins:
                raise RequestRejected(403, "Forbidden origin")
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise RequestRejected(415, "Content-Type must be application/json")
            supplied = self.headers.get(TOKEN_HEADER) or ""
            if not hmac.compare_digest(supplied.encode("utf-8"), api_token.encode("utf-8")):
                raise RequestRejected(403, "Missing or invalid workbench token; reload the page")

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise RequestRejected(400, "Invalid Content-Length") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise RequestRejected(413, "Request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RequestRejected(400, "Body must be valid JSON") from exc
            if not isinstance(data, dict):
                raise RequestRejected(400, "Body must be a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            try:
                self._check_host()
            except RequestRejected as rej:
                self._send_json(rej.code, {"error": str(rej)})
                return
            if self.path not in {"/", "/index.html"}:
                self.send_error(404)
                return
            ms = parse_manuscript(target)
            scan = state.load_scan()
            html = render_html_report(
                ms,
                scan,
                audits=state.load_audits(),
                rewrites=state.load_rewrites(),
                baseline=state.load_baseline(),
                live_mode=True,
                api_token=api_token,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self) -> None:  # noqa: N802
            try:
                self._check_post_guards()
                body = self._read_json()
                self._send_json(200, self._dispatch(body))
            except RequestRejected as rej:
                self._send_json(rej.code, {"error": str(rej), **rej.extra})
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self._send_json(500, {"error": "Internal error; see the workbench server console."})

        def _dispatch(self, body: dict[str, Any]) -> dict[str, Any]:
            ms = parse_manuscript(target)
            scan = state.load_scan()
            profile = load_profile(scan["profile"])
            p_map = ms.paragraph_map()

            if self.path == "/api/apply":
                try:
                    res = apply_verified_rewrites(state, ms, dry_run=False, backup=True, allow_compiled=allow_compiled)
                except RuntimeError as exc:  # stale-file refusal from the patcher
                    raise RequestRejected(409, str(exc)) from exc
                if res["paragraphs_applied"] > 0:
                    new_report = analyze_manuscript(parse_manuscript(target), profile)
                    state.save_scan(new_report)
                    res["density_after"] = new_report["summary"]["lexical_density"]
                res.update(state.report_orphaned_approvals())
                res["hint"] = " ".join(h for h in (res.get("hint"), res.get("orphan_hint")) if h)
                return res

            if self.path not in {"/api/check-rewrite", "/api/decision"}:
                raise RequestRejected(404, "Unknown endpoint")

            pid = body.get("paragraph_id", "")
            if not isinstance(pid, str) or pid not in p_map:
                raise RequestRejected(404, "Unknown paragraph")
            para = p_map[pid]
            proposed_raw = body.get("proposed_text", "")
            if not isinstance(proposed_raw, str):
                raise RequestRejected(400, "proposed_text must be a string")

            if self.path == "/api/check-rewrite":
                return verify_rewrite(
                    para,
                    proposed_raw,
                    profile,
                    scan,
                    voice_bible=state.load_voice_bible(),
                    manuscript=ms,
                    allow_new_facts=True,  # Live user edits in UI may intentionally add new facts
                    author=True,  # preview must match the /api/decision gate
                )

            action = body.get("action", "")
            expected_hash = body.get("original_hash")
            if not expected_hash:
                raise RequestRejected(400, "original_hash is required")
            if expected_hash != para.content_hash:
                raise RequestRejected(409, "Paragraph changed since this page loaded; reload first")
            rewrites = state.load_rewrites()
            anchor = paragraph_anchors(ms, state).get(pid)
            if not valid_decision_anchor(body.get("anchor")) or not anchor_matches({"anchor": body.get("anchor")}, anchor):
                # Repeated text (e.g. "No.") whose position changed since the page loaded.
                raise RequestRejected(409, "Paragraph moved since this page loaded; reload first")

            if action == "undo":
                rec = rewrites.get(pid)
                if rec and rec.get("status") != STATUS_APPLIED:
                    if rec.get("original_hash") != para.content_hash or not anchor_matches(rec, anchor):
                        # Made against other text (IDs shifted): never reopen it here.
                        archive_rewrite_record(rewrites, pid, rec)
                    elif rec.get("source") == "user":
                        sup = rec.get("superseded_suggestion")
                        if sup:
                            restored = {k: v for k, v in rec.items() if k not in {
                                "superseded_suggestion", "approved_at", "forced", "force_reason"}}
                            restored.update(sup)
                            passed = bool(sup.get("verification", {}).get("passed"))
                            restored["status"] = STATUS_VERIFIED if passed else STATUS_NEEDS_REVISION
                            rewrites[pid] = restored
                        else:
                            rewrites.pop(pid)
                    elif rec.get("action") == "keep_voice":
                        rec["status"] = "suggest_keep"
                        for k in ("approved_at", "forced", "force_reason"):
                            rec.pop(k, None)
                    elif rec.get("proposed_text") or rec.get("allow_delete"):
                        passed = bool(rec.get("verification", {}).get("passed"))
                        rec["status"] = STATUS_VERIFIED if passed else STATUS_NEEDS_REVISION
                        for k in ("approved_at", "forced", "force_reason"):
                            rec.pop(k, None)
                    else:
                        rewrites.pop(pid)
                    state.save_rewrites(rewrites)
                return {"ok": True, "status": "reopened"}

            if action == "rule_voice":
                report = scan.get("paragraphs", {}).get(pid, {})
                rule_id = body.get("rule_id")
                targets = [rule_id] if isinstance(rule_id, str) and rule_id else sorted(
                    {f["rule_id"] for f in report.get("findings", [])})
                if not targets:
                    raise RequestRejected(400, "Nothing flagged on this passage to rule as voice")
                for rid in targets:
                    hit = next((f for f in report.get("findings", []) if f["rule_id"] == rid), None)
                    state.add_ruling(rid, hit["match"] if hit else "*", why=f"Ruled in workbench on {pid}")
                record_dismissal(rewrites, para, anchor)
                state.save_rewrites(rewrites)
                state.save_scan(analyze_manuscript(parse_manuscript(target), profile))  # takes effect now
                return {"ok": True, "status": "dismissed", "ruled": targets}

            if action == "dismissed":
                record_dismissal(rewrites, para, anchor)
                state.save_rewrites(rewrites)
                return {"ok": True, "status": "dismissed"}

            if action == "accepted":
                try:
                    rec = stored_suggestion_for(rewrites, para, anchor)
                except ApprovalRefused as exc:
                    raise RequestRejected(409, str(exc)) from exc
                if rec.get("status") == "suggest_keep":
                    # Accepting the LLM's KEEP_VOICE triage = keep the original.
                    record_dismissal(rewrites, para, anchor)
                    state.save_rewrites(rewrites)
                    return {"ok": True, "status": "dismissed"}
                # Approve exactly the stored suggestion, and only if it is what the author saw.
                if not suggestion_text_matches(rec.get("proposed_text", ""), proposed_raw):
                    raise RequestRejected(409, "Suggestion changed since this page loaded; reload")
                proposed = rec.get("proposed_text", "")
                allow_del = bool(rec.get("allow_delete", False))
                source = rec.get("source", "llm")
                rationale = rec.get("rationale", "")
                rules = rec.get("rules_applied", [])
            elif action == "custom":
                proposed = proposed_raw.strip()
                if not proposed:
                    raise RequestRejected(400, "Custom rewrite text is empty")
                allow_del, source, rationale, rules = False, "user", "Author custom rewrite", []
            elif action == "delete":
                proposed, allow_del, source, rationale, rules = "", True, "user", "Author deleted paragraph", ["ED-08"]
            else:
                raise RequestRejected(400, "Unknown action")

            ver = verify_rewrite(
                para,
                proposed,
                profile,
                scan,
                voice_bible=state.load_voice_bible(),
                manuscript=ms,
                allow_delete=allow_del,
                allow_new_facts=(action == "custom"),
                author=True,
            )
            try:
                record_author_approval(
                    rewrites, para, proposed, ver,
                    source=source, rationale=rationale, rules_applied=rules, allow_delete=allow_del,
                    force=bool(body.get("force", False)),
                    force_reason=str(body.get("force_reason", "") or ""),
                    anchor=anchor,
                )
            except ApprovalRefused as exc:
                raise RequestRejected(422, str(exc), {"gate_failed": True, "verification": ver}) from exc
            state.save_rewrites(rewrites)
            return {"ok": True, "status": "approved", "verification": ver}

    return Handler


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def serve_workbench(
    target_path: str | Path, port: int = 3132, host: str = "127.0.0.1", allow_compiled: bool = False
) -> None:
    if host not in LOOPBACK_HOSTS:
        # Off-loopback, any network client can forge the Host header, read the page and
        # lift the write token, so the server would protect nothing. Refuse.
        raise SystemExit(f"Refusing to serve the workbench on non-loopback host {host!r}; use 127.0.0.1.")
    target = Path(target_path).expanduser().resolve()
    state = ProjectState(target)
    if not state.scan_path.exists():
        ms = parse_manuscript(target)
        prof = load_profile("hybrid")
        state.save_scan(analyze_manuscript(ms, prof))

    api_token = secrets.token_urlsafe(32)
    handler = make_handler(target, state, api_token, allowed_hosts_for(host, port), allow_compiled=allow_compiled)
    server = HTTPServer((host, port), handler)
    print(f"Prose Review Workbench running at http://{host}:{port} (Ctrl+C to stop)")
    print(f"Manuscript: {target}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
