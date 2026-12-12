"""Local-only interactive Review Workbench server (stdlib http.server).

Serves the exact same intuitive Review Workbench on http://127.0.0.1:<port>
with live Python endpoints:
  - POST /api/check-rewrite  -> live anti-regression + cliché + tautology check
  - POST /api/decision       -> save Accept / Your Rewrite / Keep Original
  - POST /api/apply          -> atomic patch with backup + instant re-scan
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from .html_report import render_html_report
from .parser import parse_manuscript
from .profiles import load_profile
from .state import ProjectState, utc_now_iso
from .static_analyzer import analyze_manuscript
from .verifier import apply_verified_rewrites, verify_rewrite


def serve_workbench(target_path: str | Path, port: int = 3132, host: str = "127.0.0.1") -> None:
    target = Path(target_path).expanduser().resolve()
    state = ProjectState(target)
    if not state.scan_path.exists():
        ms = parse_manuscript(target)
        prof = load_profile("hybrid")
        state.save_scan(analyze_manuscript(ms, prof))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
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
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                ms = parse_manuscript(target)
                scan = state.load_scan()
                profile = load_profile(scan["profile"])
                p_map = ms.paragraph_map()

                if self.path == "/api/check-rewrite":
                    pid = body.get("paragraph_id", "")
                    if pid not in p_map:
                        self._send_json(404, {"error": f"Unknown paragraph {pid}"})
                        return
                    res = verify_rewrite(
                        p_map[pid],
                        body.get("proposed_text", ""),
                        profile,
                        scan,
                        voice_bible=state.load_voice_bible(),
                        manuscript=ms,
                        allow_new_facts=True,  # Live user edits in UI may intentionally add new facts
                    )
                    self._send_json(200, res)
                    return

                if self.path == "/api/decision":
                    pid = body.get("paragraph_id", "")
                    action = body.get("action", "")
                    if pid not in p_map:
                        self._send_json(404, {"error": f"Unknown paragraph {pid}"})
                        return
                    para = p_map[pid]
                    rewrites = state.load_rewrites()
                    if action == "undo":
                        if pid in rewrites and rewrites[pid].get("status") != "applied":
                            rewrites[pid]["status"] = "verified" if rewrites[pid].get("proposed_text") else "pending"
                            state.save_rewrites(rewrites)
                        self._send_json(200, {"ok": True, "status": "reopened"})
                        return
                    if action == "dismissed":
                        entry = rewrites.get(pid, {})
                        entry.update({
                            "paragraph_id": pid,
                            "scene_id": para.scene_id,
                            "file_path": para.file_path,
                            "original_hash": para.content_hash,
                            "original_text": para.text,
                            "status": "dismissed",
                            "updated_at": utc_now_iso(),
                        })
                        rewrites[pid] = entry
                        state.save_rewrites(rewrites)
                        self._send_json(200, {"ok": True, "status": "dismissed"})
                        return

                    proposed = (body.get("proposed_text") or "").strip()
                    allow_del = (action == "delete") or bool(body.get("allow_delete", False))
                    ver = verify_rewrite(
                        para,
                        proposed,
                        profile,
                        scan,
                        voice_bible=state.load_voice_bible(),
                        manuscript=ms,
                        allow_delete=allow_del,
                        allow_new_facts=(action == "custom"),
                    )
                    rewrites[pid] = {
                        "paragraph_id": pid,
                        "scene_id": para.scene_id,
                        "file_path": para.file_path,
                        "original_hash": para.content_hash,
                        "original_text": para.text,
                        "proposed_text": proposed,
                        "rationale": (
                            rewrites.get(pid, {}).get("rationale", "")
                            if action == "accepted"
                            else "Author custom rewrite"
                        ),
                        "source": "user" if action == "custom" else "llm",
                        "verification": ver,
                        "status": "verified",
                        "submitted_at": utc_now_iso(),
                    }
                    state.save_rewrites(rewrites)
                    self._send_json(200, {"ok": True, "status": "verified", "verification": ver})
                    return

                if self.path == "/api/apply":
                    res = apply_verified_rewrites(state, ms, dry_run=False, backup=True)
                    if res["paragraphs_applied"] > 0:
                        ms_after = parse_manuscript(target)
                        new_report = analyze_manuscript(ms_after, profile)
                        state.save_scan(new_report)
                        res["density_after"] = new_report["summary"]["lexical_density"]
                    self._send_json(200, res)
                    return

                self.send_error(404)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    server = HTTPServer((host, port), Handler)
    print(f"Prose Review Workbench running at http://{host}:{port} (Ctrl+C to stop)")
    print(f"Manuscript: {target}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
