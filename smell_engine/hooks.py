"""Optional project hooks, configured per manuscript in `<state dir>/config.json`.

    {
      "external_verifiers": [
        {"name": "restatement", "cmd": ["python3", "/path/tools/check_restatement.py", "{file}"],
         "mode": "block", "timeout": 120}
      ],
      "post_apply_hook": {"cmd": ["python3", "tools/build_manuscript.py"], "cwd": "/path/to/project", "timeout": 300}
    }

External verifiers run on every LLM candidate before the author sees it. The candidate paragraph is
written to a temp file (after a `---` headnote rule, matching drafts/ conventions) and `{file}` /
`{dir}` in `cmd` are replaced with its path. Exit 0 = clean, 1 = findings (blocked or warned per
`mode`), anything else = the check did not run (always reported, never treated as a pass).
Commands run as argument lists (no shell) with a timeout.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def load_config(state_dir: Path) -> dict[str, Any]:
    path = state_dir / "config.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"_error": f"{path} is not valid JSON"}
    if not isinstance(data, dict):
        return {"_error": f"{path} must be a JSON object"}
    return data


def _valid_cmd(cmd: Any) -> bool:
    return isinstance(cmd, list) and bool(cmd) and all(isinstance(c, str) for c in cmd)


def _env_for(project_dir: Path | None) -> dict[str, str]:
    """Pin workspace tools to the book being edited (they otherwise resolve tools/.active-project)."""
    import os

    env = dict(os.environ)
    if project_dir is not None:
        env["NOVEL_PROJECT"] = str(project_dir)
    return env


def run_external_verifiers(state_dir: Path, text: str, project_root: Path | None = None) -> tuple[list[str], list[str]]:
    """Run configured verifiers on one candidate paragraph. Returns (hard_failures, warnings)."""
    cfg = load_config(state_dir)
    hard: list[str] = []
    warns: list[str] = []
    if cfg.get("_error"):
        # A config that cannot be read may have been meant to block: fail closed.
        hard.append(f"{cfg['_error']}: external verifiers DID NOT RUN. Fix the JSON.")
        return hard, warns
    verifiers = cfg.get("external_verifiers", [])
    if not text.strip():
        return hard, warns
    if not isinstance(verifiers, list):
        hard.append("external_verifiers must be a list of verifier objects; checks DID NOT RUN.")
        return hard, warns
    if not verifiers:
        return hard, warns
    with tempfile.TemporaryDirectory(prefix="ai-smell-candidate-") as tmp:
        cand = Path(tmp) / "candidate.md"
        cand.write_text("# candidate\n\n---\n\n" + text.strip() + "\n", encoding="utf-8")
        for v in verifiers:
            if not isinstance(v, dict):
                hard.append("External verifier entry is not an object; DID NOT RUN.")
                continue
            name = str(v.get("name", "external"))
            mode = str(v.get("mode", "warn")).strip().lower()
            cmd = v.get("cmd")
            if not _valid_cmd(cmd):
                # Fail closed for a blocking check that cannot run.
                (hard if mode != "warn" else warns).append(
                    f"External verifier '{name}' has no valid cmd list (must be an argv list); DID NOT RUN.")
                continue
            if mode not in {"warn", "block"}:
                hard.append(f"External verifier '{name}' has unknown mode {v.get('mode')!r} (use 'warn' or 'block').")
                continue
            sink = hard if mode == "block" else warns
            argv = [c.replace("{file}", str(cand)).replace("{dir}", tmp) for c in cmd]
            cwd = v.get("cwd") or (str(project_root) if project_root else None)
            try:
                proc = subprocess.run(argv, capture_output=True, text=True, cwd=cwd, env=_env_for(project_root),
                                      timeout=int(v.get("timeout", 120)))
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                # A blocking check that did not run has not passed: fail closed.
                sink.append(f"External verifier '{name}' DID NOT RUN ({type(exc).__name__}).")
                continue
            if proc.returncode == 0:
                continue
            detail = (proc.stdout or proc.stderr).strip().splitlines()
            summary = detail[-1][:200] if detail else ""
            if proc.returncode == 1:
                sink.append(f"External verifier '{name}' flagged the rewrite: {summary}")
            else:
                sink.append(f"External verifier '{name}' DID NOT RUN (exit {proc.returncode}): {summary}")
    return hard, warns


def run_post_apply_hook(state_dir: Path, project_dir: Path | None = None) -> dict[str, Any] | None:
    """Run the configured post-apply command (e.g. rebuild the compiled manuscript)."""
    cfg = load_config(state_dir)
    if cfg.get("_error"):
        return {"ran": False, "error": cfg["_error"]}  # a rebuild that may be configured did not run
    hook = cfg.get("post_apply_hook")
    if not isinstance(hook, dict) or not _valid_cmd(hook.get("cmd")):
        return None
    cwd = hook.get("cwd") or None
    try:
        proc = subprocess.run(hook["cmd"], cwd=cwd, capture_output=True, text=True, env=_env_for(project_dir),
                              timeout=int(hook.get("timeout", 300)))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ran": False, "error": type(exc).__name__}
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-5:]
    return {"ran": True, "returncode": proc.returncode, "output_tail": tail}
