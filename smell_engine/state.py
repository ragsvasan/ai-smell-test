"""Incremental project state manager for novel-scale de-AI workflows.

Stores all scan outputs, voice calibration, work queues, LLM audits, and
verified rewrite diffs inside a local state directory (.ai-smell/) without
modifying the user's manuscript files until they explicitly run `apply`.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def state_dir_for(target: str | Path) -> Path:
    p = Path(target).expanduser().resolve()
    if p.is_dir():
        return p / ".ai-smell"
    return p.parent / f".ai-smell-{p.stem}"


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class ProjectState:
    """Manages persistent incremental state for a single manuscript."""

    def __init__(self, target: str | Path) -> None:
        self.target = Path(target).expanduser().resolve()
        self.dir = state_dir_for(self.target)

    @property
    def scan_path(self) -> Path:
        return self.dir / "scan_report.json"

    @property
    def baseline_path(self) -> Path:
        return self.dir / "baseline_summary.json"

    @property
    def voice_bible_path(self) -> Path:
        return self.dir / "voice_bible.json"

    @property
    def queue_path(self) -> Path:
        return self.dir / "work_queue.json"

    @property
    def audits_path(self) -> Path:
        return self.dir / "llm_audits.json"

    @property
    def rewrites_path(self) -> Path:
        return self.dir / "rewrites.json"

    def save_scan(self, report: dict[str, Any]) -> dict[str, Any]:
        """Save latest static scan, remap hash-anchored state on ID shifts, and update work queue."""
        report_with_ts = dict(report)
        report_with_ts["scanned_at"] = utc_now_iso()
        atomic_write_json(self.scan_path, report_with_ts)

        if not self.baseline_path.exists():
            atomic_write_json(self.baseline_path, {
                "captured_at": report_with_ts["scanned_at"],
                "profile": report["profile"],
                "summary": report["summary"],
            })

        self._remap_state_by_content_hash(report_with_ts["paragraphs"])
        queue = self._sync_work_queue(report_with_ts)
        atomic_write_json(self.queue_path, queue)
        return queue

    def _remap_state_by_content_hash(self, paragraphs: dict[str, dict[str, Any]]) -> None:
        """Keep unapplied rewrites & audits attached to their exact paragraph across splits/deletes."""
        # Build unique (file_path, content_hash) -> new_pid index
        hash_to_pids: dict[tuple[str, str], list[str]] = {}
        for pid, p in paragraphs.items():
            key = (p["file_path"], p["content_hash"])
            hash_to_pids.setdefault(key, []).append(pid)

        rewrites = self.load_rewrites()
        if rewrites:
            new_rw: dict[str, Any] = {}
            changed = False
            for pid, rw in rewrites.items():
                if rw.get("status") == "applied":
                    new_rw[pid] = rw
                    continue
                if pid in paragraphs and paragraphs[pid]["content_hash"] == rw.get("original_hash"):
                    new_rw[pid] = rw
                    continue
                matches = hash_to_pids.get((rw.get("file_path", ""), rw.get("original_hash", "")), [])
                if len(matches) == 1:
                    new_pid = matches[0]
                    rw = dict(rw)
                    rw["paragraph_id"] = new_pid
                    rw["scene_id"] = paragraphs[new_pid]["scene_id"]
                    new_rw[new_pid] = rw
                    changed = True
                else:
                    new_rw[pid] = rw
            if changed:
                self.save_rewrites(new_rw)

        audits = self.load_audits()
        if audits:
            hash_only: dict[str, list[str]] = {}
            for pid, p in paragraphs.items():
                hash_only.setdefault(p["content_hash"], []).append(pid)
            new_aud: dict[str, Any] = {}
            aud_changed = False
            for pid, aud in audits.items():
                chash = aud.get("content_hash", "")
                if pid in paragraphs and (not chash or paragraphs[pid]["content_hash"] == chash):
                    new_aud[pid] = aud
                elif chash and len(hash_only.get(chash, [])) == 1:
                    new_pid = hash_only[chash][0]
                    aud = dict(aud)
                    aud["paragraph_id"] = new_pid
                    new_aud[new_pid] = aud
                    aud_changed = True
                else:
                    new_aud[pid] = aud
            if aud_changed:
                self.save_audits(new_aud)

    def _sync_work_queue(self, report: dict[str, Any]) -> dict[str, Any]:
        """Incrementally merge new static scan into work_queue.json using paragraph hashes.

        Unchanged scenes keep their existing status (audited/rewritten/applied/skipped)
        so re-scanning a 100k-word novel after editing 2 chapters only re-queues what changed.
        """
        prev = read_json(self.queue_path, default={})
        prev_items = {item["scene_id"]: item for item in prev.get("items", [])}
        paras = report["paragraphs"]
        audits = self.load_audits()

        items: list[dict[str, Any]] = []
        for sc in report["scenes"]:
            sid = sc["scene_id"]
            scene_hashes = [paras[pid]["content_hash"] for pid in sc["paragraph_ids"] if pid in paras]
            scene_sig = "|".join(scene_hashes)

            # Boost scene priority if LLM audits flagged subtle smells in this scene
            llm_boost = 0
            for pid in sc["paragraph_ids"]:
                if pid in audits:
                    sev_items = audits[pid].get("issues", [])
                    llm_boost += min(25, len(sev_items) * 10)
            combined_priority = min(100, sc["priority_score"] + llm_boost)

            old = prev_items.get(sid)
            if old and old.get("scene_hash_sig") == scene_sig:
                status = old.get("status", "pending")
                # If it was previously marked clean/pending but now has new LLM audit issues, reopen
                if status == "clean" and combined_priority >= 12:
                    status = "pending"
            else:
                status = "pending" if combined_priority >= 10 else "clean"

            items.append({
                "scene_id": sid,
                "chapter_id": sc["chapter_id"],
                "chapter_title": sc["chapter_title"],
                "scene_title": sc["scene_title"],
                "file_path": sc["file_path"],
                "word_count": sc["word_count"],
                "paragraph_count": sc["paragraph_count"],
                "paragraph_ids": sc["paragraph_ids"],
                "scene_hash_sig": scene_sig,
                "static_priority": sc["priority_score"],
                "priority_score": combined_priority,
                "lexical_density": sc["lexical_density"],
                "severe": sc["severe"],
                "flagged_paragraphs": sc["flagged_paragraphs"],
                "status": status,
                "updated_at": old.get("updated_at") if (old and old.get("scene_hash_sig") == scene_sig) else utc_now_iso(),
            })

        items.sort(key=lambda x: (-x["priority_score"], x["scene_id"]))
        return {
            "updated_at": utc_now_iso(),
            "profile": report["profile"],
            "items": items,
        }

    def load_scan(self) -> dict[str, Any]:
        data = read_json(self.scan_path)
        if not data:
            raise FileNotFoundError(
                f"No scan found at {self.scan_path}. Run `novel_smell.py scan {self.target}` first."
            )
        return data

    def load_baseline(self) -> dict[str, Any] | None:
        return read_json(self.baseline_path)

    def load_queue(self) -> dict[str, Any]:
        data = read_json(self.queue_path)
        if not data:
            raise FileNotFoundError(
                f"No work queue at {self.queue_path}. Run `novel_smell.py scan {self.target}` first."
            )
        return data

    def save_queue(self, queue: dict[str, Any]) -> None:
        queue["updated_at"] = utc_now_iso()
        atomic_write_json(self.queue_path, queue)

    def load_voice_bible(self) -> dict[str, Any] | None:
        return read_json(self.voice_bible_path)

    def save_voice_bible(self, bible: dict[str, Any]) -> None:
        bible["updated_at"] = utc_now_iso()
        atomic_write_json(self.voice_bible_path, bible)

    def load_audits(self) -> dict[str, Any]:
        return read_json(self.audits_path, default={})

    def save_audits(self, audits: dict[str, Any]) -> None:
        atomic_write_json(self.audits_path, audits)

    def load_rewrites(self) -> dict[str, Any]:
        return read_json(self.rewrites_path, default={})

    def save_rewrites(self, rewrites: dict[str, Any]) -> None:
        atomic_write_json(self.rewrites_path, rewrites)
