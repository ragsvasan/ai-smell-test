"""Incremental project state manager for novel-scale de-AI workflows.

Stores all scan outputs, voice calibration, work queues, LLM audits, and
verified rewrite diffs inside a local state directory (.ai-smell/) without
modifying the user's manuscript files until they explicitly run `apply`.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .parser import _sha256

# Keys under this prefix never collide with a paragraph ID (`chNN:sNN:pNNN`), so archived
# records can never be displayed, approved, or applied against a live paragraph.
ARCHIVE_PREFIX = "archived/"
STATUS_APPLIED_STR = "applied"
STATUS_ORPHANED_STR = "orphaned"
# Unreviewed suggestions may fall back to following unique text by hash when no position
# history is available; author decisions never do.
logger = logging.getLogger(__name__)
HASH_MOVABLE_STATUSES = {"verified", "needs_revision"}
SEQ_HISTORY_LIMIT = 40


def _archive_key(store: dict[str, Any], pid: str, chash: str) -> str:
    base = f"{ARCHIVE_PREFIX}{pid}/{(chash or 'nohash')[:12]}"
    key, n = base, 1
    while key in store:
        n += 1
        key = f"{base}/{n}"
    return key


def _rows_by_file(rows: list[tuple[str, str, int, str]]) -> dict[str, tuple[list[str], list[str]]]:
    """(pid, file_path, char_start, content_hash) rows -> {file: (pids, hashes)} in file order."""
    by_file: dict[str, list[tuple[int, str, str]]] = {}
    for pid, fpath, start, chash in rows:
        by_file.setdefault(fpath, []).append((int(start), pid, chash))
    out: dict[str, tuple[list[str], list[str]]] = {}
    for fpath, entries in by_file.items():
        entries.sort()
        out[fpath] = ([e[1] for e in entries], [e[2] for e in entries])
    return out


def sequence_hash(hashes: list[str]) -> str:
    """Fingerprint of a file's ordered paragraph-hash sequence."""
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()[:16]


def anchors_from_rows(rows: list[tuple[str, str, int, str]]) -> dict[str, dict[str, Any]]:
    """Position anchors: {pid: {"seq", "ord", "dup"}}.

    `seq` fingerprints the file's whole paragraph sequence, `ord` is the paragraph's index in
    it, `dup` says its text occurs more than once in the file. A record carrying (seq, ord) can
    be re-located after edits by aligning the old sequence with the new one (see
    `align_positions`), which is how line-tracking diff tools identify "the same" line; local
    neighbour signatures cannot, because dialogue like "Yeah." / "No." repeats.
    """
    out: dict[str, dict[str, Any]] = {}
    for fpath, (pids, hashes) in _rows_by_file(rows).items():
        seq = sequence_hash(hashes)
        counts = Counter(hashes)
        for i, pid in enumerate(pids):
            out[pid] = {"file": fpath, "seq": seq, "ord": i, "dup": counts[hashes[i]] > 1}
    return out


def valid_decision_anchor(anchor: Any) -> bool:
    """An incoming decision's anchor must be complete; only legacy stored records may lack one."""
    return (
        isinstance(anchor, dict)
        and isinstance(anchor.get("file"), str) and bool(anchor.get("file"))
        and isinstance(anchor.get("seq"), str) and bool(anchor.get("seq"))
        and isinstance(anchor.get("ord"), int) and not isinstance(anchor.get("ord"), bool)
    )


def stored_anchor(current: dict[str, Any] | None) -> dict[str, Any] | None:
    """The part of a paragraph anchor persisted on records and decisions."""
    if not current:
        return None
    return {
        "file": current.get("file", ""),
        "seq": current.get("seq", ""),
        "ord": current.get("ord", 0),
        "dup": bool(current.get("dup")),
    }


def anchor_matches(record: dict[str, Any] | None, current: dict[str, Any] | None) -> bool:
    """Can `record` be bound to the paragraph whose anchor is `current`? (Hash is checked separately.)

    Text that was unique when the decision was made AND is unique now needs no position proof:
    the hash identifies it. If it was repeated then, or is repeated now, the record must have
    been made against this exact file state and index.
    """
    stored = (record or {}).get("anchor")
    cur_dup = bool(current and current.get("dup"))
    if not stored:
        return not cur_dup
    if not isinstance(stored, dict):
        return False  # malformed anchor: never proof of position
    # Paragraph IDs number chapters across the whole book, so an added/removed file renumbers
    # them: text unique in its file is only proof of identity within THAT file.
    if current and stored.get("file") and current.get("file") and stored["file"] != current["file"]:
        return False
    if not stored.get("dup") and not cur_dup:
        return True
    if not current:
        return False
    return stored.get("seq") == current.get("seq") and stored.get("ord") == current.get("ord")


SHORT_PARAGRAPH_WORDS = 12


def align_positions(old: list[str], new: list[str], weak: set[str] | frozenset[str] = frozenset()) -> dict[int, int]:
    """Map old paragraph indices to new ones through unchanged runs (difflib alignment).

    Unique text maps wherever the alignment carries it. Repeated text ("Yeah.", "No.") maps only
    when it is pinned on BOTH sides by unchanged paragraphs whose text is itself unique (or by
    the file edge): content alone cannot tell "line kept, neighbour edited" from "line deleted,
    identical line added next door", and a fuzz of 20k random edit scripts against hidden
    paragraph identities showed every looser rule re-binds to the wrong copy. Unmapped records
    are orphaned and reported instead.

    `weak` hashes (short paragraphs such as "I nodded.") are unique only by chance: they map only
    when at least one side is pinned by an unchanged unique neighbour, or by the file edge while
    the paragraph two away still aligns uniquely (never into a rewritten ending), so an
    approval never follows a short line into an unrelated scene after its neighbours changed.
    """
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    old_counts, new_counts = Counter(old), Counter(new)
    raw: dict[int, int] = {}
    for i, j, size in sm.get_matching_blocks():
        for k in range(size):
            raw[i + k] = j + k

    def unique_pin(oi: int, nj: int) -> bool:
        return (
            raw.get(oi) == nj
            and old_counts[old[oi]] == 1
            and new_counts[new[nj]] == 1
        )

    out: dict[int, int] = {}
    for oi, nj in raw.items():
        h = old[oi]
        if old_counts[h] > 1 or new_counts[h] > 1:
            prev_ok = (oi == 0 and nj == 0) or (oi > 0 and nj > 0 and unique_pin(oi - 1, nj - 1))
            next_ok = (oi == len(old) - 1 and nj == len(new) - 1) or (
                oi < len(old) - 1 and nj < len(new) - 1 and unique_pin(oi + 1, nj + 1)
            )
            if not (prev_ok and next_ok):
                continue
        elif h in weak:
            # A real unique neighbour must pin one side, or the file edge while the paragraph two
            # away still aligns uniquely, so a short line at EOF never follows into a rewritten ending.
            at_start = oi == 0 and nj == 0
            at_end = oi == len(old) - 1 and nj == len(new) - 1
            prev_pin = oi > 0 and nj > 0 and unique_pin(oi - 1, nj - 1)
            next_pin = oi < len(old) - 1 and nj < len(new) - 1 and unique_pin(oi + 1, nj + 1)
            # (the edge counts when the paragraph two away still pins: an edit to the line's only
            # neighbour must not orphan it, but a replaced closing scene that ends on the same
            # "I nodded." must not inherit the old scene's approval)
            def kept_unique(k: int) -> bool:  # the paragraph k still aligns somewhere, uniquely
                return k in raw and old_counts[old[k]] == 1 and new_counts[new[raw[k]]] == 1

            near_pin = (at_end and oi >= 2 and kept_unique(oi - 2)) or (
                at_start and oi + 2 < len(old) and kept_unique(oi + 2))
            if not (prev_pin or next_pin or (at_start and at_end) or near_pin):
                continue
        out[oi] = nj
    return out


def archive_rewrite_record(store: dict[str, Any], pid: str, record: dict[str, Any]) -> str:
    """Move a rewrite record out of the live paragraph-ID namespace (in place on `store`).

    Applied records keep status `applied` as history; anything else becomes `orphaned`.
    Removes `store[pid]` only if it is this same record object.
    """
    rec = dict(record)
    if rec.get("status") != STATUS_APPLIED_STR:
        rec["orphaned_from_status"] = rec.get("status")
        rec["status"] = STATUS_ORPHANED_STR
    rec["archived_from"] = pid
    rec["archived_at"] = utc_now_iso()
    key = _archive_key(store, pid, rec.get("original_hash", ""))
    if store.get(pid) is record:
        del store[pid]
    store[key] = rec
    return key


def _apply_ruled_voice(report: dict[str, Any], rulings: list[Any]) -> None:
    """Mark findings the author ruled as deliberate voice; they stop counting toward the queue."""
    rules = [r for r in rulings or [] if isinstance(r, dict) and r.get("rule_id")]
    if not rules:
        return
    for pr in report.get("paragraphs", {}).values():
        changed = False
        for f in pr.get("findings", []):
            for r in rules:
                phrase = _norm_ws(r.get("phrase") or "*")
                if r["rule_id"] == f.get("rule_id") and (phrase == "*" or phrase in _norm_ws(str(f.get("match", "")))):
                    f["ruled_voice"] = True
                    f["tier"] = "ruled_voice"
                    changed = True
                    break
        if changed:
            ruled_def = [f for f in pr["findings"] if f.get("ruled_voice") and f.get("severity") in {"severe", "structural"}
                         and not f.get("_ruled_counted")]
            for f in ruled_def:
                f["_ruled_counted"] = True
                m = pr.setdefault("metrics", {})
                key = "severe" if f["severity"] == "severe" else "structural"
                m[key] = max(0, m.get(key, 0) - 1)
                pr["priority_score"] = max(0, pr.get("priority_score", 0) - (24 if key == "severe" else 12))
            from .static_analyzer import recompute_candidate

            recompute_candidate(pr)


def _refresh_ruled_aggregates(report: dict[str, Any]) -> None:
    """Re-derive every count a ruling can change: severe, structural, and lexical density."""
    paras = report.get("paragraphs", {})

    def tally(pids: Any) -> tuple[int, int]:
        ms = [paras.get(pid, {}).get("metrics", {}) for pid in pids]
        return sum(m.get("severe", 0) for m in ms), sum(m.get("structural", 0) for m in ms)

    for sc in report.get("scenes", []):
        sev, struct = tally(sc.get("paragraph_ids", []))
        sc["severe"], sc["structural"] = sev, struct
        sc["lexical_density"] = round((sev + struct) / max(sc.get("word_count", 0) or 1, 1) * 1000, 1)
    try:
        from .profiles import load_profile
        from .static_analyzer import _density_label

        prof = load_profile(report.get("profile", "fiction"))
    except Exception:  # noqa: BLE001 - an unknown profile leaves labels; counts are still re-derived
        logger.debug("density label not refreshed", exc_info=True)
        prof, _density_label = None, None  # type: ignore[assignment]
    by_chapter: dict[str, list[str]] = {}
    for sc in report.get("scenes", []):
        by_chapter.setdefault(sc.get("chapter_id", ""), []).extend(sc.get("paragraph_ids", []))
    for ch in report.get("chapters", []):
        sev, struct = tally(by_chapter.get(ch.get("chapter_id", ""), []))
        ch["severe"], ch["structural"] = sev, struct
        ch["lexical_density"] = round((sev + struct) / max(ch.get("word_count", 0) or 1, 1) * 1000, 1)
        if prof is not None:
            ch["density_label"] = _density_label(ch["lexical_density"], prof)
    summary = report.get("summary")
    if isinstance(summary, dict):
        sev, struct = tally(paras.keys())
        summary["severe"], summary["structural"] = sev, struct
        words = sum(int(p.get("word_count", 0) or 0) for p in paras.values())
        summary["lexical_density"] = round((sev + struct) / max(words, 1) * 1000, 1)
        if prof is not None:
            summary["density_label"] = _density_label(summary["lexical_density"], prof)


def _norm_ws(s: str) -> str:
    """Rulings must match across soft-wrapped drafts: collapse whitespace, lowercase."""
    import re as _re

    return _re.sub(r"\s+", " ", s or "").strip().lower()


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
        _apply_ruled_voice(report_with_ts, (self.load_voice_bible() or {}).get("ruled_voice", []))
        _refresh_ruled_aggregates(report_with_ts)
        previous = read_json(self.scan_path, default={}) or {}
        atomic_write_json(self.scan_path, report_with_ts)

        if not self.baseline_path.exists():
            atomic_write_json(self.baseline_path, {
                "captured_at": report_with_ts["scanned_at"],
                "profile": report["profile"],
                "summary": report["summary"],
            })

        self._remap_state_by_content_hash(report_with_ts["paragraphs"], previous.get("paragraphs", {}))
        queue = self._sync_work_queue(report_with_ts)
        atomic_write_json(self.queue_path, queue)
        return queue

    @property
    def sequences_path(self) -> Path:
        return self.dir / "sequences.json"

    def register_sequences(self, rows: list[tuple[str, str, int, str]]) -> None:
        """Remember file paragraph sequences that records' anchors may refer to (bounded)."""
        hist = read_json(self.sequences_path, default={}) or {}
        changed = False
        for fpath, (_pids, hashes) in _rows_by_file(rows).items():
            seq = sequence_hash(hashes)
            per = hist.setdefault(fpath, {})
            if seq in per:
                if list(per)[-1] != seq:
                    per[seq] = per.pop(seq)
                    changed = True
                continue
            per[seq] = hashes
            while len(per) > SEQ_HISTORY_LIMIT:
                per.pop(next(iter(per)))
            changed = True
        if changed:
            atomic_write_json(self.sequences_path, hist)

    def _remap_state_by_content_hash(
        self,
        paragraphs: dict[str, dict[str, Any]],
        previous: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Re-key rewrites & audits to the paragraph they were made for, by position.

        Every record carries an anchor (file sequence fingerprint + index). The old sequence is
        aligned with the new one; a record moves only to the exact position its old index maps
        to through an unchanged run. Anything else (its paragraph changed or vanished, the
        alignment is ambiguous, two records claim one slot) is archived under `archived/...` as
        `orphaned` and reported, never re-bound to a look-alike.
        """
        def _rows(src: dict[str, dict[str, Any]]) -> list[tuple[str, str, int, str]]:
            return [(pid, p["file_path"], int(p.get("char_start", 0)), p["content_hash"]) for pid, p in src.items()]

        new_rows = _rows(paragraphs)
        old_rows = _rows(previous or {})
        self.register_sequences(old_rows)
        self.register_sequences(new_rows)
        history = read_json(self.sequences_path, default={}) or {}
        new_files = _rows_by_file(new_rows)
        old_files = _rows_by_file(old_rows)
        new_anchor = anchors_from_rows(new_rows)
        align_cache: dict[tuple[str, str], dict[int, int]] = {}
        weak = frozenset(p["content_hash"] for p in paragraphs.values()
                         if int(p.get("word_count", SHORT_PARAGRAPH_WORDS) or 0) < SHORT_PARAGRAPH_WORDS)

        def resolve(fpath: str, seq: str, ordinal: int) -> str | None:
            nf = new_files.get(fpath)
            if not nf or not isinstance(ordinal, int):
                return None
            pids, hashes = nf
            if seq == sequence_hash(hashes):
                return pids[ordinal] if 0 <= ordinal < len(pids) else None
            old = history.get(fpath, {}).get(seq)
            if old is None:
                return None
            key = (fpath, seq)
            if key not in align_cache:
                align_cache[key] = align_positions(old, hashes, weak)
            j = align_cache[key].get(ordinal)
            return pids[j] if j is not None else None

        def legacy_position(pid: str, fpath: str, chash: str) -> tuple[str, int] | None:
            of = old_files.get(fpath)
            if not of or pid not in of[0]:
                return None
            idx = of[0].index(pid)
            if of[1][idx] != chash:
                return None
            return sequence_hash(of[1]), idx

        def unique_in_new(fpath: str, chash: str) -> str | None:
            nf = new_files.get(fpath)
            if not nf or not chash or nf[1].count(chash) != 1 or chash in weak:
                return None
            return nf[0][nf[1].index(chash)]

        rewrites = self.load_rewrites()
        if rewrites:
            new_rw: dict[str, Any] = {}
            archived: list[tuple[str, dict[str, Any]]] = []
            claims: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for pid, rw in rewrites.items():
                if pid.startswith(ARCHIVE_PREFIX):
                    new_rw[pid] = rw
                    continue
                fpath = rw.get("file_path", "")
                status = rw.get("status")
                if status == STATUS_APPLIED_STR:
                    # History only (never applied again): keep it where its text now is, if unique.
                    prop = rw.get("proposed_text", "")
                    target = unique_in_new(fpath, _sha256(prop)) if prop else None
                    if target is not None:
                        claims.setdefault(target, []).append((pid, rw))
                    else:
                        archived.append((pid, rw))
                    continue
                chash = rw.get("original_hash", "")
                st = rw.get("anchor") or {}
                target = None
                if st.get("seq"):
                    target = resolve(fpath, st["seq"], st.get("ord"))
                else:
                    pos = legacy_position(pid, fpath, chash)
                    if pos is not None:
                        target = resolve(fpath, pos[0], pos[1])
                if target is not None and paragraphs[target]["content_hash"] != chash:
                    target = None
                if target is None and status in HASH_MOVABLE_STATUSES and not st.get("dup"):
                    target = unique_in_new(fpath, chash)
                if target is None:
                    archived.append((pid, rw))
                else:
                    claims.setdefault(target, []).append((pid, rw))
            live = {t for t, g in claims.items() if any(r.get("status") != STATUS_APPLIED_STR for _, r in g)}
            for target, group in claims.items():
                live_group = [m for m in group if m[1].get("status") != STATUS_APPLIED_STR]
                if target in live:
                    archived.extend(m for m in group if m[1].get("status") == STATUS_APPLIED_STR)
                    group = live_group
                if len(group) > 1:
                    # Two records claim one slot: nobody can tell which is right; archive all.
                    archived.extend(group)
                    continue
                _pid, rw = group[0]
                rw = dict(rw)
                rw["paragraph_id"] = target
                rw["scene_id"] = paragraphs[target]["scene_id"]
                if rw.get("status") != STATUS_APPLIED_STR:
                    rw["anchor"] = stored_anchor(new_anchor.get(target))
                new_rw[target] = rw
            for pid, rw in archived:
                archive_rewrite_record(new_rw, pid, rw)
            if new_rw != rewrites:
                self.save_rewrites(new_rw)

        audits = self.load_audits()
        if audits:
            new_aud: dict[str, Any] = {}
            aud_claims: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for pid, aud in audits.items():
                if pid.startswith(ARCHIVE_PREFIX):
                    new_aud[pid] = aud
                    continue
                chash = aud.get("content_hash", "")
                if not chash:
                    if pid in paragraphs:
                        new_aud[pid] = aud
                    continue
                # The file the audit was made in (IDs renumber across files when one is added).
                fpath = (previous or {}).get(pid, {}).get("file_path") or (
                    paragraphs[pid]["file_path"] if pid in paragraphs else ""
                )
                target = None
                pos = legacy_position(pid, fpath, chash)
                if pos is not None:
                    target = resolve(fpath, pos[0], pos[1])
                elif not previous and pid in paragraphs and paragraphs[pid]["content_hash"] == chash \
                        and not new_anchor.get(pid, {}).get("dup"):
                    target = pid
                if target is not None and paragraphs[target]["content_hash"] != chash:
                    target = None
                if target is None:
                    target = unique_in_new(fpath, chash)
                if target is None:
                    new_aud[_archive_key(new_aud, pid, chash)] = {**aud, "orphaned": True}
                else:
                    aud_claims.setdefault(target, []).append((pid, aud))
            for target, group in aud_claims.items():
                if len(group) == 1:
                    aud = dict(group[0][1])
                    aud["paragraph_id"] = target
                    new_aud[target] = aud
                else:
                    for pid, aud in group:
                        new_aud[_archive_key(new_aud, pid, aud.get("content_hash", ""))] = {**aud, "orphaned": True}
            if new_aud != audits:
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

            # A scene with nothing to triage (no candidate, echo, or audit) never sits in the queue:
            # next-batch could only serve it as all-context and it could never be completed.
            from .queue_builder import needs_triage

            has_work = any(needs_triage(paras.get(pid, {}), audits.get(pid)) if pid in paras else True
                           for pid in sc["paragraph_ids"])
            old = prev_items.get(sid)
            if old and old.get("scene_hash_sig") == scene_sig:
                status = old.get("status", "pending")
                # Previously clean but now has work (a new audit issue, a ruling change): reopen
                if status == "clean" and (combined_priority >= 12 or has_work):
                    status = "pending"
            else:
                # a CANDIDATE paragraph is work whatever the scene's priority score (one queued
                # gloss or pivot pair scores low but must still be served)
                status = "pending" if (combined_priority >= 10 or has_work) else "clean"
            if status == "pending" and not has_work:
                status = "clean"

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

    def save_source(self, choice: str) -> None:
        """Persist the canonical-source choice for a project directory (read by the parser)."""
        atomic_write_json(self.dir / "source.json", {"source": choice, "updated_at": utc_now_iso()})

    def report_orphaned_approvals(self, mark: bool = True) -> dict[str, Any]:
        """Count author approvals archived as orphaned that the author has not been told about.

        Approvals are never silently re-bound after their paragraph moves or changes; this makes
        sure their loss is never silent either. With mark=True each is reported once.
        """
        rewrites = self.load_rewrites()
        fresh = [
            (k, r) for k, r in rewrites.items()
            if k.startswith(ARCHIVE_PREFIX)
            and r.get("orphaned_from_status") == "approved"
            and not r.get("orphan_reported")
        ]
        if mark and fresh:
            for _, r in fresh:
                r["orphan_reported"] = utc_now_iso()
            self.save_rewrites(rewrites)
        n = len(fresh)
        return {
            "orphaned_approvals": n,
            "orphaned_approval_ids": [r.get("archived_from", k) for k, r in fresh],
            "orphan_hint": (
                f"{n} approved rewrite(s) were orphaned because their paragraph moved or changed; "
                "they will not be applied. Re-approve them with `decide`."
                if n else ""
            ),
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

    def project_notes_dir(self) -> Path | None:
        """`<project>/notes/` of a novel-workspace project containing the target, if any."""
        start = self.target if self.target.is_dir() else self.target.parent
        for cand in (start, start.parent, start.parent.parent):
            if (cand / "notes").is_dir() and ((cand / "drafts").is_dir() or (cand / "manuscript").is_dir()
                                              or (cand / "notes" / "project.json").is_file()):
                return cand / "notes"
        return None

    @property
    def book_rulings_path(self) -> Path | None:
        notes = self.project_notes_dir()
        return notes / "ai-smell-allow.json" if notes else None

    def load_voice_bible(self) -> dict[str, Any] | None:
        """Voice bible + the BOOK's own rulings (`<project>/notes/ai-smell-allow.json`): intent
        verdicts belong with the book, not in the tool's state. Also carries engine settings."""
        vb = read_json(self.voice_bible_path)
        book = read_json(self.book_rulings_path, default=None) if self.book_rulings_path else None
        try:
            cfg = read_json(self.dir / "config.json", default={}) or {}
        except (OSError, ValueError):
            # Unreadable config: verifiers fail closed in hooks; here, require the strict backend.
            cfg = {"require_spacy": True, "require_nli": True}
        book_rules = [r for r in (book or {}).get("rulings", []) if isinstance(r, dict)] if isinstance(book, dict) else []
        if vb is None and not book_rules and not cfg.get("require_spacy") and not cfg.get("require_nli"):
            return None
        vb = dict(vb or {})
        if book_rules:
            vb["ruled_voice"] = list(vb.get("ruled_voice", []) or []) + book_rules
        if isinstance(cfg, dict) and cfg.get("require_spacy"):
            vb["engine"] = {**(vb.get("engine") or {}), "require_spacy": True}
        if isinstance(cfg, dict) and cfg.get("require_nli"):
            vb["engine"] = {**(vb.get("engine") or {}), "require_nli": True}
        return vb

    def add_ruling(self, rule_id: str, phrase: str, why: str) -> dict[str, Any]:
        """Record 'Rule as author voice'. In a novel-workspace project it is written to the book's
        `notes/ai-smell-allow.json` (with its `why`); otherwise to the tool's voice bible."""
        entry = {"rule_id": rule_id, "phrase": _norm_ws(phrase or "*") or "*", "why": why,
                 "ruled_at": utc_now_iso()}
        path = self.book_rulings_path
        if path is not None:
            data = read_json(path, default=None)
            if not isinstance(data, dict):
                data = {"_README": [
                    "Author-voice rulings for the ai-smell-test editor (SHAPE vs INTENT: the detector is",
                    "shared and judgement-free; every verdict that a flagged construction is this book's",
                    "voice lives here, with its why). Matching findings stop counting toward the queue.",
                ], "rulings": []}
            rules = [r for r in data.get("rulings", []) if isinstance(r, dict)]
            if not any(r.get("rule_id") == rule_id and r.get("phrase") == entry["phrase"] for r in rules):
                rules.append(entry)
            data["rulings"] = rules
            atomic_write_json(path, data)
            return entry
        vb = read_json(self.voice_bible_path) or {}
        rules = [r for r in vb.get("ruled_voice", []) if isinstance(r, dict)]
        if not any(r.get("rule_id") == rule_id and r.get("phrase") == entry["phrase"] for r in rules):
            rules.append(entry)
        vb["ruled_voice"] = rules
        self.save_voice_bible(vb)
        return entry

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
