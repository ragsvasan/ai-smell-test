"""Anti-regression verification gate and safe offset-preserving patch applier.

Solves the #1 failure mode of LLM-assisted prose revision: an LLM removing one
AI cliché while silently introducing another ('It wasn't X—it was Y', em-dash
bloat, cross-chapter pet words, or accidentally dropping character names).
"""
from __future__ import annotations

import difflib
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .editorial_corpus import directive_id_set
from .parser import Manuscript, Paragraph, _sha256
from .profiles import LoadedProfile
from .state import ProjectState, utc_now_iso
from .static_analyzer import EM_DASH_RE, analyze_paragraph

# Capitalized mid-sentence tokens (likely character names, places, organizations)
ENTITY_RE = re.compile(r"(?<!^)(?<![.!?\"“‘]\s)\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
COMMON_CAPS = {
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "The", "This", "That", "There",
    "These", "Those", "Here", "When", "Where", "While", "After", "Before", "Still",
    "Even", "Just", "Only", "Maybe", "Perhaps", "Suddenly", "Finally", "Really",
    "Actually", "Well", "Yes", "God", "Lord",
}


def _extract_entities(text: str) -> set[str]:
    ents: set[str] = set()
    for m in ENTITY_RE.finditer(text):
        val = m.group(1)
        if val not in COMMON_CAPS:
            ents.add(val)
    return ents


def verify_rewrite(
    para: Paragraph,
    proposed_text: str,
    profile: LoadedProfile,
    scan_report: dict[str, Any],
    voice_bible: dict[str, Any] | None = None,
    allow_length_change: bool = False,
) -> dict[str, Any]:
    """Re-score a proposed rewrite against static rules, echo banlist, and entity guardrails."""
    proposed_clean = proposed_text.strip()
    if not proposed_clean:
        return {
            "passed": False,
            "hard_failures": ["Proposed rewrite is empty."],
            "warnings": [],
            "score_before": scan_report["paragraphs"].get(para.id, {}).get("priority_score", 0),
            "score_after": 100,
            "score_delta": 100,
        }

    before = analyze_paragraph(para, profile)
    fake_after_para = Paragraph(
        id=para.id,
        chapter_id=para.chapter_id,
        scene_id=para.scene_id,
        index_in_scene=para.index_in_scene,
        index_global=para.index_global,
        file_path=para.file_path,
        char_start=para.char_start,
        char_end=para.char_end,
        line_start=para.line_start,
        line_end=para.line_end,
        text=proposed_clean,
        word_count=len(proposed_clean.split()),
        content_hash=_sha256(proposed_clean),
        is_dialogue_heavy=para.is_dialogue_heavy,
    )
    after = analyze_paragraph(fake_after_para, profile)

    hard_failures: list[str] = []
    warnings: list[str] = []

    before_rule_matches = {(f["rule_id"], f["match"].lower()) for f in before["findings"]}
    after_rule_matches = {(f["rule_id"], f["match"].lower()) for f in after["findings"]}

    # 1. Did the rewrite introduce ANY brand-new severe or structural tell?
    new_severe = [
        f for f in after["findings"]
        if f["severity"] == "severe" and (f["rule_id"], f["match"].lower()) not in before_rule_matches
    ]
    new_structural = [
        f for f in after["findings"]
        if f["severity"] == "structural" and (f["rule_id"], f["match"].lower()) not in before_rule_matches
    ]
    if new_severe:
        samples = ", ".join(f"{f['rule_name']}: '{f['match']}'" for f in new_severe[:3])
        hard_failures.append(f"Rewrite introduced new severe AI tell(s): {samples}")

    before_lex = before["metrics"]["severe"] + before["metrics"]["structural"]
    after_lex = after["metrics"]["severe"] + after["metrics"]["structural"]
    if after_lex > before_lex:
        samples = ", ".join(f"{f['rule_name']}: '{f['match']}'" for f in (new_severe + new_structural)[:4])
        hard_failures.append(
            f"Lexical AI flags increased ({before_lex} -> {after_lex}): {samples or 'check structural hits'}"
        )
    elif new_structural:
        samples = ", ".join(f"'{f['match']}'" for f in new_structural[:3])
        warnings.append(f"Introduced new structural/corpus hit(s): {samples}")

    if after["metrics"]["severe"] > 0:
        rem = ", ".join(f"'{f['match']}'" for f in after["findings"] if f["severity"] == "severe")
        warnings.append(f"Still contains severe AI flag(s): {rem}")

    # 2. Did the rewrite inject any manuscript-wide echoed phrase or top pet word?
    echoes = scan_report.get("cross_chapter_echoes", {})
    orig_low = para.text.lower()
    prop_low = proposed_clean.lower()

    injected_echoes: list[str] = []
    for e in echoes.get("phrases", [])[:20]:
        phr = e["phrase"]
        if phr in prop_low and phr not in orig_low:
            injected_echoes.append(f"phrase '{phr}'")
    for e in echoes.get("words", [])[:15]:
        w = e["word"]
        pat = re.compile(rf"\b{re.escape(w)}\b")
        if pat.search(prop_low) and not pat.search(orig_low):
            injected_echoes.append(f"pet-word '{w}'")

    if injected_echoes:
        hard_failures.append(
            "Rewrite injected manuscript-wide overused echo(es): " + ", ".join(injected_echoes[:4])
        )

    # 3. Check em-dash inflation when manuscript already warns on em-dashes
    macro_signals = {w["signal"] for w in scan_report.get("macro_warnings", [])}
    em_before = len(EM_DASH_RE.findall(para.text))
    em_after = len(EM_DASH_RE.findall(proposed_clean))
    if "em_dash_overuse" in macro_signals and em_after > em_before:
        warnings.append(
            f"Em-dashes increased ({em_before} -> {em_after}) while manuscript already has em_dash_overuse."
        )

    # 4. Preserve character names / proper nouns / key numbers / voice_bible preserve_terms
    orig_ents = _extract_entities(para.text)
    prop_ents = _extract_entities(proposed_clean)
    dropped_ents = sorted(e for e in orig_ents if e not in prop_ents and e.lower() not in prop_low)
    if dropped_ents:
        warnings.append(f"Proper noun(s) present in original not found in rewrite: {', '.join(dropped_ents[:5])}")

    if voice_bible:
        for term in voice_bible.get("preserve_terms", []):
            if term in para.text and term not in proposed_clean:
                hard_failures.append(f"Required preserve_term '{term}' was removed.")

    orig_nums = set(NUMBER_RE.findall(para.text))
    prop_nums = set(NUMBER_RE.findall(proposed_clean))
    dropped_nums = sorted(orig_nums - prop_nums)
    if dropped_nums:
        warnings.append(f"Number(s) in original missing from rewrite: {', '.join(dropped_nums[:5])}")

    # 5. Wild length drift guard
    if not allow_length_change and para.word_count >= 25:
        ratio = len(proposed_clean.split()) / max(para.word_count, 1)
        if ratio < 0.55 or ratio > 1.50:
            warnings.append(
                f"Large word-count shift ({para.word_count}w -> {len(proposed_clean.split())}w, {round(ratio*100)}%). "
                "Verify no plot/fact details were dropped or padded."
            )

    score_before = before["priority_score"]
    score_after = after["priority_score"]
    if para.text.strip() == proposed_clean:
        warnings.append("Proposed text is identical to original.")

    return {
        "passed": len(hard_failures) == 0,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "score_before": score_before,
        "score_after": score_after,
        "score_delta": score_after - score_before,
        "lexical_flags_before": before_lex,
        "lexical_flags_after": after_lex,
        "severe_before": before["metrics"]["severe"],
        "severe_after": after["metrics"]["severe"],
        "em_dashes_before": em_before,
        "em_dashes_after": em_after,
        "remaining_findings": [
            {"severity": f["severity"], "rule": f["rule_name"], "match": f["match"]}
            for f in after["findings"]
        ],
    }


def record_audits(state: ProjectState, payload: dict[str, Any]) -> dict[str, Any]:
    """Store LLM deep-prose audit findings and update work queue status/priorities."""
    audits = state.load_audits()
    queue = state.load_queue()
    added = 0

    for entry in payload.get("audits", []):
        pid = entry.get("paragraph_id")
        issues = entry.get("issues", [])
        if not pid:
            continue
        audits[pid] = {
            "paragraph_id": pid,
            "audited_at": utc_now_iso(),
            "issues": issues,
        }
        added += len(issues)

    state.save_audits(audits)

    audited_scenes = set(payload.get("scene_ids", []))
    for item in queue["items"]:
        if item["scene_id"] in audited_scenes and item["status"] == "pending":
            item["status"] = "audited"
            item["updated_at"] = utc_now_iso()
        # Boost priority for scenes with newly reported LLM issues
        scene_issue_count = sum(len(audits.get(pid, {}).get("issues", [])) for pid in item["paragraph_ids"])
        if scene_issue_count > 0:
            item["priority_score"] = min(100, item["static_priority"] + min(25, scene_issue_count * 10))

    state.save_queue(queue)
    return {"paragraphs_audited": len(payload.get("audits", [])), "issues_recorded": added}


def submit_and_verify_rewrites(
    state: ProjectState,
    manuscript: Manuscript,
    profile: LoadedProfile,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate proposed rewrites through the anti-regression gate and persist results."""
    scan_report = state.load_scan()
    voice_bible = state.load_voice_bible()
    rewrites_store = state.load_rewrites()
    queue = state.load_queue()
    p_map = manuscript.paragraph_map()

    results: list[dict[str, Any]] = []
    passed_count = 0
    failed_count = 0

    for item in payload.get("rewrites", []):
        pid = item.get("paragraph_id")
        if not pid or pid not in p_map:
            results.append({"paragraph_id": pid, "passed": False, "error": f"Unknown paragraph_id: {pid}"})
            failed_count += 1
            continue

        para = p_map[pid]
        expected_hash = item.get("original_hash")
        if expected_hash and expected_hash != para.content_hash:
            results.append({
                "paragraph_id": pid,
                "passed": False,
                "error": f"Hash mismatch (expected {expected_hash}, live file has {para.content_hash}). Re-scan first.",
            })
            failed_count += 1
            continue

        proposed = item.get("proposed_text", "")
        verification = verify_rewrite(
            para,
            proposed,
            profile,
            scan_report,
            voice_bible=voice_bible,
            allow_length_change=bool(item.get("allow_length_change", False)),
        )

        status = "verified" if verification["passed"] else "needs_revision"
        known_ed = directive_id_set()
        rules_applied = [str(r).strip() for r in item.get("rules_applied", []) if str(r).strip()]
        unknown_ed = [r for r in rules_applied if r not in known_ed]
        if unknown_ed:
            verification.setdefault("warnings", []).append(
                f"Unknown editorial_corpus rule ID(s) cited: {', '.join(unknown_ed)}"
            )

        rewrites_store[pid] = {
            "paragraph_id": pid,
            "scene_id": para.scene_id,
            "file_path": para.file_path,
            "original_hash": para.content_hash,
            "original_text": para.text,
            "proposed_text": proposed.strip(),
            "rationale": item.get("rationale", ""),
            "rules_applied": rules_applied,
            "verification": verification,
            "status": status,
            "submitted_at": utc_now_iso(),
        }

        if verification["passed"]:
            passed_count += 1
        else:
            failed_count += 1

        results.append({
            "paragraph_id": pid,
            "status": status,
            **verification,
        })

    state.save_rewrites(rewrites_store)

    # Mark scenes whose submitted rewrites all passed as `rewritten`
    submitted_scenes = set(payload.get("scene_ids", []))
    failed_scenes = {
        p_map[r["paragraph_id"]].scene_id
        for r in results
        if not r.get("passed") and r.get("paragraph_id") in p_map
    }
    for q_item in queue["items"]:
        if q_item["scene_id"] in submitted_scenes and q_item["scene_id"] not in failed_scenes:
            q_item["status"] = "rewritten"
            q_item["updated_at"] = utc_now_iso()
    state.save_queue(queue)

    return {
        "submitted": len(results),
        "verified": passed_count,
        "needs_revision": failed_count,
        "results": results,
    }


def _compute_patched_file_text(
    file_path: Path,
    file_rewrites: list[tuple[Paragraph, dict[str, Any]]],
) -> tuple[str, str]:
    """Compute (original_text, new_text) for one file by applying verified span replacements."""
    raw = file_path.read_text(encoding="utf-8")
    # Apply in reverse character offset order so earlier offsets never shift
    ordered = sorted(file_rewrites, key=lambda pair: pair[0].char_start, reverse=True)
    updated = raw
    for para, rw in ordered:
        live_slice = updated[para.char_start : para.char_end]
        if _sha256(live_slice) != rw["original_hash"]:
            raise RuntimeError(
                f"Refusing to patch {file_path} ({para.id}): file changed since rewrite was generated. Re-scan first."
            )
        updated = updated[: para.char_start] + rw["proposed_text"] + updated[para.char_end :]
    return raw, updated


def generate_unified_diff(
    state: ProjectState,
    manuscript: Manuscript,
    only_paragraph_ids: set[str] | None = None,
) -> str:
    """Produce standard unified diff for all verified, unapplied rewrites."""
    rewrites = state.load_rewrites()
    p_map = manuscript.paragraph_map()

    by_file: dict[Path, list[tuple[Paragraph, dict[str, Any]]]] = defaultdict(list)
    for pid, rw in rewrites.items():
        if rw.get("status") != "verified":
            continue
        if only_paragraph_ids and pid not in only_paragraph_ids:
            continue
        if pid not in p_map:
            continue
        by_file[Path(p_map[pid].file_path)].append((p_map[pid], rw))

    if not by_file:
        return ""

    diff_chunks: list[str] = []
    for fpath in sorted(by_file):
        orig, patched = _compute_patched_file_text(fpath, by_file[fpath])
        diff = difflib.unified_diff(
            orig.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{fpath.name}",
            tofile=f"b/{fpath.name}",
            n=2,
        )
        diff_chunks.append("".join(diff))
    return "\n".join(diff_chunks)


def apply_verified_rewrites(
    state: ProjectState,
    manuscript: Manuscript,
    dry_run: bool = False,
    backup: bool = True,
    only_paragraph_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Atomically patch verified rewrites back into manuscript source files."""
    rewrites = state.load_rewrites()
    p_map = manuscript.paragraph_map()

    by_file: dict[Path, list[tuple[Paragraph, dict[str, Any]]]] = defaultdict(list)
    for pid, rw in rewrites.items():
        if rw.get("status") != "verified":
            continue
        if only_paragraph_ids and pid not in only_paragraph_ids:
            continue
        if pid not in p_map:
            continue
        by_file[Path(p_map[pid].file_path)].append((p_map[pid], rw))

    if not by_file:
        return {"files_modified": 0, "paragraphs_applied": 0, "backups": [], "dry_run": dry_run}

    # Pre-validate ALL files before writing any file (all-or-nothing safety)
    planned: list[tuple[Path, str, list[tuple[Paragraph, dict[str, Any]]]]] = []
    for fpath in sorted(by_file):
        _, patched = _compute_patched_file_text(fpath, by_file[fpath])
        planned.append((fpath, patched, by_file[fpath]))

    backups: list[str] = []
    applied_pids: list[str] = []

    if not dry_run:
        backup_dir = state.dir / "backups" / utc_now_iso().replace(":", "-")[:19]
        for fpath, patched, pairs in planned:
            if backup:
                backup_dir.mkdir(parents=True, exist_ok=True)
                bpath = backup_dir / fpath.name
                shutil.copy2(fpath, bpath)
                backups.append(str(bpath))

            fd, tmp_name = tempfile.mkstemp(dir=str(fpath.parent), prefix=f".{fpath.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(patched)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, fpath)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

            for para, _ in pairs:
                rewrites[para.id]["status"] = "applied"
                rewrites[para.id]["applied_at"] = utc_now_iso()
                applied_pids.append(para.id)

        state.save_rewrites(rewrites)

        # Update scene queue status
        queue = state.load_queue()
        applied_scenes = {p_map[pid].scene_id for pid in applied_pids}
        for q_item in queue["items"]:
            if q_item["scene_id"] in applied_scenes:
                q_item["status"] = "applied"
                q_item["updated_at"] = utc_now_iso()
        state.save_queue(queue)
    else:
        for _, _, pairs in planned:
            applied_pids.extend(para.id for para, _ in pairs)

    return {
        "files_modified": len(planned),
        "paragraphs_applied": len(applied_pids),
        "applied_paragraph_ids": applied_pids,
        "backups": backups,
        "dry_run": dry_run,
    }


def import_workbench_decisions(
    state: ProjectState,
    manuscript: Manuscript,
    profile: LoadedProfile,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Import decisions exported from the offline Review Workbench HTML (Accept / Your Rewrite / Dismiss)."""
    scan_report = state.load_scan()
    voice_bible = state.load_voice_bible()
    rewrites = state.load_rewrites()
    p_map = manuscript.paragraph_map()

    accepted = 0
    custom = 0
    dismissed = 0
    warnings: list[dict[str, Any]] = []

    for d in payload.get("decisions", []):
        pid = d.get("paragraph_id")
        action = d.get("action")
        if not pid or pid not in p_map:
            continue
        para = p_map[pid]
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
            dismissed += 1
            continue

        proposed = (d.get("proposed_text") or "").strip()
        if not proposed:
            continue
        ver = verify_rewrite(para, proposed, profile, scan_report, voice_bible=voice_bible)
        if not ver["passed"] or ver["warnings"]:
            warnings.append({
                "paragraph_id": pid,
                "hard_failures": ver["hard_failures"],
                "warnings": ver["warnings"],
            })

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
        if action == "custom":
            custom += 1
        else:
            accepted += 1

    state.save_rewrites(rewrites)
    return {
        "accepted": accepted,
        "custom_rewrites": custom,
        "dismissed": dismissed,
        "verification_notes": warnings,
    }
