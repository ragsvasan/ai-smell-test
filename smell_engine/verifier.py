"""Anti-regression & anti-invention verification gate + offset-safe patch applier.

Enforces senior human line-editor discipline on every proposed rewrite:
  1. Target-Defect Resolution: existing severe/structural defects (tautologies,
     grammar bugs, machine-like chapter endings) must actually drop, not persist.
  2. Positional Closer Verification: re-runs `detect_chapter_ending_smells()` on
     chapter/scene-ending rewrites so one tidy closer isn't swapped for another.
  3. Anti-Invention / Continuity Guard: blocks hallucinated proper nouns, numbers,
     clock times/seasons/counts ('twice that autumn', 'nine o'clock', 'alarm for six'),
     and concrete setting/vehicle props ('passenger seat' on a bike path, 'parking garage',
     'downstairs', 'nightstand') absent from the surrounding scene.
  4. First-Class DELETE (`proposed_text == ""` with `allow_delete=True`) and
     Multi-Paragraph SPLIT (`\\n\\n` inside `proposed_text`), cleanly collapsing
     blank lines on delete so no formatting artifacts remain.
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

from .cliche_detector import detect_chapter_ending_smells
from .editorial_corpus import directive_id_set
from .parser import Manuscript, Paragraph, _sha256
from .profiles import LoadedProfile
from .state import ProjectState, utc_now_iso
from .static_analyzer import EM_DASH_RE, analyze_paragraph

ENTITY_RE = re.compile(r"(?<!^)(?<![.!?\"“‘—]\s)(?<![.!?\"“‘—])\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
INVENTED_TIME_OR_COUNT_RE = re.compile(
    r"\b("
    r"o['’]clock|midnight|noon|"
    r"twice|thrice|three\s+times|four\s+times|five\s+times|"
    r"spring|summer|autumn|winter|"
    r"january|february|march|april|june|july|august|september|october|november|december|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"half\s+(?:an\s+)?hour|twenty|thirty|forty|fifty|dozen|"
    r"three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r")\b",
    re.IGNORECASE,
)

# Concrete physical setting/vehicle/prop words that LLMs habitually invent to pad endings
CONCRETE_PROP_WATCHLIST = [
    "passenger seat", "steering wheel", "windshield", "parking garage", "parking lot",
    "crosswalk", "downstairs", "upstairs", "staircase", "coffee", "kettle", "mug",
    "nightstand", "boarding pass", "suitcase", "alarm", "inbox", "spreadsheet",
    "fence", "balcony", "elevator", "umbrella", "cigarette", "bartender", "waiter",
]

COMMON_CAPS = {
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "The", "This", "That", "There",
    "These", "Those", "Here", "When", "Where", "While", "After", "Before", "Still",
    "Even", "Just", "Only", "Maybe", "Perhaps", "Suddenly", "Finally", "Really",
    "Actually", "Well", "Yes", "God", "Lord", "Not", "And", "But", "For", "Nor",
    "Yet", "Once", "Some", "Every", "Neither", "Either", "None", "Most", "Back",
}


def _extract_entities(text: str) -> set[str]:
    ents: set[str] = set()
    for m in ENTITY_RE.finditer(text):
        val = m.group(1)
        if val not in COMMON_CAPS:
            ents.add(val)
    return ents


def _scene_context_text(para: Paragraph, manuscript: Manuscript | None) -> tuple[str, str, bool, bool]:
    """Return (full_scene_text, chapter_first_para_text, is_chapter_end, is_scene_end)."""
    if manuscript is None:
        return para.text, "", False, False
    for ch in manuscript.chapters:
        if ch.id != para.chapter_id:
            continue
        first_text = ch.paragraphs[0].text if ch.paragraphs else ""
        for sc_idx, sc in enumerate(ch.scenes):
            if sc.id == para.scene_id:
                sc_text = "\n\n".join(p.text for p in sc.paragraphs)
                is_sc_end = bool(sc.paragraphs and sc.paragraphs[-1].id == para.id)
                is_ch_end = is_sc_end and (sc_idx == len(ch.scenes) - 1)
                return sc_text, first_text, is_ch_end, is_sc_end
    return para.text, "", False, False


def _check_invented_facts(
    scene_text: str,
    proposed_text: str,
    allow_new_facts: bool,
) -> tuple[list[str], list[str]]:
    """Detect newly invented entities, numbers, times/seasons/counts, and concrete props."""
    hard: list[str] = []
    warns: list[str] = []
    scene_low = scene_text.lower()
    prop_low = proposed_text.lower()

    # 1. Newly invented proper nouns / named entities
    scene_ents = {e.lower() for e in _extract_entities(scene_text)}
    new_ents = sorted(
        e for e in _extract_entities(proposed_text)
        if e.lower() not in scene_ents and e.lower() not in scene_low
    )
    if new_ents:
        msg = f"Invented proper noun(s) absent from scene: {', '.join(new_ents[:4])}"
        (warns if allow_new_facts else hard).append(msg)

    # 2. Newly invented digits
    scene_nums = set(NUMBER_RE.findall(scene_text))
    new_nums = sorted(set(NUMBER_RE.findall(proposed_text)) - scene_nums)
    if new_nums:
        msg = f"Invented number(s) absent from scene: {', '.join(new_nums[:4])}"
        (warns if allow_new_facts else hard).append(msg)

    # 3. Newly invented clock times, seasons, calendar markers, or counts ('twice', 'autumn', 'six', 'o'clock')
    scene_times = {m.group(0).lower() for m in INVENTED_TIME_OR_COUNT_RE.finditer(scene_low)}
    new_times = sorted({
        m.group(0).lower()
        for m in INVENTED_TIME_OR_COUNT_RE.finditer(prop_low)
        if m.group(0).lower() not in scene_times
    })
    if new_times:
        msg = f"Invented time/season/count detail(s) absent from scene: {', '.join(new_times[:5])}"
        (warns if allow_new_facts else hard).append(msg)

    # 4. Newly invented concrete setting/vehicle/room props ('passenger seat', 'parking garage', 'nightstand')
    new_props = [
        prop for prop in CONCRETE_PROP_WATCHLIST
        if re.search(rf"\b{re.escape(prop)}\b", prop_low)
        and not re.search(rf"\b{re.escape(prop)}\b", scene_low)
    ]
    if new_props:
        msg = f"Invented concrete prop/setting absent from scene: {', '.join(new_props[:4])}"
        (warns if allow_new_facts else hard).append(msg)

    return hard, warns


def verify_rewrite(
    para: Paragraph,
    proposed_text: str,
    profile: LoadedProfile,
    scan_report: dict[str, Any],
    voice_bible: dict[str, Any] | None = None,
    manuscript: Manuscript | None = None,
    allow_length_change: bool = False,
    allow_delete: bool = False,
    allow_new_facts: bool = False,
) -> dict[str, Any]:
    """Re-score a proposed rewrite against static rules, closers, echo banlist, and anti-invention laws."""
    proposed_clean = proposed_text.strip()
    orig_report = scan_report.get("paragraphs", {}).get(para.id, {})
    score_before_hint = orig_report.get("priority_score", 0)

    # First-class DELETE support for cutting gratuitous standalone mic-drop/summary paragraphs
    if not proposed_clean:
        if not allow_delete:
            return {
                "passed": False,
                "hard_failures": ["Proposed rewrite is empty (pass allow_delete=true to delete this paragraph)."],
                "warnings": [],
                "score_before": score_before_hint,
                "score_after": 100,
                "score_delta": 100,
            }
        hard_del: list[str] = []
        if voice_bible:
            for term in voice_bible.get("preserve_terms", []):
                if term in para.text:
                    hard_del.append(f"Deleting paragraph would drop required preserve_term '{term}'.")
        return {
            "passed": len(hard_del) == 0,
            "hard_failures": hard_del,
            "warnings": [],
            "deleted": True,
            "score_before": score_before_hint,
            "score_after": 0,
            "score_delta": -score_before_hint,
            "lexical_flags_before": orig_report.get("metrics", {}).get("severe", 0) + orig_report.get("metrics", {}).get("structural", 0),
            "lexical_flags_after": 0,
            "severe_before": orig_report.get("metrics", {}).get("severe", 0),
            "severe_after": 0,
            "em_dashes_before": len(EM_DASH_RE.findall(para.text)),
            "em_dashes_after": 0,
            "remaining_findings": [],
        }

    scene_text, ch_first_text, is_ch_end, is_sc_end = _scene_context_text(para, manuscript)
    if orig_report.get("is_chapter_ending"):
        is_ch_end = True
        is_sc_end = True

    before = analyze_paragraph(para, profile)
    if is_sc_end:
        before_closers = detect_chapter_ending_smells(
            para.text,
            first_para_text=ch_first_text if is_ch_end else "",
            is_chapter_end=is_ch_end,
        )
        for ch_hit in before_closers:
            before["findings"].append(ch_hit)
            if ch_hit["severity"] == "severe":
                before["metrics"]["severe"] += 1
            elif ch_hit["severity"] == "structural":
                before["metrics"]["structural"] += 1

    # Support multi-paragraph SPLIT (`\n\n` inside proposed_clean)
    segments = [seg.strip() for seg in re.split(r"\n\s*\n", proposed_clean) if seg.strip()]
    after_findings: list[dict[str, Any]] = []
    after_severe = 0
    after_structural = 0
    after_scores: list[int] = []

    for seg_idx, seg in enumerate(segments):
        fake_para = Paragraph(
            id=f"{para.id}_seg{seg_idx}",
            chapter_id=para.chapter_id,
            scene_id=para.scene_id,
            index_in_scene=para.index_in_scene,
            index_global=para.index_global,
            file_path=para.file_path,
            char_start=para.char_start,
            char_end=para.char_end,
            line_start=para.line_start,
            line_end=para.line_end,
            text=seg,
            word_count=len(seg.split()),
            content_hash=_sha256(seg),
            is_dialogue_heavy=para.is_dialogue_heavy,
        )
        seg_res = analyze_paragraph(fake_para, profile)
        if is_sc_end and seg_idx == len(segments) - 1:
            after_closers = detect_chapter_ending_smells(
                seg,
                first_para_text=ch_first_text if is_ch_end else "",
                is_chapter_end=is_ch_end,
            )
            for ch_hit in after_closers:
                seg_res["findings"].append(ch_hit)
                if ch_hit["severity"] == "severe":
                    seg_res["metrics"]["severe"] += 1
                elif ch_hit["severity"] == "structural":
                    seg_res["metrics"]["structural"] += 1
                seg_res["priority_score"] = min(100, seg_res["priority_score"] + 18)

        after_findings.extend(seg_res["findings"])
        after_severe += seg_res["metrics"]["severe"]
        after_structural += seg_res["metrics"]["structural"]
        after_scores.append(seg_res["priority_score"])

    hard_failures: list[str] = []
    warnings: list[str] = []

    before_rule_matches = {(f["rule_id"], f["match"].lower()) for f in before["findings"]}

    # 1. Did the rewrite introduce ANY brand-new severe or structural tell?
    new_severe = [
        f for f in after_findings
        if f["severity"] == "severe" and (f["rule_id"], f["match"].lower()) not in before_rule_matches
    ]
    new_structural = [
        f for f in after_findings
        if f["severity"] == "structural" and (f["rule_id"], f["match"].lower()) not in before_rule_matches
    ]
    if new_severe:
        samples = ", ".join(f"{f['rule_name']}: '{f['match']}'" for f in new_severe[:3])
        hard_failures.append(f"Rewrite introduced new severe defect(s): {samples}")

    before_lex = before["metrics"]["severe"] + before["metrics"]["structural"]
    after_lex = after_severe + after_structural
    if after_lex > before_lex:
        samples = ", ".join(f"{f['rule_name']}: '{f['match']}'" for f in (new_severe + new_structural)[:4])
        hard_failures.append(
            f"Hard/structural defects increased ({before_lex} -> {after_lex}): {samples or 'check structural hits'}"
        )
    elif new_structural:
        samples = ", ".join(f"'{f['match']}'" for f in new_structural[:3])
        warnings.append(f"Introduced new structural/corpus hit(s): {samples}")

    # 2. Did the rewrite FAIL to fix an existing non-corpus defect (e.g. leaving a tautology or grammar bug unfixed)?
    unresolved = [
        f for f in after_findings
        if f["severity"] in {"severe", "structural"}
        and f["rule_id"] != "kobak_corpus"
        and f["rule_id"] in {bf["rule_id"] for bf in before["findings"]}
    ]
    if unresolved:
        samples = ", ".join(f"{f['rule_name']} ('{f['match']}')" for f in unresolved[:3])
        hard_failures.append(f"Rewrite left existing defect(s) unresolved: {samples}")

    # 3. Did the rewrite inject any manuscript-wide echoed phrase or top pet word?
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

    # 4. Anti-Invention / Continuity Hallucination Guard
    inv_hard, inv_warn = _check_invented_facts(scene_text, proposed_clean, allow_new_facts=allow_new_facts)
    hard_failures.extend(inv_hard)
    warnings.extend(inv_warn)

    # 5. Em-dash inflation guard
    macro_signals = {w["signal"] for w in scan_report.get("macro_warnings", [])}
    em_before = len(EM_DASH_RE.findall(para.text))
    em_after = len(EM_DASH_RE.findall(proposed_clean))
    if "em_dash_overuse" in macro_signals and em_after > em_before:
        warnings.append(
            f"Em-dashes increased ({em_before} -> {em_after}) while manuscript already has em_dash_overuse."
        )

    # 6. Preserve character names / proper nouns / key numbers / voice_bible preserve_terms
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

    # 7. Wild length drift guard (cuts down to 45% are normal when trimming thesis wraps; >130% bloat warns!)
    if not allow_length_change and para.word_count >= 25:
        ratio = len(proposed_clean.split()) / max(para.word_count, 1)
        if ratio < 0.40 or ratio > 1.30:
            warnings.append(
                f"Large word-count shift ({para.word_count}w -> {len(proposed_clean.split())}w, {round(ratio*100)}%). "
                "Verify nothing essential was lost and no padding was added."
            )

    score_before = max(before["priority_score"], score_before_hint)
    score_after = max(after_scores) if after_scores else 0
    if para.text.strip() == proposed_clean:
        warnings.append("Proposed text is identical to original.")

    return {
        "passed": len(hard_failures) == 0,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "deleted": False,
        "split_paragraphs": len(segments),
        "score_before": score_before,
        "score_after": score_after,
        "score_delta": score_after - score_before,
        "lexical_flags_before": before_lex,
        "lexical_flags_after": after_lex,
        "severe_before": before["metrics"]["severe"],
        "severe_after": after_severe,
        "em_dashes_before": em_before,
        "em_dashes_after": em_after,
        "remaining_findings": [
            {"severity": f["severity"], "rule": f["rule_name"], "match": f["match"]}
            for f in after_findings
        ],
    }


def record_audits(state: ProjectState, payload: dict[str, Any], manuscript: Manuscript | None = None) -> dict[str, Any]:
    """Store LLM deep-prose audit findings (with content_hash for split/delete resilience)."""
    audits = state.load_audits()
    queue = state.load_queue()
    p_map = manuscript.paragraph_map() if manuscript else {}
    added = 0

    for entry in payload.get("audits", []):
        pid = entry.get("paragraph_id")
        issues = entry.get("issues", [])
        if not pid:
            continue
        audits[pid] = {
            "paragraph_id": pid,
            "content_hash": p_map[pid].content_hash if pid in p_map else entry.get("content_hash", ""),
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
    """Validate proposed rewrites through the anti-regression + anti-invention gate."""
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
        allow_del = bool(item.get("allow_delete", False))
        verification = verify_rewrite(
            para,
            proposed,
            profile,
            scan_report,
            voice_bible=voice_bible,
            manuscript=manuscript,
            allow_length_change=bool(item.get("allow_length_change", False)),
            allow_delete=allow_del,
            allow_new_facts=bool(item.get("allow_new_facts", False)),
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
            "allow_delete": allow_del,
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
    """Compute (original_text, new_text) applying replacements, splits, and clean deletes."""
    raw = file_path.read_text(encoding="utf-8")
    ordered = sorted(file_rewrites, key=lambda pair: pair[0].char_start, reverse=True)
    updated = raw
    for para, rw in ordered:
        live_slice = updated[para.char_start : para.char_end]
        if _sha256(live_slice) != rw["original_hash"]:
            raise RuntimeError(
                f"Refusing to patch {file_path} ({para.id}): file changed since rewrite was generated. Re-scan first."
            )
        rep_text = rw["proposed_text"]
        c_start, c_end = para.char_start, para.char_end
        # On DELETE (empty proposed_text), also trim one adjacent blank-line block so no gap remains
        if not rep_text and rw.get("allow_delete"):
            while c_end < len(updated) and updated[c_end] in "\r\n":
                c_end += 1
            if c_end == len(updated):
                while c_start > 0 and updated[c_start - 1] in "\r\n":
                    c_start -= 1
                if c_start > 0:
                    rep_text = "\n"
        updated = updated[:c_start] + rep_text + updated[c_end:]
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
    """Atomically patch verified rewrites (including splits and deletes) back into source files."""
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
    """Import decisions exported from the offline Review Workbench HTML."""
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
        allow_del = bool(d.get("allow_delete", False)) or (action == "delete")
        if not proposed and not allow_del:
            continue
        ver = verify_rewrite(
            para,
            proposed,
            profile,
            scan_report,
            voice_bible=voice_bible,
            manuscript=manuscript,
            allow_delete=allow_del,
            allow_new_facts=(action == "custom"),  # Author's own hand-written edits may add facts
        )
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
            "allow_delete": allow_del,
            "rationale": (
                rewrites.get(pid, {}).get("rationale", "")
                if action == "accepted"
                else "Author custom rewrite"
            ),
            "source": "user" if action in {"custom", "delete"} else "llm",
            "verification": ver,
            "status": "verified",
            "submitted_at": utc_now_iso(),
        }
        if action in {"custom", "delete"}:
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
