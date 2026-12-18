#!/usr/bin/env python3
"""novel_smell.py — Novel-scale hybrid (static forensics + session-LLM) AI-smell CLI.

Primary workflow (zero separate API cost — uses Antigravity or Claude Code tokens):
  1. python3 novel_smell.py scan <manuscript> --profile fiction|nonfiction|hybrid
  2. python3 novel_smell.py calibrate <manuscript> [--samples id1,id2]
  3. python3 novel_smell.py next-batch <manuscript> --format md
  4. Active LLM session audits subtle smells + writes surgical rewrites -> JSON
  5. python3 novel_smell.py submit-audit <manuscript> --input audit.json
  6. python3 novel_smell.py submit-rewrites <manuscript> --input rewrites.json
  7. python3 novel_smell.py diff <manuscript>
  8. python3 novel_smell.py apply <manuscript>
  9. python3 novel_smell.py report <manuscript> --html report.html

Optional unattended API/Ollama runner:
  python3 novel_smell.py auto-batch <manuscript> --provider ollama|gemini|openai|anthropic
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from smell_engine.editorial_corpus import load_editorial_corpus
from smell_engine.html_report import _build_workbench_payload, render_html_report
from smell_engine.parser import SourceAmbiguityError, parse_manuscript
from smell_engine.profiles import load_profile
from smell_engine.providers import run_provider_batch
from smell_engine.queue_builder import build_next_batch, calibrate_voice, format_batch_markdown
from smell_engine.server import serve_workbench
from smell_engine.state import ARCHIVE_PREFIX, ProjectState, read_json
from smell_engine.static_analyzer import analyze_manuscript
from smell_engine.verifier import (
    ApprovalRefused,
    CompiledTargetError,
    apply_verified_rewrites,
    generate_unified_diff,
    gate_author_decision,
    import_workbench_decisions,
    record_audits,
    paragraph_anchors,
    record_author_approval,
    record_dismissal,
    stored_suggestion_for,
    submit_and_verify_rewrites,
    verify_rewrite,
)


def _print_scan_summary(report: dict[str, Any], queue: dict[str, Any], state_dir: Path) -> None:
    s = report["summary"]
    print(
        f"Scan complete ({report['profile']}) — {s['word_count']:,} words · "
        f"{s['chapter_count']} chapter(s) · {s['scene_count']} scene(s) · {s['paragraph_count']} paragraphs"
    )
    print(f"Lexical density: {s['lexical_density']}/1000w — {s['density_label']}")
    print(
        f"  AI tells: {s.get('ai_tells', 0)} · Chapter endings: {s.get('chapter_ending_flags', 0)} "
        f"({s.get('chapters_with_clean_closers', 0)}/{s['chapter_count']} ch) · "
        f"Clichés: {s.get('cliches', 0)} · Silly/awkward: {s.get('silly_constructions', 0)} · "
        f"Grammar/craft: {s.get('grammar_craft', 0)} · "
        f"Flagged paragraphs: {s['flagged_paragraphs']}/{s['paragraph_count']}"
    )
    print(
        f"  Em-dashes: {s['em_dash_per_1000w']}/1000w · Antithesis: {s['antithesis_per_1000w']}/1000w · "
        f"Tricolons: {s['tricolon_per_1000w']}/1000w"
    )
    if report["macro_warnings"]:
        print("\nManuscript-wide signals:")
        for w in report["macro_warnings"]:
            print(f"  ! [{w['signal']}] {w['detail']}")

    echoes = report["cross_chapter_echoes"]
    if echoes["phrases"]:
        print("\nTop cross-chapter phrase echoes:")
        for e in echoes["phrases"][:8]:
            print(f"  - \"{e['phrase']}\" ({e['count']}x across {e['chapter_count']} ch)")
    if echoes["words"]:
        print("\nTop cross-chapter pet / corpus words:")
        for e in echoes["words"][:8]:
            print(f"  - {e['word']:<16s} {e['count']:>3d}x across {e['chapter_count']} ch ({e['rate_per_10k']}/10k)")

    pending = [x for x in queue["items"] if x["status"] == "pending"]
    print(f"\nWork queue: {len(pending)} pending scene(s) saved to {state_dir}")
    if pending:
        print("Highest-priority scenes:")
        for item in pending[:5]:
            print(
                f"  - {item['scene_id']} ({item['chapter_title']} / {item['scene_title']}) — "
                f"priority {item['priority_score']}/100, density {item['lexical_density']}/1000w, "
                f"{item['word_count']}w"
            )


def cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser().resolve()
    if args.source and args.source != "auto":
        if not target.is_dir():
            print("--source applies to a project directory, not a single file.", file=sys.stderr)
            return 2
    manuscript = parse_manuscript(args.path, source=args.source)
    if args.source and target.is_dir():
        ProjectState(args.path).save_source(args.source)
    print(f"Source: {manuscript.source_mode} ({len(manuscript.files)} file(s))", file=sys.stderr)
    for w in manuscript.source_warnings:
        print(f"  ⚠ {w}", file=sys.stderr)
    custom = Path(args.custom_rules) if args.custom_rules else None
    profile = load_profile(args.profile, custom_rules_path=custom)
    report = analyze_manuscript(manuscript, profile, include_soft=args.soft)
    state = ProjectState(args.path)
    queue = state.save_scan(report)

    if args.html:
        html_out = render_html_report(
            manuscript,
            report,
            audits=state.load_audits(),
            rewrites=state.load_rewrites(),
            baseline=state.load_baseline(),
        )
        out_path = Path(args.html)
        out_path.write_text(html_out, encoding="utf-8")
        print(f"HTML report written to {out_path}", file=sys.stderr)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_scan_summary(report, queue, state.dir)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan_report = state.load_scan()
    samples = [s.strip() for s in args.samples.split(",") if s.strip()] if args.samples else None
    notes = args.note or None
    preserve = [s.strip() for s in args.preserve.split(",") if s.strip()] if args.preserve else None

    bible = calibrate_voice(
        manuscript,
        scan_report,
        sample_paragraph_ids=samples,
        style_notes=notes,
        preserve_terms=preserve,
    )
    prior = read_json(state.voice_bible_path) or {}
    if prior.get("ruled_voice"):
        bible["ruled_voice"] = prior["ruled_voice"]  # calibration must never erase author rulings
    state.save_voice_bible(bible)
    if args.json:
        print(json.dumps(bible, indent=2))
    else:
        t = bible["stylometric_targets"]
        print(f"Voice Bible saved to {state.voice_bible_path} (source: {bible['calibration_source']})")
        print(f"  Samples: {', '.join(bible['sample_paragraph_ids'])}")
        print(
            f"  Targets: mean sentence {t['mean_sentence_words']}w, σ≥{t['sentence_length_std_dev']}, "
            f"short ≤8w {t['short_sentence_pct']}%, long ≥24w {t['long_sentence_pct']}%, "
            f"em-dash cap {t['em_dash_per_1000w_cap']}/1000w"
        )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = ProjectState(args.path)
    scan = state.load_scan()
    baseline = state.load_baseline()
    queue = state.load_queue()
    rewrites = state.load_rewrites()
    audits = state.load_audits()

    counts: dict[str, int] = {}
    for item in queue["items"]:
        counts[item["status"]] = counts.get(item["status"], 0) + 1

    rw_counts: dict[str, int] = {}
    archived_rewrites = 0
    for key, rw in rewrites.items():
        if key.startswith(ARCHIVE_PREFIX):
            archived_rewrites += 1
            continue
        st = rw.get("status", "unknown")
        rw_counts[st] = rw_counts.get(st, 0) + 1
    archived_audits = sum(1 for k in audits if k.startswith(ARCHIVE_PREFIX))

    payload = {
        "profile": scan["profile"],
        "state_dir": str(state.dir),
        "current": scan["summary"],
        "baseline": baseline["summary"] if baseline else None,
        "queue_statuses": counts,
        "audited_paragraphs": len(audits) - archived_audits,
        "rewrite_statuses": rw_counts,
        "archived_rewrites": archived_rewrites,
        "orphaned_approvals": sum(
            1 for k, r in rewrites.items()
            if k.startswith(ARCHIVE_PREFIX) and r.get("orphaned_from_status") == "approved"
        ),
        "archived_audits": archived_audits,
        "voice_calibrated": "stylometric_targets" in (read_json(state.voice_bible_path) or {}),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    s = scan["summary"]
    print(f"Manuscript status ({scan['profile']}) — {s['word_count']:,} words")
    if baseline:
        bs = baseline["summary"]
        print(
            f"  Lexical density: {bs['lexical_density']} -> {s['lexical_density']}/1000w ({s['density_label']})"
        )
        print(f"  Severe flags:    {bs['severe']} -> {s['severe']}")
        print(
            f"  Cross-ch echoes: {bs['cross_chapter_phrase_echoes'] + bs['cross_chapter_word_echoes']} -> "
            f"{s['cross_chapter_phrase_echoes'] + s['cross_chapter_word_echoes']}"
        )
    else:
        print(f"  Lexical density: {s['lexical_density']}/1000w ({s['density_label']})")
    print(f"  Queue scenes:    {counts}")
    print(f"  LLM audits:      {len(audits) - archived_audits} paragraph(s)")
    print(f"  Rewrites:        {rw_counts or 'none'}")
    calibrated = "stylometric_targets" in (read_json(state.voice_bible_path) or {})
    print(f"  Voice Bible:     {'calibrated' if calibrated else 'not calibrated yet'}")
    return 0


def cmd_next_batch(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    if args.mode in {"craft", "develop"}:
        from smell_engine import devedit, editor

        pk = (editor.craft_packet(state, manuscript) if args.mode == "craft"
              else devedit.build_packet(state, manuscript, max_scenes=args.scenes))
        md = editor.craft_markdown(pk) if args.mode == "craft" else devedit.format_packet_markdown(pk)
        print(md if args.format == "md" else json.dumps(pk, indent=2, ensure_ascii=False))
        return 0
    if args.mode == "scene-audit":
        from smell_engine.scene_audit import build_scene_audit_packet, format_scene_audit_markdown

        sp = build_scene_audit_packet(state, manuscript, max_scenes=args.scenes, full_sweep=args.full_sweep)
        print(format_scene_audit_markdown(sp) if args.format == "md" else json.dumps(sp, indent=2, ensure_ascii=False))
        return 0
    packet = build_next_batch(
        state,
        manuscript,
        max_scenes=args.scenes,
        max_words=args.max_words,
        chapter_filter=args.chapter,
        mode=args.mode,
        include_audited=args.include_audited,
    )
    if args.format == "md":
        print(format_batch_markdown(packet))
    else:
        print(json.dumps(packet, indent=2, ensure_ascii=False))
    return 0


def _read_json_input(path_arg: str) -> dict[str, Any]:
    raw = sys.stdin.read() if path_arg == "-" else Path(path_arg).read_text(encoding="utf-8")
    return json.loads(raw)


def cmd_submit_audit(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    payload = _read_json_input(args.input)
    res = record_audits(state, payload, manuscript=manuscript)
    print(json.dumps(res, indent=2))
    return 2 if res.get("rejected") else 0  # like submit-rewrites: fix the rejected issues and resubmit


def cmd_submit_rewrites(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    profile = load_profile(args.profile or scan["profile"])
    payload = _read_json_input(args.input)
    res = submit_and_verify_rewrites(state, manuscript, profile, payload)
    print(json.dumps(res, indent=2))
    return 0 if res["needs_revision"] == 0 else 2


def cmd_diff(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    only = {s.strip() for s in args.ids.split(",") if s.strip()} if args.ids else None
    diff_text = generate_unified_diff(state, manuscript, only_paragraph_ids=only)
    if not diff_text:
        print("No verified unapplied rewrites to diff.")
    else:
        print(diff_text)
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan_before = state.load_scan()
    only = {s.strip() for s in args.ids.split(",") if s.strip()} if args.ids else None
    res = apply_verified_rewrites(
        state,
        manuscript,
        dry_run=args.dry_run,
        backup=not args.no_backup,
        only_paragraph_ids=only,
        allow_compiled=args.allow_compiled,
    )
    if not args.dry_run and res["paragraphs_applied"] > 0:
        # Re-scan immediately so progress metrics update automatically
        updated_ms = parse_manuscript(args.path)
        profile = load_profile(scan_before["profile"])
        new_report = analyze_manuscript(updated_ms, profile)
        state.save_scan(new_report)
        res["density_before"] = scan_before["summary"]["lexical_density"]
        res["density_after"] = new_report["summary"]["lexical_density"]
        res["severe_before"] = scan_before["summary"]["severe"]
        res["severe_after"] = new_report["summary"]["severe"]
    if not args.dry_run:
        res.update(state.report_orphaned_approvals())
    print(json.dumps(res, indent=2))
    for h in (res.get("hint"), res.get("orphan_hint")):
        if h:
            print(h, file=sys.stderr)
    return 2 if res.get("post_apply_hook_failed") else 0


def cmd_report(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    html_out = render_html_report(
        manuscript,
        scan,
        audits=state.load_audits(),
        rewrites=state.load_rewrites(),
        baseline=state.load_baseline(),
    )
    if args.html:
        out_path = Path(args.html)
        out_path.write_text(html_out, encoding="utf-8")
        print(f"HTML report written to {out_path}")
    else:
        print(html_out)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    serve_workbench(args.path, port=args.port, host=args.host, allow_compiled=args.allow_compiled)
    return 0


def cmd_apply_decisions(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    profile = load_profile(scan["profile"])
    payload = _read_json_input(args.input)
    imp = import_workbench_decisions(state, manuscript, profile, payload)
    out: dict[str, Any] = {"imported": imp}
    if args.apply:
        res = apply_verified_rewrites(
            state, manuscript, dry_run=False, backup=not args.no_backup, allow_compiled=args.allow_compiled
        )
        if res["paragraphs_applied"] > 0:
            ms_after = parse_manuscript(args.path)
            new_report = analyze_manuscript(ms_after, profile)
            state.save_scan(new_report)
            res["density_after"] = new_report["summary"]["lexical_density"]
        res.update(state.report_orphaned_approvals())
        out["applied"] = res
        for h in (res.get("hint"), res.get("orphan_hint")):
            if h:
                print(h, file=sys.stderr)
    print(json.dumps(out, indent=2))
    return 2 if out.get("applied", {}).get("post_apply_hook_failed") else 0


def cmd_rules(args: argparse.Namespace) -> int:
    directives = load_editorial_corpus()
    if args.domain:
        directives = [d for d in directives if d.get("domain") == args.domain]
    if args.json:
        print(json.dumps(directives, indent=2, ensure_ascii=False))
        return 0
    print(f"Editorial Rules Corpus ({len(directives)} directives — editorial_corpus.json)")
    for d in directives:
        print(f"  [{d['id']}] ({d['domain']}) {d['title']}: {d['rule']}")
    return 0


def _fresh_scan(path: str, profile_name: str | None = None) -> tuple[Any, ProjectState, dict[str, Any]]:
    """Parse the book and rescan it if its text changed since the last scan (the editor never works
    from a stale report)."""
    manuscript = parse_manuscript(path)
    state = ProjectState(path)
    try:
        scan = state.load_scan()
    except FileNotFoundError:
        scan = {}
    live = {p.id: p.content_hash for p in manuscript.paragraphs}
    old = {pid: r.get("content_hash") for pid, r in (scan.get("paragraphs") or {}).items()}
    if live != old:
        profile = load_profile(profile_name or scan.get("profile") or "fiction")
        scan = analyze_manuscript(manuscript, profile)
        state.save_scan(scan)
        print("(text changed since the last scan: rescanned)", file=sys.stderr)
    return manuscript, state, scan


def cmd_edit(args: argparse.Namespace) -> int:
    from smell_engine import devedit, editor

    try:
        manuscript, state, _scan = _fresh_scan(args.path, args.profile)
    except SourceAmbiguityError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.skip:
        editor.set_skip(state, args.skip, True)
    if args.unskip:
        editor.set_skip(state, args.unskip, False)
    step = editor.next_step(state, manuscript, only=args.pass_)
    if args.format == "json":
        print(json.dumps(step, indent=2, ensure_ascii=False))
        return 0
    st = step["status"]
    d = st["develop"]
    print(f"# Editor — next: {step['pass']} / {step['action']}")
    print(f"develop {d['carded']}/{d['scenes']} scenes carded"
          + (f" · letter: {d['letter']}" if d.get("letter") else "")
          + f" | line: {st['line']['pending_scenes']} scene(s) | craft: {st['craft']['pending_paragraphs']} para(s)"
          + (f" | copy: {st['copy']['pending_fixes']} fix(es), {st['copy']['questions']} question(s)"
             if st["copy"]["built"] else " | copy: not started")
          + f" | awaiting author: {st['awaiting_author']}"
          + (f" | skipped: {', '.join(st['skipped'])}" if st["skipped"] else ""))
    print(f"\n{step['say']}\n")
    act = step["action"]
    if act == "read_scenes":
        print(devedit.format_packet_markdown(step["packet"]))
    elif act == "letter_ready":
        print(Path(step["letter_path"]).read_text(encoding="utf-8"))
    elif act == "triage_packet":
        print(format_batch_markdown(build_next_batch(state, manuscript, max_scenes=1, max_words=2500, mode="both")))
    elif act == "craft_packet":
        print(editor.craft_markdown(step["packet"]))
    elif act == "review_one":
        print(f"Run: review-one {args.path} --filter suggested --index 0   ({step['remaining']} waiting)")
    elif act == "style_question":
        q = step["question"]
        print(f"Style question: '{q['variant']}' appears {q['count']}x; '{q['likely']}' appears {q['likely_count']}x.\n"
              f"Is '{q['variant']}' a misspelling of '{q['likely']}', or a different name?\n"
              f"Record: copyedit-name {args.path} --variant {q['variant']} --as {q['likely']}   (or --as distinct)")
    elif act == "copy_fix":
        f = step["fix"]
        print(f"[{f['kind']}] {f['note']}\n  “{f['context']}”\n  {f['before']!r} -> {f['after']!r}\n"
              f"Record: copyedit-decide {args.path} --id {f['id']} --action accept|keep"
              + (f"  (author says 'all of them': add --all-like --expect {step['same_kind']})" if step["same_kind"] > 1 else ""))
    return 0


def cmd_submit_devcards(args: argparse.Namespace) -> int:
    from smell_engine import devedit

    manuscript = parse_manuscript(args.path)
    res = devedit.record_cards(ProjectState(args.path), manuscript, _read_json_input(args.input))
    print(json.dumps(res, indent=2))
    return 2 if res["rejected"] else 0


def cmd_letter(args: argparse.Namespace) -> int:
    from smell_engine import editor

    manuscript = parse_manuscript(args.path)
    path = editor.write_letter(ProjectState(args.path), manuscript)
    print(Path(path).read_text(encoding="utf-8"))
    print(f"\n(written to {path})", file=sys.stderr)
    return 0


def cmd_copyedit(args: argparse.Namespace) -> int:
    from smell_engine import copyedit

    manuscript, state, _scan = _fresh_scan(args.path)
    copyedit.build_queue(state, manuscript)
    print(json.dumps(copyedit.summary(state), indent=2, ensure_ascii=False))
    return 0


def cmd_copyedit_name(args: argparse.Namespace) -> int:
    from smell_engine import copyedit

    state = ProjectState(args.path)
    copyedit.answer_name(state, args.variant, args.as_)
    copyedit.build_queue(state, parse_manuscript(args.path))
    print(json.dumps({"variant": args.variant, "as": args.as_}))
    return 0


def cmd_copyedit_decide(args: argparse.Namespace) -> int:
    """Accept (apply now) or keep one copyedit fix, or every identical fix with --all-like."""
    from smell_engine import copyedit

    manuscript, state, _scan = _fresh_scan(args.path)
    copyedit.ensure_fresh(state, manuscript)
    try:
        chosen = copyedit.select(state, args.id, args.all_like)
    except ValueError as exc:
        print(f"{exc} (the book changed and the queue was rebuilt: run `edit --pass copy` for the current fix)",
              file=sys.stderr)
        return 2
    if args.all_like and args.action == "accept":
        # the author saw one instance and a count: apply all only when they confirmed that count,
        # and only for fixes that cannot depend on the sentence around them
        if args.expect != len(chosen):
            print(json.dumps({"refused": f"--all-like covers {len(chosen)} instance(s); show them to the author "
                                         f"and pass --expect {len(chosen)}",
                              "instances": [f["context"] for f in chosen]}, indent=2, ensure_ascii=False))
            return 2
        if chosen[0]["kind"] not in copyedit.SAFE_BULK and not _human_at_terminal():
            print(f"--all-like is refused off a terminal for '{chosen[0]['kind']}' fixes: each depends on its "
                  "sentence. Decide them one at a time.", file=sys.stderr)
            return 2
    if args.action == "keep":
        n = copyedit.dismiss(state, [f["id"] for f in chosen])
        print(json.dumps({"kept_original": n}))
        return 0
    pmap = manuscript.paragraph_map()
    rewrites = state.load_rewrites()
    anchors = paragraph_anchors(manuscript, state)
    decided_by = "terminal" if _human_at_terminal() else "noninteractive"
    by_para: dict[str, list[dict[str, Any]]] = {}
    for f in chosen:
        by_para.setdefault(f["paragraph_id"], []).append(f)
    approved, skipped = [], []
    for pid, fixes in by_para.items():
        para = pmap.get(pid)
        rec = rewrites.get(pid) or {}
        if para is None or any(f["content_hash"] != para.content_hash for f in fixes):
            skipped.append({"paragraph_id": pid, "reason": "paragraph changed; rerun copyedit"})
            continue
        if rec.get("status") in {"verified", "needs_revision", "suggest_keep", "approved"} and \
                rec.get("original_hash") == para.content_hash:
            skipped.append({"paragraph_id": pid, "reason": "a line-edit decision is open on this paragraph; decide it first"})
            continue
        try:
            proposed = copyedit.apply_fixes(para.text, fixes)
        except ValueError as exc:
            skipped.append({"paragraph_id": pid, "reason": str(exc)})
            continue
        from smell_engine.hooks import run_external_verifiers
        from smell_engine.verifier import _project_dir

        ext_hard, _ext_warn = run_external_verifiers(state.dir, proposed, project_root=_project_dir(state))
        if ext_hard:
            skipped.append({"paragraph_id": pid, "reason": "; ".join(ext_hard)})
            continue
        ver = {"passed": True, "hard_failures": [], "warnings": [], "action": "copyedit",
               "fixes": [{k: f[k] for k in ("kind", "before", "after", "start")} for f in fixes]}
        record_author_approval(rewrites, para, proposed, ver, source="copyedit",
                               rationale="; ".join(sorted({f["note"] for f in fixes})), rules_applied=[],
                               allow_delete=False, anchor=anchors.get(pid), decided_by=decided_by)
        approved.append(pid)
    state.save_rewrites(rewrites)
    out: dict[str, Any] = {"approved_paragraphs": approved, "skipped": skipped}
    if approved:
        try:
            res = apply_verified_rewrites(state, manuscript, dry_run=False, backup=True,
                                          only_paragraph_ids=set(approved), allow_compiled=args.allow_compiled)
        except CompiledTargetError as exc:
            for pid in approved:  # never leave an approval behind for a write that was refused
                rewrites.pop(pid, None)
            state.save_rewrites(rewrites)
            print(str(exc), file=sys.stderr)
            return 2
        out["applied"] = res
        ms_after, state, _ = _fresh_scan(args.path)
        copyedit.build_queue(state, ms_after)
    print(json.dumps(out, indent=2))
    if out.get("applied", {}).get("post_apply_hook_failed"):
        return 2
    return 2 if skipped and not approved else 0


def cmd_gate4_sample(args: argparse.Namespace) -> int:
    from smell_engine import gate4

    state = ProjectState(args.path)
    if args.show is not None:
        trial = gate4.load_trial(state)
        item = next((i for i in (trial or {}).get("items", []) if i["n"] == args.show), None)
        if item is None:
            print(f"No passage {args.show}.", file=sys.stderr)
            return 2
        print(gate4.blind_view(item))
        return 0
    trial = gate4.load_trial(state)
    labelled = bool(trial) and any(i.get("label") for i in trial.get("items", []))
    if args.restart and labelled and not sys.stdin.isatty():
        print("--restart would discard the author's labels; only the author, at a terminal, may restart a "
              "labelled trial.", file=sys.stderr)
        return 2
    if not trial or args.restart:  # never silently redraw: passage numbers must keep their text
        try:
            if args.restart and trial:
                print(f"archived previous trial: {gate4.archive_trial(state)}", file=sys.stderr)
                trial["closed"] = True
                from smell_engine.state import atomic_write_json
                atomic_write_json(state.dir / "gate4_trial.json", trial)
            trial = gate4.build_sample(state, parse_manuscript(args.path), count=args.count, seed=args.seed)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.interactive:
        if not sys.stdin.isatty():
            print("--interactive needs the author at a terminal.", file=sys.stderr)
            return 2
        for item in trial["items"]:
            if item.get("label"):
                continue
            print(gate4.blind_view(item))
            ans = input("> ").strip()
            if not ans:
                break
            gate4.mark(state, item["n"], ans, "terminal")
        print(json.dumps(gate4.report(state), indent=2))
        return 0
    left = [i["n"] for i in trial["items"] if not i.get("label")]
    print(json.dumps({"passages": len(trial["items"]), "unlabelled": left, "pool_sizes": trial["pool_sizes"],
                      "next": f"gate4-sample <path> --show {left[0]}" if left else "gate4-report <path>"}, indent=2))
    return 0


def cmd_gate4_mark(args: argparse.Namespace) -> int:
    from smell_engine import gate4

    tty = sys.stdin.isatty()
    if not tty and not args.relayed_from_author:
        print("gate4-mark off a terminal records the AUTHOR's answer only: pass --relayed-from-author with the "
              "label they gave. Never label passages yourself.", file=sys.stderr)
        return 2
    try:
        item = gate4.mark(ProjectState(args.path), args.n, args.label, "terminal" if tty else "chat", tag=args.tag)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"n": item["n"], "label": item["label"], "source": item["label_source"]}))
    return 0


def cmd_gate4_report(args: argparse.Namespace) -> int:
    from smell_engine import gate4

    try:
        print(json.dumps(gate4.report(ProjectState(args.path)), indent=2))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def cmd_install_nli(args: argparse.Namespace) -> int:
    from smell_engine.nli_gate import install, nli_status

    if args.status:
        print(json.dumps(nli_status(), indent=2))
        return 0
    try:
        st = install(progress=lambda m: print(m, file=sys.stderr))
    except Exception as exc:  # noqa: BLE001 — network/disk errors are reported, never half-installed
        print(f"install-nli failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(st, indent=2))
    return 0 if st["installed"] and st["loaded"] else 1


def _sentence_diff(original: str, proposed: str) -> list[str]:
    """Sentence-level diff for review: cut sentences struck through, replacements shown in place."""
    import difflib

    from smell_engine.fidelity import sentence_spans

    a = [t for _, _, t in sentence_spans(original)]
    b = [t for _, _, t in sentence_spans(proposed)] if proposed.strip() else []
    if not b:
        return ["~~DELETE WHOLE PARAGRAPH~~"]
    out: list[str] = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            if i2 - i1 > 2:
                out.append(f"  … ({i2 - i1} unchanged sentences)")
            else:
                out.extend(f"  [{i}] {a[i]}" for i in range(i1, i2))
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            # one sentence edited in place (a clause trim, a surgical swap): show the words that went
            out.extend(f"~ [{i}] {_word_diff(a[i], b[j])}" for i, j in zip(range(i1, i2), range(j1, j2)))
            continue
        out.extend(f"- [{i}] ~~{a[i]}~~" for i in range(i1, i2))
        out.extend(f"+ {t}" for t in b[j1:j2])
    return out


def _word_diff(old: str, new: str) -> str:
    """Inline word diff: deleted runs as ~~x~~, added runs as **x**, the rest as written."""
    import difflib

    a, b = re.findall(r"\S+", old), re.findall(r"\S+", new)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            parts.append(" ".join(a[i1:i2]))
            continue
        if i2 > i1:
            parts.append("~~" + " ".join(a[i1:i2]) + "~~")
        if j2 > j1:
            parts.append("**" + " ".join(b[j1:j2]) + "**")
    return " ".join(parts)


def cmd_review_one(args: argparse.Namespace) -> int:
    """Show ONE single pending passage at a time in an easy-to-comprehend layout."""
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    payload = _build_workbench_payload(
        manuscript,
        scan,
        audits=state.load_audits(),
        rewrites=state.load_rewrites(),
        baseline=state.load_baseline(),
    )
    items = [it for it in payload["items"] if it["decision"] not in {"applied", "dismissed"}]
    if args.filter == "suggested":
        items = [it for it in items if it["suggested_text"]]
    elif args.filter != "all":
        items = [it for it in items if args.filter in it["categories"]]

    if not items:
        print(f"No pending passages left for filter='{args.filter}'.")
        return 0

    idx = max(0, min(args.index, len(items) - 1))
    it = items[idx]
    if args.json:
        print(json.dumps({"index": idx, "total": len(items), "item": it}, indent=2, ensure_ascii=False))
        return 0

    print(f"=== Passage {idx + 1} of {len(items)} · {it['chapter_title']} (Line {it['line_start']}, id={it['id']}) ===")
    print("\nWHAT'S WRONG:")
    for f in it["findings"]:
        print(f"  - [{f['category'].upper()}] {f['name']}: \"{f['match']}\" — {f['why']}")
    for a in it["llm_notes"]:
        print(f"  - [EDITOR] {a['explanation']}")
    for eh in it["echo_hits"]:
        print(f"  - [ECHO] Repeated across manuscript: {eh}")
    for n in it["structural_notes"]:
        print(f"  - [RHYTHM] {n['label']}")

    if it.get("rw_status") == "suggest_keep":
        print("\nLLM TRIAGE: KEEP_VOICE — no edit proposed.")
        if it.get("suggested_rationale"):
            print(f"  Defense: {it['suggested_rationale']}")
        print(f"  Agree: `decide --id {it['id']} --action accept` (keeps original) · "
              f"book-wide: `--action rule-voice` · or write your own: `--action custom --text ...`")
    if it.get("new_nouns"):
        print(f"\n  NEW NOUNS (check they are not invented): {', '.join(it['new_nouns'])}")
    if it.get("rw_status") == "needs_revision":
        print("\n  !! SUGGESTION FAILED THE VERIFICATION GATE — do not accept without revising:")
        for hf in it.get("gate_failures", []):
            print(f"     - {hf}")

    print("\nORIGINAL:")
    print(f"  {it['original_text']}")

    if it["suggested_text"] and it.get("rw_status") == "suggest_keep":
        pass  # KEEP_VOICE: nothing changes; the triage block above says so
    elif it["suggested_text"]:
        print("\nSUGGESTED CHANGE (only what differs; every other sentence stays byte-identical):")
        for line in _sentence_diff(it["original_text"], it["suggested_text"]):
            print(f"  {line}")
        if it["suggested_rationale"]:
            rules_str = f" (Rules: {', '.join(it['rules_applied'])})" if it.get("rules_applied") else ""
            print(f"\nWHY: {it['suggested_rationale']}{rules_str}")
    else:
        print("\nSUGGESTED REWRITE: (none generated yet — ask your LLM session to draft one, or provide your own)")

    print(
        f"\nNEXT: Accept (`decide --id {it['id']} --action accept --apply`), "
        f"Edit (`--action custom --text \"...\" --apply`), Keep (`--action keep`), "
        f"or Rule as author voice book-wide (`--action rule-voice`)."
    )
    return 0


def _human_at_terminal() -> bool:
    """True only when both stdin and stdout are attached to a TTY (an author typing)."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def cmd_decide(args: argparse.Namespace) -> int:
    """Record a single passage decision (accept / custom / keep) and optionally apply straight to file."""
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    profile = load_profile(scan["profile"])
    p_map = manuscript.paragraph_map()

    if args.id not in p_map:
        print(f"Unknown paragraph ID: {args.id}", file=sys.stderr)
        return 1

    para = p_map[args.id]
    rewrites = state.load_rewrites()
    anchor = paragraph_anchors(manuscript, state).get(args.id)

    if args.action == "rule-voice":
        if not _human_at_terminal():
            print(
                "rule-voice relaxes the gate book-wide, so it is only accepted from an interactive terminal "
                "(or the live workbench's Rule as Author Voice button).",
                file=sys.stderr,
            )
            return 1
        report = scan.get("paragraphs", {}).get(args.id, {})
        targets = [args.rule_id] if args.rule_id else sorted({f["rule_id"] for f in report.get("findings", [])})
        if not targets:
            print("Nothing flagged on this passage to rule as voice; use --rule-id.", file=sys.stderr)
            return 1
        ruled = []
        for rid in targets:
            phrase = args.phrase
            if phrase is None:
                hit = next((f for f in report.get("findings", []) if f["rule_id"] == rid), None)
                phrase = hit["match"] if hit else "*"
            ruled.append(state.add_ruling(rid, phrase, why=args.why or f"Ruled on {args.id}"))
        record_dismissal(rewrites, para, anchor,
                         decided_by="terminal" if _human_at_terminal() else "noninteractive")
        state.save_rewrites(rewrites)
        state.save_scan(analyze_manuscript(parse_manuscript(args.path), profile))  # ruling takes effect now
        print(json.dumps({"paragraph_id": args.id, "status": "dismissed", "ruled_voice": ruled,
                          "stored_in": str(state.book_rulings_path or state.voice_bible_path)}, indent=2))
        return 0

    if args.action == "keep" or (
        args.action == "accept" and rewrites.get(args.id, {}).get("status") == "suggest_keep"
    ):
        record_dismissal(rewrites, para, anchor,
                         decided_by="terminal" if _human_at_terminal() else "noninteractive")
        state.save_rewrites(rewrites)
        print(json.dumps({"paragraph_id": args.id, "status": "dismissed"}, indent=2))
        return 0

    existing: dict | None = None
    if args.action == "delete":
        proposed = ""
        allow_del = True
        source = "user"
        rationale = "Author deleted paragraph"
        rules_applied: list[str] = ["ED-08"]
    elif args.action == "accept":
        try:
            existing = stored_suggestion_for(rewrites, para, anchor)
        except ApprovalRefused as exc:
            print(str(exc), file=sys.stderr)
            return 1
        proposed = existing.get("proposed_text", "")
        allow_del = bool(existing.get("allow_delete", False))
        source = existing.get("source", "llm")
        rationale = existing.get("rationale", "")
        rules_applied = existing.get("rules_applied", [])
    else:  # custom
        if not args.text or not args.text.strip():
            print("--text is required for --action custom", file=sys.stderr)
            return 1
        proposed = args.text.strip()
        allow_del = False
        source = "user"
        rationale = "Author custom rewrite"
        rules_applied = []

    if args.force and not (args.reason or "").strip():
        print("--force requires --reason \"why this gate failure is acceptable\"", file=sys.stderr)
        return 1
    # An agent can run this CLI as easily as the author can, so the two gate relaxations
    # (forcing past a failure, relaxed fact-check on custom text) need a human at a terminal.
    # Non-interactive runs (agents, scripts) get the full gate; use the live workbench instead.
    interactive = _human_at_terminal()
    if args.force and not interactive:
        print(
            "--force is only accepted from an interactive terminal (or the live workbench). "
            "Revise the rewrite so it passes the gate instead.",
            file=sys.stderr,
        )
        return 1

    ver = gate_author_decision(
        para, proposed, profile, scan, state=state, manuscript=manuscript,
        kind=args.action, author_present=interactive,
        existing=existing if args.action == "accept" else None, allow_delete=allow_del,
    )
    try:
        record_author_approval(
            rewrites, para, proposed, ver,
            source=source, rationale=rationale, rules_applied=rules_applied, allow_delete=allow_del,
            force=bool(args.force), force_reason=args.reason or "",
            anchor=anchor, decided_by="terminal" if interactive else "noninteractive",
        )
    except ApprovalRefused as exc:
        print(json.dumps({
            "paragraph_id": args.id,
            "action": args.action,
            "status": "refused",
            "error": str(exc),
            "verification": ver,
        }, indent=2))
        return 2
    state.save_rewrites(rewrites)

    out: dict[str, Any] = {"paragraph_id": args.id, "action": args.action, "status": "approved", "verification": ver}
    if args.apply:
        res = apply_verified_rewrites(
            state,
            manuscript,
            dry_run=False,
            backup=not args.no_backup,
            only_paragraph_ids={args.id},
            allow_compiled=args.allow_compiled,
        )
        if res["paragraphs_applied"] > 0:
            ms_after = parse_manuscript(args.path)
            new_report = analyze_manuscript(ms_after, profile)
            state.save_scan(new_report)
        res.update(state.report_orphaned_approvals())
        out["applied"] = res
        for h in (res.get("hint"), res.get("orphan_hint")):
            if h:
                print(h, file=sys.stderr)
    print(json.dumps(out, indent=2))
    return 2 if out.get("applied", {}).get("post_apply_hook_failed") else 0


def cmd_auto_batch(args: argparse.Namespace) -> int:
    """Optional unattended LLM runner (Ollama / Gemini / OpenAI / Anthropic)."""
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
    scan = state.load_scan()
    profile = load_profile(scan["profile"])
    packet = build_next_batch(
        state,
        manuscript,
        max_scenes=args.scenes,
        max_words=args.max_words,
        chapter_filter=args.chapter,
        mode="both",
    )
    if not packet["scenes"]:
        print("No pending scenes left.")
        return 0

    llm_out = run_provider_batch(
        packet,
        provider=args.provider,
        model=args.model,
        ollama_url=args.ollama_url,
    )
    audit_res = record_audits(state, llm_out) if llm_out.get("audits") else None
    rw_res = (
        submit_and_verify_rewrites(state, manuscript, profile, llm_out)
        if llm_out.get("rewrites")
        else None
    )
    print(json.dumps({"provider": args.provider, "audit": audit_res, "rewrites": rw_res}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="novel_smell.py",
        description="Novel-scale hybrid (static forensics + session-LLM) AI-smell detector & revision engine.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Run full static forensics and build/update incremental work queue")
    p_scan.add_argument(
        "--source", choices=["auto", "drafts", "manuscript", "compiled"], default=None,
        help="Which copy of the book is canonical in a project directory (saved for later commands). "
             "auto = use notes/presented-order-source.json + drafts/, refuse if several copies exist.",
    )
    p_scan.add_argument("path", help="Manuscript file (.md/.txt) or folder of chapter files")
    p_scan.add_argument("--profile", choices=["fiction", "nonfiction", "hybrid"], default="hybrid")
    p_scan.add_argument("--custom-rules", help="Optional path to extra JSON rules file")
    p_scan.add_argument("--soft", action="store_true", help="Include noisy soft signals (e.g. close-range stem repetition)")
    p_scan.add_argument("--html", help="Write interactive HTML heatmap report to this path")
    p_scan.add_argument("--json", action="store_true", help="Output full scan report JSON")
    p_scan.set_defaults(func=cmd_scan)

    p_cal = sub.add_parser("calibrate", help="Build/update author Voice Bible from gold paragraphs")
    p_cal.add_argument("path", help="Manuscript path")
    p_cal.add_argument("--samples", help="Comma-separated paragraph IDs to anchor the author's voice")
    p_cal.add_argument("--note", action="append", help="Author style guardrail (repeatable)")
    p_cal.add_argument("--preserve", help="Comma-separated terms/names that must never be altered")
    p_cal.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=cmd_calibrate)

    p_st = sub.add_parser("status", help="Show manuscript de-AI progress vs. baseline")
    p_st.add_argument("path", help="Manuscript path")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    p_nb = sub.add_parser("next-batch", help="Emit next token-efficient review packet for Antigravity / Claude Code")
    p_nb.add_argument("path", help="Manuscript path")
    p_nb.add_argument("--scenes", type=int, default=2, help="Max scenes per batch (default 2)")
    p_nb.add_argument("--max-words", type=int, default=2500, help="Target word budget per packet (default 2500)")
    p_nb.add_argument("--chapter", help="Filter to a specific chapter ID (e.g. ch03)")
    p_nb.add_argument("--mode", choices=["audit", "rewrite", "both", "scene-audit", "craft", "develop"], default="both",
                      help="scene-audit: whole scenes for the read-only Scene Reader (no rewrites)")
    p_nb.add_argument("--full-sweep", action="store_true", help="scene-audit: every scene, not only flagged ones")
    p_nb.add_argument("--include-audited", action="store_true")
    p_nb.add_argument("--format", choices=["json", "md"], default="md")
    p_nb.set_defaults(func=cmd_next_batch)

    p_sa = sub.add_parser("submit-audit", help="Record LLM deep-prose audit findings from JSON file or stdin ('-')")
    p_sa.add_argument("path", help="Manuscript path")
    p_sa.add_argument("--input", required=True, help="Path to audit JSON or '-' for stdin")
    p_sa.set_defaults(func=cmd_submit_audit)

    p_sr = sub.add_parser("submit-rewrites", help="Verify proposed rewrites against anti-regression gate")
    p_sr.add_argument("path", help="Manuscript path")
    p_sr.add_argument("--input", required=True, help="Path to rewrites JSON or '-' for stdin")
    p_sr.add_argument("--profile", choices=["fiction", "nonfiction", "hybrid"])
    p_sr.set_defaults(func=cmd_submit_rewrites)

    p_df = sub.add_parser("diff", help="Preview diff of pending suggestions and author-approved rewrites (read-only)")
    p_df.add_argument("path", help="Manuscript path")
    p_df.add_argument("--ids", help="Optional comma-separated paragraph IDs to include")
    p_df.set_defaults(func=cmd_diff)

    p_ap = sub.add_parser("apply", help="Atomically patch AUTHOR-APPROVED rewrites into source files and re-scan (unreviewed suggestions are never applied)")
    p_ap.add_argument("path", help="Manuscript path")
    p_ap.add_argument("--allow-compiled", action="store_true", help="Allow writing into a generated file (full-manuscript.md, built chapters)")
    p_ap.add_argument("--ids", help="Optional comma-separated paragraph IDs to apply")
    p_ap.add_argument("--dry-run", action="store_true", help="Validate without modifying files")
    p_ap.add_argument("--no-backup", action="store_true", help="Skip saving pre-patch backups")
    p_ap.set_defaults(func=cmd_apply)

    p_rp = sub.add_parser("report", help="Render standalone interactive Review Workbench HTML")
    p_rp.add_argument("path", help="Manuscript path")
    p_rp.add_argument("--html", help="Output HTML file path (defaults to stdout)")
    p_rp.set_defaults(func=cmd_report)

    p_sv = sub.add_parser("serve", help="Launch live local Review Workbench (accept, write your own, live-check, apply)")
    p_sv.add_argument("path", help="Manuscript path")
    p_sv.add_argument("--allow-compiled", action="store_true", help="Allow Apply to write into a generated file")
    p_sv.add_argument("--port", type=int, default=3132, help="Local port (default 3132)")
    p_sv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_sv.set_defaults(func=cmd_serve)

    p_ad = sub.add_parser("apply-decisions", help="Import decisions JSON exported from the offline HTML Workbench")
    p_ad.add_argument("path", help="Manuscript path")
    p_ad.add_argument("--allow-compiled", action="store_true", help="Allow writing into a generated file (full-manuscript.md, built chapters)")
    p_ad.add_argument("--input", required=True, help="Path to prose-review-decisions.json (or '-' for stdin)")
    p_ad.add_argument("--apply", action="store_true", help="Also patch accepted/custom rewrites into source files immediately")
    p_ad.add_argument("--no-backup", action="store_true")
    p_ad.set_defaults(func=cmd_apply_decisions)

    p_rl = sub.add_parser("rules", help="Inspect the deterministic Senior-Editor Rules Corpus (ED-01..ED-20)")
    p_rl.add_argument("--domain", choices=["universal", "fiction", "nonfiction"])
    p_rl.add_argument("--json", action="store_true")
    p_rl.set_defaults(func=cmd_rules)

    p_ro = sub.add_parser("review-one", help="Show ONE pending passage cleanly (ideal for step-by-step chat/CLI review)")
    p_ro.add_argument("path", help="Manuscript path")
    p_ro.add_argument("--index", type=int, default=0, help="0-based item index (default 0)")
    p_ro.add_argument("--filter", choices=["all", "suggested", "closer", "ai_tell", "cliche", "silly", "grammar", "echo"], default="suggested")
    p_ro.add_argument("--json", action="store_true")
    p_ro.set_defaults(func=cmd_review_one)

    p_dc = sub.add_parser("decide", help="Accept, replace with your own text, or keep ONE passage (optionally --apply immediately)")
    p_dc.add_argument("path", help="Manuscript path")
    p_dc.add_argument("--allow-compiled", action="store_true", help="Allow writing into a generated file (full-manuscript.md, built chapters)")
    p_dc.add_argument("--id", required=True, help="Paragraph ID (e.g. ch08:s02:p004)")
    p_dc.add_argument("--action", choices=["accept", "custom", "delete", "keep", "rule-voice"], required=True)
    p_dc.add_argument("--rule-id", help="For rule-voice: the rule to rule as author voice (default: the passage's flagged rules)")
    p_dc.add_argument("--why", help="For rule-voice: why this construction is the book's voice (recorded with the ruling)")
    p_dc.add_argument("--phrase", help="For rule-voice: phrase to exempt book-wide (default: the matched text; '*' = every match)")
    p_dc.add_argument("--text", help="Your custom rewrite text (required for --action custom)")
    p_dc.add_argument("--force", action="store_true", help="Approve even though the verification gate failed (requires --reason)")
    p_dc.add_argument("--reason", help="Why a gate failure is acceptable (recorded with the approval)")
    p_dc.add_argument("--apply", action="store_true", help="Write this single change straight into the manuscript file with backup")
    p_dc.add_argument("--no-backup", action="store_true")
    p_dc.set_defaults(func=cmd_decide)

    p_ed = sub.add_parser("edit", help="The full editor: rescan if needed, then show the ONE next step "
                                        "(develop -> line -> craft -> copy)")
    p_ed.add_argument("path", help="Manuscript path (a workspace root uses its active project)")
    p_ed.add_argument("--pass", dest="pass_", choices=["develop", "line", "craft", "copy"], help="only this pass")
    p_ed.add_argument("--skip", choices=["develop", "line", "craft", "copy"], help="skip a pass from now on")
    p_ed.add_argument("--unskip", choices=["develop", "line", "craft", "copy"])
    p_ed.add_argument("--profile", choices=["fiction", "nonfiction", "hybrid"], help="for a first scan")
    p_ed.add_argument("--format", choices=["md", "json"], default="md")
    p_ed.set_defaults(func=cmd_edit)

    p_dc2 = sub.add_parser("submit-devcards", help="Record developmental scene cards (quotes checked verbatim)")
    p_dc2.add_argument("path")
    p_dc2.add_argument("--input", required=True, help="cards JSON or '-'")
    p_dc2.set_defaults(func=cmd_submit_devcards)

    p_lt = sub.add_parser("letter", help="Write the editorial letter from the scene cards")
    p_lt.add_argument("path")
    p_lt.set_defaults(func=cmd_letter)

    p_ce = sub.add_parser("copyedit", help="Build the book's style sheet and pending copyedit fixes")
    p_ce.add_argument("path")
    p_ce.set_defaults(func=cmd_copyedit)

    p_cn = sub.add_parser("copyedit-name", help="Answer a style question: a name variant is a misspelling, or distinct")
    p_cn.add_argument("path")
    p_cn.add_argument("--variant", required=True)
    p_cn.add_argument("--as", dest="as_", required=True, help="the correct spelling, or 'distinct'")
    p_cn.set_defaults(func=cmd_copyedit_name)

    p_cd = sub.add_parser("copyedit-decide", help="Accept (applied now) or keep one copyedit fix")
    p_cd.add_argument("path")
    p_cd.add_argument("--id", required=True)
    p_cd.add_argument("--action", required=True, choices=["accept", "keep"])
    p_cd.add_argument("--all-like", action="store_true", help="every pending fix with the same before -> after")
    p_cd.add_argument("--expect", type=int, help="with --all-like: the instance count the author confirmed")
    p_cd.add_argument("--allow-compiled", action="store_true")
    p_cd.set_defaults(func=cmd_copyedit_decide)

    p_g4 = sub.add_parser("gate4-sample", help="Blind 30-passage author trial: sample, then mark F/V/U one passage at a time")
    p_g4.add_argument("path", help="Manuscript path")
    p_g4.add_argument("--count", type=int, default=30)
    p_g4.add_argument("--seed", type=int)
    p_g4.add_argument("--restart", action="store_true", help="discard a trial in progress")
    p_g4.add_argument("--interactive", action="store_true", help="author at a terminal: show each passage and read F/V/U")
    p_g4.add_argument("--show", type=int, help="print passage N (blind) and exit")
    p_g4.set_defaults(func=cmd_gate4_sample)

    p_g4m = sub.add_parser("gate4-mark", help="Record the AUTHOR's F/V/U for one trial passage (relayed from chat)")
    p_g4m.add_argument("path", help="Manuscript path")
    p_g4m.add_argument("--n", type=int, required=True)
    p_g4m.add_argument("--label", required=True, choices=["F", "V", "U", "f", "v", "u"])
    p_g4m.add_argument("--tag", help="the tag shown with the passage (required for a relayed label)")
    p_g4m.add_argument("--relayed-from-author", action="store_true",
                       help="required off a terminal: this label is the author's own answer, relayed verbatim")
    p_g4m.set_defaults(func=cmd_gate4_mark)

    p_g4r = sub.add_parser("gate4-report", help="Per-tier agreement, Cohen's kappa and Accept-Without-Edit for the trial")
    p_g4r.add_argument("path", help="Manuscript path")
    p_g4r.set_defaults(func=cmd_gate4_report)

    p_ni = sub.add_parser("install-nli", help="Download the pinned local NLI model (~255 MB) for the semantic fidelity layer")
    p_ni.add_argument("--status", action="store_true", help="Only report whether it is installed")
    p_ni.set_defaults(func=cmd_install_nli)

    p_ab = sub.add_parser("auto-batch", help="Optional: run next-batch via local Ollama or cloud API key")
    p_ab.add_argument("path", help="Manuscript path")
    p_ab.add_argument("--provider", choices=["ollama", "gemini", "openai", "anthropic"], required=True)
    p_ab.add_argument("--model", help="Override default model name for provider")
    p_ab.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama base URL")
    p_ab.add_argument("--scenes", type=int, default=1)
    p_ab.add_argument("--max-words", type=int, default=2000)
    p_ab.add_argument("--chapter", help="Filter to specific chapter ID")
    p_ab.set_defaults(func=cmd_auto_batch)

    return p


def _resolve_workspace_target(path: str) -> str:
    """A novel-workspace ROOT means its active project, resolved exactly as tools/_paths.py does
    (NOVEL_PROJECT, then tools/.active-project). If it cannot be resolved, refuse: scanning the
    whole workspace as one book would mix every book together."""
    import os

    root = Path(path).expanduser()
    marker = root / "tools" / ".active-project"
    if not root.is_dir() or not marker.is_file():
        return path
    override = (os.environ.get("NOVEL_PROJECT") or "").strip()
    name = override or marker.read_text(encoding="utf-8").strip()
    if override and Path(override).is_absolute():
        project = Path(override).resolve()
        ok = project.is_dir()
    else:
        project = (root / name).resolve()
        ok = bool(name) and project.is_dir() and project.is_relative_to(root.resolve())
    if not ok:
        raise SystemExit(
            f"Workspace root {root}: active project {name!r} does not resolve to a project directory "
            "(check tools/.active-project or NOVEL_PROJECT). Refusing to scan the whole workspace as one book."
        )
    print(f"Workspace root: using active project {project.name}", file=sys.stderr)
    return str(project)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "path", None):
        args.path = _resolve_workspace_target(args.path)
    try:
        return args.func(args)
    except SourceAmbiguityError as exc:
        print(f"SOURCE AMBIGUOUS: {exc}", file=sys.stderr)
        return 2
    except CompiledTargetError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
