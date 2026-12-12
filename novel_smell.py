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
import sys
from pathlib import Path
from typing import Any

from smell_engine.editorial_corpus import load_editorial_corpus
from smell_engine.html_report import _build_workbench_payload, render_html_report
from smell_engine.parser import parse_manuscript
from smell_engine.profiles import load_profile
from smell_engine.providers import run_provider_batch
from smell_engine.queue_builder import build_next_batch, calibrate_voice, format_batch_markdown
from smell_engine.server import serve_workbench
from smell_engine.state import ProjectState, utc_now_iso
from smell_engine.static_analyzer import analyze_manuscript
from smell_engine.verifier import (
    apply_verified_rewrites,
    generate_unified_diff,
    import_workbench_decisions,
    record_audits,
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
    manuscript = parse_manuscript(args.path)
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
    for rw in rewrites.values():
        st = rw.get("status", "unknown")
        rw_counts[st] = rw_counts.get(st, 0) + 1

    payload = {
        "profile": scan["profile"],
        "state_dir": str(state.dir),
        "current": scan["summary"],
        "baseline": baseline["summary"] if baseline else None,
        "queue_statuses": counts,
        "audited_paragraphs": len(audits),
        "rewrite_statuses": rw_counts,
        "voice_calibrated": state.voice_bible_path.exists(),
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
    print(f"  LLM audits:      {len(audits)} paragraph(s)")
    print(f"  Rewrites:        {rw_counts or 'none'}")
    print(f"  Voice Bible:     {'calibrated' if state.voice_bible_path.exists() else 'not calibrated yet'}")
    return 0


def cmd_next_batch(args: argparse.Namespace) -> int:
    manuscript = parse_manuscript(args.path)
    state = ProjectState(args.path)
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
    return 0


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
    print(json.dumps(res, indent=2))
    return 0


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
    serve_workbench(args.path, port=args.port, host=args.host)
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
        res = apply_verified_rewrites(state, manuscript, dry_run=False, backup=not args.no_backup)
        if res["paragraphs_applied"] > 0:
            ms_after = parse_manuscript(args.path)
            new_report = analyze_manuscript(ms_after, profile)
            state.save_scan(new_report)
            res["density_after"] = new_report["summary"]["lexical_density"]
        out["applied"] = res
    print(json.dumps(out, indent=2))
    return 0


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

    print("\nORIGINAL:")
    print(f"  {it['original_text']}")

    if it["suggested_text"]:
        print("\nSUGGESTED REWRITE:")
        print(f"  {it['suggested_text']}")
        if it["suggested_rationale"]:
            rules_str = f" (Rules: {', '.join(it['rules_applied'])})" if it.get("rules_applied") else ""
            print(f"\nWHY: {it['suggested_rationale']}{rules_str}")
    else:
        print("\nSUGGESTED REWRITE: (none generated yet — ask your LLM session to draft one, or provide your own)")

    print(
        f"\nNEXT: Accept (`decide --id {it['id']} --action accept --apply`), "
        f"Edit (`--action custom --text \"...\" --apply`), or Keep (`--action keep`)."
    )
    return 0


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

    if args.action == "keep":
        entry = rewrites.get(args.id, {})
        entry.update({
            "paragraph_id": args.id,
            "scene_id": para.scene_id,
            "file_path": para.file_path,
            "original_hash": para.content_hash,
            "original_text": para.text,
            "status": "dismissed",
            "updated_at": utc_now_iso(),
        })
        rewrites[args.id] = entry
        state.save_rewrites(rewrites)
        print(json.dumps({"paragraph_id": args.id, "status": "dismissed"}, indent=2))
        return 0

    if args.action == "delete":
        proposed = ""
        allow_del = True
        source = "user"
        rationale = "Author deleted paragraph"
        rules_applied = ["ED-08"]
    elif args.action == "accept":
        existing = rewrites.get(args.id)
        if not existing or (not existing.get("proposed_text") and not existing.get("allow_delete")):
            print(f"No suggested rewrite found for {args.id}. Use --action custom --text ...", file=sys.stderr)
            return 1
        proposed = existing["proposed_text"]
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

    ver = verify_rewrite(
        para,
        proposed,
        profile,
        scan,
        voice_bible=state.load_voice_bible(),
        manuscript=manuscript,
        allow_delete=allow_del,
        allow_new_facts=(args.action == "custom"),
    )
    rewrites[args.id] = {
        "paragraph_id": args.id,
        "scene_id": para.scene_id,
        "file_path": para.file_path,
        "original_hash": para.content_hash,
        "original_text": para.text,
        "proposed_text": proposed,
        "allow_delete": allow_del,
        "rationale": rationale,
        "rules_applied": rules_applied,
        "source": source,
        "verification": ver,
        "status": "verified",
        "submitted_at": utc_now_iso(),
    }
    state.save_rewrites(rewrites)

    out: dict[str, Any] = {"paragraph_id": args.id, "action": args.action, "verification": ver}
    if args.apply:
        res = apply_verified_rewrites(
            state,
            manuscript,
            dry_run=False,
            backup=not args.no_backup,
            only_paragraph_ids={args.id},
        )
        if res["paragraphs_applied"] > 0:
            ms_after = parse_manuscript(args.path)
            new_report = analyze_manuscript(ms_after, profile)
            state.save_scan(new_report)
        out["applied"] = res
    print(json.dumps(out, indent=2))
    return 0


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
    p_nb.add_argument("--mode", choices=["audit", "rewrite", "both"], default="both")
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

    p_df = sub.add_parser("diff", help="Show unified diff of verified unapplied rewrites")
    p_df.add_argument("path", help="Manuscript path")
    p_df.add_argument("--ids", help="Optional comma-separated paragraph IDs to include")
    p_df.set_defaults(func=cmd_diff)

    p_ap = sub.add_parser("apply", help="Atomically patch verified rewrites into source files and re-scan")
    p_ap.add_argument("path", help="Manuscript path")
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
    p_sv.add_argument("--port", type=int, default=3132, help="Local port (default 3132)")
    p_sv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_sv.set_defaults(func=cmd_serve)

    p_ad = sub.add_parser("apply-decisions", help="Import decisions JSON exported from the offline HTML Workbench")
    p_ad.add_argument("path", help="Manuscript path")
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
    p_dc.add_argument("--id", required=True, help="Paragraph ID (e.g. ch08:s02:p004)")
    p_dc.add_argument("--action", choices=["accept", "custom", "delete", "keep"], required=True)
    p_dc.add_argument("--text", help="Your custom rewrite text (required for --action custom)")
    p_dc.add_argument("--apply", action="store_true", help="Write this single change straight into the manuscript file with backup")
    p_dc.add_argument("--no-backup", action="store_true")
    p_dc.set_defaults(func=cmd_decide)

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


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
