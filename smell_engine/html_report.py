"""Interactive, human-friendly Review Workbench HTML for novel-scale manuscripts.

Works in TWO seamless modes from one self-contained template (zero external CDNs):
  1. Offline HTML file (`novel_smell.py report --html out.html`):
     - Browse flagged passages side-by-side (Original vs Suggested Rewrite / Write Your Own)
     - Filter by AI-ness, Cliché, Silly/Awkward, Echoes, Chapter, or Has Suggested Rewrite
     - Accept, write your own rewrite, or dismiss; auto-saves in localStorage
     - Click "Download My Edits (.json)" to feed into `novel_smell.py apply-decisions`
  2. Live Local Server (`novel_smell.py serve <manuscript>`):
     - Same UI, plus live Python verification as you edit ("Check My Rewrite")
     - Decisions save directly to `.ai-smell/` and "Apply Approved Changes" patches safely
"""
from __future__ import annotations

import html as htmllib
import json
from datetime import date
from pathlib import Path
from typing import Any

from .state import anchor_matches, anchors_from_rows, stored_anchor
from .parser import Manuscript


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside a <script> tag."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def _plain_health_verdict(summary: dict[str, Any]) -> tuple[str, str, str]:
    """Return (label, tone_class, plain_english_explanation)."""
    density = summary.get("lexical_density", 0.0)
    cliches = summary.get("cliches", 0)
    silly = summary.get("silly_constructions", 0)
    echoes = summary.get("cross_chapter_phrase_echoes", 0) + summary.get("cross_chapter_word_echoes", 0)
    ai_tells = summary.get("ai_tells", 0)

    if density >= 7.5:
        return (
            "Heavy AI-ness",
            "tone-red",
            f"Strong AI prose signals ({density}/1000 words): {ai_tells} AI tells, {cliches} clichés, {silly} awkward/silly constructions, and {echoes} repeated cross-chapter echoes.",
        )
    if density >= 2.5 or ai_tells >= 25 or silly >= 15 or echoes >= 12:
        return (
            "Needs Polish",
            "tone-amber",
            f"Clean on crude clichés, but recurring prose habits stand out: {ai_tells} AI tells, {cliches} clichés, {silly} tautologies/silly constructions, and {echoes} cross-chapter echoes.",
        )
    return (
        "Mostly Clean",
        "tone-green",
        f"Low surface AI density ({density}/1000 words) with {ai_tells} AI tells, {cliches} clichés, and {silly} awkward constructions to spot-check.",
    )


def _build_workbench_payload(
    manuscript: Manuscript,
    scan_report: dict[str, Any],
    audits: dict[str, Any] | None = None,
    rewrites: dict[str, Any] | None = None,
    baseline: dict[str, Any] | None = None,
    live_mode: bool = False,
    api_token: str = "",
) -> dict[str, Any]:
    audits = audits or {}
    rewrites = rewrites or {}
    para_reports = scan_report["paragraphs"]
    ch_title_map = {ch.id: ch.title for ch in manuscript.chapters}
    sc_title_map = {sc.id: sc.title for sc in manuscript.scenes}

    anchors = anchors_from_rows([(q.id, q.file_path, q.char_start, q.content_hash) for q in manuscript.paragraphs])
    items: list[dict[str, Any]] = []
    for p in manuscript.paragraphs:
        pr = para_reports.get(p.id, {})
        findings = pr.get("findings", [])
        notes = pr.get("structural_notes", [])
        echo_hits = pr.get("echo_hits", [])
        audit_issues = audits.get(p.id, {}).get("issues", [])
        rw = rewrites.get(p.id)

        score = pr.get("priority_score", 0)
        has_anything = bool(findings or echo_hits or audit_issues or rw or score >= 12)
        if not has_anything:
            continue

    # Build plain-English categories for easy filtering
        cats: list[str] = []
        if any(f.get("category", "ai_tell") == "ai_tell" for f in findings) or audit_issues:
            cats.append("ai_tell")
        if any(f.get("category") == "closer" for f in findings):
            cats.append("closer")
        if any(f.get("category") == "cliche" for f in findings):
            cats.append("cliche")
        if any(f.get("category") == "silly" for f in findings):
            cats.append("silly")
        if any(f.get("category") == "grammar" for f in findings):
            cats.append("grammar")
        if echo_hits:
            cats.append("echo")
        if notes and not cats:
            cats.append("rhythm")

        # Initial decision state from stored rewrites
        decision = "pending"
        user_text = ""
        suggested_text = ""
        rationale = ""
        rw_status = ""
        gate_failures: list[str] = []
        if rw:
            rw_status = rw.get("status", "")
            suggested_text = rw.get("proposed_text", "")
            rationale = rw.get("rationale", "")
            if rw_status != "applied" and (
                (rw.get("original_hash") and rw.get("original_hash") != p.content_hash)
                or not anchor_matches(rw, anchors.get(p.id))
            ):
                # Stale record (paragraph text changed since it was written): never surface it.
                rw = None
                rw_status = ""
                suggested_text = ""
                rationale = ""
            elif rw_status == "applied":
                decision = "applied"
                user_text = suggested_text
            elif rw_status == "approved":
                decision = "custom" if rw.get("source") == "user" else "accepted"
                user_text = suggested_text
            elif rw_status == "dismissed":
                decision = "dismissed"
            if rw is not None and rw_status == "needs_revision":
                gate_failures = rw.get("verification", {}).get("hard_failures", [])

        items.append({
            "id": p.id,
            "chapter_id": p.chapter_id,
            "chapter_title": ch_title_map.get(p.chapter_id, p.chapter_id),
            "scene_id": p.scene_id,
            "scene_title": sc_title_map.get(p.scene_id, ""),
            "line_start": p.line_start,
            "line_end": p.line_end,
            "word_count": p.word_count,
            "content_hash": p.content_hash,
            "anchor": stored_anchor(anchors.get(p.id)),
            "priority": score + (20 if audit_issues else 0) + (15 if suggested_text else 0),
            "raw_priority": score,
            "categories": cats,
            "original_text": p.text,
            "findings": [
                {
                    "category": f.get("category", "ai_tell"),
                    "severity": f["severity"],
                    "name": f["rule_name"],
                    "start": f["start"],
                    "end": f["end"],
                    "match": f["match"],
                    "why": f["message"],
                }
                for f in findings
            ],
            "structural_notes": [
                {"code": n["code"], "label": n["label"], "detail": n["detail"]} for n in notes
            ],
            "echo_hits": echo_hits,
            "llm_notes": [
                {
                    "category": a.get("category", "craft"),
                    "severity": a.get("severity", "medium"),
                    "quote": a.get("quote", ""),
                    "explanation": a.get("explanation", ""),
                }
                for a in audit_issues
            ],
            "suggested_text": suggested_text,
            "suggested_rationale": rationale,
            "rules_applied": rw.get("rules_applied", []) if rw else [],
            "rw_status": rw_status,
            "gate_failures": gate_failures,
            "triage_action": (rw or {}).get("action", "") if rw_status in {"verified", "needs_revision", "suggest_keep"} else "",
            "new_nouns": ((rw or {}).get("verification") or {}).get("new_nouns", []),
            "changed_sentences": ((rw or {}).get("verification") or {}).get("changed_sentences", []),
            "decision": decision,
            "user_text": user_text,
        })

    # Sort: passages with suggested rewrites or high severity/priority first
    items.sort(key=lambda x: (-int(bool(x["suggested_text"])), -x["priority"], x["line_start"]))

    # Per-chapter breakdown for Chapter Overview tab
    ch_stats: list[dict[str, Any]] = []
    for ch in scan_report["chapters"]:
        cid = ch["chapter_id"]
        ch_paras = [pr for pr in para_reports.values() if pr["chapter_id"] == cid]
        ch_stats.append({
            "chapter_id": cid,
            "title": ch["title"],
            "word_count": ch["word_count"],
            "lexical_density": ch["lexical_density"],
            "em_dash_per_1000w": ch["em_dash_per_1000w"],
            "tricolon_per_1000w": ch["tricolon_per_1000w"],
            "ai_tells": sum(r["metrics"].get("ai_tells", 0) for r in ch_paras),
            "closers": sum(r["metrics"].get("chapter_closers", 0) for r in ch_paras),
            "cliches": sum(r["metrics"].get("cliches", 0) for r in ch_paras),
            "silly": sum(r["metrics"].get("silly", 0) for r in ch_paras),
            "grammar": sum(r["metrics"].get("grammar_craft", 0) for r in ch_paras),
            "flagged_count": sum(1 for it in items if it["chapter_id"] == cid),
            "suggested_count": sum(1 for it in items if it["chapter_id"] == cid and it["suggested_text"]),
        })

    label, tone, explanation = _plain_health_verdict(scan_report["summary"])
    manuscript_name = Path(manuscript.root_path).name
    if manuscript_name == "full-manuscript.md":
        manuscript_name = Path(manuscript.root_path).parent.name + " / full-manuscript.md"

    return {
        "live_mode": live_mode,
        # Per-process secret for the local live server's write endpoints; never in offline files.
        "api_token": api_token if live_mode else "",
        "generated_date": date.today().strftime("%b %-d, %Y"),
        "manuscript_name": manuscript_name,
        "manuscript_root": manuscript.root_path,
        "profile": scan_report["profile"],
        "verdict": {"label": label, "tone": tone, "explanation": explanation},
        "summary": scan_report["summary"],
        "baseline": baseline["summary"] if (baseline and baseline.get("summary")) else None,
        "macro_warnings": scan_report.get("macro_warnings", []),
        "echoes": scan_report.get("cross_chapter_echoes", {"phrases": [], "words": []}),
        "chapters": ch_stats,
        "items": items,
    }


def render_html_report(
    manuscript: Manuscript,
    scan_report: dict[str, Any],
    audits: dict[str, Any] | None = None,
    rewrites: dict[str, Any] | None = None,
    baseline: dict[str, Any] | None = None,
    live_mode: bool = False,
    api_token: str = "",
) -> str:
    """Render the intuitive, interactive Review Workbench HTML."""
    payload = _build_workbench_payload(
        manuscript,
        scan_report,
        audits=audits,
        rewrites=rewrites,
        baseline=baseline,
        live_mode=live_mode,
        api_token=api_token,
    )
    data_js = _safe_json_for_script(payload)
    title = htmllib.escape(f"Prose Review Workbench — {payload['manuscript_name']}")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f6f7fb; --surface: #ffffff; --surface2: #f1f5f9; --fg: #0f172a; --muted: #64748b; --border: #e2e8f0;
  --accent: #4f46e5; --accent-fg: #ffffff;
  --ai-bg: #fee2e2; --ai-fg: #991b1b; --ai-bd: #ef4444;
  --closer-bg: #fce7f3; --closer-fg: #9d174d; --closer-bd: #ec4899;
  --cliche-bg: #ffedd5; --cliche-fg: #9a3412; --cliche-bd: #f97316;
  --silly-bg: #f3e8ff; --silly-fg: #6b21a8; --silly-bd: #a855f7;
  --gram-bg: #ccfbf1; --gram-fg: #115e59; --gram-bd: #14b8a6;
  --echo-bg: #e0f2fe; --echo-fg: #075985; --echo-bd: #0ea5e9;
  --ok-bg: #dcfce7; --ok-fg: #166534; --ok-bd: #22c55e;
  --del-bg: #fee2e2; --del-fg: #991b1b; --ins-bg: #dcfce7; --ins-fg: #166534;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120; --surface: #151e32; --surface2: #1e293b; --fg: #f1f5f9; --muted: #94a3b8; --border: #2c3a52;
    --accent: #6366f1; --accent-fg: #ffffff;
    --ai-bg: #450a0a; --ai-fg: #fecaca; --ai-bd: #f87171;
    --closer-bg: #500724; --closer-fg: #fbcfe8; --closer-bd: #f472b6;
    --cliche-bg: #431407; --cliche-fg: #fed7aa; --cliche-bd: #fb923c;
    --silly-bg: #3b0764; --silly-fg: #e9d5ff; --silly-bd: #c084fc;
    --gram-bg: #134e4a; --gram-fg: #99f6e4; --gram-bd: #2dd4bf;
    --echo-bg: #082f49; --echo-fg: #bae6fd; --echo-bd: #38bdf8;
    --ok-bg: #052e16; --ok-fg: #bbf7d0; --ok-bd: #4ade80;
    --del-bg: #450a0a; --del-fg: #fca5a5; --ins-bg: #052e16; --ins-fg: #86efac;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); line-height: 1.55; }}
.topbar {{ position: sticky; top: 0; z-index: 30; background: var(--surface); border-bottom: 1px solid var(--border); padding: .85rem 1.5rem; display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }}
.brand h1 {{ margin: 0; font-size: 1.08rem; font-weight: 700; display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; }}
.brand .sub {{ font-size: .8rem; color: var(--muted); }}
.verdict-pill {{ font-size: .72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; text-transform: uppercase; letter-spacing: .04em; }}
.tone-green {{ background: var(--ok-bg); color: var(--ok-fg); }}
.tone-amber {{ background: var(--cliche-bg); color: var(--cliche-fg); }}
.tone-red {{ background: var(--ai-bg); color: var(--ai-fg); }}
.top-actions {{ display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }}
.progress-pill {{ font-size: .8rem; color: var(--muted); background: var(--surface2); padding: .35rem .75rem; border-radius: 999px; }}
.btn {{ font: inherit; font-size: .83rem; font-weight: 600; padding: .45rem .9rem; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); color: var(--fg); cursor: pointer; transition: opacity .12s, transform .06s; }}
.btn:hover {{ opacity: .92; }}
.btn:active {{ transform: translateY(1px); }}
.btn:disabled {{ opacity: .45; cursor: not-allowed; }}
.btn-primary {{ background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }}
.btn-accept {{ background: #16a34a; color: #fff; border-color: #16a34a; }}
.btn-save {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.btn-ghost {{ background: transparent; color: var(--muted); }}
.container {{ max-width: 1220px; margin: 0 auto; padding: 1.25rem 1.5rem 4rem; }}
.summary-banner {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 1.15rem; }}
.summary-banner p {{ margin: 0 0 .85rem; font-size: .92rem; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; }}
.kpi {{ background: var(--surface2); border-radius: 9px; padding: .7rem .9rem; cursor: pointer; border: 1px solid transparent; transition: border-color .15s; }}
.kpi:hover {{ border-color: var(--accent); }}
.kpi .label {{ font-size: .74rem; color: var(--muted); font-weight: 600; }}
.kpi .val {{ font-size: 1.35rem; font-weight: 800; margin-top: 2px; }}
.kpi .hint {{ font-size: .72rem; color: var(--muted); }}
.tabs {{ display: flex; gap: .35rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem; }}
.tab {{ font: inherit; font-size: .88rem; font-weight: 600; padding: .6rem 1.05rem; border: none; background: transparent; color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; }}
.tab[aria-selected="true"] {{ color: var(--accent); border-bottom-color: var(--accent); }}
.panel {{ display: none; }}
.panel.active {{ display: block; }}
.filters {{ display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-bottom: 1rem; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: .7rem .9rem; }}
.chip {{ font: inherit; font-size: .8rem; font-weight: 600; padding: .3rem .72rem; border-radius: 999px; border: 1px solid var(--border); background: var(--surface2); color: var(--fg); cursor: pointer; }}
.chip.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.filters select, .filters input {{ font: inherit; font-size: .82rem; padding: .35rem .65rem; border-radius: 7px; border: 1px solid var(--border); background: var(--surface); color: var(--fg); }}
.filters input {{ flex: 1; min-width: 170px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .9rem; font-size: .78rem; color: var(--muted); margin-bottom: .9rem; align-items: center; }}
.swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: -1px; margin-right: 4px; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; margin-bottom: 1rem; overflow: hidden; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
.card.decided-accepted, .card.decided-custom, .card.decided-applied {{ border-left: 4px solid var(--ok-bd); }}
.card.decided-dismissed {{ opacity: .62; }}
.card-head {{ display: flex; justify-content: space-between; align-items: center; gap: .75rem; flex-wrap: wrap; padding: .75rem 1.1rem; background: var(--surface2); border-bottom: 1px solid var(--border); }}
.loc {{ font-weight: 700; font-size: .9rem; }}
.loc span {{ font-weight: 400; color: var(--muted); font-size: .8rem; margin-left: .4rem; }}
.tags {{ display: flex; gap: .35rem; flex-wrap: wrap; align-items: center; }}
.tag {{ font-size: .7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
.tag-ai {{ background: var(--ai-bg); color: var(--ai-fg); }}
.tag-closer {{ background: var(--closer-bg); color: var(--closer-fg); }}
.tag-cliche {{ background: var(--cliche-bg); color: var(--cliche-fg); }}
.tag-silly {{ background: var(--silly-bg); color: var(--silly-fg); }}
.tag-gram {{ background: var(--gram-bg); color: var(--gram-fg); }}
.tag-echo {{ background: var(--echo-bg); color: var(--echo-fg); }}
.tag-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.done-banner {{ display: flex; align-items: center; justify-content: space-between; gap: .75rem; flex-wrap: wrap; padding: .65rem 1.1rem; background: var(--ok-bg); color: var(--ok-fg); font-size: .85rem; font-weight: 600; }}
.done-banner.dismissed {{ background: var(--surface2); color: var(--muted); }}
.done-preview {{ font-family: Georgia, serif; font-weight: 400; font-size: .86rem; opacity: .9; max-width: 640px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.staged-bar {{ display: none; background: var(--ok-bg); color: var(--ok-fg); border-bottom: 1px solid var(--ok-bd); padding: .55rem 1.5rem; font-size: .84rem; font-weight: 600; text-align: center; }}
.staged-bar.show {{ display: block; }}
.prog-wrap {{ display: flex; align-items: center; gap: .5rem; }}
.prog-track {{ width: 96px; height: 8px; background: var(--surface2); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }}
.prog-fill {{ height: 100%; background: #16a34a; width: 0%; transition: width .2s; }}
.btn-ready {{ background: #16a34a; color: #fff; border-color: #16a34a; }}
.focus-bar {{ display: flex; justify-content: space-between; align-items: center; gap: .75rem; flex-wrap: wrap; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: .6rem 1rem; margin-bottom: .9rem; }}
.focus-pos {{ font-size: .9rem; font-weight: 700; }}
.focus-hint {{ font-size: .76rem; color: var(--muted); }}
.view-toggle {{ display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
.view-toggle button {{ font: inherit; font-size: .78rem; font-weight: 600; padding: .32rem .72rem; border: none; background: var(--surface2); color: var(--muted); cursor: pointer; }}
.view-toggle button.active {{ background: var(--accent); color: #fff; }}
mark.hl-closer {{ background: var(--closer-bg); color: var(--closer-fg); border-bottom: 2px solid var(--closer-bd); }}
mark.hl-gram {{ background: var(--gram-bg); color: var(--gram-fg); border-bottom: 2px solid var(--gram-bd); }}
.bar-closer {{ background: var(--closer-bd); }}
.bar-gram {{ background: var(--gram-bd); }}
.card-body {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; }}
@media (max-width: 860px) {{ .card-body {{ grid-template-columns: 1fr; }} }}
.col {{ padding: 1rem 1.15rem; }}
.col-orig {{ border-right: 1px solid var(--border); }}
@media (max-width: 860px) {{ .col-orig {{ border-right: none; border-bottom: 1px solid var(--border); }} }}
.col-title {{ font-size: .72rem; font-weight: 800; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-bottom: .55rem; display: flex; justify-content: space-between; align-items: center; }}
.prose {{ font-family: Georgia, "Times New Roman", serif; font-size: 1rem; line-height: 1.72; white-space: pre-wrap; margin-bottom: .85rem; }}
mark {{ padding: 1px 3px; border-radius: 3px; cursor: help; }}
mark.hl-ai {{ background: var(--ai-bg); color: var(--ai-fg); border-bottom: 2px solid var(--ai-bd); }}
mark.hl-cliche {{ background: var(--cliche-bg); color: var(--cliche-fg); border-bottom: 2px solid var(--cliche-bd); }}
mark.hl-silly {{ background: var(--silly-bg); color: var(--silly-fg); border-bottom: 2px solid var(--silly-bd); }}
.reasons {{ margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: .4rem; }}
.reasons li {{ font-size: .82rem; background: var(--surface2); padding: .45rem .65rem; border-radius: 7px; }}
.reasons .r-badge {{ font-size: .68rem; font-weight: 700; text-transform: uppercase; padding: 1px 6px; border-radius: 4px; margin-right: .35rem; }}
.diff-view {{ font-family: Georgia, "Times New Roman", serif; font-size: .98rem; line-height: 1.7; background: var(--surface2); padding: .75rem .9rem; border-radius: 8px; margin-bottom: .7rem; white-space: pre-wrap; }}
.diff-del {{ background: var(--del-bg); color: var(--del-fg); text-decoration: line-through; padding: 0 2px; border-radius: 3px; }}
.diff-ins {{ background: var(--ins-bg); color: var(--ins-fg); padding: 0 2px; border-radius: 3px; }}
textarea.editor {{ width: 100%; min-height: 135px; font-family: Georgia, "Times New Roman", serif; font-size: .98rem; line-height: 1.65; padding: .7rem .85rem; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); color: var(--fg); resize: vertical; }}
textarea.editor:focus {{ outline: 2px solid var(--accent); border-color: transparent; }}
.rationale {{ font-size: .8rem; color: var(--muted); margin: .45rem 0 .7rem; font-style: italic; }}
.check-box {{ font-size: .8rem; padding: .45rem .7rem; border-radius: 7px; margin: .5rem 0 .75rem; display: none; }}
.check-box.show {{ display: block; }}
.check-box.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.check-box.warn {{ background: var(--cliche-bg); color: var(--cliche-fg); }}
.check-box.fail {{ background: var(--ai-bg); color: var(--ai-fg); }}
.card-actions {{ display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-top: .5rem; }}
.mode-link {{ font-size: .75rem; color: var(--accent); background: none; border: none; cursor: pointer; font-weight: 600; padding: 0; }}
.empty {{ text-align: center; padding: 2.5rem 1rem; color: var(--muted); background: var(--surface); border: 1px dashed var(--border); border-radius: 12px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
.pcard {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.15rem; }}
.pcard h3 {{ margin: 0 0 .35rem; font-size: .95rem; }}
.pcard .hint {{ font-size: .8rem; color: var(--muted); margin: 0 0 .75rem; }}
.echo-item {{ display: flex; justify-content: space-between; align-items: center; padding: .45rem .6rem; border-radius: 7px; cursor: pointer; border-bottom: 1px solid var(--border); font-size: .86rem; }}
.echo-item:hover {{ background: var(--surface2); }}
.echo-phrase {{ font-weight: 600; }}
.echo-meta {{ font-size: .76rem; color: var(--muted); }}
.ch-row {{ display: grid; grid-template-columns: 230px 1fr 220px; gap: .75rem; align-items: center; padding: .6rem .8rem; background: var(--surface); border: 1px solid var(--border); border-radius: 9px; margin-bottom: .5rem; cursor: pointer; }}
.ch-row:hover {{ border-color: var(--accent); }}
@media (max-width: 720px) {{ .ch-row {{ grid-template-columns: 1fr; }} }}
.bar-track {{ height: 12px; background: var(--surface2); border-radius: 999px; overflow: hidden; display: flex; }}
.bar-ai {{ background: var(--ai-bd); }}
.bar-cliche {{ background: var(--cliche-bd); }}
.bar-silly {{ background: var(--silly-bd); }}
.toast {{ position: fixed; bottom: 1.25rem; right: 1.25rem; background: #0f172a; color: #f8fafc; padding: .7rem 1rem; border-radius: 9px; font-size: .85rem; box-shadow: 0 8px 24px rgba(0,0,0,.25); opacity: 0; pointer-events: none; transition: opacity .2s; z-index: 50; }}
.toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1><span id="msName"></span> <span id="verdictPill" class="verdict-pill"></span></h1>
    <div class="sub" id="msSub"></div>
  </div>
  <div class="top-actions">
    <div class="prog-wrap">
      <div class="prog-track" aria-hidden="true"><div class="prog-fill" id="progFill"></div></div>
      <span class="progress-pill" id="progressPill">0 edits ready</span>
    </div>
    <button class="btn" id="btnExport" type="button">Download My Edits (.json)</button>
    <button class="btn btn-primary" id="btnApplyLive" type="button" style="display:none">Apply Approved Changes to File</button>
  </div>
</header>
<div class="staged-bar" id="stagedBar"></div>

<main class="container">
  <section class="summary-banner">
    <p id="verdictExplain"></p>
    <div class="kpis" id="kpiStrip"></div>
  </section>

  <nav class="tabs" role="tablist">
    <button class="tab" role="tab" aria-selected="true" data-tab="review">1. Review &amp; Rewrite</button>
    <button class="tab" role="tab" aria-selected="false" data-tab="patterns">2. Book-Wide Patterns &amp; Echoes</button>
    <button class="tab" role="tab" aria-selected="false" data-tab="chapters">3. Chapter Map</button>
  </nav>

  <section id="tab-review" class="panel active">
    <div class="filters">
      <button class="chip active" data-filter="all" type="button">All Flagged</button>
      <button class="chip" data-filter="suggested" type="button">Has Suggested Rewrite</button>
      <button class="chip" data-filter="closer" type="button">Chapter Endings</button>
      <button class="chip" data-filter="ai_tell" type="button">AI-ness</button>
      <button class="chip" data-filter="cliche" type="button">Clichés</button>
      <button class="chip" data-filter="silly" type="button">Silly / Awkward</button>
      <button class="chip" data-filter="grammar" type="button">Grammar &amp; Craft</button>
      <button class="chip" data-filter="echo" type="button">Repeated Echoes</button>
      <select id="chapterSelect" aria-label="Filter by chapter"><option value="">All Chapters</option></select>
      <input id="searchInput" type="search" placeholder="Search text or phrase...">
      <label style="font-size:.8rem;display:flex;align-items:center;gap:.35rem;cursor:pointer;white-space:nowrap"><input id="hideDoneToggle" type="checkbox"> Hide Done</label>
    </div>

    <div class="legend">
      <strong>Highlight key:</strong>
      <span><i class="swatch" style="background:var(--ai-bd)"></i>AI-ness tell</span>
      <span><i class="swatch" style="background:var(--closer-bd)"></i>Clean/machine-like chapter ending</span>
      <span><i class="swatch" style="background:var(--cliche-bd)"></i>Cliché / dead metaphor</span>
      <span><i class="swatch" style="background:var(--silly-bd)"></i>Silly / tautology / awkward repeat</span>
      <span><i class="swatch" style="background:var(--gram-bd)"></i>Grammar &amp; line-edit craft</span>
      <span style="margin-left:auto" id="matchCount"></span>
    </div>

    <div class="focus-bar" id="focusBar">
      <div style="display:flex;align-items:center;gap:.65rem;flex-wrap:wrap">
        <div class="view-toggle" role="group" aria-label="View mode">
          <button id="btnViewOne" class="active" type="button">One at a Time</button>
          <button id="btnViewList" type="button">List View</button>
        </div>
        <span class="focus-pos" id="focusPos">Passage 1 of 1</span>
      </div>
      <div style="display:flex;align-items:center;gap:.5rem" id="focusNav">
        <span class="focus-hint">Keys: &larr;/&rarr; step</span>
        <button class="btn" id="btnPrev" type="button">&larr; Previous</button>
        <button class="btn btn-primary" id="btnNext" type="button">Next &rarr;</button>
      </div>
    </div>

    <div id="cardsRoot"></div>
    <div style="text-align:center;margin-top:1rem">
      <button class="btn" id="btnMore" type="button" style="display:none">Show 25 More Passages</button>
    </div>
  </section>

  <section id="tab-patterns" class="panel">
    <div class="grid2" id="patternsRoot"></div>
  </section>

  <section id="tab-chapters" class="panel">
    <p style="font-size:.86rem;color:var(--muted);margin-top:0">Click any chapter to filter the Review Queue to that chapter.</p>
    <div id="chaptersRoot"></div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
const DATA = {data_js};
const STORAGE_KEY = 'ai_smell_workbench_v1_' + DATA.manuscript_root;

let state = {{
  filter: 'all',
  chapter: '',
  search: '',
  hideDone: false,
  viewMode: 'one', // 'one' | 'list'
  focusIndex: 0,
  limit: 25,
  decisions: {{}}, // id -> {{ action: 'accepted'|'custom'|'dismissed', text: '...' }}
  expandedDone: {{}}, // id -> bool (when user clicks "Expand / Edit" on a Done card)
  diffView: {{}},  // id -> bool
}};

// Restore any unsaved offline edits from localStorage. In live mode the server is the
// only source of truth, so stale browser state can never mask what Apply would write.
if (!DATA.live_mode) {{
  try {{
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');
    if (saved && typeof saved === 'object') {{
      // Keep a saved decision only if it was made against this paragraph's current text.
      const hashes = {{}};
      const anchors = {{}};
      for (const it of DATA.items) {{ hashes[it.id] = it.content_hash; anchors[it.id] = it; }}
      for (const [id, d] of Object.entries(saved)) {{
        if (d && d.hash && hashes[id] && d.hash === hashes[id] && anchorOk(d, anchors[id])) state.decisions[id] = d;
      }}
    }}
  }} catch (e) {{}}
}}

// Seed from persisted server/file rewrites if user hasn't overridden locally
for (const it of DATA.items) {{
  if (!state.decisions[it.id]) {{
    if (it.decision === 'custom') state.decisions[it.id] = {{ action: 'custom', text: it.user_text }};
    else if (it.decision === 'accepted') state.decisions[it.id] = {{ action: 'accepted', text: it.user_text }};
    else if (it.decision === 'dismissed') state.decisions[it.id] = {{ action: 'dismissed', text: '' }};
    else if (it.decision === 'applied') state.decisions[it.id] = {{ action: 'applied', text: it.user_text }};
  }}
  if (it.suggested_text) state.diffView[it.id] = true;
}}

// Decisions made on this page are bound to the text they were made against.
function stampHashes() {{
  for (const [id, d] of Object.entries(state.decisions)) {{
    if (d && !d.hash) {{
      const it = DATA.items.find(x => x.id === id);
      if (it) {{ d.hash = it.content_hash; d.anchor = it.anchor; }}
    }}
  }}
}}

function persistLocal() {{
  stampHashes();
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state.decisions)); }} catch (e) {{}}
}}

let toastTimer = null;
function toast(msg, ms) {{
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  // One timer at a time: an earlier short toast must not hide a later long notice.
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), ms || 2600);
}}

// Same rule as the server's anchor_matches: text unique then and now needs no position
// proof; text repeated then or now must match the exact file state and index.
function anchorOk(d, it) {{
  const s = d.anchor, c = it.anchor;
  const curDup = !!(c && c.dup);
  if (!s) return !curDup;
  if (c && s.file && c.file && s.file !== c.file) return false;  // IDs renumber across files
  if (!s.dup && !curDup) return true;
  return !!c && s.seq === c.seq && s.ord === c.ord;
}}

// What the Apply button tells the author for a server result (pure, testable).
function applyResultUi(res) {{
  if (!res.paragraphs_applied) {{
    return {{ msg: res.hint || 'Nothing was applied: no approved edit matched the current manuscript. Reload the page.', ms: 8000, reloadMs: 0 }};
  }}
  const msg = `Applied ${{res.paragraphs_applied}} rewrite(s)!${{res.hint ? ' ' + res.hint : ''}} Reloading fresh scan...`;
  return {{ msg, ms: res.hint ? 8000 : 2600, reloadMs: res.hint ? 8000 : 900 }};
}}

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function wordDiffHtml(orig, rev) {{
  const a = orig.trim().split(/\\s+/);
  const b = rev.trim().split(/\\s+/);
  const m = a.length, n = b.length;
  if (m * n > 90000) return esc(rev);
  const dp = Array.from({{length: m + 1}}, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {{
    for (let j = n - 1; j >= 0; j--) {{
      dp[i][j] = a[i] === b[j] ? dp[i+1][j+1] + 1 : Math.max(dp[i+1][j], dp[i][j+1]);
    }}
  }}
  const out = [];
  let i = 0, j = 0;
  while (i < m && j < n) {{
    if (a[i] === b[j]) {{ out.push(esc(a[i])); i++; j++; }}
    else if (dp[i+1][j] >= dp[i][j+1]) {{ out.push('<span class="diff-del">' + esc(a[i++]) + '</span>'); }}
    else {{ out.push('<span class="diff-ins">' + esc(b[j++]) + '</span>'); }}
  }}
  while (i < m) out.push('<span class="diff-del">' + esc(a[i++]) + '</span>');
  while (j < n) out.push('<span class="diff-ins">' + esc(b[j++]) + '</span>');
  return out.join(' ');
}}

function renderHighlighted(text, findings) {{
  const sorted = [...findings].sort((x, y) => x.start - y.start);
  let out = '', pos = 0;
  for (const f of sorted) {{
    if (f.start < pos || f.end > text.length) continue;
    if (pos < f.start) out += esc(text.slice(pos, f.start));
    const cls = f.category === 'closer' ? 'hl-closer' : f.category === 'cliche' ? 'hl-cliche' : f.category === 'silly' ? 'hl-silly' : f.category === 'grammar' ? 'hl-gram' : 'hl-ai';
    out += `<mark class="${{cls}}" title="${{esc(f.name + ': ' + f.why)}}">${{esc(text.slice(f.start, f.end))}}</mark>`;
    pos = f.end;
  }}
  if (pos < text.length) out += esc(text.slice(pos));
  return out;
}}

// Fast offline browser check for custom user rewrites
function offlineCheckRewrite(text) {{
  const issues = [];
  const checks = [
    [/\\b([a-z]{{3,}})\\s+(?:like|the way|as)\\s+(?:he|she|they|it|i|we|you)\\s+(?:always|usually|normally|had always)\\s+\\1\\b/i, 'Circular phrasing ("X like he always X")'],
    [/\\b(delve into|testament to|tapestry of|breath caught|shiver down|unspoken understanding|in that moment,? (?:she|he|they) realized)\\b/i, 'Strong AI cliché'],
    [/\\bsomething\\s+closer?\\s+to\\b/i, 'Hedge phrase ("something close(r) to")'],
    [/[—–]\\s*not\\s+[^.!?\\n]{{2,45}},\\s*(?:just|only|simply|merely)\\b/i, 'Softened dash-negation ("— not X, just Y")'],
    [/\\bI want to (?:be (?:honest|exact|clear)|record that plainly)\\b/i, 'Meta-honesty throat-clearing'],
    [/\\b(deafening silence|time stood still|elephant in the room|cut the tension with a knife|like something out of a movie)\\b/i, 'Cliché / lazy comparison'],
  ];
  for (const [re, label] of checks) {{
    const m = text.match(re);
    if (m) issues.push(`${{label}}: "${{m[0]}}"`);
  }}
  return issues;
}}

function updateHeader() {{
  document.getElementById('msName').textContent = DATA.manuscript_name;
  const vp = document.getElementById('verdictPill');
  vp.textContent = DATA.verdict.label;
  vp.className = 'verdict-pill ' + DATA.verdict.tone;
  const s = DATA.summary;
  document.getElementById('msSub').textContent =
    `${{s.word_count.toLocaleString()}} words · ${{s.chapter_count}} chapters · ${{DATA.profile}} profile · ${{DATA.generated_date}}` +
    (DATA.live_mode ? ' · LIVE MODE (auto-saves)' : ' · Offline Review File');
  document.getElementById('verdictExplain').textContent = DATA.verdict.explanation;

  const withSugg = DATA.items.filter(x => x.suggested_text).length;
  const kpis = [
    {{ label: 'AI-ness Tells', val: s.ai_tells || 0, hint: 'LLM habits & corpus', filter: 'ai_tell' }},
    {{ label: 'Chapter Endings', val: s.chapter_ending_flags || 0, hint: `${{s.chapters_with_clean_closers || 0}}/${{s.chapter_count}} ch too clean`, filter: 'closer' }},
    {{ label: 'Clichés', val: s.cliches || 0, hint: 'Worn idioms & tropes', filter: 'cliche' }},
    {{ label: 'Silly / Awkward', val: s.silly_constructions || 0, hint: 'Tautologies & repeats', filter: 'silly' }},
    {{ label: 'Grammar & Craft', val: s.grammar_craft || 0, hint: 'Usage, bloat & sticky lines', filter: 'grammar' }},
    {{ label: 'Repeated Echoes', val: (s.cross_chapter_phrase_echoes || 0) + (s.cross_chapter_word_echoes || 0), hint: 'Phrases across chapters', filter: 'echo' }},
    {{ label: 'Ready Rewrites', val: withSugg, hint: 'LLM suggestions to review', filter: 'suggested' }},
  ];
  const strip = document.getElementById('kpiStrip');
  strip.innerHTML = kpis.map(k =>
    `<div class="kpi" data-kfilter="${{k.filter}}"><div class="label">${{k.label}}</div><div class="val">${{k.val}}</div><div class="hint">${{k.hint}}</div></div>`
  ).join('');
  strip.querySelectorAll('.kpi').forEach(el => {{
    el.addEventListener('click', () => {{
      switchTab('review');
      setFilter(el.dataset.kfilter);
    }});
  }});

  if (DATA.live_mode) {{
    document.getElementById('btnApplyLive').style.display = '';
  }}
  updateProgress();
}}

function updateProgress() {{
  let acc = 0, cust = 0, dis = 0, app = 0;
  for (const d of Object.values(state.decisions)) {{
    if (d.action === 'accepted') acc++;
    else if (d.action === 'custom') cust++;
    else if (d.action === 'dismissed') dis++;
    else if (d.action === 'applied') app++;
  }}
  const ready = acc + cust;
  const reviewed = acc + cust + dis + app;
  const denom = Math.max(1, DATA.items.filter(x => x.suggested_text).length || DATA.items.length);
  const pct = Math.min(100, Math.round(reviewed / denom * 100));
  document.getElementById('progFill').style.width = pct + '%';
  document.getElementById('progressPill').textContent =
    `${{reviewed}} done (${{ready}} ready to apply · ${{dis}} kept)`;

  const expBtn = document.getElementById('btnExport');
  const applyBtn = document.getElementById('btnApplyLive');
  const bar = document.getElementById('stagedBar');

  if (ready > 0) {{
    expBtn.textContent = `Download ${{ready}} Edit${{ready === 1 ? '' : 's'}} (.json)`;
    expBtn.classList.add('btn-ready');
    if (DATA.live_mode) {{
      applyBtn.textContent = `Apply ${{ready}} Edit${{ready === 1 ? '' : 's'}} to Manuscript`;
      applyBtn.disabled = false;
      applyBtn.classList.add('btn-ready');
      bar.textContent = `✓ ${{ready}} edit${{ready === 1 ? '' : 's'}} saved locally — click "Apply ${{ready}} Edit${{ready === 1 ? '' : 's'}} to Manuscript" above whenever you're ready to patch the file.`;
    }} else {{
      bar.textContent = `✓ ${{ready}} edit${{ready === 1 ? '' : 's'}} checked off in your browser — click "Download ${{ready}} Edit${{ready === 1 ? '' : 's'}} (.json)" (or run novel_smell.py serve) to write them into your manuscript.`;
    }}
    bar.classList.add('show');
  }} else {{
    expBtn.textContent = 'Download My Edits (.json)';
    expBtn.classList.remove('btn-ready');
    if (DATA.live_mode) {{
      applyBtn.textContent = 'Apply Approved Changes to File';
      applyBtn.disabled = true;
      applyBtn.classList.remove('btn-ready');
    }}
    bar.classList.remove('show');
  }}
}}

function filteredItems() {{
  const q = state.search.trim().toLowerCase();
  return DATA.items.filter(it => {{
    const dec = state.decisions[it.id];
    const isDone = dec && dec.action && dec.action !== 'pending';
    if (state.hideDone && isDone) return false;
    if (state.chapter && it.chapter_id !== state.chapter) return false;
    if (state.filter === 'suggested' && !it.suggested_text) return false;
    else if (state.filter !== 'all' && state.filter !== 'suggested' && !it.categories.includes(state.filter)) return false;
    if (q) {{
      const hay = (it.original_text + ' ' + it.echo_hits.join(' ') + ' ' + it.findings.map(f => f.match + ' ' + f.name).join(' ')).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
}}

function renderCards() {{
  const list = filteredItems();
  const root = document.getElementById('cardsRoot');
  const focusPos = document.getElementById('focusPos');
  const focusNav = document.getElementById('focusNav');
  const btnPrev = document.getElementById('btnPrev');
  const btnNext = document.getElementById('btnNext');

  if (!list.length) {{
    document.getElementById('matchCount').textContent = '0 passages';
    focusPos.textContent = '0 passages match';
    focusNav.style.display = 'none';
    root.innerHTML = '<div class="empty">No passages match this filter. Try switching to <strong>All Flagged</strong> or unchecking <strong>Hide Done</strong>.</div>';
    document.getElementById('btnMore').style.display = 'none';
    return;
  }}

  let slice;
  if (state.viewMode === 'one') {{
    if (state.focusIndex >= list.length) state.focusIndex = list.length - 1;
    if (state.focusIndex < 0) state.focusIndex = 0;
    slice = [list[state.focusIndex]];
    document.getElementById('matchCount').textContent = `${{list.length}} passage(s) in filter`;
    focusPos.textContent = `Passage ${{state.focusIndex + 1}} of ${{list.length}}`;
    focusNav.style.display = 'flex';
    btnPrev.disabled = state.focusIndex === 0;
    btnNext.disabled = state.focusIndex >= list.length - 1;
  }} else {{
    slice = list.slice(0, state.limit);
    document.getElementById('matchCount').textContent = `Showing ${{slice.length}} of ${{list.length}} passage(s)`;
    focusPos.textContent = `List View (${{list.length}} passages)`;
    focusNav.style.display = 'none';
  }}
  root.innerHTML = slice.map(it => {{
    const dec = state.decisions[it.id] || {{ action: 'pending', text: '' }};
    const isDone = dec.action !== 'pending';
    const isCollapsedDone = isDone && !state.expandedDone[it.id];
    const decClass = isDone ? ' decided-' + dec.action : '';
    const statusTag =
      dec.action === 'accepted' ? '<span class="tag tag-ok">✓ Accepted</span>' :
      dec.action === 'custom' ? '<span class="tag tag-ok">✓ Your Rewrite Saved</span>' :
      dec.action === 'applied' ? '<span class="tag tag-ok">✓ Applied to File</span>' :
      dec.action === 'dismissed' ? '<span class="tag">Kept Original</span>' : '';

    const catTags = [];
    if (it.categories.includes('closer')) catTags.push('<span class="tag tag-closer">Chapter Ending</span>');
    if (it.categories.includes('ai_tell')) catTags.push('<span class="tag tag-ai">AI-ness</span>');
    if (it.categories.includes('cliche')) catTags.push('<span class="tag tag-cliche">Cliché</span>');
    if (it.categories.includes('silly')) catTags.push('<span class="tag tag-silly">Silly / Awkward</span>');
    if (it.categories.includes('grammar')) catTags.push('<span class="tag tag-gram">Grammar &amp; Craft</span>');
    if (it.categories.includes('echo')) catTags.push('<span class="tag tag-echo">Repeated Echo</span>');

    if (isCollapsedDone) {{
      const doneLabel =
        dec.action === 'accepted' ? '✓ Accepted Suggested Rewrite — ready to apply' :
        dec.action === 'custom' ? '✓ Your Rewrite Saved — ready to apply' :
        dec.action === 'applied' ? '✓ Applied to manuscript file' :
        '— Kept original (dismissed)';
      const preview = dec.text ? `<span class="done-preview">&ldquo;${{esc(dec.text)}}&rdquo;</span>` : '';
      return `
      <article class="card${{decClass}}" data-card="${{it.id}}">
        <div class="card-head">
          <div class="loc">${{esc(it.chapter_title)}} <span>Line ${{it.line_start}} &middot; ${{it.word_count}} words</span></div>
          <div class="tags">${{catTags.join('')}}${{statusTag}}</div>
        </div>
        <div class="done-banner${{dec.action === 'dismissed' ? ' dismissed' : ''}}">
          <div>${{doneLabel}} ${{preview}}</div>
          <div style="display:flex;gap:.45rem">
            <button class="btn" data-expand="${{it.id}}" type="button">Expand / Edit</button>
            ${{dec.action !== 'applied' ? `<button class="btn btn-ghost" data-undo="${{it.id}}" type="button">Undo</button>` : ''}}
          </div>
        </div>
      </article>`;
    }}

    const reasonItems = [];
    for (const f of it.findings) {{
      const cls = f.category === 'closer' ? 'tag-closer' : f.category === 'cliche' ? 'tag-cliche' : f.category === 'silly' ? 'tag-silly' : f.category === 'grammar' ? 'tag-gram' : 'tag-ai';
      const lbl = f.category === 'closer' ? 'Chapter Ending' : f.category === 'cliche' ? 'Cliché' : f.category === 'silly' ? 'Silly' : f.category === 'grammar' ? 'Grammar' : 'AI Tell';
      reasonItems.push(`<li><span class="r-badge ${{cls}}">${{lbl}}</span><strong>${{esc(f.name)}}</strong>: &ldquo;${{esc(f.match)}}&rdquo; &mdash; ${{esc(f.why)}}</li>`);
    }}
    for (const a of it.llm_notes) {{
      reasonItems.push(`<li><span class="r-badge tag-ai">Editor Note</span>${{a.quote ? '&ldquo;' + esc(a.quote) + '&rdquo; &mdash; ' : ''}}${{esc(a.explanation)}}</li>`);
    }}
    for (const eh of it.echo_hits) {{
      reasonItems.push(`<li><span class="r-badge tag-echo">Echo</span>Repeated across book: ${{esc(eh)}}</li>`);
    }}
    for (const n of it.structural_notes) {{
      reasonItems.push(`<li><span class="r-badge tag-ai">Rhythm</span>${{esc(n.label)}} &mdash; ${{esc(n.detail)}}</li>`);
    }}

    const currentDraft = dec.text || it.suggested_text || it.original_text;
    const showDiff = Boolean(state.diffView[it.id] && (dec.text || it.suggested_text));
    const rightHeader = it.suggested_text
      ? `Suggested Rewrite (editable) <button class="mode-link" data-togglediff="${{it.id}}" type="button">${{showDiff ? 'Edit text' : 'Show word diff'}}</button>`
      : 'Write Your Own Rewrite';

    const rightBody = showDiff
      ? `<div class="diff-view">${{wordDiffHtml(it.original_text, currentDraft)}}</div>`
      : `<textarea class="editor" data-editor="${{it.id}}" aria-label="Your rewrite">${{esc(currentDraft)}}</textarea>`;

    return `
    <article class="card${{decClass}}" data-card="${{it.id}}">
      <div class="card-head">
        <div class="loc">${{esc(it.chapter_title)}} <span>Line ${{it.line_start}} &middot; ${{it.word_count}} words</span></div>
        <div class="tags">${{catTags.join('')}}${{statusTag}}</div>
      </div>
      <div class="card-body">
        <div class="col col-orig">
          <div class="col-title">Original Passage</div>
          <div class="prose">${{renderHighlighted(it.original_text, it.findings)}}</div>
          <ul class="reasons">${{reasonItems.join('')}}</ul>
        </div>
        <div class="col">
          <div class="col-title">${{rightHeader}}</div>
          ${{rightBody}}
          ${{it.suggested_rationale ? `<div class="rationale">Why: ${{esc(it.suggested_rationale)}}${{it.rules_applied && it.rules_applied.length ? ' · <strong>Rules: ' + esc(it.rules_applied.join(', ')) + '</strong>' : ''}}</div>` : ''}}
          <div class="check-box" id="chk-${{it.id}}"></div>
          <div class="card-actions">
            ${{it.suggested_text ? `<button class="btn btn-accept" data-accept="${{it.id}}" type="button">Accept Suggested</button>` : ''}}
            <button class="btn btn-save" data-save="${{it.id}}" type="button">Save My Rewrite</button>
            <button class="btn" data-check="${{it.id}}" type="button">Check My Rewrite</button>
            <button class="btn btn-ghost" data-dismiss="${{it.id}}" type="button">Keep Original</button>
            <button class="btn btn-ghost" data-rulevoice="${{it.id}}" type="button" title="Keep this, and stop flagging this phrase anywhere in the book">Rule as Author Voice</button>
          </div>
        </div>
      </div>
    </article>`;
  }}).join('');

  document.getElementById('btnMore').style.display = (state.viewMode === 'list' && list.length > state.limit) ? '' : 'none';
  wireCardEvents();
}}

function getDraftText(id) {{
  const ta = document.querySelector(`textarea[data-editor="${{id}}"]`);
  if (ta) return ta.value.trim();
  const it = DATA.items.find(x => x.id === id);
  const dec = state.decisions[id];
  return (dec && dec.text) || (it && it.suggested_text) || (it && it.original_text) || '';
}}

async function apiPost(path, body) {{
  let resp;
  try {{
    resp = await fetch(path, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json', 'X-Workbench-Token': DATA.api_token }},
      body: JSON.stringify(body || {{}}),
    }});
  }} catch (e) {{
    return {{ error: 'Server unreachable', _status: 0 }};
  }}
  let data = {{}};
  try {{ data = await resp.json(); }} catch (e) {{ data = {{ error: 'Bad response from server' }}; }}
  data._status = resp.status;
  return data;
}}

// Returns true when the server recorded the decision. On a gate failure the author can
// approve anyway only by confirming and giving a reason; otherwise the local decision is undone.
async function saveDecisionRemote(id, action, text, prev) {{
  if (!DATA.live_mode) return true;
  const it = DATA.items.find(x => x.id === id);
  const body = {{ paragraph_id: id, original_hash: it.content_hash, anchor: it.anchor, action, proposed_text: text }};
  let res = await apiPost('/api/decision', body);
  if (res._status === 422 && res.gate_failed) {{
    const fails = ((res.verification || {{}}).hard_failures || []).join('\\n - ');
    if (confirm('This rewrite FAILED the verification gate:\\n - ' + fails + '\\n\\nApprove it anyway?')) {{
      const reason = (prompt('Reason for approving despite the gate failure (recorded):') || '').trim();
      if (reason) res = await apiPost('/api/decision', {{ ...body, force: true, force_reason: reason }});
    }}
  }}
  if (res._status !== 200 || res.error) {{
    // Roll back to the last decision the server actually holds.
    if (prev === undefined) delete state.decisions[id]; else state.decisions[id] = prev;
    persistLocal();
    toast('Not saved: ' + (res.error || 'request refused'));
    return false;
  }}
  return true;
}}

async function checkRewrite(id) {{
  const text = getDraftText(id);
  const box = document.getElementById('chk-' + id);
  const it = DATA.items.find(x => x.id === id);
  if (!text || text === it.original_text.trim()) {{
    box.className = 'check-box show warn';
    box.textContent = 'Edit the text in the box first, then check it.';
    return;
  }}
  if (DATA.live_mode) {{
    const res = await apiPost('/api/check-rewrite', {{ paragraph_id: id, proposed_text: text }});
    if (res.error) {{ box.className = 'check-box show fail'; box.textContent = 'Error: ' + res.error; return; }}
    if (!res.passed) {{
      box.className = 'check-box show fail';
      box.textContent = 'Needs tweak: ' + (res.hard_failures || []).join(' · ');
    }} else if (res.warnings && res.warnings.length) {{
      box.className = 'check-box show warn';
      box.textContent = `Clean on AI/cliché rules (score ${{res.score_before}} → ${{res.score_after}}). Note: ${{res.warnings.join(' · ')}}`;
    }} else {{
      box.className = 'check-box show ok';
      box.textContent = `Clean! Passed all AI-ness, cliché, tautology & echo checks (score ${{res.score_before}} → ${{res.score_after}}).`;
    }}
  }} else {{
    const issues = offlineCheckRewrite(text);
    if (issues.length) {{
      box.className = 'check-box show warn';
      box.textContent = 'Heads up: ' + issues.join(' · ');
    }} else {{
      box.className = 'check-box show ok';
      box.textContent = 'Looks clean on quick checks! (Full anti-regression verification runs on apply.)';
    }}
  }}
}}

function wireCardEvents() {{
  document.querySelectorAll('[data-expand]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      state.expandedDone[btn.dataset.expand] = true;
      renderCards();
    }});
  }});

  document.querySelectorAll('[data-undo]').forEach(btn => {{
    btn.addEventListener('click', async () => {{
      const id = btn.dataset.undo;
      const prev = state.decisions[id];
      delete state.decisions[id];
      delete state.expandedDone[id];
      persistLocal();
      if (!(await saveDecisionRemote(id, 'undo', '', prev))) {{ updateProgress(); renderCards(); return; }}
      updateProgress();
      renderCards();
      toast('Reopened passage for review.');
    }});
  }});

  document.querySelectorAll('[data-togglediff]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const id = btn.dataset.togglediff;
      const ta = document.querySelector(`textarea[data-editor="${{id}}"]`);
      if (ta) {{
        state.decisions[id] = {{ action: (state.decisions[id] && state.decisions[id].action) || 'pending', text: ta.value }};
      }}
      state.diffView[id] = !state.diffView[id];
      renderCards();
    }});
  }});

  document.querySelectorAll('[data-accept]').forEach(btn => {{
    btn.addEventListener('click', async () => {{
      const id = btn.dataset.accept;
      const it = DATA.items.find(x => x.id === id);
      const prev = state.decisions[id];
      state.decisions[id] = {{ action: 'accepted', text: it.suggested_text }};
      delete state.expandedDone[id];
      persistLocal();
      if (!(await saveDecisionRemote(id, 'accepted', it.suggested_text, prev))) {{ updateProgress(); renderCards(); return; }}
      updateProgress();
      if (state.viewMode === 'one' && !state.hideDone) {{
        const list = filteredItems();
        if (state.focusIndex < list.length - 1) state.focusIndex++;
      }}
      renderCards();
      toast('✓ Accepted! Saved & advanced.');
    }});
  }});

  document.querySelectorAll('[data-save]').forEach(btn => {{
    btn.addEventListener('click', async () => {{
      const id = btn.dataset.save;
      // If currently in diff view, flip to edit box so user can write
      if (state.diffView[id]) {{
        state.diffView[id] = false;
        renderCards();
        const ta = document.querySelector(`textarea[data-editor="${{id}}"]`);
        if (ta) ta.focus();
        return;
      }}
      const text = getDraftText(id);
      const it = DATA.items.find(x => x.id === id);
      if (!text || text === it.original_text.trim()) {{
        toast('Make an edit in the box first, or click Keep Original.');
        return;
      }}
      const prev = state.decisions[id];
      state.decisions[id] = {{ action: 'custom', text }};
      delete state.expandedDone[id];
      persistLocal();
      if (!(await saveDecisionRemote(id, 'custom', text, prev))) {{ updateProgress(); renderCards(); return; }}
      updateProgress();
      if (state.viewMode === 'one' && !state.hideDone) {{
        const list = filteredItems();
        if (state.focusIndex < list.length - 1) state.focusIndex++;
      }}
      renderCards();
      toast('✓ Your rewrite saved!');
    }});
  }});

  document.querySelectorAll('[data-rulevoice]').forEach(btn => {{
    btn.addEventListener('click', async () => {{
      const id = btn.dataset.rulevoice;
      if (!DATA.live_mode) {{ toast('Rule as Author Voice needs the live workbench (novel_smell.py serve).'); return; }}
      const prev = state.decisions[id];
      state.decisions[id] = {{ action: 'dismissed', text: '' }};
      persistLocal();
      if (!(await saveDecisionRemote(id, 'rule_voice', '', prev))) {{ updateProgress(); renderCards(); return; }}
      updateProgress();
      renderCards();
      toast('Ruled as author voice: similar passages will stop being flagged after the next scan.');
    }});
  }});

  document.querySelectorAll('[data-check]').forEach(btn => {{
    btn.addEventListener('click', () => checkRewrite(btn.dataset.check));
  }});

  document.querySelectorAll('[data-dismiss]').forEach(btn => {{
    btn.addEventListener('click', async () => {{
      const id = btn.dataset.dismiss;
      const prev = state.decisions[id];
      state.decisions[id] = {{ action: 'dismissed', text: '' }};
      delete state.expandedDone[id];
      persistLocal();
      if (!(await saveDecisionRemote(id, 'dismissed', '', prev))) {{ updateProgress(); renderCards(); return; }}
      updateProgress();
      if (state.viewMode === 'one' && !state.hideDone) {{
        const list = filteredItems();
        if (state.focusIndex < list.length - 1) state.focusIndex++;
      }}
      renderCards();
      toast('Kept original.');
    }});
  }});
}}

function renderPatterns() {{
  const root = document.getElementById('patternsRoot');
  const phrases = (DATA.echoes.phrases || []).slice(0, 20);
  const words = (DATA.echoes.words || []).slice(0, 15);
  const warns = DATA.macro_warnings || [];

  const warnHtml = warns.length
    ? warns.map(w => `<div class="echo-item" style="cursor:default"><div><strong>${{esc(w.signal.replace(/_/g,' '))}}</strong><div class="echo-meta">${{esc(w.detail)}}</div></div></div>`).join('')
    : '<p class="hint">No manuscript-wide structural warnings.</p>';

  const phraseHtml = phrases.length
    ? phrases.map(e => `<div class="echo-item" data-search="${{esc(e.phrase)}}"><span class="echo-phrase">&ldquo;${{esc(e.phrase)}}&rdquo;</span><span class="echo-meta">${{e.count}}x across ${{e.chapter_count}} ch &rarr;</span></div>`).join('')
    : '<p class="hint">No cross-chapter phrase echoes found.</p>';

  const wordHtml = words.length
    ? words.map(e => `<div class="echo-item" data-search="${{esc(e.word)}}"><span class="echo-phrase">${{esc(e.word)}}</span><span class="echo-meta">${{e.count}}x across ${{e.chapter_count}} ch (${{e.rate_per_10k}}/10k) &rarr;</span></div>`).join('')
    : '<p class="hint">No overused pet words found.</p>';

  root.innerHTML = `
    <div class="pcard">
      <h3>Repeated Phrases Across Chapters</h3>
      <p class="hint">Click any phrase to jump straight to those passages in the Review Queue.</p>
      ${{phraseHtml}}
    </div>
    <div>
      <div class="pcard" style="margin-bottom:1rem">
        <h3>Book-Wide Cadence &amp; Structure Signals</h3>
        ${{warnHtml}}
      </div>
      <div class="pcard">
        <h3>Overused Pet / Corpus Words</h3>
        <p class="hint">Click a word to filter the Review Queue.</p>
        ${{wordHtml}}
      </div>
    </div>`;

  root.querySelectorAll('[data-search]').forEach(el => {{
    el.addEventListener('click', () => {{
      state.search = el.dataset.search;
      document.getElementById('searchInput').value = state.search;
      state.filter = 'all';
      state.chapter = '';
      document.getElementById('chapterSelect').value = '';
      switchTab('review');
      setFilter('all');
    }});
  }});
}}

function renderChapters() {{
  const root = document.getElementById('chaptersRoot');
  const maxTot = Math.max(1, ...DATA.chapters.map(c => c.ai_tells + (c.closers || 0) + c.cliches + c.silly));
  root.innerHTML = DATA.chapters.map(c => {{
    const pAi = (c.ai_tells / maxTot * 100).toFixed(1);
    const pEn = ((c.closers || 0) / maxTot * 100).toFixed(1);
    const pCl = (c.cliches / maxTot * 100).toFixed(1);
    const pSi = (c.silly / maxTot * 100).toFixed(1);
    return `
      <div class="ch-row" data-jumpch="${{c.chapter_id}}">
        <div><strong>${{esc(c.title)}}</strong><div class="echo-meta">${{c.word_count.toLocaleString()}} words · ${{c.em_dash_per_1000w}} em-dash/1k</div></div>
        <div class="bar-track" title="AI: ${{c.ai_tells}}, Endings: ${{c.closers || 0}}, Clichés: ${{c.cliches}}, Silly: ${{c.silly}}">
          <div class="bar-ai" style="width:${{pAi}}%"></div>
          <div class="bar-closer" style="width:${{pEn}}%"></div>
          <div class="bar-cliche" style="width:${{pCl}}%"></div>
          <div class="bar-silly" style="width:${{pSi}}%"></div>
        </div>
        <div class="echo-meta" style="text-align:right">AI: ${{c.ai_tells}} · End: ${{c.closers || 0}} · Cliché: ${{c.cliches}} · Silly: ${{c.silly}} ${{c.suggested_count ? '· <strong>' + c.suggested_count + ' rewrites</strong>' : ''}}</div>
      </div>`;
  }}).join('');

  root.querySelectorAll('[data-jumpch]').forEach(el => {{
    el.addEventListener('click', () => {{
      state.chapter = el.dataset.jumpch;
      document.getElementById('chapterSelect').value = state.chapter;
      switchTab('review');
      renderCards();
    }});
  }});
}}

function switchTab(name) {{
  document.querySelectorAll('.tab').forEach(t => t.setAttribute('aria-selected', String(t.dataset.tab === name)));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
}}

function setFilter(f) {{
  state.filter = f;
  state.focusIndex = 0;
  state.limit = 25;
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c.dataset.filter === f));
  renderCards();
}}

function setViewMode(mode) {{
  state.viewMode = mode;
  document.getElementById('btnViewOne').classList.toggle('active', mode === 'one');
  document.getElementById('btnViewList').classList.toggle('active', mode === 'list');
  renderCards();
}}

function buildExportPayload() {{
  stampHashes();
  const decisions = [];
  for (const it of DATA.items) {{
    const d = state.decisions[it.id];
    if (!d || d.action === 'pending' || d.action === 'applied') continue;
    if (d.hash !== it.content_hash) continue;  // made against other text: never export
    if (!anchorOk(d, it)) continue;
    decisions.push({{
      paragraph_id: it.id,
      original_hash: d.hash,
      anchor: d.anchor,
      action: d.action,
      proposed_text: d.text || '',
    }});
  }}
  return {{
    manuscript_root: DATA.manuscript_root,
    exported_at: new Date().toISOString(),
    decisions,
  }};
}}

document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => switchTab(t.dataset.tab)));
document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => setFilter(c.dataset.filter)));
document.getElementById('chapterSelect').addEventListener('change', e => {{ state.chapter = e.target.value; state.focusIndex = 0; state.limit = 25; renderCards(); }});
document.getElementById('searchInput').addEventListener('input', e => {{ state.search = e.target.value; state.focusIndex = 0; state.limit = 25; renderCards(); }});
document.getElementById('hideDoneToggle').addEventListener('change', e => {{ state.hideDone = e.target.checked; state.focusIndex = 0; state.limit = 25; renderCards(); }});
document.getElementById('btnMore').addEventListener('click', () => {{ state.limit += 25; renderCards(); }});
document.getElementById('btnViewOne').addEventListener('click', () => setViewMode('one'));
document.getElementById('btnViewList').addEventListener('click', () => setViewMode('list'));
document.getElementById('btnPrev').addEventListener('click', () => {{ if (state.focusIndex > 0) {{ state.focusIndex--; renderCards(); }} }});
document.getElementById('btnNext').addEventListener('click', () => {{ const n = filteredItems().length; if (state.focusIndex < n - 1) {{ state.focusIndex++; renderCards(); }} }});
document.addEventListener('keydown', e => {{
  if (state.viewMode !== 'one') return;
  const tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
  if (tag === 'textarea' || tag === 'input' || tag === 'select') return;
  if (e.key === 'ArrowRight') {{ const n = filteredItems().length; if (state.focusIndex < n - 1) {{ state.focusIndex++; renderCards(); }} }}
  else if (e.key === 'ArrowLeft') {{ if (state.focusIndex > 0) {{ state.focusIndex--; renderCards(); }} }}
}});

document.getElementById('btnExport').addEventListener('click', () => {{
  const payload = buildExportPayload();
  if (!payload.decisions.length) {{
    toast('Accept, write, or dismiss at least one passage first.');
    return;
  }}
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'prose-review-decisions.json';
  a.click();
  toast(`Downloaded ${{payload.decisions.length}} decision(s)!`);
}});

document.getElementById('btnApplyLive').addEventListener('click', async () => {{
  if (!confirm('Apply the rewrites YOU approved (accepted or custom) to your manuscript? Unreviewed suggestions are never applied. (A backup will be saved automatically.)')) return;
  const res = await apiPost('/api/apply', {{}});
  if (res.error) {{ toast('Error: ' + res.error); return; }}
  // Orphan notices are reported once, so leave time to read them before reloading.
  const ui = applyResultUi(res);
  toast(ui.msg, ui.ms);
  if (ui.reloadMs) setTimeout(() => location.reload(), ui.reloadMs);
}});

// Populate chapter dropdown
const sel = document.getElementById('chapterSelect');
for (const c of DATA.chapters) {{
  const opt = document.createElement('option');
  opt.value = c.chapter_id;
  opt.textContent = `${{c.title}} (${{c.flagged_count}})`;
  sel.appendChild(opt);
}}

updateHeader();
renderCards();
renderPatterns();
renderChapters();
</script>
</body>
</html>"""
