"""Voice Bible calibration and token-efficient LLM batch packet builder.

Designed specifically so Antigravity or Claude Code can de-AI a 50k-150k word
manuscript using existing session tokens (zero extra API cost) without losing
author voice or macro-manuscript consistency.
"""
from __future__ import annotations

import math
from typing import Any

from .editorial_corpus import select_directives_for_batch
from .parser import Manuscript, Paragraph
from .state import ProjectState, utc_now_iso
from .fidelity import sentence_spans
from .static_analyzer import EM_DASH_RE, split_sentences

FICTION_LLM_CHECKLIST = [
    "Subtext over-explaining: Does the narrator spell out emotions or realizations that action/dialogue already showed?",
    "Tidy epiphanies & moral wrap-ups: Do scenes/chapters end on a neat philosophical takeaway instead of a concrete beat or unresolved image?",
    "Voice homogenization: Do distinct characters sound like the same calm, articulate narrator?",
    "Sanitized / overly polite conflict: Do characters communicate like therapists instead of flawed humans with friction, evasion, and messy timing?",
    "Generic sensory shorthand: Swap stock imagery (flickering shadows, electric tension, pounding hearts) for world-specific, character-filtered perception.",
    "Rhythm uniformity: Break up medium-length declarative chains and repetitive ', her X -ing' participial tails.",
    "Cross-chapter echoes: Eliminate manuscript-wide pet words/phrases listed in echo_banlist below.",
]

NONFICTION_LLM_CHECKLIST = [
    "Throat-clearing & meta-signposting: Cut wind-ups ('At its core', 'Importantly', 'The reality is') and start with the actual claim or evidence.",
    "Manufactured binary contrasts: Eliminate 'It isn't X—it's Y' and 'Not just A, but B' frames unless a real contrast genuinely requires it.",
    "Generic examples & abstract inflation: Replace vague Latinate abstractions ('fostering systemic resilience') with concrete actors, numbers, or mechanisms.",
    "Balanced hedge-padding: Remove performative 'both sides' filler and doubled hedges ('may potentially').",
    "Symmetric rule-of-three & mic-drop closers: Break repetitive 3-item lists and cut breathless one-sentence aphorisms at section ends.",
    "Cross-chapter echoes: Replace overused transition phrases and Kobak/pet words listed in echo_banlist below.",
]


def _hard_constraints_summary(manuscript: Manuscript, limit: int = 3000) -> str:
    """notes/hard-constraints.md of a project directory, if present (first `limit` chars)."""
    from pathlib import Path

    root = Path(manuscript.root_path)
    root = root if root.is_dir() else root.parent
    for cand in (root / "notes" / "hard-constraints.md", root.parent / "notes" / "hard-constraints.md"):
        if cand.is_file():
            text = cand.read_text(encoding="utf-8", errors="replace").strip()
            return text[:limit] + ("\n…(truncated)" if len(text) > limit else "")
    return ""


from .scene_audit import SEMANTIC_CATEGORIES as _SEMANTIC  # noqa: E402


def needs_triage(report: dict, audit_entry: dict | None) -> bool:
    """The one test for "this paragraph has work": a CANDIDATE, or a live (hash-matching) audit
    with issues. next-batch, the queue sync and scene completion all use it."""
    if report and _is_candidate(report):
        return True
    return bool(audit_entry and audit_entry.get("issues")
                and (not report or audit_entry.get("content_hash") in {None, "", report.get("content_hash")}))


def _is_candidate(report: dict) -> bool:
    """CANDIDATE for LLM review: an objective defect, or a cluster of 3+ distinct shape signals.
    A single rhetorical shape never makes a paragraph a target (it is usually voice)."""
    if "is_candidate" in report:
        # A cross-chapter echo is a book-level SHAPE (often the narrator's own tic): it adds one
        # signal toward the 3-signal cluster, but never makes a paragraph a candidate on its own.
        echo_bonus = 1 if report.get("echo_hits") else 0
        return bool(report["is_candidate"]) or report.get("shape_signal_count", 0) + echo_bonus >= 3
    return report.get("priority_score", 0) >= 10  # scans written before tiering


def _std_dev(vals: list[int | float]) -> float:
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def calibrate_voice(
    manuscript: Manuscript,
    scan_report: dict[str, Any],
    sample_paragraph_ids: list[str] | None = None,
    style_notes: list[str] | None = None,
    preserve_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Build a Voice Bible from user-selected gold paragraphs (or cleanest auto-samples)."""
    p_map = manuscript.paragraph_map()
    para_reports = scan_report["paragraphs"]

    chosen: list[Paragraph] = []
    if sample_paragraph_ids:
        for pid in sample_paragraph_ids:
            if pid in p_map:
                chosen.append(p_map[pid])
    else:
        # Auto-pick cleanest substantive paragraphs with healthy sentence-length variance
        candidates = []
        for pid, r in para_reports.items():
            if r["word_count"] < 40 or r["metrics"]["severe"] > 0:
                continue
            p = p_map.get(pid)
            if not p:
                continue
            std = r["metrics"]["sentence_std_dev"] or 5.0
            candidates.append((r["priority_score"], -std, p))
        candidates.sort(key=lambda t: (t[0], t[1]))
        chosen = [c[2] for c in candidates[:6]]

    if not chosen:
        chosen = manuscript.paragraphs[:5]

    all_sent_lens: list[int] = []
    total_words = 0
    total_em = 0
    for p in chosen:
        total_words += p.word_count
        total_em += len(EM_DASH_RE.findall(p.text))
        for s in split_sentences(p.text):
            wc = len(s.split())
            if wc > 0:
                all_sent_lens.append(wc)

    mean_sent = round(sum(all_sent_lens) / max(len(all_sent_lens), 1), 1)
    std_sent = round(_std_dev(all_sent_lens), 1)
    short_pct = round(sum(1 for x in all_sent_lens if x <= 8) / max(len(all_sent_lens), 1) * 100, 1)
    long_pct = round(sum(1 for x in all_sent_lens if x >= 24) / max(len(all_sent_lens), 1) * 100, 1)

    return {
        "created_at": utc_now_iso(),
        "profile": scan_report["profile"],
        "calibration_source": "user_samples" if sample_paragraph_ids else "auto_cleanest_paragraphs",
        "sample_paragraph_ids": [p.id for p in chosen],
        "stylometric_targets": {
            "mean_sentence_words": mean_sent,
            "sentence_length_std_dev": max(std_sent, 4.5),
            "short_sentence_pct": short_pct,
            "long_sentence_pct": long_pct,
            "em_dash_per_1000w_cap": min(
                round(total_em / max(total_words, 1) * 1000, 1) + 2.0,
                float(scan_report["summary"].get("em_dash_per_1000w", 10.0) * 0.6 + 4.0),
            ),
        },
        "author_guardrails": style_notes or [
            "Preserve all plot facts, chronology, character names, numbers, and domain terminology verbatim.",
            "Match the author's natural register; do NOT flatten into overly casual slang or stiff academic prose.",
            "Prefer surgical sentence-level edits over rewriting clean sentences.",
            "Never replace one AI tell with another (no 'It wasn't X—it was Y', no tricolon padding, no neat summary endings).",
        ],
        "preserve_terms": preserve_terms or [],
        "gold_excerpts": [
            {"paragraph_id": p.id, "excerpt": p.text[:400]} for p in chosen[:3]
        ],
    }


def _select_scene_window(
    scene_para_ids: list[str],
    p_map: dict[str, Paragraph],
    para_reports: dict[str, dict[str, Any]],
    audits: dict[str, Any],
    max_words: int,
) -> list[dict[str, Any]]:
    """Return all paragraphs of a scene, or surgically windowed passages if the scene is huge."""
    scene_words = sum(p_map[pid].word_count for pid in scene_para_ids if pid in p_map)

    def pack(pid: str, role: str) -> dict[str, Any]:
        p = p_map[pid]
        r = para_reports[pid]
        audit_entry = audits.get(pid)
        return {
            "paragraph_id": pid,
            "role": role,  # "candidate" (may be edited) | "context" (read-only)
            "file_path": p.file_path,
            # Sentence indices the LLM must address for CUT_SPAN / TRIM_CLAUSE / SURGICAL_REWRITE.
            # Same splitter the tool applies (quote-aware), so indices shown == indices applied.
            "sentences": [s for _, _, s in sentence_spans(p.text)] if role == "candidate" else [],
            "lines": f"{p.line_start}-{p.line_end}",
            "word_count": p.word_count,
            "content_hash": p.content_hash,
            "priority_score": r["priority_score"],
            "text": p.text,
            "static_findings": [
                {
                    "rule_id": f.get("rule_id", ""),
                    "category": f.get("category", "ai_tell"),
                    "severity": f["severity"],
                    "rule": f["rule_name"],
                    "match": f["match"],
                    "why": f["message"],
                }
                for f in r["findings"]
            ],
            "structural_notes": [n["label"] for n in r["structural_notes"]],
            "structural_codes": [n["code"] for n in r["structural_notes"]],
            "echo_hits": r["echo_hits"],
            "prior_llm_audit": audit_entry.get("issues", []) if audit_entry else [],
        }

    # If the whole scene fits in the budget, include all paragraphs (mark clean ones as context)
    if scene_words <= max_words:
        out = []
        for pid in scene_para_ids:
            if pid not in p_map:
                continue
            r = para_reports[pid]
            is_target = needs_triage(r, audits.get(pid))
            out.append(pack(pid, "candidate" if is_target else "context"))
        return out

    # Otherwise select highest-priority paragraphs + 1 neighbor paragraph on each side for continuity
    flagged_indices = [
        idx
        for idx, pid in enumerate(scene_para_ids)
        if pid in para_reports and needs_triage(para_reports[pid], audits.get(pid))
    ]
    if not flagged_indices:
        flagged_indices = [0]

    # Sort flagged indices by priority descending and pack within word budget
    flagged_indices.sort(key=lambda idx: -para_reports[scene_para_ids[idx]]["priority_score"])
    selected_targets: set[int] = set()
    selected_context: set[int] = set()
    used_words = 0

    # Always anchor the scene's opening paragraph (idx 0) so physical setting/continuity is never lost
    if len(scene_para_ids) > 0 and 0 not in selected_targets:
        selected_context.add(0)
        used_words += p_map[scene_para_ids[0]].word_count

    for idx in flagged_indices:
        pid = scene_para_ids[idx]
        w = p_map[pid].word_count
        if used_words + w > max_words and selected_targets:
            continue
        selected_targets.add(idx)
        selected_context.discard(idx)
        used_words += w
        # Include ±2 neighboring paragraphs for full physical & conversational continuity
        for nb in (idx - 2, idx - 1, idx + 1, idx + 2):
            if 0 <= nb < len(scene_para_ids) and nb not in selected_targets and nb not in selected_context:
                nw = p_map[scene_para_ids[nb]].word_count
                if used_words + nw <= int(max_words * 1.25):
                    selected_context.add(nb)
                    used_words += nw

    ordered = sorted(selected_targets | selected_context)
    return [
        pack(scene_para_ids[idx], "candidate" if idx in selected_targets else "context")
        for idx in ordered
    ]


def build_next_batch(
    state: ProjectState,
    manuscript: Manuscript,
    max_scenes: int = 2,
    max_words: int = 2500,
    chapter_filter: str | None = None,
    mode: str = "both",  # "audit" | "rewrite" | "both"
    include_audited: bool = False,
) -> dict[str, Any]:
    """Build a compact, self-contained Review Packet for Antigravity or Claude Code."""
    scan_report = state.load_scan()
    queue = state.load_queue()
    voice_bible = state.load_voice_bible()
    audits = state.load_audits()
    p_map = manuscript.paragraph_map()
    para_reports = scan_report["paragraphs"]

    eligible_statuses = {"pending", "audited"} if (include_audited or mode == "rewrite") else {"pending"}
    candidates = [
        item
        for item in queue["items"]
        if item["status"] in eligible_statuses
        and (not chapter_filter or item["chapter_id"] == chapter_filter)
    ]
    candidates.sort(key=lambda x: (-x["priority_score"], x["scene_id"]))

    chosen_scenes: list[dict[str, Any]] = []
    budget_left = max_words

    for item in candidates:
        if len(chosen_scenes) >= max_scenes:
            break
        if budget_left < 250 and chosen_scenes:
            break
        passages = _select_scene_window(
            item["paragraph_ids"],
            p_map,
            para_reports,
            audits,
            max_words=max(budget_left, 600),
        )
        words_in_packet = sum(p["word_count"] for p in passages)
        scene_obj = next((sc for sc in manuscript.scenes if sc.id == item["scene_id"]), None)
        chosen_scenes.append({
            "scene_id": item["scene_id"],
            "craft_notes": (getattr(scene_obj, "craft_notes", "") or "")[:4000],
            "chapter_id": item["chapter_id"],
            "chapter_title": item["chapter_title"],
            "scene_title": item["scene_title"],
            "file_path": item["file_path"],
            "priority_score": item["priority_score"],
            "lexical_density": item["lexical_density"],
            "packet_words": words_in_packet,
            "total_scene_words": item["word_count"],
            "passages": passages,
        })
        budget_left -= words_in_packet

    profile = scan_report["profile"]
    if profile == "fiction":
        checklist = FICTION_LLM_CHECKLIST
    elif profile == "nonfiction":
        checklist = NONFICTION_LLM_CHECKLIST
    else:
        checklist = FICTION_LLM_CHECKLIST[:4] + NONFICTION_LLM_CHECKLIST[:4]

    echoes = scan_report.get("cross_chapter_echoes", {})
    echo_banlist = {
        "overused_phrases": [
            f"{e['phrase']} ({e['count']}x across {e['chapter_count']} ch)"
            for e in echoes.get("phrases", [])[:15]
        ],
        "overused_pet_words": [
            f"{e['word']} ({e['count']}x across {e['chapter_count']} ch)"
            for e in echoes.get("words", [])[:15]
        ],
    }

    # Collect all rule IDs and structural codes triggered in this batch so we inject
    # the EXACT matching deterministic Senior-Editor Directives from editorial_corpus.json
    triggered_ids: set[str] = set()
    has_echoes = False
    for sc in chosen_scenes:
        for p in sc["passages"]:
            for f in p["static_findings"]:
                if f.get("rule_id"):
                    triggered_ids.add(f["rule_id"])
            for code in p.get("structural_codes", []):
                triggered_ids.add(code)
            if p.get("echo_hits"):
                has_echoes = True
    macro_sigs = {w["signal"] for w in scan_report.get("macro_warnings", [])}
    editorial_directives = select_directives_for_batch(
        profile,
        triggered_rule_ids=triggered_ids,
        has_echoes=has_echoes,
        macro_signals=macro_sigs,
    )

    from .author_memory import select_examples

    author_memory = select_examples(state, triggered_ids)

    return {
        "packet_version": 3,
        "author_memory": author_memory,
        "hard_constraints": _hard_constraints_summary(manuscript),
        "generated_at": utc_now_iso(),
        "mode": mode,
        "profile": profile,
        "manuscript_root": manuscript.root_path,
        "remaining_pending_scenes": sum(1 for x in queue["items"] if x["status"] == "pending"),
        "macro_warnings": scan_report.get("macro_warnings", []),
        "echo_banlist": echo_banlist,
        "voice_bible": voice_bible or {
            "note": "No voice_bible.json yet — run `novel_smell.py calibrate` or infer author voice from [context] paragraphs."
        },
        "editorial_directives": editorial_directives,
        "deep_llm_checklist": checklist,
        "scenes": chosen_scenes,
        "submission_schemas": {
            "submit_audit": {
                "scene_ids": ["ch01:s01"],
                "audits": [
                    {
                        "paragraph_id": "ch01:s01:p004",
                        "issues": [
                            {
                                "category": "subtext_overexplained | tidy_epiphany | voice_homogenization | sanitized_conflict | generic_imagery | pacing_flatness | essay_signposting | abstraction_bloat",
                                "severity": "high | medium",
                                "quote": "exact short excerpt",
                                "explanation": "why this reads as AI and how to fix it in the author's voice",
                            }
                        ],
                    }
                ],
            },
            "submit_rewrites": {
                "_contract": (
                    "Triage EVERY candidate with exactly one action. KEEP_VOICE first whenever the flagged "
                    "shape is deliberate voice, characterization, dialogue realism, or load-bearing theme. "
                    "CUT_SPAN deletes whole sentences by index (zero new words). TRIM_CLAUSE deletes an exact "
                    "clause inside a sentence when only a tail, lead-in or interrupter is the tell (zero new "
                    "words; the tool heals the punctuation). Prefer KEEP_VOICE, then CUT_SPAN, then TRIM_CLAUSE; "
                    "SURGICAL_REWRITE is the last resort and replaces only "
                    "the listed sentence indices; every other sentence is copied byte-for-byte by the tool. "
                    "Never add names, numbers, times, quoted speech, or props absent from the scene."
                ),
                "scene_ids": ["ch01:s01"],
                "rewrites": [
                    {
                        "paragraph_id": "ch01:s01:p004",
                        "original_hash": "<from passage.content_hash>",
                        "action": "KEEP_VOICE",
                        "defense": "<one sentence: why this is the author's voice>",
                        "suggest_rule_as_voice": {"rule_id": "<rule id>", "phrase": "<matched phrase or *>"},
                    },
                    {
                        "paragraph_id": "ch01:s01:p005",
                        "original_hash": "<hash>",
                        "action": "CUT_SPAN",
                        "cut_sentences": [3],
                        "rationale": "<why the cut sentence is redundant>",
                        "rules_applied": ["ED-08", "ED-21"],
                    },
                    {
                        "paragraph_id": "ch01:s01:p007",
                        "original_hash": "<hash>",
                        "action": "TRIM_CLAUSE",
                        "trims": [{"sentence": 1, "delete_span": ", something quiet rearranging itself between them"}],
                        "rationale": "<why the clause is the tell and the rest of the sentence stands>",
                        "rules_applied": ["ED-01"],
                    },
                    {
                        "paragraph_id": "ch01:s01:p006",
                        "original_hash": "<hash>",
                        "action": "SURGICAL_REWRITE",
                        "replacements": {"1": "<new text for sentence 1 only>"},
                        "rationale": "<what defect the replacement fixes>",
                        "rules_applied": ["ED-14"],
                    },
                ],
            },
        },
    }


def format_batch_markdown(packet: dict[str, Any]) -> str:
    """Render a Review Packet as clean, token-efficient Markdown for an active LLM session."""
    lines: list[str] = []
    lines.append(f"# AI-Smell Hybrid Review Packet ({packet['profile']} · mode={packet['mode']})")
    lines.append(f"Pending scenes remaining: {packet['remaining_pending_scenes']}")
    lines.append("")
    lines.append("## Triage contract (one action per CANDIDATE)")
    lines.append(packet["submission_schemas"]["submit_rewrites"]["_contract"])
    lines.append("")
    if packet.get("hard_constraints"):
        lines.append("## Project hard constraints")
        lines.append(packet["hard_constraints"])
        lines.append("")

    if packet["macro_warnings"]:
        lines.append("## Manuscript-Wide Warnings")
        for w in packet["macro_warnings"]:
            lines.append(f"- **{w['signal']}**: {w['detail']}")
        lines.append("")

    eb = packet["echo_banlist"]
    if eb["overused_phrases"] or eb["overused_pet_words"]:
        lines.append("## Cross-Chapter Echo Banlist (DO NOT inject these in rewrites)")
        if eb["overused_phrases"]:
            lines.append("- **Phrases**: " + ", ".join(eb["overused_phrases"]))
        if eb["overused_pet_words"]:
            lines.append("- **Pet words**: " + ", ".join(eb["overused_pet_words"]))
        lines.append("")

    vb = packet["voice_bible"]
    if "stylometric_targets" in vb:
        t = vb["stylometric_targets"]
        lines.append("## Voice Bible Targets")
        lines.append(
            f"- Target sentence length: ~{t['mean_sentence_words']}w (σ≥{t['sentence_length_std_dev']}) · "
            f"short ≤8w: {t['short_sentence_pct']}% · long ≥24w: {t['long_sentence_pct']}% · "
            f"em-dash cap: {t['em_dash_per_1000w_cap']}/1000w"
        )
        for g in vb.get("author_guardrails", []):
            lines.append(f"- {g}")
        if vb.get("preserve_terms"):
            lines.append("- **Preserve verbatim**: " + ", ".join(vb["preserve_terms"]))
        lines.append("")

    if packet.get("editorial_directives"):
        lines.append("## Mandatory Editorial Rules Corpus (Cite rule IDs in `rules_applied`)")
        for d in packet["editorial_directives"]:
            lines.append(f"- **{d['id']} — {d['title']}**: {d['rule']}")
            lines.append(f"  - Bad: _{d['bad_example']}_")
            lines.append(f"  - Good: _{d['good_example']}_")
            lines.append(f"  - Avoid: {d['anti_pattern']}")
        lines.append("")

    from .author_memory import format_examples

    lines.extend(format_examples(packet.get("author_memory", [])))

    lines.append("## Deep LLM Checks (Beyond Static Rules)")
    for item in packet["deep_llm_checklist"]:
        lines.append(f"- {item}")
    lines.append("")

    if not packet["scenes"]:
        lines.append("_No pending scenes left! Your manuscript queue is clear._")
        return "\n".join(lines)

    for sc in packet["scenes"]:
        lines.append(
            f"## Scene `{sc['scene_id']}` — {sc['chapter_title']} / {sc['scene_title']} "
            f"(priority {sc['priority_score']}/100 · density {sc['lexical_density']}/1000w)"
        )
        if sc.get("craft_notes"):
            lines.append("**Scene craft notes (author's constraints — obey them):**")
            lines.append(sc["craft_notes"])
            lines.append("")
        for p in sc["passages"]:
            tag = "CANDIDATE" if p["role"] == "candidate" else "CONTEXT ONLY"
            lines.append(
                f"### [{tag}] `{p['paragraph_id']}` (hash=`{p['content_hash']}`, "
                f"lines {p['lines']}, score={p['priority_score']})"
            )
            if p.get("sentences"):
                for i, sent in enumerate(p["sentences"]):
                    lines.append(f"[{i}] {sent}")
            else:
                lines.append(p["text"])
            if p["static_findings"]:
                lines.append("")
                lines.append("Static flags:")
                for f in p["static_findings"]:
                    lines.append(f"  - `[{f['severity']}]` **{f['rule']}**: \"{f['match']}\" — {f['why']}")
            if p["structural_notes"]:
                lines.append("Rhythm/Structure: " + "; ".join(p["structural_notes"]))
            if p["echo_hits"]:
                lines.append("Cross-chapter echoes: " + "; ".join(p["echo_hits"]))
            if p["prior_llm_audit"]:
                lines.append("Prior LLM audit notes:")
                for a in p["prior_llm_audit"]:
                    lines.append(f"  - `{a.get('category', 'prose')}` ({a.get('severity', 'medium')}): {a.get('explanation', '')}")
                    if a.get("verified") and a.get("quote") and a.get("category") in _SEMANTIC:
                        lines.append(f"    - flagged span: \"{a['quote']}\"")
                        if a.get("evidence_quote"):
                            lines.append(f"    - already shown in `{a.get('evidence_pid')}`: \"{a['evidence_quote']}\" "
                                         "(prefer CUT_SPAN / TRIM_CLAUSE of the flagged span, or KEEP_VOICE)")
            lines.append("")

    return "\n".join(lines)
