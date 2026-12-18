"""Author editorial memory (v4 Phase 4c): the author's own past decisions, fed back as few-shot.

Every author decision is already stored with the project: accepted suggestions, the author's own
rewrites (with the suggestion they replaced), kept originals, and book-wide "rule as voice"
rulings. This module reads that record (it writes nothing) and picks the decisions nearest to the
paragraphs in a packet, so the session LLM triages the way this author edits: overrides first,
because they are where the LLM was wrong.
"""
from __future__ import annotations

from typing import Any

from .editorial_corpus import load_editorial_corpus
from .state import ProjectState

MAX_EXAMPLES = 5
AUTHOR_PRESENT = {"terminal", "workbench"}
MAX_CHARS = 220
_OVERRIDE_WEIGHT = 1.5


def _clip(t: str) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= MAX_CHARS else t[:MAX_CHARS - 1] + "…"


def _ed_triggers() -> dict[str, set[str]]:
    try:
        return {d["id"]: set(d.get("triggers", [])) for d in load_editorial_corpus()}
    except Exception:  # noqa: BLE001 — a missing corpus only weakens retrieval
        return {}


def collect_decisions(state: ProjectState) -> list[dict[str, Any]]:
    """Every decided record (live or archived history) as a memory example."""
    eds = _ed_triggers()
    out: list[dict[str, Any]] = []
    for key, rec in (state.load_rewrites() or {}).items():
        if not isinstance(rec, dict):
            continue
        if rec.get("decided_by") not in AUTHOR_PRESENT:
            continue  # only decisions the author made in person teach the next batch
        status, source = rec.get("status"), rec.get("source", "llm")
        rules = set(rec.get("triggered_rules") or [])
        for ed in rec.get("rules_applied") or []:
            rules |= eds.get(ed, set())
        sup = rec.get("superseded_suggestion") or {}
        if source == "user" and status in {"approved", "applied"} and (sup.get("proposed_text") or sup.get("allow_delete")):
            kind, llm_text, final = "custom", sup.get("proposed_text", ""), rec.get("proposed_text", "")
        elif source == "llm" and status in {"approved", "applied"}:
            kind, llm_text, final = "accept", rec.get("proposed_text", ""), rec.get("proposed_text", "")
        elif status == "dismissed" and (rec.get("proposed_text") or rec.get("action") == "keep_voice"):
            kind, llm_text, final = "keep", rec.get("proposed_text", ""), rec.get("original_text", "")
        else:
            continue
        out.append({"key": key, "kind": kind, "rules": sorted(rules), "action": rec.get("action", ""),
                    "original": rec.get("original_text", ""), "llm": llm_text, "final": final})
    vb = state.load_voice_bible() or {}
    for r in vb.get("ruled_voice", []) or []:
        if isinstance(r, dict) and r.get("rule_id"):
            out.append({"key": f"ruling:{r['rule_id']}:{r.get('phrase', '*')}", "kind": "rule_voice",
                        "rules": [r["rule_id"]], "action": "", "original": r.get("phrase", "*"),
                        "llm": "", "final": r.get("why", "")})
    return out


def select_examples(state: ProjectState, triggered: set[str], limit: int = MAX_EXAMPLES) -> list[dict[str, Any]]:
    """Up to `limit` past decisions ranked by rule overlap (Jaccard), overrides weighted up."""
    scored = []
    for d in collect_decisions(state):
        rules = set(d["rules"])
        if not rules or not triggered:
            continue
        j = len(rules & triggered) / len(rules | triggered)
        if j <= 0:
            continue
        w = j * (_OVERRIDE_WEIGHT if d["kind"] in {"custom", "keep", "rule_voice"} else 1.0)
        scored.append((w, d))
    scored.sort(key=lambda x: -x[0])
    return [{**d, "original": _clip(d["original"]), "llm": _clip(d["llm"]), "final": _clip(d["final"])}
            for _w, d in scored[:limit]]


def format_examples(examples: list[dict[str, Any]]) -> list[str]:
    if not examples:
        return []
    lines = ["## Author's Decisions on This Book (match this ear)"]
    for e in examples:
        rules = ", ".join(e["rules"][:3])
        if e["kind"] == "custom":
            lines.append(f"- [{rules}] the author REWROTE the suggestion. Original: \"{e['original']}\" · "
                         f"suggested: \"{e['llm']}\" · author's text: \"{e['final']}\"")
        elif e["kind"] == "keep":
            lines.append(f"- [{rules}] the author KEPT the original over a {e['action'] or 'suggested'} edit: "
                         f"\"{e['original']}\"")
        elif e["kind"] == "rule_voice":
            lines.append(f"- [{rules}] ruled AUTHOR VOICE book-wide ('{e['original']}')"
                         + (f": {e['final']}" if e["final"] else ""))
        else:
            lines.append(f"- [{rules}] the author ACCEPTED a {e['action'] or 'suggested'} edit: \"{e['original']}\" → "
                         f"\"{e['final'] or '(deleted)'}\"")
    lines.append("")
    return lines
