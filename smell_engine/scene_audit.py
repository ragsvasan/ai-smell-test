"""Read-only Scene Reader (v4 Phase 4a): whole-scene semantic audits, validated before they count.

Static detectors cannot see a narrator explaining a beat the scene already dramatized, or
translating unspoken tension into psychological nouns. The session LLM can, given the WHOLE scene.
This mode asks it to read scenes and report only four semantic categories. It writes no prose;
`record_audits` keeps an issue only if it passes deterministic checks (live hash, verbatim quote
outside quoted speech, an earlier verbatim evidence passage for a restatement), so a hallucinated
finding never reaches the queue. A verified issue makes its paragraph a CANDIDATE, and a
CUT_SPAN / TRIM_CLAUSE of the cited sentence is treated like a closer cut (dropped names that the
evidence repeats become warnings).
"""
from __future__ import annotations

import hashlib
from typing import Any

from .nlp_utils import dialogue_spans
from .parser import Manuscript, Paragraph
from .state import ProjectState, atomic_write_json, read_json, utc_now_iso

SEMANTIC_CATEGORIES = {"narrated_restatement", "paraphrased_subtext", "mid_scene_thesis_gloss",
                       "thematic_scene_button"}
# Categories whose cited sentence may be CUT like a summary tail.
CUTTABLE_CATEGORIES = {"narrated_restatement", "thematic_scene_button", "mid_scene_thesis_gloss"}
MIN_QUOTE_WORDS = 5
MIN_EVIDENCE_WORDS = 4
MAX_SCENE_WORDS = 3500

CONTRACT = (
    "Read each scene whole. In a clean human scene, return `issues: []`: that is the expected answer for most "
    "scenes. Report an issue ONLY when deleting or trimming one specific narrator span removes redundant "
    "explanation while losing zero plot facts, sensory staging, or character voice. Allowed categories: "
    "narrated_restatement (the narrator explains a beat an EARLIER paragraph already dramatized: cite it as "
    "evidence_pid + evidence_quote), paraphrased_subtext (the narrator translates unspoken tension into abstract "
    "psychological nouns), mid_scene_thesis_gloss (the narrator steps out of scene time to state a general "
    "moral), thematic_scene_button (the closing sentence wraps the scene's theme in a bow). Every `quote` "
    "(5+ words) and `evidence_quote` (4+ words) must be copied VERBATIM from narration (never from quoted "
    "speech); anything else is discarded by the tool. Write no rewrites in this mode."
)


def _scene_hash(paras: list[Paragraph]) -> str:
    return hashlib.sha256("\n".join(p.content_hash for p in paras).encode()).hexdigest()[:16]


def _log_path(state: ProjectState):
    return state.dir / "scene_audits.json"


def load_scene_log(state: ProjectState) -> dict[str, Any]:
    return read_json(_log_path(state), default={}) or {}


def _tier1(report: dict[str, Any], scene_pids: list[str]) -> bool:
    """A scene worth a semantic read: any shape, closer, echo, defect, or voice-outlier signal."""
    paras = report.get("paragraphs", {})
    for pid in scene_pids:
        pr = paras.get(pid, {})
        if pr.get("findings") or pr.get("echo_hits") or pr.get("structural_notes") or pr.get("voice_outlier"):
            return True
    return False


def build_scene_audit_packet(state: ProjectState, manuscript: Manuscript, max_scenes: int = 1,
                             full_sweep: bool = False) -> dict[str, Any]:
    """Whole scenes (no window clipping) not yet scene-audited at their current text."""
    report = state.load_scan()
    log = load_scene_log(state)
    picked: list[dict[str, Any]] = []
    pending = 0
    for sc in manuscript.scenes:
        pids = [p.id for p in sc.paragraphs]
        rec = log.get(sc.id, {})
        sh = _scene_hash(sc.paragraphs)
        if not pids or (rec.get("scene_hash") == sh and rec.get("complete")):
            continue
        # a long scene is read in parts: resume after the last paragraph already read at this text
        start = 0
        if rec.get("scene_hash") == sh and rec.get("read_through") in pids:
            start = max(0, pids.index(rec["read_through"]) + 1 - 2)  # two paragraphs of overlap
        if not full_sweep and not _tier1(report, pids):
            continue
        pending += 1
        if len(picked) >= max_scenes:
            continue
        words = 0
        passages = []
        for p in sc.paragraphs[start:]:
            if words + p.word_count > MAX_SCENE_WORDS and passages:
                break
            words += p.word_count
            passages.append({"paragraph_id": p.id, "content_hash": p.content_hash, "text": p.text})
        picked.append({"scene_id": sc.id, "scene_hash": sh, "read_through": passages[-1]["paragraph_id"],
                       "craft_notes": (sc.craft_notes or "")[:4000], "passages": passages,
                       "truncated": passages[-1]["paragraph_id"] != pids[-1]})
    return {
        "packet_version": 4, "mode": "scene-audit", "generated_at": utc_now_iso(),
        "selection": "full-sweep" if full_sweep else "tier-1", "remaining_scenes": pending,
        "contract": CONTRACT, "scenes": picked,
        "submission_schema": {
            "mode": "scene-audit", "scene_ids": ["ch03:s02"],
            "scenes_read": [{"scene_id": "ch03:s02", "scene_hash": "<from the packet>",
                             "read_through": "<from the packet>"}],
            "audits": [{
                "paragraph_id": "ch03:s02:p007", "content_hash": "<from the packet>",
                "issues": [{"category": "narrated_restatement", "severity": "high",
                            "quote": "<verbatim narrator span, 5+ words>", "target_sentence": 1,
                            "evidence_pid": "ch03:s02:p005", "evidence_quote": "<verbatim, 4+ words>",
                            "recommended_action": "CUT_SPAN | TRIM_CLAUSE | KEEP_VOICE"}],
            }],
        },
    }


def format_scene_audit_markdown(packet: dict[str, Any]) -> str:
    lines = [f"# AI-Smell Scene Reader ({packet['selection']}) — {packet['remaining_scenes']} scene(s) pending", "",
             "## Contract", packet["contract"], ""]
    if not packet["scenes"]:
        lines.append("_No scenes left to read._")
    for sc in packet["scenes"]:
        lines.append(f"## Scene `{sc['scene_id']}`" + (" (truncated)" if sc["truncated"] else ""))
        if sc["craft_notes"]:
            lines += ["**Craft notes:**", sc["craft_notes"], ""]
        for p in sc["passages"]:
            lines += [f"### `{p['paragraph_id']}` (hash=`{p['content_hash']}`)", p["text"], ""]
    lines += ["## Submit (submit-audit)", "```json", __import__("json").dumps(packet["submission_schema"], indent=2), "```"]
    return "\n".join(lines)


def _verbatim_narration(quote: str, para: Paragraph, min_words: int) -> str | None:
    """None if `quote` is a verbatim narrator span of `para`, else the reason it is not."""
    q = (quote or "").strip()
    if len(q.split()) < min_words:
        return f"quote must be {min_words}+ words"
    at = para.text.find(q)
    if at < 0:
        return "quote is not verbatim in the paragraph"
    if any(s < at + len(q) and at < e for s, e in dialogue_spans(para.text, include_unquoted=False)):
        return "quote overlaps quoted speech"
    return None


_SERVER_KEYS = {"verified", "evidence_hash"}  # set by the tool only


def normalize_issue(issue: dict[str, Any]) -> dict[str, Any]:
    """Coerce an LLM-supplied issue to plain strings and strip fields only the tool may set."""
    out = {k: v for k, v in issue.items() if k not in _SERVER_KEYS}
    for k in ("category", "quote", "evidence_pid", "evidence_quote", "severity", "explanation",
              "recommended_action"):
        if k in out and not isinstance(out[k], str):
            out[k] = "" if out[k] is None else str(out[k])
    out["category"] = str(out.get("category", "")).strip().lower()
    return out


_CONTENT_RE = __import__("re").compile(r"[^\W\d_]{4,}")
_STOP = {"that", "this", "with", "from", "they", "them", "their", "there", "were", "what", "when", "which",
         "would", "could", "should", "have", "into", "about", "been", "then", "than", "your", "just"}


def _content(text: str) -> set[str]:
    return {w.lower().rstrip("s") for w in _CONTENT_RE.findall(text)} - _STOP


def validate_issue(issue: dict[str, Any], pid: str, p_map: dict[str, Paragraph],
                   scene_order: dict[str, list[str]]) -> str | None:
    """None if a semantic issue is grounded in the text; otherwise why it is rejected."""
    cat = issue.get("category")
    if cat not in SEMANTIC_CATEGORIES:
        return None  # legacy free-form audit categories keep their old (unvalidated, advisory) path
    para = p_map[pid]
    order = scene_order.get(para.scene_id, [])
    why = _verbatim_narration(str(issue.get("quote", "")), para, MIN_QUOTE_WORDS)
    if why:
        return why
    if cat == "thematic_scene_button" and (not order or order[-1] != pid):
        return "a thematic_scene_button must be in the scene's last paragraph"
    if cat == "narrated_restatement":
        ev = issue.get("evidence_pid")
        if ev not in p_map or p_map[ev].scene_id != para.scene_id:
            return "evidence_pid must be a paragraph of the same scene"
        if order.index(ev) >= order.index(pid):
            return "evidence_pid must come earlier in the scene"
        eq = str(issue.get("evidence_quote", "")).strip()
        why = _verbatim_narration(eq, p_map[ev], MIN_EVIDENCE_WORDS)
        if why:
            return f"evidence_quote: {why}"
        # the restatement must restate it: shared content words between the claim and the beat
        if len(_content(issue.get("quote", "")) & _content(p_map[ev].text)) < 2:
            return "quote shares too little with the evidence paragraph to be its restatement"
    return None


def mark_scenes_read(state: ProjectState, manuscript: Manuscript, scenes_read: list[Any],
                     skip: set[str] | None = None) -> list[str]:
    """Record scenes as read only for the exact text the packet served (echoed scene_hash) and only
    as far as it was served (read_through); a scene with rejected findings is not marked."""
    log = load_scene_log(state)
    by_id = {sc.id: sc for sc in manuscript.scenes}
    done = []
    for r in scenes_read:
        if not isinstance(r, dict):
            continue
        sc = by_id.get(str(r.get("scene_id", "")))
        if sc is None or sc.id in (skip or set()) or str(r.get("scene_hash", "")) != _scene_hash(sc.paragraphs):
            continue
        pids = [p.id for p in sc.paragraphs]
        through = str(r.get("read_through", ""))
        if through not in pids:
            continue
        prev = log.get(sc.id, {})
        if prev.get("scene_hash") == _scene_hash(sc.paragraphs) and prev.get("read_through") in pids:
            through = max(through, prev["read_through"], key=pids.index)
        log[sc.id] = {"scene_hash": _scene_hash(sc.paragraphs), "read_through": through,
                      "complete": through == pids[-1], "read_at": utc_now_iso()}
        done.append(sc.id)
    atomic_write_json(_log_path(state), log)
    return done


def cuttable_audit_quotes(audit_entry: dict[str, Any] | None, content_hash: str,
                          p_map: dict[str, Paragraph] | None = None) -> list[str]:
    """Verified quotes on this paragraph whose sentence may be cut like a summary tail. A
    restatement counts only while its evidence paragraph still reads as it did when verified."""
    if not audit_entry or audit_entry.get("content_hash") != content_hash:
        return []
    out = []
    for i in audit_entry.get("issues", []):
        if i.get("category") not in CUTTABLE_CATEGORIES or not i.get("verified"):
            continue
        if i.get("category") == "narrated_restatement":
            ev = (p_map or {}).get(i.get("evidence_pid", ""))
            if ev is None or ev.content_hash != i.get("evidence_hash"):
                continue
        out.append(str(i.get("quote", "")))
    return out
