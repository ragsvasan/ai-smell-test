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
import logging
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .cliche_detector import detect_chapter_ending_smells
from .editorial_corpus import directive_id_set
from .hooks import run_external_verifiers, run_post_apply_hook
from .fidelity import (
    _nlp as _fidelity_nlp,
    changed_sentence_indices,
    check_delete,
    check_fidelity,
    rebuild_paragraph,
    sentence_spans,
)


def _project_dir(state: ProjectState) -> Path:
    notes = state.project_notes_dir()
    if notes is not None:
        return notes.parent
    return state.target if state.target.is_dir() else state.target.parent


def fidelity_backend_ok() -> bool:
    return _fidelity_nlp() is not None
from .parser import Manuscript, Paragraph, _sha256
from .profiles import LoadedProfile
from .state import (
    ProjectState,
    anchor_matches,
    anchors_from_rows,
    archive_rewrite_record,
    stored_anchor,
    utc_now_iso,
    valid_decision_anchor,
)
from .static_analyzer import EM_DASH_RE, analyze_paragraph

logger = logging.getLogger(__name__)

ENTITY_RE = re.compile(r"(?<!^)(?<![.!?\"“‘—]\s)(?<![.!?\"“‘—])\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
COMMON_CAPS = {
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "The", "This", "That", "There",
    "These", "Those", "Here", "When", "Where", "While", "After", "Before", "Still",
    "Even", "Just", "Only", "Maybe", "Perhaps", "Suddenly", "Finally", "Really",
    "Actually", "Well", "Yes", "God", "Lord", "Not", "And", "But", "For", "Nor",
    "Yet", "Once", "Some", "Every", "Neither", "Either", "None", "Most", "Back",
}


# Rewrite record lifecycle. Only APPROVED records are ever written to the manuscript.
#   verified        -> passed the gate; an unreviewed suggestion awaiting the author
#   needs_revision  -> failed the gate; may only be approved with force + reason
#   approved        -> the author explicitly approved it (accept / custom / delete)
#   applied         -> written to disk
#   dismissed       -> author kept the original
#   orphaned        -> its paragraph changed or vanished; never applied (state.py archives it)
STATUS_VERIFIED = "verified"
STATUS_NEEDS_REVISION = "needs_revision"
STATUS_APPROVED = "approved"
STATUS_APPLIED = "applied"
STATUS_DISMISSED = "dismissed"
STATUS_ORPHANED = "orphaned"
STATUS_SUGGEST_KEEP = "suggest_keep"  # LLM triage: KEEP_VOICE — author confirms (dismiss) or rules it voice

_BLOCK_SYNTAX_RE = re.compile(r"\s*(?:#|\*\s*\*\s*\*|-{3,}|<!--|`{3}|~{3}|>|\||\[\^)")

LLM_ACTIONS = {"KEEP_VOICE": "keep_voice", "CUT_SPAN": "cut_span", "TRIM_CLAUSE": "trim_clause",
               "SURGICAL_REWRITE": "surgical"}
_ACTION_NAMES = "KEEP_VOICE, CUT_SPAN, TRIM_CLAUSE, or SURGICAL_REWRITE"


def resolve_llm_action(para: Paragraph, item: dict[str, Any]) -> tuple[str, str, bool, list[int] | None]:
    """Turn an LLM triage item into (action, proposed_text, allow_delete, target_sentences).

    CUT_SPAN and SURGICAL_REWRITE are rebuilt by the tool from sentence indices, so every sentence
    the LLM did not name is copied byte-for-byte. TRIM_CLAUSE deletes an exact clause inside named
    sentences (zero new words; the tool heals the seam's punctuation). A legacy free-form `proposed_text` with no action is
    still accepted as 'rewrite' but gets the strict free-form gate (cut cap, full diff).
    """
    raw = str(item.get("action", "") or "").strip().upper()
    if not raw:
        if "proposed_text" not in item:
            raise ValueError(f"action required: {_ACTION_NAMES}")
        return "rewrite", str(item.get("proposed_text", "")), bool(item.get("allow_delete", False)), None
    if raw not in LLM_ACTIONS:
        raise ValueError(f"Unknown action '{raw}'. Use {_ACTION_NAMES}.")
    action = LLM_ACTIONS[raw]
    n = len(sentence_spans(para.text))
    if action == "keep_voice":
        if not str(item.get("defense", "")).strip():
            raise ValueError("KEEP_VOICE needs a one-sentence 'defense'.")
        return action, para.text, False, []
    if action == "cut_span":
        if item.get("delete_paragraph"):
            return action, "", True, list(range(n))
        idx = item.get("cut_sentences")
        if not isinstance(idx, list) or not idx or not all(isinstance(i, int) and not isinstance(i, bool) for i in idx):
            raise ValueError("CUT_SPAN needs 'cut_sentences': [int, ...] or 'delete_paragraph': true.")
        if any(not (0 <= i < n) for i in idx):
            raise ValueError(f"CUT_SPAN sentence index out of range (paragraph has {n} sentences).")
        if len(set(idx)) >= n:
            return action, "", True, list(range(n))
        return action, rebuild_paragraph(para.text, {i: "" for i in idx}), False, sorted(set(idx))
    if action == "trim_clause":
        from .trim import resolve_trim_clause

        proposed, touched = resolve_trim_clause(para.text, item.get("trims"))  # TrimError is a ValueError
        return action, proposed, False, touched
    repl = item.get("replacements")
    if not isinstance(repl, dict) or not repl:
        raise ValueError('SURGICAL_REWRITE needs \'replacements\': {"<sentence index>": "<new text>"}.')
    try:
        mapping = {int(k): str(v) for k, v in repl.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError("SURGICAL_REWRITE replacement keys must be sentence indices.") from exc
    for i, v in mapping.items():
        if len(v.splitlines()) > 1 or any(ch in v for ch in "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"):
            raise ValueError(f"SURGICAL_REWRITE replacement {i} contains a line break; one sentence span stays one span.")
        if _BLOCK_SYNTAX_RE.match(v) or "```" in v or "~~~" in v or "<!--" in v:
            raise ValueError(f"SURGICAL_REWRITE replacement {i} contains markdown block syntax.")
    return action, rebuild_paragraph(para.text, mapping), False, sorted(mapping)


def _audit_quotes(state: ProjectState, para: Paragraph, manuscript: Manuscript | None) -> list[str]:
    from .scene_audit import cuttable_audit_quotes

    return cuttable_audit_quotes(state.load_audits().get(para.id), para.content_hash,
                                 manuscript.paragraph_map() if manuscript else None)


def _preceding_paragraphs(para: Paragraph, manuscript: Manuscript | None, k: int) -> str:
    """The k paragraphs before `para` in its scene (the NLI premise for an added clause)."""
    if manuscript is None:
        return ""
    sc = next((s for s in manuscript.scenes if s.id == para.scene_id), None)
    if sc is None:
        return ""
    ids = [p.id for p in sc.paragraphs]
    i = ids.index(para.id) if para.id in ids else 0
    return " ".join(p.text for p in sc.paragraphs[max(0, i - k):i])


def _deleted_runs(original: str, proposed: str) -> list[str]:
    """The word runs a pure deletion removed (for the NLI trim rule)."""
    import difflib

    a, b = original.split(), proposed.split()
    return [" ".join(a[i1:i2]) for tag, i1, i2, _j1, _j2 in
            difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag in {"delete", "replace"}]


class CompiledTargetError(RuntimeError):
    """An apply would write into a generated build artifact."""


class ApprovalRefused(Exception):
    """Raised when an author approval cannot be recorded (gate failure without force, stale record)."""

    def __init__(self, message: str, verification: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.verification = verification or {}


def paragraph_anchors(manuscript: Manuscript, state: ProjectState | None = None) -> dict[str, dict[str, Any]]:
    """Anchors for every paragraph; with `state`, remember the sequences so a later rescan can
    re-locate records made against this exact file state."""
    rows = [(p.id, p.file_path, p.char_start, p.content_hash) for p in manuscript.paragraphs]
    if state is not None:
        state.register_sequences(rows)
    return anchors_from_rows(rows)


def stored_suggestion_for(
    rewrites: dict[str, Any], para: Paragraph, anchor: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the stored suggestion for `para`, refusing if it was generated against different text.

    Never re-bind a record to whatever paragraph currently holds its ID: a delete or split
    above it shifts IDs, and re-binding silently overwrites the wrong paragraph.
    """
    rec = rewrites.get(para.id)
    if not rec or rec.get("status") not in {STATUS_VERIFIED, STATUS_NEEDS_REVISION, STATUS_APPROVED, STATUS_SUGGEST_KEEP}:
        raise ApprovalRefused(f"No pending suggestion for {para.id}. Use a custom rewrite instead.")
    if rec.get("status") != STATUS_SUGGEST_KEEP and not rec.get("proposed_text") and not rec.get("allow_delete"):
        raise ApprovalRefused(f"No pending suggestion for {para.id}. Use a custom rewrite instead.")
    if (
        rec.get("original_hash") != para.content_hash
        or (rec.get("file_path") and rec.get("file_path") != para.file_path)
        or not anchor_matches(rec, anchor)
    ):
        raise ApprovalRefused(
            f"Suggestion for {para.id} was written against different text (paragraph changed or IDs "
            "shifted). Re-scan and request a fresh rewrite; it will not be applied."
        )
    return rec


def record_author_approval(
    rewrites: dict[str, Any],
    para: Paragraph,
    proposed_text: str,
    verification: dict[str, Any],
    *,
    source: str,
    rationale: str,
    rules_applied: list[str],
    allow_delete: bool,
    force: bool = False,
    force_reason: str = "",
    anchor: dict[str, Any] | None = None,
    decided_by: str = "noninteractive",
) -> dict[str, Any]:
    """Record an explicit author approval. Gate failures require force AND a non-empty reason.
    `decided_by`: "terminal" / "workbench" (the author present) or "noninteractive" (a script or
    agent relaying a decision); only author-present decisions teach author memory and Gate 4."""
    reason = (force_reason or "").strip()
    if not verification.get("passed"):
        if not (force and reason):
            raise ApprovalRefused(
                "Rewrite failed the verification gate: "
                + "; ".join(verification.get("hard_failures", []) or ["unknown failure"])
                + ". Revise it, or approve explicitly with force and a reason.",
                verification,
            )
    entry = {
        "paragraph_id": para.id,
        "scene_id": para.scene_id,
        "file_path": para.file_path,
        "original_hash": para.content_hash,
        "original_text": para.text,
        "proposed_text": proposed_text,
        "allow_delete": allow_delete,
        "rationale": rationale,
        "rules_applied": rules_applied,
        "source": source,
        "verification": verification,
        "status": STATUS_APPROVED,
        "anchor": stored_anchor(anchor),
        "approved_at": utc_now_iso(),
        "submitted_at": utc_now_iso(),
        "decided_by": decided_by,
    }
    if not verification.get("passed"):
        entry["forced"] = True
        entry["force_reason"] = reason
    prior = rewrites.get(para.id)
    if prior and _prior_is_stale(prior, para, anchor):
        # Applied history, or a record made for other text / another copy of repeated text:
        # archive it (an orphaned approval is then reported), never overwrite or inherit from it.
        archive_rewrite_record(rewrites, para.id, prior)
    elif prior and source == "user":
        # Keep the LLM suggestion for this exact text so undoing the author's own rewrite can
        # restore it, however many times the author re-saved, accepted, or kept before.
        sup = prior.get("superseded_suggestion")
        if (
            not sup
            and prior.get("source", "llm") == "llm"
            and (prior.get("proposed_text") or prior.get("allow_delete"))
            and prior.get("status") in {STATUS_VERIFIED, STATUS_NEEDS_REVISION, STATUS_APPROVED, STATUS_DISMISSED}
        ):
            sup = {
                k: prior[k] for k in ("proposed_text", "allow_delete", "rationale", "rules_applied",
                                      "verification", "source", "submitted_at") if k in prior
            }
            sup["status"] = (
                STATUS_VERIFIED if prior.get("verification", {}).get("passed") else STATUS_NEEDS_REVISION
            )
        if sup:
            entry["superseded_suggestion"] = sup
    rewrites[para.id] = entry
    return entry


def add_ruled_voice(voice_bible: dict[str, Any] | None, rule_id: str, phrase: str, why: str = "") -> dict[str, Any]:
    """Record a book-wide 'Rule as author voice' ruling (rule_id + phrase, '*' = every match)."""
    vb = dict(voice_bible or {})
    rulings = [r for r in vb.get("ruled_voice", []) if isinstance(r, dict)]
    entry = {"rule_id": rule_id, "phrase": (phrase or "*").strip().lower() or "*", "why": why, "ruled_at": utc_now_iso()}
    if not any(r.get("rule_id") == entry["rule_id"] and r.get("phrase") == entry["phrase"] for r in rulings):
        rulings.append(entry)
    vb["ruled_voice"] = rulings
    return vb


def _prior_is_stale(prior: dict[str, Any], para: Paragraph, anchor: dict[str, Any] | None) -> bool:
    return (
        prior.get("status") == STATUS_APPLIED
        or prior.get("original_hash") != para.content_hash
        or (bool(prior.get("file_path")) and prior.get("file_path") != para.file_path)
        or not anchor_matches(prior, anchor)
    )


def suggestion_text_matches(stored: str, seen: Any) -> bool:
    """True when the text the author saw is exactly the stored suggestion.

    Only line endings and outer whitespace are normalised: an inserted paragraph break is a
    structural change (a SPLIT) the author must see, so it must not compare equal.
    """
    if not isinstance(seen, str):
        return False
    def _norm(t: str) -> str:
        return t.replace("\r\n", "\n").replace("\r", "\n").strip()
    return _norm(stored) == _norm(seen)


def record_dismissal(
    rewrites: dict[str, Any], para: Paragraph, anchor: dict[str, Any] | None = None,
    decided_by: str = "noninteractive",
) -> dict[str, Any]:
    """Mark `para` as kept-original without laundering a stale record.

    A prior record made against different text (IDs shifted) or applied history is archived
    first, so its proposed_text/verification can never be re-stamped with the current hash.
    """
    prior = rewrites.get(para.id)
    if prior and _prior_is_stale(prior, para, anchor):
        archive_rewrite_record(rewrites, para.id, prior)
    entry = rewrites.get(para.id, {})
    for k in ("approved_at", "forced", "force_reason"):
        entry.pop(k, None)
    entry.update({
        "paragraph_id": para.id,
        "scene_id": para.scene_id,
        "file_path": para.file_path,
        "original_hash": para.content_hash,
        "original_text": para.text,
        "status": STATUS_DISMISSED,
        "anchor": stored_anchor(anchor),
        "updated_at": utc_now_iso(),
        "decided_by": decided_by,
    })
    rewrites[para.id] = entry
    return entry


def _extract_entities(text: str) -> set[str]:
    ents: set[str] = set()
    for m in ENTITY_RE.finditer(text):
        val = m.group(1)
        if val not in COMMON_CAPS:
            ents.add(val)
    return ents


def _scene_craft_notes(para: Paragraph, manuscript: Manuscript | None) -> str:
    if manuscript is None:
        return ""
    for sc in manuscript.scenes:
        if sc.id == para.scene_id:
            return getattr(sc, "craft_notes", "") or ""
    return ""


def is_ruled_voice(finding: dict[str, Any], voice_bible: dict[str, Any] | None) -> bool:
    """True if the author ruled this rule/phrase as deliberate voice book-wide."""
    for r in (voice_bible or {}).get("ruled_voice", []) or []:
        if not isinstance(r, dict) or r.get("rule_id") != finding.get("rule_id"):
            continue
        phrase = " ".join((r.get("phrase") or "*").split()).lower()
        if phrase == "*" or phrase in " ".join(str(finding.get("match", "")).split()).lower():
            return True
    return False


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


_SUMMARY_COUNTS = {"one", "two", "both", "once", "twice"}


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
    author: bool = False,
    action: str = "rewrite",
    target_sentences: list[int] | None = None,
    llm: bool = False,
    audit_quotes: list[str] | None = None,
) -> dict[str, Any]:
    """Re-score a proposed rewrite: defect counts, closers, echoes, and fidelity invariants.

    `author=True` marks the author's own decision (CLI decide / live workbench): judgment checks
    become warnings. LLM submissions (`author=False`) get every check as a hard gate.
    `action` is 'rewrite' (free-form), 'surgical' (sentence-scoped; `target_sentences` lists the
    only sentences allowed to change), 'cut_span' (pure deletion of whole sentences) or
    'trim_clause' (pure deletion of a clause inside the target sentences).
    """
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
        warn_del: list[str] = []
        if voice_bible:
            for term in voice_bible.get("preserve_terms", []):
                if term in para.text:
                    hard_del.append(f"Deleting paragraph would drop required preserve_term '{term}'.")
        if ((voice_bible or {}).get("engine") or {}).get("require_spacy") and not fidelity_backend_ok():
            hard_del.append("Fidelity check DID NOT RUN: spaCy + en_core_web_sm are required (require_spacy) but unavailable.")
        scene_for_del, _f, _c, _s = _scene_context_text(para, manuscript)
        reasons = check_delete(para.text, scene_for_del)
        if reasons:
            msg = f"Deleting this paragraph removes story content ({', '.join(reasons)}); only the author may delete it."
            (warn_del if author else hard_del).append(msg)
        if llm and para.word_count > 40 and not any(
            f.get("category") == "closer" for f in orig_report.get("findings", [])
        ):
            hard_del.append(
                f"An LLM may not delete a {para.word_count}-word paragraph; only short flagged closers/summaries "
                "can be cut whole. Cut specific sentences, or leave it to the author."
            )
        return {
            "passed": len(hard_del) == 0,
            "hard_failures": hard_del,
            "warnings": warn_del,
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

    # Book-wide "Rule as author voice" rulings never count against a rewrite.
    before_findings = [f for f in before["findings"] if not is_ruled_voice(f, voice_bible)]
    after_findings = [f for f in after_findings if not is_ruled_voice(f, voice_bible)]

    # A defect inside the ORIGINAL's verbatim-locked speech cannot be fixed by an LLM rewrite (the
    # quote is locked), so for an LLM it never counts as "left unresolved"; it stays a CANDIDATE
    # for the author. Only those same defects are excused on the after side: anything new
    # (a split segment that merely looks like speech, a term added to a quote) still counts, and
    # the author path (quotes not locked) counts everything.
    locked_before = {(f["rule_id"], f["match"].lower()) for f in before_findings if f.get("in_locked_speech")}

    def _defects(fs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [f for f in fs if f["severity"] in {"severe", "structural"}
                and not (llm and f.get("in_locked_speech") and (f["rule_id"], f["match"].lower()) in locked_before)]

    before_def = _defects(before_findings)
    after_def = _defects(after_findings)
    before_matches = {(f["rule_id"], f["match"].lower()) for f in before_def}
    introduced = [f for f in after_def if (f["rule_id"], f["match"].lower()) not in before_matches]
    before_lex, after_lex = len(before_def), len(after_def)

    # 1. Instance-count non-regression on objective DEFECTS (shapes never block).
    if introduced or after_lex > before_lex:
        samples = ", ".join(f"{f['rule_name']}: '{f['match']}'" for f in introduced[:4]) or "see remaining findings"
        hard_failures.append(f"Rewrite introduced defect(s) ({before_lex} -> {after_lex}): {samples}")
    elif before_lex and after_lex >= before_lex:
        samples = ", ".join(f"{f['rule_name']} ('{f['match']}')" for f in after_def[:3])
        msg = f"Rewrite left existing defect(s) unresolved: {samples}"
        (hard_failures if llm else warnings).append(msg)

    # 1b. Sentence-scope invariant: only declared sentences may change; cuts are visible.
    orig_sentences = len(sentence_spans(para.text))
    changed = changed_sentence_indices(para.text, proposed_clean)
    if action in {"surgical", "trim_clause"} and target_sentences is not None:
        stray = [i for i in changed if i not in set(target_sentences)]
        if stray:
            hard_failures.append(f"Sentence(s) outside the declared targets were modified: {stray}")
    if action == "trim_clause":
        from .trim import is_pure_deletion

        if not is_pure_deletion(para.text, proposed_clean):
            hard_failures.append("TRIM_CLAUSE text adds or reorders words; a trim may only delete.")
    if llm and not allow_length_change and action == "rewrite" and orig_sentences >= 2:
        kept_ratio = len(proposed_clean.split()) / max(para.word_count, 1)
        if kept_ratio < 0.65:
            hard_failures.append(
                f"Free-form rewrite removes {round((1 - kept_ratio) * 100)}% of a {orig_sentences}-sentence paragraph; "
                "submit it as CUT_SPAN (whole sentences) or SURGICAL_REWRITE so the cut is explicit."
            )
    # A cut whose every removed sentence carries a flagged closer/summary is the canonical fix
    # (cut the summary tail, never invent) and is shown struck through: exempt from the trim cap.
    closer_starts = [f.get("start") for f in orig_report.get("findings", [])
                     if f.get("category") == "closer" and isinstance(f.get("start"), int)]
    spans_o = sentence_spans(para.text)
    real_closer_starts = list(closer_starts)
    # A verified scene audit (restatement / button / gloss) marks its quoted sentence for the name
    # downgrade below, but never earns the trim-cap exemption (that is for real closer tails).
    for q in audit_quotes or []:
        at = para.text.find(q) if q else -1
        if at >= 0:
            closer_starts.append(at)
    real_closer_cut = bool(
        action in {"cut_span", "trim_clause"} and target_sentences and real_closer_starts
        and all(0 <= i < len(spans_o) and any(spans_o[i][0] <= s < spans_o[i][1] for s in real_closer_starts)
                for i in target_sentences))
    closer_targets = bool(
        action in {"cut_span", "trim_clause"} and target_sentences and closer_starts
        and all(0 <= i < len(spans_o) and any(spans_o[i][0] <= s < spans_o[i][1] for s in closer_starts)
                for i in target_sentences)
    )
    # The trim-cap exemption is for cutting a summary tail, not for gutting the paragraph behind one.
    closer_cut = (real_closer_cut and para.word_count - len(proposed_clean.split()) <= 25
                  and len(proposed_clean.split()) >= 0.4 * para.word_count)
    # Every LLM-origin edit (surgical, cut, free-form, or a non-interactive custom decision) may
    # trim, not gut: the cap applies whatever action the text arrived under.
    if llm and not closer_cut and (
            orig_sentences >= 3 or (orig_sentences == 2 and para.word_count > 25)):
        kept_ratio = len(proposed_clean.split()) / max(para.word_count, 1)
        if kept_ratio < 0.5 or len(changed) * 2 > orig_sentences:
            hard_failures.append(
                f"Edit removes or rewrites too much of a {orig_sentences}-sentence paragraph "
                f"({len(changed)} sentences, {round((1 - kept_ratio) * 100)}% of words); an LLM may trim, "
                "not gut, a paragraph. Leave larger cuts to the author."
            )
    if llm and orig_sentences == 1 and para.word_count >= 20 and not allow_length_change:
        kept_ratio = len(proposed_clean.split()) / max(para.word_count, 1)
        if kept_ratio < 0.4:
            hard_failures.append(
                f"Edit cuts {round((1 - kept_ratio) * 100)}% of a one-sentence paragraph; an LLM may trim, "
                "not gut, it. Leave larger cuts to the author."
            )
    if llm and not allow_length_change and action in {"surgical", "rewrite"} and para.word_count >= 25:
        grow = len(proposed_clean.split()) / max(para.word_count, 1)
        if grow > 1.5:
            hard_failures.append(
                f"Rewrite pads the paragraph to {round(grow * 100)}% of its length; an LLM line edit may not add "
                "half again as many words."
            )
    if True:  # author or LLM: a decision may never change how the file parses (force is the escape)
        # The edited text must still parse as plain prose paragraphs: no fences, headings, rules,
        # tables, quotes-blocks, comments, or exotic line separators that change how the file parses.
        if any(ch in proposed_clean for ch in "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"):
            hard_failures.append("Rewrite contains a non-newline line separator (U+2028/U+2029 etc.).")
        for seg in segments:
            if any(_BLOCK_SYNTAX_RE.match(line) for line in seg.splitlines() if line.strip()) or len(seg.splitlines()) > 1:
                hard_failures.append("Rewrite introduces markdown block syntax or a line break inside a paragraph.")
                break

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

    # 4. Fidelity: open-set grounding (names, numbers, time markers, quotes, speakers, POV, tense)
    fid = check_fidelity(
        para.text,
        proposed_clean,
        scene_text,
        craft_notes=_scene_craft_notes(para, manuscript),
        allow_new_facts=allow_new_facts,
        strict=llm,
        require_spacy=bool(((voice_bible or {}).get("engine") or {}).get("require_spacy")),
        # Shapes (negation pivots, dash antitheses) are demoted to structural-soft for queueing, but
        # rewriting the flagged span is still the sanctioned fix.
        # Closer hits are excluded: their match can be the whole paragraph, which would switch the
        # negation/meaning checks off for it (closer cuts have their own path above).
        flagged_phrases=[str(f.get("match", "")) for f in orig_report.get("findings", [])
                         if f.get("severity") in {"severe", "structural", "structural-soft"}
                         and f.get("category") != "closer"
                         and len(str(f.get("match", "")).split()) < max(para.word_count, 1)],
    )
    if closer_targets:
        # Cutting a flagged summary/closer sentence may drop the numbers or names it restates; the
        # author sees the cut struck through with this note and decides. Summary counts in words
        # ("two sisters, one house") are restatement; a name or a figure ("Clara", "1942") the
        # cut erases from the whole scene stays a block.
        elsewhere_raw = scene_text.replace(para.text, " ") + " " + proposed_clean
        elsewhere = elsewhere_raw.lower()

        def _named_elsewhere(name: str) -> bool:
            # A name counts only capitalised: "Smoke rose" never names Rose. A name that is also an
            # ordinary word in this scene ("rose", "will") must be capitalised mid-sentence, since
            # a sentence-initial "Will" may be the verb.
            hits = list(re.finditer(rf"\b{re.escape(name)}\b", elsewhere_raw, re.IGNORECASE))
            homograph = any(m.group(0)[:1].islower() for m in hits)
            for m in hits:
                if not m.group(0)[:1].isupper():
                    continue
                before = elsewhere_raw[:m.start()].rstrip(" \t\"'“‘(")
                if not homograph or (before and before[-1] not in ".!?\n"):
                    return True
            return False

        def _restated(h: str) -> bool:
            items = [x.strip() for x in h.split(":", 1)[-1].split(",") if x.strip()]
            # Only the smallest summary counts ("two sisters, one house") are restatement by default;
            # any other number ("the twelve ledgers") must still appear in the scene.
            if h.startswith("Name"):
                return bool(items) and all(_named_elsewhere(x) for x in items)
            return bool(items) and all(
                x.lower() in _SUMMARY_COUNTS or re.search(rf"\b{re.escape(x.lower())}\b", elsewhere)
                for x in items)

        moved = [h for h in fid["hard"] if h.startswith(("Number(s) dropped", "Name(s) dropped")) and _restated(h)]
        fid["hard"] = [h for h in fid["hard"] if h not in moved]
        warnings.extend(f"Closer cut — {h}" for h in moved)
    if author:
        # The author's own judgment: POV/tense notes become warnings, never blocks.
        warnings.extend(h for h in fid["hard"] if h.startswith(("POV drift", "Tense drift")))
        fid["hard"] = [h for h in fid["hard"] if not h.startswith(("POV drift", "Tense drift"))]
    hard_failures.extend(fid["hard"])
    warnings.extend(fid["warnings"])

    # 4b. Layer B: local NLI (additive; LLM edits only). It can add a block, never remove one.
    nli_ran: bool | None = None
    if llm and action != "keep_voice":
        from .nli_gate import check_nli

        engine = (voice_bible or {}).get("engine") or {}
        nli = check_nli(
            para.text, proposed_clean, action, changed,
            # the same spans check_fidelity treats as flagged (never closers or whole-paragraph
            # matches), plus verified scene-audit quotes
            flagged_spans=[str(f.get("match", "")) for f in orig_report.get("findings", [])
                           if f.get("severity") in {"severe", "structural", "structural-soft"}
                           and f.get("category") != "closer"
                           and len(str(f.get("match", "")).split()) < max(para.word_count, 1)]
                          + list(audit_quotes or []),
            scene_window=_preceding_paragraphs(para, manuscript, 3),
            trimmed_spans=_deleted_runs(para.text, proposed_clean) if action == "trim_clause" else None,
        )
        nli_ran = nli["ran"]
        if nli["ran"]:
            hard_failures.extend(nli["hard"])
        elif action not in {"cut_span"} and proposed_clean:
            if engine.get("require_nli"):
                hard_failures.append("NLI check DID NOT RUN: the local NLI model is required (require_nli) but is "
                                     "not installed, failed verification, or onnxruntime is missing; run "
                                     "`novel_smell.py install-nli --status`.")
            else:
                warnings.append("Semantic (NLI) check not run: only the deterministic gate judged this edit.")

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
        "new_nouns": fid["new_nouns"],
        "fidelity_backend": fid["backend"],
        "nli_ran": nli_ran,  # None: not applicable (author decision / keep); False: model unavailable
        "changed_sentences": changed,
        "action": action,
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


def gate_author_decision(
    para: Paragraph,
    proposed: str,
    profile: LoadedProfile,
    scan_report: dict[str, Any],
    *,
    state: ProjectState,
    manuscript: Manuscript | None,
    kind: str,
    author_present: bool,
    existing: dict[str, Any] | None = None,
    allow_delete: bool = False,
) -> dict[str, Any]:
    """The one gate every author decision (accept / custom / delete) goes through.

    `author_present` is a human at a terminal or the token-holding live workbench: judgment checks
    become warnings and custom text gets the relaxed fact check. Anything else (agents, scripts,
    decisions files) gets the full LLM gate. Accepting a stored suggestion re-checks it under the
    action it was submitted with and never drops the failures it was stored with, so a
    `needs_revision` suggestion can only be approved with --force by a present author.
    """
    action, targets = "rewrite", None
    if kind == "accept" and existing:
        action = existing.get("action") or "rewrite"
        targets = existing.get("target_sentences")
        if action == "keep_voice":
            action, targets = "rewrite", None
    ver = verify_rewrite(
        para, proposed, profile, scan_report,
        voice_bible=state.load_voice_bible(),
        manuscript=manuscript,
        allow_delete=allow_delete,
        allow_new_facts=(kind == "custom" and author_present),
        author=author_present,
        llm=not author_present,
        action=action,
        target_sentences=targets,
        audit_quotes=_audit_quotes(state, para, manuscript),
    )
    hard = list(ver.get("hard_failures", []))
    if proposed.strip():
        ext_hard, ext_warn = run_external_verifiers(state.dir, proposed, project_root=_project_dir(state))
        hard.extend(ext_hard)
        ver.setdefault("warnings", []).extend(ext_warn)
    if kind == "accept" and existing:
        for h in (existing.get("verification") or {}).get("hard_failures", []) or []:
            if h not in hard:
                hard.append(f"(failed at submission) {h}")
    ver["hard_failures"] = hard
    ver["passed"] = not hard
    return ver


def record_audits(state: ProjectState, payload: dict[str, Any], manuscript: Manuscript | None = None) -> dict[str, Any]:
    """Store LLM deep-prose audit findings (with content_hash for split/delete resilience).

    Semantic findings (scene-audit categories) are kept only when grounded in the live text; a kept
    one reopens its scene for triage. A scene-audit submission is read-only: it never moves a
    scene's queue status forward, and it marks a scene read only for the packet hash it echoes."""
    from .queue_builder import needs_triage
    from .scene_audit import SEMANTIC_CATEGORIES, mark_scenes_read, normalize_issue, validate_issue

    audits = state.load_audits()
    queue = state.load_queue()
    p_map = manuscript.paragraph_map() if manuscript else {}
    scene_order = ({sc.id: [p.id for p in sc.paragraphs] for sc in manuscript.scenes} if manuscript else {})
    added = 0
    rejected: list[dict[str, Any]] = []
    newly_verified: set[str] = set()
    scene_mode = payload.get("mode") == "scene-audit"

    for entry in payload.get("audits", []) or []:
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("paragraph_id") or "")
        issues = [normalize_issue(i) for i in entry.get("issues", []) or [] if isinstance(i, dict)]
        if not pid:
            continue
        semantic = [i for i in issues if i["category"] in SEMANTIC_CATEGORIES]
        if semantic:
            # Semantic findings count only when grounded: the live paragraph, verbatim quotes.
            if pid not in p_map:
                rejected.extend({"paragraph_id": pid, "category": i["category"], "reason": "unknown paragraph"}
                                for i in semantic)
                issues = [i for i in issues if i not in semantic]
            elif entry.get("content_hash") != p_map[pid].content_hash:
                rejected.extend({"paragraph_id": pid, "category": i["category"],
                                 "reason": "content_hash is missing or stale"} for i in semantic)
                issues = [i for i in issues if i not in semantic]
            else:
                kept = []
                for i in issues:
                    why = validate_issue(i, pid, p_map, scene_order)
                    if why:
                        rejected.append({"paragraph_id": pid, "category": i["category"], "reason": why})
                        continue
                    if i["category"] in SEMANTIC_CATEGORIES:
                        i = {**i, "verified": True}
                        if i.get("evidence_pid") in p_map:
                            i["evidence_hash"] = p_map[i["evidence_pid"]].content_hash
                        newly_verified.add(pid)
                    kept.append(i)
                issues = kept
        if not issues:
            continue  # nothing grounded: the paragraph does not become a candidate
        audits[pid] = {
            "paragraph_id": pid,
            "content_hash": p_map[pid].content_hash if pid in p_map else str(entry.get("content_hash", "")),
            "audited_at": utc_now_iso(),
            "issues": issues,
        }
        added += len(issues)

    state.save_audits(audits)

    rewrites = state.load_rewrites()
    triaged = {STATUS_VERIFIED, STATUS_SUGGEST_KEEP, STATUS_APPROVED, STATUS_DISMISSED, STATUS_APPLIED}
    audited_scenes = {str(x) for x in payload.get("scene_ids", []) or []}
    for item in queue["items"]:
        if not scene_mode and item["scene_id"] in audited_scenes and item["status"] == "pending":
            item["status"] = "audited"
            item["updated_at"] = utc_now_iso()
        # A newly verified finding with no live triage record reopens its scene now, not at rescan.
        for pid in item["paragraph_ids"]:
            rec = rewrites.get(pid) or {}
            live = rec.get("status") in triaged and pid in p_map and rec.get("original_hash") == p_map[pid].content_hash
            if pid in newly_verified and not live and item["status"] != "pending":
                item["status"] = "pending"
                item["updated_at"] = utc_now_iso()
        scene_issue_count = sum(len(audits.get(pid, {}).get("issues", [])) for pid in item["paragraph_ids"])
        if scene_issue_count > 0:
            item["priority_score"] = min(100, item["static_priority"] + min(25, scene_issue_count * 10))

    state.save_queue(queue)
    read: list[str] = []
    if manuscript is not None and scene_mode:
        bad_scenes = {p_map[r["paragraph_id"]].scene_id for r in rejected if r.get("paragraph_id") in p_map}
        read = mark_scenes_read(state, manuscript, payload.get("scenes_read", []) or [], skip=bad_scenes)
    return {"paragraphs_audited": len(payload.get("audits", []) or []), "issues_recorded": added,
            "rejected": rejected, "scenes_read": read}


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
    anchors = paragraph_anchors(manuscript, state)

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
        if not expected_hash:
            results.append({
                "paragraph_id": pid,
                "passed": False,
                "error": "original_hash required (copy passage.content_hash from the packet).",
            })
            failed_count += 1
            continue
        if expected_hash != para.content_hash:
            results.append({
                "paragraph_id": pid,
                "passed": False,
                "error": f"Hash mismatch (expected {expected_hash}, live file has {para.content_hash}). Re-scan first.",
            })
            failed_count += 1
            continue

        try:
            action, proposed, allow_del, targets = resolve_llm_action(para, item)
        except ValueError as exc:
            results.append({"paragraph_id": pid, "passed": False, "error": str(exc)})
            failed_count += 1
            continue

        if action == "keep_voice":
            verification = {
                "passed": True, "hard_failures": [], "warnings": [], "action": "keep_voice",
                "defense": str(item.get("defense", "")).strip(),
            }
        else:
            # The LLM may not relax its own gate: allow_new_facts / allow_length_change are
            # author-only switches and are ignored on this path even if the payload sets them.
            verification = verify_rewrite(
                para,
                proposed,
                profile,
                scan_report,
                voice_bible=voice_bible,
                manuscript=manuscript,
                allow_length_change=False,
                allow_delete=allow_del,
                allow_new_facts=False,
                llm=True,
                action=action,
                target_sentences=targets,
                audit_quotes=_audit_quotes(state, para, manuscript),
            )
        if action != "keep_voice" and proposed.strip():
            ext_hard, ext_warn = run_external_verifiers(state.dir, proposed, project_root=_project_dir(state))
            if ext_hard:
                verification["hard_failures"] = list(verification.get("hard_failures", [])) + ext_hard
                verification["passed"] = False
            if ext_warn:
                verification.setdefault("warnings", []).extend(ext_warn)
        ignored_flags = [f for f in ("allow_new_facts", "allow_length_change") if item.get(f)]
        if ignored_flags:
            verification.setdefault("warnings", []).append(
                f"Ignored author-only flag(s) in LLM submission: {', '.join(ignored_flags)}"
            )

        prior = rewrites_store.get(pid)
        if prior and _prior_is_stale(prior, para, anchors.get(pid)):
            archive_rewrite_record(rewrites_store, pid, prior)
            prior = None
        if prior and prior.get("status") in {STATUS_APPROVED, STATUS_DISMISSED}:
            # The author already decided on this exact text; an LLM may not overwrite that.
            results.append({
                "paragraph_id": pid,
                "passed": False,
                "error": "Author already decided this paragraph; undo that decision first.",
            })
            failed_count += 1
            continue

        if action == "keep_voice":
            status = STATUS_SUGGEST_KEEP
        else:
            status = STATUS_VERIFIED if verification["passed"] else STATUS_NEEDS_REVISION
        known_ed = directive_id_set()
        rules_applied = [str(r).strip() for r in item.get("rules_applied", []) if str(r).strip()]
        unknown_ed = [r for r in rules_applied if r not in known_ed]
        if unknown_ed:
            verification.setdefault("warnings", []).append(
                f"Unknown editorial_corpus rule ID(s) cited: {', '.join(unknown_ed)}"
            )

        cur_anchor = anchors.get(pid, {})
        rewrites_store[pid] = {
            "paragraph_id": pid,
            "anchor": stored_anchor(cur_anchor),
            "scene_id": para.scene_id,
            "file_path": para.file_path,
            "original_hash": para.content_hash,
            "original_text": para.text,
            "proposed_text": proposed.strip(),
            "allow_delete": allow_del,
            "rationale": item.get("rationale", "") or item.get("defense", ""),
            "rules_applied": rules_applied,
            # the static rules that put this paragraph in the queue (author-memory retrieval key)
            "triggered_rules": sorted({str(f.get("rule_id")) for f in
                                       (scan_report.get("paragraphs", {}).get(pid, {}).get("findings", []))
                                       if f.get("rule_id")}),
            "source": "llm",
            "action": action,
            "target_sentences": targets,
            "suggest_rule_as_voice": item.get("suggest_rule_as_voice") if action == "keep_voice" else None,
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

    # A scene leaves the queue only when EVERY candidate paragraph in it has a live triage record
    # (suggestion, keep-voice, or author decision) — declaring scene_ids alone changes nothing.
    from .queue_builder import needs_triage

    para_reports = scan_report.get("paragraphs", {})
    live_audits = state.load_audits()
    triaged_statuses = {STATUS_VERIFIED, STATUS_SUGGEST_KEEP, STATUS_APPROVED, STATUS_DISMISSED, STATUS_APPLIED}
    for q_item in queue["items"]:
        # the same predicate next-batch serves by: a candidate, or a paragraph with a live audit
        cand = [pid for pid in q_item.get("paragraph_ids", [])
                if needs_triage(para_reports.get(pid, {}), live_audits.get(pid))]
        if not cand or q_item["status"] not in {"pending", "audited"}:
            continue
        if all(rewrites_store.get(pid, {}).get("status") in triaged_statuses for pid in cand):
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
    """Preview diff for gate-passed suggestions and author-approved rewrites (read-only)."""
    rewrites = state.load_rewrites()
    p_map = manuscript.paragraph_map()
    anchors = paragraph_anchors(manuscript, state)

    by_file: dict[Path, list[tuple[Paragraph, dict[str, Any]]]] = defaultdict(list)
    for pid, rw in rewrites.items():
        if rw.get("status") not in {STATUS_VERIFIED, STATUS_APPROVED}:
            continue
        if rw.get("original_hash") != getattr(p_map.get(pid), "content_hash", None):
            continue
        if rw.get("file_path") != p_map[pid].file_path or not anchor_matches(rw, anchors.get(pid)):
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
    allow_compiled: bool = False,
) -> dict[str, Any]:
    """Atomically patch AUTHOR-APPROVED rewrites (including splits and deletes) into source files.

    Gate-passed suggestions (`verified`) are never written: the author must approve each one
    via `decide`, the live workbench, or `apply-decisions`.
    """
    rewrites = state.load_rewrites()
    p_map = manuscript.paragraph_map()
    anchors = paragraph_anchors(manuscript, state)

    unplaceable_approvals = 0
    by_file: dict[Path, list[tuple[Paragraph, dict[str, Any]]]] = defaultdict(list)
    for pid, rw in rewrites.items():
        if rw.get("status") != STATUS_APPROVED:
            continue
        if only_paragraph_ids and pid not in only_paragraph_ids:
            continue
        if pid not in p_map:
            unplaceable_approvals += 1  # its paragraph no longer exists: never a silent no-op
            continue
        if not rw.get("allow_delete") and rw.get("proposed_text", "").strip() == p_map[pid].text.strip():
            continue  # identical to the original: nothing to write
        if rw.get("file_path") != p_map[pid].file_path:
            unplaceable_approvals += 1  # IDs renumbered across files: never write into another file
            continue
        if rw.get("original_hash") != p_map[pid].content_hash:
            # Paragraph changed since approval: skip it and still apply the rest.
            unplaceable_approvals += 1
            continue
        if not anchor_matches(rw, anchors.get(pid)):
            # Duplicated text whose neighbours changed: cannot prove this is the paragraph the
            # author approved, so never write it (a rescan archives it as orphaned).
            unplaceable_approvals += 1
            continue
        by_file[Path(p_map[pid].file_path)].append((p_map[pid], rw))

    # Pending suggestions that match live text but were never approved: report them so a
    # zero-write apply is never a silent no-op.
    skipped_unapproved = sum(
        1 for pid, rw in rewrites.items()
        if rw.get("status") in {STATUS_VERIFIED, STATUS_NEEDS_REVISION}
        and pid in p_map
        and (not only_paragraph_ids or pid in only_paragraph_ids)
        and rw.get("original_hash") == p_map[pid].content_hash
    )
    hints = []
    if skipped_unapproved:
        hints.append(
            f"{skipped_unapproved} suggestion(s) await author approval and were not applied. "
            "Review with `review-one`, then `decide --action accept|custom|delete`."
        )
    if unplaceable_approvals:
        hints.append(
            f"{unplaceable_approvals} approved rewrite(s) could not be placed (paragraph changed or "
            "repeated text moved); re-scan and re-approve them."
        )
    hint = " ".join(hints)

    if not by_file:
        return {
            "files_modified": 0, "paragraphs_applied": 0, "backups": [], "dry_run": dry_run,
            "skipped_unapproved": skipped_unapproved, "unplaceable_approvals": unplaceable_approvals,
            "hint": hint,
        }

    compiled = set(getattr(manuscript, "compiled_files", []) or [])
    blocked = sorted(str(f) for f in by_file if str(f) in compiled)
    if blocked and not allow_compiled and not dry_run:
        raise CompiledTargetError(
            "Refusing to edit generated file(s) "
            + ", ".join(Path(b).name for b in blocked)
            + ": they are rebuilt from the project's sources and your edits would be lost. Point the tool at "
            "the source files (scan --source drafts|manuscript), or pass --allow-compiled to edit anyway."
        )

    planned: list[tuple[Path, str, list[tuple[Paragraph, dict[str, Any]]]]] = []
    for fpath in sorted(by_file):
        _, patched = _compute_patched_file_text(fpath, by_file[fpath])
        planned.append((fpath, patched, by_file[fpath]))

    backups: list[str] = []
    applied_pids: list[str] = []

    post_hook: dict[str, Any] | None = None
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
        post_hook = run_post_apply_hook(state.dir, project_dir=_project_dir(state))
        if post_hook and (not post_hook.get("ran") or post_hook.get("returncode") != 0):
            post_hook["failed"] = True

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

    if post_hook and post_hook.get("failed"):
        tail = " / ".join(post_hook.get("output_tail") or [post_hook.get("error", "")])
        hint = (hint + " " if hint else "") + (
            f"POST-APPLY HOOK FAILED (exit {post_hook.get('returncode', 'did not run')}): {tail}. "
            "The edit IS applied; the gate did not pass."
        )
    return {
        "skipped_unapproved": skipped_unapproved,
        "unplaceable_approvals": unplaceable_approvals,
        "hint": hint,
        "post_apply_hook": post_hook,
        "post_apply_hook_failed": bool(post_hook and post_hook.get("failed")),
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
    anchors = paragraph_anchors(manuscript, state)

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
        # Every decision must prove it was made against this paragraph's current text;
        # a missing hash would let a stale export bind to whatever now holds this ID.
        exported_hash = d.get("original_hash")
        if (
            not exported_hash
            or exported_hash != para.content_hash
            or not valid_decision_anchor(d.get("anchor"))
            or not anchor_matches({"anchor": d.get("anchor")}, anchors.get(pid))
        ):
            warnings.append({
                "paragraph_id": pid,
                "hard_failures": [
                    "Decision has no original_hash, the paragraph changed since export, or its "
                    "repeated text moved (anchor mismatch); skipped."
                ],
                "warnings": [],
            })
            continue
        if action == "dismissed":
            record_dismissal(rewrites, para, anchors.get(pid))
            dismissed += 1
            continue

        if action not in {"accepted", "custom", "delete"}:
            warnings.append({"paragraph_id": pid, "hard_failures": [f"Unknown action '{action}'"], "warnings": []})
            continue
        prior = rewrites.get(pid, {})
        if action == "accepted":
            try:
                rec = stored_suggestion_for(rewrites, para, anchors.get(pid))
            except ApprovalRefused as exc:
                warnings.append({"paragraph_id": pid, "hard_failures": [str(exc)], "warnings": []})
                continue
            if rec.get("status") == STATUS_SUGGEST_KEEP:
                record_dismissal(rewrites, para, anchors.get(pid))  # accepting KEEP_VOICE = keep original
                dismissed += 1
                continue
            if not suggestion_text_matches(rec.get("proposed_text", ""), d.get("proposed_text")):
                warnings.append({
                    "paragraph_id": pid,
                    "hard_failures": ["Stored suggestion differs from the text you accepted; skipped. Re-export."],
                    "warnings": [],
                })
                continue
            proposed = rec.get("proposed_text", "")
            allow_del = bool(rec.get("allow_delete", False))
            rationale = rec.get("rationale", "")
            rules = rec.get("rules_applied", [])
            source = rec.get("source", "llm")
        else:
            proposed = (d.get("proposed_text") or "").strip() if action == "custom" else ""
            allow_del = action == "delete"
            if not proposed and not allow_del:
                continue
            rationale = "Author deleted paragraph" if allow_del else "Author custom rewrite"
            rules = []
            source = "user"

        # A decisions file can be hand-written by anyone (including an agent), so it gets the
        # full gate: no relaxed fact check and no forced approvals. Use the live workbench or
        # an interactive `decide` for those.
        ver = gate_author_decision(
            para, proposed, profile, scan_report, state=state, manuscript=manuscript,
            kind={"accepted": "accept"}.get(action, action), author_present=False,
            existing=rec if action == "accepted" else None, allow_delete=allow_del,
        )
        try:
            record_author_approval(
                rewrites, para, proposed, ver,
                source=source, rationale=rationale, rules_applied=rules, allow_delete=allow_del,
                anchor=anchors.get(pid),
            )
        except ApprovalRefused as exc:
            live_prior = rewrites.get(pid)
            if live_prior and _prior_is_stale(live_prior, para, anchors.get(pid)):
                archive_rewrite_record(rewrites, pid, live_prior)
                live_prior = None
            if action != "accepted" and (not live_prior or live_prior.get("status") != STATUS_APPROVED):
                # Keep the author's text visible for revision, but never approved. A current
                # approval is left untouched; stale or applied priors were archived above.
                rewrites[pid] = {
                    "paragraph_id": pid,
                    "anchor": stored_anchor(anchors.get(pid)),
                    "scene_id": para.scene_id,
                    "file_path": para.file_path,
                    "original_hash": para.content_hash,
                    "original_text": para.text,
                    "proposed_text": proposed,
                    "allow_delete": allow_del,
                    "rationale": rationale,
                    "source": source,
                    "verification": ver,
                    "status": STATUS_NEEDS_REVISION,
                    "submitted_at": utc_now_iso(),
                }
            warnings.append({"paragraph_id": pid, "hard_failures": [str(exc)], "warnings": ver["warnings"]})
            continue
        if ver["warnings"]:
            warnings.append({"paragraph_id": pid, "hard_failures": [], "warnings": ver["warnings"]})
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
