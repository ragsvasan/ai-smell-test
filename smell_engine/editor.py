"""The full editor's front door: one book, four passes in an editor's order, one next step at a time.

  1. develop  — scene cards (purpose, change, stakes, repeats, sags, arcs, threads, plot holes,
                motivation, missing context), then the editorial letter. Advice only.
  2. line     — AI-prose tells (static + scene reader + NLI-gated edits).
  3. craft    — weak-but-human sentences (filter verbs, tag adverbs, walls of text...).
  4. copy     — the book's own style sheet: spelling, names, hyphenation, numbers, punctuation.

`edit` rescans when the text changed, picks the first pass with work, and returns exactly one
thing to do: a packet to read, a passage for the author to decide, a style question, or a
copyedit fix. Every edit still goes through the same gate and the author's one-at-a-time approval.
"""
from __future__ import annotations

from typing import Any

from . import copyedit, craft, devedit
from .parser import Manuscript
from .queue_builder import needs_triage
from .state import ProjectState, atomic_write_json, read_json, utc_now_iso

PASSES = ("develop", "line", "craft", "copy")
_TRIAGED = {"verified", "suggest_keep", "approved", "dismissed", "applied", "needs_revision"}
_AWAITING_AUTHOR = {"verified", "suggest_keep", "needs_revision"}


def _state_path(state: ProjectState):
    return state.dir / "editor.json"


def load_editor_state(state: ProjectState) -> dict[str, Any]:
    return read_json(_state_path(state), default={}) or {}


def set_skip(state: ProjectState, pass_: str, skip: bool) -> dict[str, Any]:
    st = load_editor_state(state)
    skipped = set(st.get("skipped", []))
    (skipped.add if skip else skipped.discard)(pass_)
    st["skipped"] = sorted(skipped)
    atomic_write_json(_state_path(state), st)
    return st


def _live_record(rec: dict[str, Any] | None, content_hash: str) -> bool:
    return bool(rec) and rec.get("status") in _TRIAGED and rec.get("original_hash") == content_hash


def awaiting_author(state: ProjectState, manuscript: Manuscript) -> list[str]:
    """Suggestions on live text the author has not decided yet, in reading order."""
    rw = state.load_rewrites()
    return [p.id for p in manuscript.paragraphs
            if (rw.get(p.id) or {}).get("status") in _AWAITING_AUTHOR
            and (rw.get(p.id) or {}).get("original_hash") == p.content_hash]


def craft_packet(state: ProjectState, manuscript: Manuscript, max_paragraphs: int = 6) -> dict[str, Any]:
    """Paragraphs with 2+ craft signals and no triage record yet, each with one paragraph of context."""
    rw = state.load_rewrites()
    report = craft.craft_report(state, manuscript, profile=state.load_scan().get("profile", "fiction"))
    todo = [pid for pid in craft.craft_candidates(report) if not _live_record(rw.get(pid), report[pid]["content_hash"])]
    pmap = manuscript.paragraph_map()
    order = [p.id for p in manuscript.paragraphs]
    from .fidelity import sentence_spans

    passages = []
    for pid in todo[:max_paragraphs]:
        i = order.index(pid)
        for j, role in ((i - 1, "context"), (i, "candidate"), (i + 1, "context")):
            if 0 <= j < len(order) and not any(x["paragraph_id"] == order[j] for x in passages):
                p = pmap[order[j]]
                passages.append({
                    "paragraph_id": p.id, "role": role, "content_hash": p.content_hash, "text": p.text,
                    "sentences": [s for _, _, s in sentence_spans(p.text)] if role == "candidate" else [],
                    "craft_findings": [{"rule": h["rule_name"], "match": h["match"], "why": h["message"]}
                                       for h in report.get(p.id, {}).get("hits", [])] if role == "candidate" else [],
                })
    return {"mode": "craft", "remaining": len(todo), "passages": passages, "contract": (
        "Line-craft pass. These are weak-but-human habits, usually the author's own: KEEP_VOICE whenever the "
        "habit is doing work (close POV needs perception beats; a long paragraph can be a deliberate pour). "
        "Otherwise prefer CUT_SPAN, then TRIM_CLAUSE (e.g. cut 'she watched as' leaving the event), and only then "
        "a SURGICAL_REWRITE of the one sentence. Never add facts, never touch dialogue. Submit with submit-rewrites.")}


def craft_markdown(pk: dict[str, Any]) -> str:
    L = [f"# Line-craft pass — {pk['remaining']} paragraph(s) to triage", "", "## Contract", pk["contract"], ""]
    for p in pk["passages"]:
        tag = "CANDIDATE" if p["role"] == "candidate" else "CONTEXT ONLY"
        L.append(f"### [{tag}] `{p['paragraph_id']}` (hash=`{p['content_hash']}`)")
        L += [f"[{i}] {s}" for i, s in enumerate(p["sentences"])] if p["sentences"] else [p["text"]]
        for f in p["craft_findings"]:
            L.append(f"  - **{f['rule']}**: \"{f['match']}\" — {f['why']}")
        L.append("")
    return "\n".join(L)


def status(state: ProjectState, manuscript: Manuscript) -> dict[str, Any]:
    done = devedit.develop_done(state)
    cards = devedit._live(devedit.load_cards(state), manuscript, include_edited=done)
    scenes = [sc for sc in manuscript.scenes if sc.paragraphs]
    scan = state.load_scan()
    queue = state.load_queue()
    audits = state.load_audits()
    paras = scan.get("paragraphs", {})
    line_pending = sum(1 for it in queue.get("items", []) if it.get("status") == "pending"
                       and any(needs_triage(paras.get(pid, {}), audits.get(pid)) for pid in it["paragraph_ids"]))
    rw = state.load_rewrites()
    report = craft.craft_report(state, manuscript, profile=scan.get("profile", "fiction"))
    craft_todo = [pid for pid in craft.craft_candidates(report)
                  if not _live_record(rw.get(pid), report[pid]["content_hash"])]
    cq = copyedit.load_queue(state)
    sheet = read_json(state.dir / "style_sheet.json", default={}) or {}
    st = load_editor_state(state)
    return {
        "develop": {"scenes": len(scenes), "carded": len(cards), "letter": st.get("letter_path"),
                    "letter_current": st.get("letter_key") == _cards_key(state, manuscript), "done": done},
        "line": {"pending_scenes": line_pending},
        "craft": {"pending_paragraphs": len(craft_todo)},
        "copy": {"pending_fixes": len(cq.get("fixes", [])), "questions": len(sheet.get("questions", [])),
                 "built": bool(cq)},
        "awaiting_author": len(awaiting_author(state, manuscript)),
        "skipped": st.get("skipped", []),
    }


LETTER_MARKER = "<!-- generated by ai-smell-test edit: regenerated from scene cards; edit your own notes elsewhere -->"


def _cards_key(state: ProjectState, manuscript: Manuscript) -> str:
    import hashlib

    live = devedit._live(devedit.load_cards(state), manuscript, include_edited=True)
    return hashlib.sha256("|".join(f"{k}:{v.get('recorded_at')}" for k, v in sorted(live.items())).encode()).hexdigest()[:16]


def write_letter(state: ProjectState, manuscript: Manuscript, title: str = "") -> str:
    """Write the letter atomically. A file of the author's own at that path is never overwritten:
    the letter then goes to editorial-letter.generated.md beside it."""
    import os
    import tempfile

    letter = devedit.build_letter(state, manuscript)
    md = LETTER_MARKER + "\n" + devedit.letter_markdown(letter, title) + "\n"
    notes = state.project_notes_dir()
    base = notes if notes else state.dir
    base.mkdir(parents=True, exist_ok=True)
    path = base / "editorial-letter.md"
    if path.exists() and LETTER_MARKER not in path.read_text(encoding="utf-8", errors="replace")[:400]:
        path = base / "editorial-letter.generated.md"
    fd, tmp = tempfile.mkstemp(dir=str(base), prefix=".letter-", suffix=".md")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(md)
    os.replace(tmp, path)
    st = load_editor_state(state)
    st.update({"letter_path": str(path), "letter_key": _cards_key(state, manuscript), "letter_at": utc_now_iso(),
               "develop_done_at": st.get("develop_done_at") or (utc_now_iso() if letter["coverage"]["carded"]
                                                                == letter["coverage"]["scenes"] else None)})
    atomic_write_json(_state_path(state), st)
    return str(path)


def next_step(state: ProjectState, manuscript: Manuscript, only: str | None = None) -> dict[str, Any]:
    """The single next thing to do. Author decisions waiting on suggestions always come first."""
    st = status(state, manuscript)
    skipped = set(st["skipped"])
    passes = [only] if only else [p for p in PASSES if p not in skipped]
    waiting = awaiting_author(state, manuscript)
    if waiting and (not only or only in {"line", "craft"}):
        return {"pass": "review", "status": st, "action": "review_one", "paragraph_id": waiting[0],
                "remaining": len(waiting),
                "say": "Show the author this ONE passage (review-one) and record their word with decide."}
    for p in passes:
        if p == "develop":
            d = st["develop"]
            if d["carded"] < d["scenes"]:
                return {"pass": "develop", "status": st, "action": "read_scenes",
                        "packet": devedit.build_packet(state, manuscript, max_scenes=1),
                        "say": "Read the scene as a critical developmental editor; fill its card; submit-devcards."}
            if d["carded"] and not d["letter_current"]:
                path = write_letter(state, manuscript)
                return {"pass": "develop", "status": status(state, manuscript), "action": "letter_ready",
                        "letter_path": path,
                        "say": "Editorial letter written. Walk the author through it, highest severity first. "
                               "Structural changes are the author's; nothing here edits prose."}
        elif p == "line":
            if st["line"]["pending_scenes"]:
                return {"pass": "line", "status": st, "action": "triage_packet",
                        "say": "Pull next-batch and triage every CANDIDATE (KEEP_VOICE > CUT_SPAN > TRIM_CLAUSE > "
                               "SURGICAL_REWRITE); submit-rewrites."}
        elif p == "craft":
            if st["craft"]["pending_paragraphs"]:
                return {"pass": "craft", "status": st, "action": "craft_packet",
                        "packet": craft_packet(state, manuscript),
                        "say": "Triage the craft packet like a line edit; submit-rewrites."}
        elif p == "copy":
            copyedit.ensure_fresh(state, manuscript)  # rebuilt whenever the text changed
            st = status(state, manuscript)
            sheet = read_json(state.dir / "style_sheet.json", default={}) or {}
            if sheet.get("questions"):
                return {"pass": "copy", "status": st, "action": "style_question", "question": sheet["questions"][0],
                        "say": "Ask the author this one style question; record it with copyedit-name."}
            cq = copyedit.load_queue(state)
            if cq.get("fixes"):
                f = cq["fixes"][0]
                same = sum(1 for x in cq["fixes"] if x["kind"] == f["kind"] and x["before"] == f["before"]
                           and x["after"] == f["after"])
                return {"pass": "copy", "status": st, "action": "copy_fix", "fix": f, "same_kind": same,
                        "say": "Show the author this fix; on their word run copyedit-decide (accept, keep, or "
                               "accept --all-like for every identical fix)."}
    return {"pass": "done", "status": st, "action": "done",
            "say": "Every pass is clean or skipped. Suggest the workspace audits (/continuity-audit, "
                   "/chronology-audit, /fact-check) before an external read."}
