"""Line-craft pass: weak but human sentences a line editor tightens (not AI tells).

Filter verbs ("she watched as the train pulled away"), manner adverbs propping up a dialogue tag
("said softly"), ornate tags ("he retorted"), adverb pile-ups, "began to / started to", and a
paragraph leaning on hedging intensifiers. Each is a SHAPE: often the author's choice (close POV
needs a beat of perception). They never block anything and never join the AI-smell queue; a
paragraph with two or more different craft signals is served in the separate craft pass
(`next-batch --mode craft`), triaged with the same actions and the same fidelity gate.

Per-book rulings the workspace already keeps are honoured: `notes/filter-verb-allow.json`
("lemmas_ruled_voice") switches a perception verb off for this book.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .nlp_utils import dialogue_spans, split_sentence_spans
from .parser import Manuscript, Paragraph
from .state import ProjectState

PERCEPTION = {"see", "watch", "hear", "feel", "notice", "realize", "realise", "sense", "observe", "smell", "taste",
              "wonder", "know", "think"}
_TAG_VERBS = r"(?:said|says|asked|asks|replied|whispered|murmured|called|answered|told)"
# lower-case adverbs only: "Emily said" / "said Emily" name a speaker, not a manner
_TAG_ADVERB_RE = re.compile(rf"\b(?i:{_TAG_VERBS})\s+([a-z]\w*ly)\b|\b([a-z]\w*ly)\s+(?i:{_TAG_VERBS})\b")
_ORNATE_TAGS_RE = re.compile(r"\b(?:exclaimed|retorted|quipped|interjected|opined|chortled|expostulated|"
                             r"ejaculated|intoned|snarled|growled|hissed|purred|breathed|chuckled|sneered)\b",
                             re.IGNORECASE)
_BEGAN_RE = re.compile(r"\b(?:began|begins|started|starts)\s+to\s+\w+", re.IGNORECASE)
_HEDGE_RE = re.compile(r"\b(?:very|really|just|quite|rather|somewhat|slightly|a\s+little|a\s+bit|kind\s+of|"
                       r"sort\s+of)\b", re.IGNORECASE)
_LY_RE = re.compile(r"\b\w{3,}ly\b")
_LY_NOT_ADVERB = {"only", "early", "family", "holy", "lonely", "lovely", "ugly", "friendly", "silly", "belly",
                  "jelly", "rally", "reply", "supply", "apply", "fly", "july", "italy", "lily", "billy", "sally",
                  "molly", "kelly", "elderly", "likely", "daily", "weekly", "monthly", "yearly", "ally", "bully",
                  "chilly", "curly", "hilly", "jolly", "oily", "orderly", "costly", "deadly", "ghostly", "lively",
                  "manly", "smelly", "woolly", "wobbly", "comply", "multiply", "imply", "rely", "occasionally"}
MIN_SIGNALS = 2
WALL_WORDS = 220


def _allowed_perception(state: ProjectState | None) -> set[str]:
    notes = state.project_notes_dir() if state else None
    path = notes / "filter-verb-allow.json" if notes else None
    if not path or not path.is_file():
        return set()
    try:
        return {str(x).lower() for x in json.loads(path.read_text(encoding="utf-8")).get("lemmas_ruled_voice", [])}
    except (OSError, ValueError):
        return set()


def _hit(rule: str, name: str, a: int, b: int, text: str, msg: str) -> dict[str, Any]:
    return {"rule_id": rule, "rule_name": name, "category": "craft", "severity": "structural-soft", "tier": "craft",
            "kind": "rule", "source": "craft", "start": a, "end": b, "match": text[a:b], "message": msg}


NONFICTION_RULES = {"craft_wall_of_text", "craft_semicolon_heavy", "craft_hedge_density", "craft_adverb_pileup"}


def detect_craft(text: str, ruled_perception: set[str] | None = None, profile: str = "fiction") -> list[dict[str, Any]]:
    hits = _detect(text, ruled_perception)
    if profile == "nonfiction":  # "we know that..." is argument, not a filter verb; tags do not apply
        hits = [h for h in hits if h["rule_id"] in NONFICTION_RULES]
    return hits


def _detect(text: str, ruled_perception: set[str] | None = None) -> list[dict[str, Any]]:
    from .fidelity import _nlp

    speech = dialogue_spans(text, include_unquoted=False)

    def narration(a: int, b: int) -> bool:
        return not any(s < b and a < e for s, e in speech)

    hits: list[dict[str, Any]] = []
    nlp = _nlp()
    if nlp is not None:
        for t in nlp(text):
            lem = t.lemma_.lower()
            if lem not in PERCEPTION or lem in (ruled_perception or set()) or t.pos_ != "VERB":
                continue
            governs = any(c.dep_ in {"ccomp", "xcomp"} for c in t.children)
            as_clause = t.i + 1 < len(t.doc) and t.doc[t.i + 1].lower_ == "as"
            if (governs or as_clause) and narration(t.idx, t.idx + len(t.text)):
                end = t.idx + len(t.text) + (3 if as_clause else 0)
                hits.append(_hit("craft_filter_verb", "Filter verb", t.idx, end, text,
                                 "A perception verb stands between the reader and the event "
                                 "('watched as the train pulled away'). Often cut to the event itself; "
                                 "keep it when the noticing is the point."))
    for m in _TAG_ADVERB_RE.finditer(text):
        adv = (m.group(1) or m.group(2) or "").lower()
        if adv not in _LY_NOT_ADVERB and narration(m.start(), m.end()):
            hits.append(_hit("craft_tag_adverb", "Adverb on a dialogue tag", m.start(), m.end(), text,
                             "An adverb propping up 'said' ('said softly'). Let the line or a beat carry it."))
    for m in _ORNATE_TAGS_RE.finditer(text):
        if narration(m.start(), m.end()) and speech:
            hits.append(_hit("craft_ornate_tag", "Ornate dialogue tag", m.start(), m.end(), text,
                             "An ornate tag draws the eye from the line ('retorted', 'quipped'). 'Said' disappears."))
    for m in _BEGAN_RE.finditer(text):
        if narration(m.start(), m.end()):
            hits.append(_hit("craft_began_to", "Began to / started to", m.start(), m.end(), text,
                             "'Began to walk' is usually 'walked'. Keep it only when the start is the point."))
    for s, e, sent in split_sentence_spans(text):
        if not narration(s, e):
            continue
        lys = [m for m in _LY_RE.finditer(sent) if m.group(0).lower() not in _LY_NOT_ADVERB]
        if len(lys) >= 3:
            hits.append(_hit("craft_adverb_pileup", "Adverb pile-up", s + lys[0].start(), s + lys[-1].end(), text,
                             "Three or more -ly adverbs in one sentence. Pick the verb that needs none."))
    narr = text
    for a, b in reversed(speech):
        narr = narr[:a] + " " + narr[b:]
    nwords = len(narr.split())
    if nwords >= WALL_WORDS:
        hits.append(_hit("craft_wall_of_text", "Wall of text", 0, min(len(text), 1), text,
                         f"{nwords} words of narration without a break. A reader's eye wants a paragraph "
                         "break where the beat turns."))
    semis = [m.start() for m in re.finditer(";", narr)]
    if len(semis) >= 3:
        hits.append(_hit("craft_semicolon_heavy", "Semicolon-heavy", semis[0], semis[0] + 1, text,
                         f"{len(semis)} semicolons in one paragraph: the rhythm clots. Full stops let it breathe."))
    hedges = list(_HEDGE_RE.finditer(narr))
    if len(hedges) >= 3:
        hits.append(_hit("craft_hedge_density", "Hedging intensifiers", 0, min(len(text), 1), text,
                         f"{len(hedges)} hedges/intensifiers (very, just, quite, rather...) in one paragraph."))
    return hits


def craft_signals(hits: list[dict[str, Any]]) -> int:
    return len({h["rule_id"] for h in hits})


def craft_report(state: ProjectState, manuscript: Manuscript, profile: str = "fiction") -> dict[str, dict[str, Any]]:
    """paragraph id -> {"hits": [...], "signals": n} for every paragraph with any craft hit.
    Cached per paragraph text (and the book's rulings), so only edited paragraphs are re-parsed."""
    from .state import atomic_write_json, read_json

    from .fidelity import _nlp

    ruled = _allowed_perception(state)
    nlp_ok = _nlp() is not None
    key = ",".join(sorted(ruled)) + f"|{profile}|nlp={nlp_ok}|v3"
    cache_path = state.dir / "craft_cache.json"
    cache = read_json(cache_path, default={}) or {}
    if cache.get("key") != key:
        cache = {"key": key, "by_hash": {}}
    by_hash = cache["by_hash"]
    out, live = {}, {}
    for p in manuscript.paragraphs:
        hits = by_hash.get(p.content_hash)
        if hits is None:
            hits = detect_craft(p.text, ruled, profile)
        live[p.content_hash] = hits
        if hits:
            out[p.id] = {"hits": hits, "signals": craft_signals(hits), "content_hash": p.content_hash}
    if live != by_hash and nlp_ok:  # a run without the parser never becomes the cached truth
        state.dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cache_path, {"key": key, "by_hash": live})
    return out


def craft_candidates(report: dict[str, dict[str, Any]], min_signals: int = MIN_SIGNALS) -> list[str]:
    return [pid for pid, r in report.items() if r["signals"] >= min_signals]


def paragraph_for(manuscript: Manuscript, pid: str) -> Paragraph | None:
    return manuscript.paragraph_map().get(pid)
