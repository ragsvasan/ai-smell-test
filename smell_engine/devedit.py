"""Developmental pass: scene cards checked against the text, then an editorial letter.

A developmental editor asks of every scene what changes, what is at stake, whether it repeats a
beat the book already played, where it sags, whose arc moves, and which threads it opens or
pays off. The session LLM reads each scene whole, in reading order, with the cards of the scenes
before it, and fills one card per scene. The tool keeps a card only when every quote in it is
verbatim from the scene it cites (a hallucinated "the scene where she burns the letter" is
rejected), then assembles the letter: scenes where nothing changes, repeated beats, sag points,
arcs, and threads opened and never paid off.

It never rewrites prose. Structure is the author's to change; the letter is advice.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .parser import Manuscript, Scene
from .state import ProjectState, atomic_write_json, read_json, utc_now_iso

MAX_SCENE_WORDS = 6000
MIN_QUOTE_WORDS = 3
CONTRACT = (
    "You are an acquisitions-grade developmental editor reading this book in order, paid to find what is "
    "wrong, not to encourage. No praise, no softening, no 'overall strong'. For each scene below, fill ONE "
    "card. Judge the scene against what it is FOR (its craft notes) and against the cards of earlier scenes: "
    "does something change, is there something at stake, does it repeat a beat, where does it sag, does a "
    "character act without a motivation the book has given them, is there a plot hole (something the story "
    "has established makes this impossible or unexplained), and where does a reader lack context the author "
    "has in their head (a term, a relationship, a rule of the world). Rate each problem `high` (a reader "
    "would stop or stop believing), `medium` or `low`. An empty list is the right answer when nothing "
    "applies; do not invent problems to fill a card. Every `quote` must be copied VERBATIM (3+ words) from "
    "the scene it cites; anything else is discarded by the tool. Never suggest new plot, props or lines; "
    "name the problem and where it is."
)
CARD_SCHEMA = {
    "scene_id": "ch03:s02", "scene_hash": "<from the packet>",
    "purpose": "<one sentence: what this scene does for the book>",
    "change": {"what": "<what is different at the end than at the start; '' if nothing>", "quote": "<verbatim>"},
    "stakes": "<what a character stands to gain or lose here, one sentence; '' if none>",
    "pov": "<POV character, if any>",
    "repeats": [{"earlier_scene": "ch02:s01", "beat": "<the beat played again>",
                 "quote": "<verbatim from THIS scene>", "earlier_quote": "<verbatim from the earlier scene>"}],
    "sags": [{"quote": "<verbatim start of the slack stretch>", "why": "<what stalls>"}],
    "arcs": [{"character": "Clara", "move": "<from -> to, one line>", "quote": "<verbatim>"}],
    "threads_opened": [{"thread": "<short name>", "quote": "<verbatim setup>"}],
    "threads_paid": [{"thread": "<name of an earlier open thread>", "quote": "<verbatim payoff>"}],
    "plot_holes": [{"problem": "<what cannot happen or is unexplained, given what>", "quote": "<verbatim>",
                    "severity": "high | medium | low"}],
    "motivation": [{"character": "Clara", "problem": "<the act and the missing reason>", "quote": "<verbatim>",
                    "severity": "high | medium | low"}],
    "missing_context": [{"term": "<term, relationship or rule the reader has not been given>",
                         "quote": "<verbatim>", "severity": "high | medium | low"}],
}


def _scene_hash(sc: Scene) -> str:
    return hashlib.sha256("\n".join(p.content_hash for p in sc.paragraphs).encode()).hexdigest()[:16]


def _path(state: ProjectState):
    return state.dir / "devcards.json"


def load_cards(state: ProjectState) -> dict[str, Any]:
    return read_json(_path(state), default={}) or {}


def _live(cards: dict[str, Any], manuscript: Manuscript, include_edited: bool = False) -> dict[str, dict[str, Any]]:
    """Cards that count. A card with rejected items is not done (its scene is re-served). After the
    letter, a scene edited since its read keeps its card (`include_edited`): line and copy edits
    must not send the editor back to the developmental pass."""
    by_id = {sc.id: sc for sc in manuscript.scenes}
    out = {}
    for sid, c in cards.items():
        if sid not in by_id or c.get("rejected_n"):
            continue
        if c.get("scene_hash") == _scene_hash(by_id[sid]) or include_edited:
            out[sid] = c
    return out


def develop_done(state: ProjectState) -> bool:
    return bool((read_json(state.dir / "editor.json", default={}) or {}).get("develop_done_at"))


def _compact(card: dict[str, Any]) -> dict[str, Any]:
    return {"scene_id": card["scene_id"], "purpose": card.get("purpose", ""),
            "change": (card.get("change") or {}).get("what", ""), "pov": card.get("pov", ""),
            "threads_open": [t.get("thread", "") for t in card.get("threads_opened", [])],
            "threads_paid": [t.get("thread", "") for t in card.get("threads_paid", [])]}


def _open_threads(cards: list[dict[str, Any]]) -> dict[str, str]:
    """thread name (lower) -> scene that opened it, minus those paid in a later scene."""
    opened: dict[str, str] = {}
    for c in cards:
        for t in c.get("threads_paid", []):
            opened.pop(t.get("thread", "").strip().lower(), None)
        for t in c.get("threads_opened", []):
            opened.setdefault(t.get("thread", "").strip().lower(), c["scene_id"])
    return opened


def build_packet(state: ProjectState, manuscript: Manuscript, max_scenes: int = 1,
                 refresh: bool = False) -> dict[str, Any]:
    """The next scene(s) in reading order without a card, whole, with the book so far as cards and
    every thread still open. Once the letter exists, edited scenes are not re-read unless `refresh`."""
    keep_edited = develop_done(state) and not refresh
    live = _live(load_cards(state), manuscript, include_edited=keep_edited)
    scenes = []
    pending = [sc for sc in manuscript.scenes if sc.paragraphs and sc.id not in live]
    for sc in pending[:max_scenes]:
        words, text = 0, []
        for p in sc.paragraphs:
            if words + p.word_count > MAX_SCENE_WORDS and text:
                break
            words += p.word_count
            text.append(p.text)
        scenes.append({"scene_id": sc.id, "scene_hash": _scene_hash(sc), "title": sc.title,
                       "craft_notes": (sc.craft_notes or "")[:3000], "text": "\n\n".join(text),
                       "truncated": len(text) < len(sc.paragraphs)})
    order = [sc.id for sc in manuscript.scenes]
    earlier = [live[sid] for sid in order if sid in live
               and (not scenes or order.index(sid) < order.index(scenes[0]["scene_id"]))]
    return {"mode": "develop", "contract": CONTRACT, "remaining_scenes": len(pending),
            "book_so_far": [_compact(c) for c in earlier][-60:],
            "open_threads": [{"thread": k, "opened_in": v} for k, v in _open_threads(earlier).items()],
            "scenes": scenes, "card_schema": CARD_SCHEMA}


def format_packet_markdown(pk: dict[str, Any]) -> str:
    import json

    lines = [f"# Developmental read — {pk['remaining_scenes']} scene(s) without a card", "", "## Contract",
             pk["contract"], ""]
    if pk.get("open_threads"):
        lines.append("## Threads still open (name a payoff with exactly one of these names)")
        lines += [f"- {t['thread']} (opened in `{t['opened_in']}`)" for t in pk["open_threads"]] + [""]
    if pk["book_so_far"]:
        lines.append("## The book so far (earlier scene cards)")
        for c in pk["book_so_far"]:
            lines.append(f"- `{c['scene_id']}` {c['purpose']} | change: {c['change'] or '—'}"
                         + (f" | opens: {', '.join(c['threads_open'])}" if c["threads_open"] else "")
                         + (f" | pays: {', '.join(c['threads_paid'])}" if c["threads_paid"] else ""))
        lines.append("")
    for sc in pk["scenes"]:
        lines += [f"## Scene `{sc['scene_id']}` (hash `{sc['scene_hash']}`)" + (" — truncated" if sc["truncated"] else "")]
        if sc["craft_notes"]:
            lines += ["**What the author says this scene is for:**", sc["craft_notes"], ""]
        lines += [sc["text"], ""]
    lines += ["## Submit (submit-devcards) — one card per scene", "```json",
              json.dumps({"cards": [pk["card_schema"]]}, indent=2), "```"]
    return "\n".join(lines)


_REQUIRED = {"repeats": ("beat", "earlier_scene"), "sags": ("why",), "arcs": ("character", "move"),
             "threads_opened": ("thread",), "threads_paid": ("thread",), "plot_holes": ("problem",),
             "motivation": ("character", "problem"), "missing_context": ("term",)}


def _served_words(sc: Scene) -> int:
    words = n = 0
    for p in sc.paragraphs:
        if words + p.word_count > MAX_SCENE_WORDS and n:
            break
        words += p.word_count
        n += 1
    return words


def _verbatim(q: Any, text: str) -> bool:
    q = str(q or "").strip()
    return len(q.split()) >= MIN_QUOTE_WORDS and q in text


def record_cards(state: ProjectState, manuscript: Manuscript, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep each card whose scene hash is live; drop (and report) every item whose quote is not verbatim."""
    by_id = {sc.id: sc for sc in manuscript.scenes}
    texts = {sid: "\n\n".join(p.text for p in sc.paragraphs) for sid, sc in by_id.items()}
    order = [sc.id for sc in manuscript.scenes]
    cards = load_cards(state)
    kept, rejected = [], []
    for raw in payload.get("cards", []) or []:
        if not isinstance(raw, dict):
            continue
        sid = str(raw.get("scene_id", ""))
        if sid not in by_id or str(raw.get("scene_hash", "")) != _scene_hash(by_id[sid]):
            rejected.append({"scene_id": sid, "reason": "unknown scene or stale scene_hash"})
            continue
        text = texts[sid]
        if not isinstance(raw.get("change"), dict):
            rejected.append({"scene_id": sid, "reason": "card needs a `change` object (what changed, or '' for nothing)"})
            continue
        n_before = len(rejected)
        served = _served_words(by_id[sid])
        card: dict[str, Any] = {"scene_id": sid, "scene_hash": _scene_hash(by_id[sid]), "recorded_at": utc_now_iso(),
                                "purpose": str(raw.get("purpose", ""))[:300], "stakes": str(raw.get("stakes", ""))[:300],
                                "pov": str(raw.get("pov", ""))[:80],
                                "partial": served < sum(p.word_count for p in by_id[sid].paragraphs)}
        ch = raw["change"]
        if str(ch.get("what", "")).strip():
            if _verbatim(ch.get("quote"), text):
                card["change"] = {"what": str(ch["what"])[:300], "quote": str(ch["quote"])}
            else:
                rejected.append({"scene_id": sid, "field": "change", "reason": "quote not verbatim"})
                card["change"] = None  # unverified: never reported as "nothing changes"
        else:
            card["change"] = {"what": "", "quote": ""}
        earlier_cards = [cards[x] for x in order[:order.index(sid)] if x in cards and not cards[x].get("rejected_n")]
        still_open = _open_threads(earlier_cards)
        for field, extra in (("repeats", "earlier_scene"), ("sags", None), ("arcs", None),
                             ("threads_opened", None), ("threads_paid", None), ("plot_holes", None),
                             ("motivation", None), ("missing_context", None)):
            items = []
            for it in raw.get(field, []) or []:
                if not isinstance(it, dict):
                    continue
                if not _verbatim(it.get("quote"), text):
                    rejected.append({"scene_id": sid, "field": field, "reason": "quote not verbatim"})
                    continue
                missing = [k for k in _REQUIRED.get(field, ()) if not str(it.get(k, "")).strip()]
                if missing:
                    rejected.append({"scene_id": sid, "field": field, "reason": f"missing {', '.join(missing)}"})
                    continue
                if field == "threads_paid" and str(it.get("thread", "")).strip().lower() not in still_open:
                    rejected.append({"scene_id": sid, "field": field,
                                     "reason": "pays off a thread no earlier scene opened (use a name from open_threads)"})
                    continue
                if extra:
                    es = str(it.get(extra, ""))
                    if es not in by_id or order.index(es) >= order.index(sid) or not _verbatim(it.get("earlier_quote"), texts[es]):
                        rejected.append({"scene_id": sid, "field": field,
                                         "reason": "earlier_scene must come before and earlier_quote be verbatim from it"})
                        continue
                item = {k: str(v)[:300] for k, v in it.items()}
                if "severity" in item and item["severity"] not in {"high", "medium", "low"}:
                    item["severity"] = "medium"
                items.append(item)
            card[field] = items
        card["rejected_n"] = len(rejected) - n_before  # a card with rejections is re-served until clean
        cards[sid] = card
        kept.append(sid)
    atomic_write_json(_path(state), cards)
    return {"cards_recorded": kept, "rejected": rejected}


def build_letter(state: ProjectState, manuscript: Manuscript) -> dict[str, Any]:
    """Assemble the editorial letter from live cards (in reading order)."""
    live = _live(load_cards(state), manuscript, include_edited=True)
    order = [sc.id for sc in manuscript.scenes if sc.paragraphs]
    cards = [live[s] for s in order if s in live]
    opened: dict[str, tuple[str, str]] = {}
    for c in cards:  # in reading order: a payoff counts only after its opening
        for t in c.get("threads_paid", []):
            opened.pop(t.get("thread", "").strip().lower(), None)
        for t in c.get("threads_opened", []):
            opened.setdefault(t.get("thread", "").strip().lower(), (c["scene_id"], t.get("quote", "")))
    return {
        "coverage": {"scenes": len(order), "carded": len(cards),
                     "partial": [c["scene_id"] for c in cards if c.get("partial")]},
        "no_change": [{"scene_id": c["scene_id"], "purpose": c.get("purpose", "")} for c in cards
                      if c.get("change") is not None and not (c.get("change") or {}).get("what")],
        "no_stakes": [c["scene_id"] for c in cards if not c.get("stakes", "").strip()],
        "repeats": [{"scene_id": c["scene_id"], **r} for c in cards for r in c.get("repeats", [])],
        "sags": [{"scene_id": c["scene_id"], **s} for c in cards for s in c.get("sags", [])],
        "arcs": [{"scene_id": c["scene_id"], **a} for c in cards for a in c.get("arcs", [])],
        "open_threads": [{"thread": k, "scene_id": v[0], "quote": v[1]} for k, v in opened.items()],
        "plot_holes": _ranked(cards, "plot_holes"),
        "motivation": _ranked(cards, "motivation"),
        "missing_context": _ranked(cards, "missing_context"),
    }


_RANK = {"high": 0, "medium": 1, "low": 2}


def _ranked(cards: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    rows = [{"scene_id": c["scene_id"], **r} for c in cards for r in c.get(field, [])]
    return sorted(rows, key=lambda r: _RANK.get(r.get("severity", "medium"), 1))


def letter_markdown(letter: dict[str, Any], title: str = "") -> str:
    cov = letter["coverage"]
    L = [f"# Editorial letter{(' — ' + title) if title else ''}", "",
         f"_Generated {utc_now_iso()[:10]} from {cov['carded']} of {cov['scenes']} scene cards. Advice, not edits: "
         "every point quotes the passage it is about._", ""]
    if cov.get("partial"):
        L += [f"> Long scenes read only in part (a payoff may sit in the unread tail): "
              f"{', '.join('`' + s + '`' for s in cov['partial'])}", ""]
    if cov["carded"] < cov["scenes"]:
        L += [f"> Partial read: {cov['scenes'] - cov['carded']} scene(s) not carded yet; thread payoffs may be "
              "further on.", ""]

    def sec(title_: str, rows: list[str]) -> None:
        if rows:
            L.extend([f"## {title_}", *rows, ""])

    sev = lambda r: f"**{r.get('severity', 'medium')}**"  # noqa: E731
    sec("Plot holes", [f"- {sev(r)} `{r['scene_id']}` {r.get('problem', '')} (“{r.get('quote')}”)"
                       for r in letter["plot_holes"]])
    sec("Motivation that does not track", [f"- {sev(r)} `{r['scene_id']}` {r.get('character', '')}: "
                                           f"{r.get('problem', '')} (“{r.get('quote')}”)" for r in letter["motivation"]])
    sec("Where the reader lacks context", [f"- {sev(r)} `{r['scene_id']}` {r.get('term', '')} (“{r.get('quote')}”)"
                                           for r in letter["missing_context"]])
    sec("Scenes where nothing changes", [f"- `{r['scene_id']}` — {r['purpose'] or 'purpose unclear'}"
                                         for r in letter["no_change"]])
    sec("Repeated beats", [f"- `{r['scene_id']}` plays again {r.get('beat', '')} (first in `{r.get('earlier_scene')}`): "
                           f"“{r.get('quote')}” / earlier “{r.get('earlier_quote')}”" for r in letter["repeats"]])
    sec("Where it sags", [f"- `{r['scene_id']}` at “{r.get('quote')}” — {r.get('why', '')}" for r in letter["sags"]])
    sec("Threads opened and not paid off", [f"- **{r['thread']}** (set up in `{r['scene_id']}`: “{r['quote']}”)"
                                            for r in letter["open_threads"]])
    sec("Scenes without stakes", [f"- `{s}`" for s in letter["no_stakes"]])
    sec("Character arcs, scene by scene", [f"- `{r['scene_id']}` {r.get('character', '')}: {r.get('move', '')} "
                                           f"(“{r.get('quote')}”)" for r in letter["arcs"]])
    return "\n".join(L)
