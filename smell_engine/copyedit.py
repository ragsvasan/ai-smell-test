"""Copyedit pass: a per-book style sheet and exact, mechanical fixes (the full editor's last pass).

A copyeditor enforces the book's OWN conventions, not a house style from outside. So the style
sheet is learned from the book (its majority ellipsis, dash, number and hyphenation forms) plus
the book's registered spelling convention (`<project>/notes/spelling.json`, the same file
tools/check_spelling.py reads) and the author's answers to the questions the tool cannot settle
(is "Rachael" a typo for "Rachel", or a second person?).

Every fix is an exact substitution at a known offset in narration. Quoted speech is never touched:
dialect, slips and "could of" in a character's mouth are voice. Nothing is applied until the
author accepts it (one at a time, or every instance of one fix at once).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .nlp_utils import dialogue_spans
from .parser import Manuscript, Paragraph
from .state import ProjectState, atomic_write_json, read_json, utc_now_iso

# Unambiguous misspellings (never a real word, never a plausible voice choice in narration).
TYPOS = {
    "teh": "the", "recieve": "receive", "recieved": "received", "seperate": "separate", "seperately": "separately",
    "definately": "definitely", "occured": "occurred", "occurence": "occurrence", "untill": "until", "wich": "which",
    "accomodate": "accommodate", "acheive": "achieve", "acheived": "achieved", "beleive": "believe",
    "beleived": "believed", "goverment": "government", "enviroment": "environment", "tommorow": "tomorrow",
    "tommorrow": "tomorrow", "wierd": "weird", "neccessary": "necessary", "publically": "publicly",
    "alot": "a lot", "arguement": "argument", "begining": "beginning", "calender": "calendar",
    "cemetary": "cemetery", "comming": "coming", "concious": "conscious", "embarass": "embarrass",
    "existance": "existence", "familar": "familiar", "foriegn": "foreign", "freind": "friend",
    "freinds": "friends", "gaurd": "guard", "happend": "happened", "harrass": "harass", "immediatly": "immediately",
    "independant": "independent", "knowlege": "knowledge", "liason": "liaison", "libary": "library",
    "maintainance": "maintenance", "millenium": "millennium", "mispell": "misspell", "noticable": "noticeable",
    "occassion": "occasion", "occassionally": "occasionally", "persistant": "persistent", "posession": "possession",
    "prefered": "preferred", "realy": "really", "recomend": "recommend", "refered": "referred",
    "relevent": "relevant", "rember": "remember", "sieze": "seize", "suprise": "surprise", "suprised": "surprised",
    "tounge": "tongue", "truely": "truly", "wether": "whether", "whereever": "wherever", "writting": "writing",
    "thier": "their", "becuase": "because", "beacuse": "because", "agian": "again", "allready": "already",
}
_DOUBLE_OK = {"had", "that", "very", "no", "so", "bye", "ha", "now", "go", "come", "on", "well", "yes", "oh",
              "tick", "knock", "night", "away", "far", "long", "round", "over", "out", "do", "is", "it", "drip",
              "tap", "bang", "boom", "tock", "la", "hush", "there", "please", "run", "again", "more", "back",
              "down", "up", "in", "slowly", "faster", "closer", "deeper", "louder", "higher", "ding", "dong",
              "knock", "chop", "beep", "honk", "clap", "step", "click", "thud", "pat", "toot", "puff", "choo"}
_MODAL_OF_RE = re.compile(r"\b(could|should|would|must|might)\s+of\b(?!\s+course\b)", re.IGNORECASE)
_DOUBLE_RE = re.compile(r"\b([A-Za-z]+)(\s+)(\1)\b", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<=\w) +([,;:!?](?![,;:!?]))")
_DOUBLE_SPACE_RE = re.compile(r"(?<=\S) {2,}(?=\S)")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]*")
_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,})-([A-Za-z]{2,})\b")
_NUM_RE = re.compile(r"(?<![\w$£€#.:/,'’^\[(-])(\d{1,2})(?![\w%:.,/'’\]-]|\s*(?:%|percent|per\s+cent|a\.m|p\.m|am\b|pm\b|"
                     r"o['’]clock|\d+/\d+|hours?\b|hrs?\b|mins?\b|minutes\b|kg\b|km\b|mph\b|cm\b|mm\b))",
                     re.IGNORECASE)
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_LABEL_WORDS = r"(?:no\.|nos?\.|number|numbers|room|rooms|page|pages|chapter|chapters|route|platform|bus|flat|apt\.?|section|" \
               r"sections|part|parts|level|levels|gate|gates|pier|studio|track|act|acts|scene|scenes|verse|verses|line|" \
               r"lines|step|floor|ward|bed|block|car|cell|exit|figure|fig\.|table|item|grade|class|size|year|years|" \
               r"age|aged|channel|lane|road|street|st\.|avenue|bay|berth|hangar|stand|seat|row|unit|box)"
_LABEL_BEFORE_RE = re.compile(_LABEL_WORDS + r"\s*$", re.IGNORECASE)
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SPELLED_NUM_RE = re.compile(r"\b(?:" + "|".join(_ONES[1:] + _TENS[2:]) + r")(?:-(?:one|two|three|four|five|six|seven|eight|nine))?\b",
                             re.IGNORECASE)


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + (f"-{_ONES[o]}" if o else "")


def _keep_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _narration_ok(text: str, a: int, b: int, locked: list[tuple[int, int]]) -> bool:
    return not any(s < b and a < e for s, e in locked)


# ---------------------------------------------------------------------------
# Style sheet
# ---------------------------------------------------------------------------

def _sheet_path(state: ProjectState) -> Path:
    return state.dir / "style_sheet.json"


def _load_spelling(state: ProjectState) -> dict[str, Any]:
    notes = state.project_notes_dir()
    path = notes / "spelling.json" if notes else None
    if not path or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"error": f"{path} is unreadable"}
    pairs = []
    for p in data.get("pairs", []) or []:
        if isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p):
            try:
                rx = re.compile(rf"(?:{p[0]})")
                refs = [int(g) for g in re.findall(r"\\(\d+)", p[1])]
                if refs and max(refs) > rx.groups:
                    continue  # a replacement naming a group the pattern lacks
                pairs.append(p)
            except re.error:
                continue
    return {"convention": data.get("convention"), "pairs": pairs,
            "keep": sorted({str(k).lower() for k in data.get("keep_regardless", []) or []}), "source": str(path)}


def _edit1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diffs) == 1 or (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                                   and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]])
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def build_style_sheet(state: ProjectState, manuscript: Manuscript) -> dict[str, Any]:
    """Learn the book's conventions; keep every answer the author already gave."""
    prev = read_json(_sheet_path(state), default={}) or {}
    full = "\n".join(p.text for p in manuscript.paragraphs)
    singles = len(re.findall(r"(?:^|\s)[‘'][A-Z]", full))
    doubles = len(re.findall(r"(?:^|\s)[“\"][A-Z]", full))
    quotes = "single" if singles >= 3 and singles >= 3 * max(doubles, 1) else "double"
    narr = []
    for p in manuscript.paragraphs:
        t = p.text
        for a, b in sorted(speech_spans(t, quotes == "single"), reverse=True):
            t = t[:a] + " " * (b - a) + t[b:]
        narr.append(t)
    blob = "\n".join(narr)

    conventions: dict[str, Any] = {"quotes": quotes}
    ell = Counter({"…": full.count("…"), "...": full.count("...")})
    if sum(ell.values()) >= 3:
        conventions["ellipsis"] = ell.most_common(1)[0][0] if ell.most_common(1)[0][1] >= 3 * min(ell.values()) else None
    dash = Counter({"—": full.count("—"), "--": len(re.findall(r"(?<!-)--(?!-)", full))})
    if sum(dash.values()) >= 3:
        conventions["dash"] = dash.most_common(1)[0][0] if dash.most_common(1)[0][1] >= 3 * min(dash.values()) else None
    if conventions.get("dash") == "—":
        spaced = len(re.findall(r"\w —\s\w", full))
        closed = len(re.findall(r"\w—\w", full))
        if spaced + closed >= 5:
            conventions["em_dash_spacing"] = ("spaced" if spaced >= 3 * closed else
                                              "closed" if closed >= 3 * spaced else None)
    digits = len(_NUM_RE.findall(blob))
    words = len(_SPELLED_NUM_RE.findall(blob))
    if digits + words >= 5:
        conventions["numbers_under_100"] = "words" if words >= 4 * digits else ("digits" if digits >= 4 * words else None)

    # hyphenation: "good-bye" vs "goodbye" — the book's majority form wins when it is clear
    toks = Counter(w.lower() for w in _WORD_RE.findall(blob))
    hyph = Counter(f"{m.group(1).lower()}-{m.group(2).lower()}" for m in _HYPHEN_RE.finditer(blob))
    hyphenation: dict[str, str] = {}
    for h, nh in hyph.items():
        closed = h.replace("-", "")
        nc = toks.get(closed, 0)
        if nc and max(nh, nc) >= 3:
            if nh >= 3 * nc:
                hyphenation[closed] = h
            elif nc >= 3 * nh:
                hyphenation[h] = closed

    # names: a rare capitalised form one letter away from a frequent one is a QUESTION for the author
    # capitalised words that never appear in lower case anywhere are names (sentence-initial included)
    lower_seen = {w for w in _WORD_RE.findall(blob) if w[:1].islower()}
    caps = Counter(m.group(0) for m in re.finditer(r"\b[A-Z][a-z]{3,}\b", blob) if m.group(0).lower() not in lower_seen)
    answers = dict(prev.get("names", {}))
    questions = []
    common = [w for w, n in caps.items() if n >= 5]
    for rare, nr in caps.items():
        if nr > 3 or rare in answers:
            continue
        for w in common:
            if w[0] == rare[0] and caps[w] >= 5 * nr and _edit1(rare.lower(), w.lower()):
                questions.append({"variant": rare, "count": nr, "likely": w, "likely_count": caps[w]})
                break

    sheet = {
        "updated_at": utc_now_iso(),
        "conventions": {**conventions, **prev.get("author_conventions", {})},
        "author_conventions": prev.get("author_conventions", {}),
        "hyphenation": {**hyphenation, **prev.get("author_hyphenation", {})},
        "author_hyphenation": prev.get("author_hyphenation", {}),
        "spelling": _load_spelling(state),
        "names": answers,
        "questions": questions,
    }
    atomic_write_json(_sheet_path(state), sheet)
    return sheet


def answer_name(state: ProjectState, variant: str, as_: str) -> dict[str, Any]:
    """Record the author's answer: the variant is a misspelling of `as_`, or 'distinct' (a real
    second name, never flagged again)."""
    sheet = read_json(_sheet_path(state), default={}) or {}
    sheet.setdefault("names", {})[variant] = None if as_.lower() == "distinct" else as_
    sheet["questions"] = [q for q in sheet.get("questions", []) if q.get("variant") != variant]
    atomic_write_json(_sheet_path(state), sheet)
    return sheet


# ---------------------------------------------------------------------------
# Fixes
# ---------------------------------------------------------------------------

def _fix(para: Paragraph, kind: str, a: int, b: int, after: str, note: str) -> dict[str, Any]:
    before = para.text[a:b]
    # the id survives other fixes in the same paragraph (so a kept fix stays kept): kind, change and
    # the words around it, not offsets or the paragraph hash
    ctx_key = para.text[max(0, a - 24):a] + "|" + para.text[b:b + 24]
    fid = hashlib.sha1(f"{para.file_path}|{kind}|{before}|{after}|{ctx_key}".encode()).hexdigest()[:10]  # noqa: S324
    s0 = para.text.rfind(".", 0, a) + 1
    e0 = para.text.find(".", b)
    ctx = para.text[s0: e0 + 1 if e0 >= 0 else len(para.text)].strip()
    return {"id": fid, "paragraph_id": para.id, "content_hash": para.content_hash, "kind": kind, "start": a, "end": b,
            "before": before, "after": after, "note": note, "context": ctx[:300], "file_path": para.file_path,
            "left": para.text[max(0, a - 12):a], "right": para.text[b:b + 12]}


def _was_kept(f: dict[str, Any], dismissed: dict[str, Any]) -> bool:
    """A kept fix stays kept when another edit nearby changes some of its surroundings: same file,
    same change, and the same words on at least one side."""
    if f["id"] in dismissed:
        return True
    for d in dismissed.values():
        if (d.get("kind"), d.get("before"), d.get("after"), d.get("file_path")) == (
                f["kind"], f["before"], f["after"], f["file_path"]) and (
                (d.get("left") and d["left"] == f["left"]) or (d.get("right") and d["right"] == f["right"])):
            return True
    return False


_CURLY_SINGLE_RE = re.compile(r"‘[^‘’]*?’(?![A-Za-z])")
_STRAIGHT_SINGLE_RE = re.compile(r"(?:(?<=^)|(?<=[\s(—–]))'(?=[A-Z])[^'\n]*?[.,!?…—–]'(?![A-Za-z])")


def speech_spans(text: str, single_quotes: bool = False) -> list[tuple[int, int]]:
    """Quoted speech, double-quoted always; single-quoted when the book writes speech that way."""
    spans = list(dialogue_spans(text, include_unquoted=False))
    if single_quotes:
        spans += [(m.start(), m.end()) for m in _CURLY_SINGLE_RE.finditer(text)]
        spans += [(m.start(), m.end()) for m in _STRAIGHT_SINGLE_RE.finditer(text)]
    return spans


def find_fixes(para: Paragraph, sheet: dict[str, Any], preserve: list[str] | None = None) -> list[dict[str, Any]]:
    """Exact substitutions for one paragraph, narration only, never overlapping, never on a
    preserved term."""
    text = para.text
    locked = speech_spans(text, (sheet.get("conventions") or {}).get("quotes") == "single")
    for term in preserve or []:
        for m in re.finditer(re.escape(term), text):
            locked.append((m.start(), m.end()))
    out: list[dict[str, Any]] = []

    def add(kind: str, a: int, b: int, after: str, note: str) -> None:
        if text[a:b] == after or not _narration_ok(text, a, b, locked):
            return
        if any(f["start"] < b and a < f["end"] for f in out):
            return
        out.append(_fix(para, kind, a, b, after, note))

    for m in _WORD_RE.finditer(text):
        w = m.group(0)
        if w.lower() in TYPOS:
            add("typo", m.start(), m.end(), _keep_case(w, TYPOS[w.lower()]), "misspelling")
    for m in _MODAL_OF_RE.finditer(text):
        add("grammar", m.start(), m.end(), f"{m.group(1)} have", "'could of' in narration is 'could have'")
    for m in _DOUBLE_RE.finditer(text):
        w = m.group(1)
        if w.lower() in _DOUBLE_OK or w.lower() != m.group(3).lower() or w[:1].isupper() and m.group(3)[:1].isupper():
            continue  # "Bora Bora", "drip drip"
        prev = re.search(r"([A-Za-z]+)\W*$", text[:m.start()])
        nxt = re.match(r"\W*([A-Za-z]+)", text[m.end():])
        if (prev and prev.group(1).lower() == w.lower()) or (nxt and nxt.group(1).lower() == w.lower()):
            continue  # a run of three is rhythm, not a slip
        add("doubled_word", m.start(), m.end(), w, "word repeated")
    for m in _DOUBLE_SPACE_RE.finditer(text):
        add("spacing", m.start(), m.end(), " ", "double space")
    for m in _SPACE_BEFORE_PUNCT_RE.finditer(text):
        add("spacing", m.start(), m.end(), m.group(1), "space before punctuation")

    sp = sheet.get("spelling") or {}
    keep = set(sp.get("keep", []))
    for pat, rep in sp.get("pairs", []):
        for m in re.finditer(rf"\b(?:{pat})\b", text, re.IGNORECASE):
            if m.group(0).lower() in keep:
                continue
            try:
                new = _keep_case(m.group(0), m.expand(rep) if "\\" in rep else rep)
            except (re.error, IndexError):
                break  # a broken pair is skipped, never a crash
            add("spelling", m.start(), m.end(), new, f"{sp.get('convention') or 'book'} spelling")

    for variant, canon in (sheet.get("names") or {}).items():
        if canon:
            for m in re.finditer(rf"\b{re.escape(variant)}\b", text):
                add("name", m.start(), m.end(), canon, f"name spelled '{canon}' elsewhere (author ruled)")

    for src, dst in (sheet.get("hyphenation") or {}).items():
        for m in re.finditer(rf"\b{re.escape(src)}\b", text, re.IGNORECASE):
            add("hyphenation", m.start(), m.end(), _keep_case(m.group(0), dst), f"the book writes '{dst}'")

    conv = sheet.get("conventions") or {}
    if conv.get("ellipsis") == "…":
        for m in re.finditer(r"(?<!\.)\.\.\.(?!\.)", text):
            add("ellipsis", m.start(), m.end(), "…", "the book uses the single ellipsis character")
    elif conv.get("ellipsis") == "...":
        for m in re.finditer("…", text):
            add("ellipsis", m.start(), m.end(), "...", "the book uses three periods")
    if conv.get("dash") == "—":
        spacing = conv.get("em_dash_spacing")
        for m in re.finditer(r"\s*(?<!-)--(?!-)\s*", text):
            core = m.group(0)
            new = " — " if spacing == "spaced" else "—" if spacing == "closed" else core.replace("--", "—")
            if m.end() == len(text) or m.start() == 0:
                new = new.strip()
            add("dash", m.start(), m.end(), new, "the book's em dash")
    if conv.get("numbers_under_100") == "words":
        for m in _NUM_RE.finditer(text):
            n = int(m.group(1))
            before_txt = text[max(0, m.start() - 14):m.start()]
            prev_word = re.search(r"([A-Za-z][\w.]*)\W*$", before_txt)
            next_word = re.match(r"\s*([A-Za-z]+)", text[m.end():])
            if _LABEL_BEFORE_RE.search(before_txt):
                continue  # labels stay digits ("Chapter 3", "Pier 9", "No. 4")
            if prev_word and (prev_word.group(1)[:1].isupper() or prev_word.group(1).lower() in _MONTHS):
                continue  # "May 3", "Apollo 11", "Studio 54"
            if next_word and next_word.group(1).lower() in _MONTHS:
                continue  # "12 June"
            words = _num_words(n)
            if not text[:m.start()].strip() or re.search(r"[.!?…][\"”’)]*\s+$", text[:m.start()]):
                words = words[:1].upper() + words[1:]  # sentence start
            add("number", m.start(), m.end(), words, "the book spells out numbers under 100")
    return sorted(out, key=lambda f: f["start"])


def apply_fixes(text: str, fixes: list[dict[str, Any]]) -> str:
    for f in sorted(fixes, key=lambda f: -f["start"]):
        if text[f["start"]:f["end"]] != f["before"]:
            raise ValueError(f"fix {f['id']} no longer matches the text")
        text = text[:f["start"]] + f["after"] + text[f["end"]:]
    return text


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------

def _queue_path(state: ProjectState) -> Path:
    return state.dir / "copyedit.json"


def load_queue(state: ProjectState) -> dict[str, Any]:
    return read_json(_queue_path(state), default={}) or {}


def build_queue(state: ProjectState, manuscript: Manuscript) -> dict[str, Any]:
    """Rebuild the style sheet and the pending-fix list; dismissed fixes on unchanged text stay dismissed."""
    sheet = build_style_sheet(state, manuscript)
    prev = load_queue(state)
    dismissed = {k: v for k, v in (prev.get("dismissed") or {}).items()}
    preserve = [str(t) for t in ((state.load_voice_bible() or {}).get("preserve_terms") or []) if str(t).strip()]
    fixes = []
    for p in manuscript.paragraphs:
        for f in find_fixes(p, sheet, preserve):
            if not _was_kept(f, dismissed):
                fixes.append(f)
    q = {"updated_at": utc_now_iso(), "fixes": fixes, "dismissed": dismissed,
         "fingerprint": fingerprint(manuscript)}
    atomic_write_json(_queue_path(state), q)
    return q


def fingerprint(manuscript: Manuscript) -> str:
    return hashlib.sha256("|".join(p.content_hash for p in manuscript.paragraphs).encode()).hexdigest()[:16]


def ensure_fresh(state: ProjectState, manuscript: Manuscript) -> dict[str, Any]:
    """The queue, rebuilt if the book's text changed since it was built (never serve a stale fix)."""
    q = load_queue(state)
    if not q or q.get("fingerprint") != fingerprint(manuscript):
        q = build_queue(state, manuscript)
    return q


SAFE_BULK = {"typo", "spelling", "name", "hyphenation", "ellipsis", "dash", "spacing"}


def summary(state: ProjectState) -> dict[str, Any]:
    q = load_queue(state)
    sheet = read_json(_sheet_path(state), default={}) or {}
    return {"pending": len(q.get("fixes", [])), "by_kind": dict(Counter(f["kind"] for f in q.get("fixes", []))),
            "questions": sheet.get("questions", []), "conventions": sheet.get("conventions", {}),
            "spelling_source": (sheet.get("spelling") or {}).get("source")}


def dismiss(state: ProjectState, fix_ids: list[str]) -> int:
    q = load_queue(state)
    keep, n = [], 0
    for f in q.get("fixes", []):
        if f["id"] in fix_ids:
            q.setdefault("dismissed", {})[f["id"]] = {k: f.get(k) for k in ("kind", "before", "after", "file_path",
                                                                            "left", "right")} | {"at": utc_now_iso()}
            n += 1
        else:
            keep.append(f)
    q["fixes"] = keep
    atomic_write_json(_queue_path(state), q)
    return n


def select(state: ProjectState, fix_id: str, all_like: bool) -> list[dict[str, Any]]:
    """The fix, or every pending fix of the same kind with the same before -> after."""
    q = load_queue(state)
    f = next((x for x in q.get("fixes", []) if x["id"] == fix_id), None)
    if f is None:
        raise ValueError(f"No pending copyedit fix {fix_id}.")
    if not all_like:
        return [f]
    return [x for x in q["fixes"] if x["kind"] == f["kind"] and x["before"] == f["before"] and x["after"] == f["after"]]


def drop(state: ProjectState, fix_ids: set[str]) -> None:
    q = load_queue(state)
    q["fixes"] = [f for f in q.get("fixes", []) if f["id"] not in fix_ids]
    atomic_write_json(_queue_path(state), q)
