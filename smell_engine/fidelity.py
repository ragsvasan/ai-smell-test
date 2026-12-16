"""Layer 3 fidelity checks: what may a rewrite change, and what may it never invent?

Deterministic, open-set invariants (no per-book word lists):
  * Sentence identity: edits are expressed per sentence and Python rebuilds the paragraph,
    so sentences outside the declared targets stay byte-identical by construction.
  * Grounding: a rewrite may not introduce proper names, numbers, clock/calendar/frequency
    markers, quoted speech, or speaker attributions that are absent from the scene (plus its
    craft notes). New common nouns are surfaced as a review badge, not blocked: replacing an
    abstraction with a plain noun is often the right edit.
  * Voice: no drift into generic second person, no flip of the narrative tense.

spaCy (en_core_web_sm) is used when installed for POS/tense; otherwise a stdlib fallback runs and
every result says which backend produced it, so a regex pass is never mistaken for a parse.
"""
from __future__ import annotations

import re
from typing import Any

from .nlp_utils import dialogue_spans, lemma, split_sentence_spans

# ---------------------------------------------------------------------------
# Sentence-scoped editing
# ---------------------------------------------------------------------------


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Sentence spans that never split inside quoted speech (a multi-sentence quote is one unit),
    so cutting or replacing a 'sentence' can never orphan a quote mark."""
    raw = split_sentence_spans(text)
    speech = dialogue_spans(text)
    merged: list[tuple[int, int]] = []
    for start, end, _ in raw:
        if merged and any(ds < merged[-1][1] < de for ds, de in speech):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(a, b, text[a:b]) for a, b in merged]


def rebuild_paragraph(text: str, replacements: dict[int, str]) -> str:
    """Rebuild `text` replacing sentence i with replacements[i] ('' cuts it).

    Every sentence not in `replacements`, and the whitespace between kept sentences, is copied
    from the original byte for byte.
    """
    spans = sentence_spans(text)
    bad = [i for i in replacements if not (0 <= i < len(spans))]
    if bad:
        raise ValueError(f"sentence index out of range: {bad} (paragraph has {len(spans)} sentences)")
    pieces: list[str] = []
    last_kept: int | None = None
    for i, (start, end, _sent) in enumerate(spans):
        seg = replacements[i].strip() if i in replacements else text[start:end]
        if not seg:
            continue
        if last_kept is not None:
            # Separator: the original whitespace that followed the previous KEPT sentence.
            nxt = spans[last_kept + 1][0] if last_kept + 1 < len(spans) else spans[last_kept][1]
            gap = text[spans[last_kept][1]:nxt]
            pieces.append(gap if gap and not gap.strip() else " ")
        pieces.append(seg)
        last_kept = i
    return "".join(pieces).strip()


def changed_sentence_indices(original: str, proposed: str) -> list[int]:
    """Indices of ORIGINAL sentences that are not carried over verbatim into `proposed`."""
    import difflib

    a = [s for _, _, s in sentence_spans(original)]
    b = [s for _, _, s in sentence_spans(proposed)]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    kept: set[int] = set()
    for i, _j, size in sm.get_matching_blocks():
        kept.update(range(i, i + size))
    return [i for i in range(len(a)) if i not in kept]


# ---------------------------------------------------------------------------
# NLP backend
# ---------------------------------------------------------------------------


_NLP_CACHE: dict[str, Any] = {}


def _nlp() -> Any | None:
    """Load spaCy once. Only a SUCCESSFUL load is cached: a transient failure (e.g. stdout
    replaced while loading) must not silently downgrade every later check to the fallback."""
    if "nlp" in _NLP_CACHE:
        return _NLP_CACHE["nlp"]
    if _NLP_CACHE.get("missing"):
        return None
    try:
        import spacy  # type: ignore
    except ImportError:
        _NLP_CACHE["missing"] = True  # not installed: permanent, fall back
        return None
    except Exception:  # noqa: BLE001 - e.g. a replaced sys.stdout during import: transient, retry later
        return None
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    except Exception:  # noqa: BLE001 - model missing or load failed: report fallback, retry next time
        return None
    _NLP_CACHE["nlp"] = nlp
    return nlp


def backend_name() -> str:
    return "spacy" if _nlp() is not None else "UNVERIFIED (stdlib fallback)"


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*|\d+(?:[.,:/-]\d+)*")
SPELLED_NUMBERS = {
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
    "million", "dozen", "half-dozen",
}
_ORDINALS = {
    "first", "second", "zero", "dozens", "hundreds", "thousands", "millions", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
    "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
}
TIME_MARKER_RE = re.compile(
    r"\b(?:o['’]clock|a\.m\.|p\.m\.|noon|midnight|twice|thrice|"
    r"(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times\b|"
    r"(?:that|last|next|this|in|in the|every|each|one)\s+(?:spring|summer|autumn|fall|winter)\b|"
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)s?\b|"
    r"(?:January|February|March|April|June|July|August|September|October|November|December)\b|"
    r"(?:yesterday|tomorrow|tonight)\b|(?:a|one|the|that|last|next|this|every)\s+(?:year|decade|week|month|weekend|fortnight)s?\b|"
    r"(?:years|decades|weeks|months)\b)",
)
_COMMON_SENTENCE_STARTERS = {
    "the", "a", "an", "and", "but", "or", "so", "then", "when", "while", "after", "before", "if", "it",
    "i", "he", "she", "they", "we", "you", "there", "this", "that", "these", "those", "his", "her", "my",
    "their", "our", "your", "its", "no", "not", "yes", "still", "even", "just", "only", "once", "later",
    "now", "here", "what", "why", "how", "who", "where", "nobody", "nothing", "everyone", "some", "all",
    "every", "each", "both", "neither", "either", "maybe", "perhaps", "because", "since", "until", "as",
    "though", "although", "by", "in", "on", "at", "for", "with", "from", "to", "of", "out", "up",
}
_FUNCTION_WORDS = _COMMON_SENTENCE_STARTERS | {
    "be", "is", "was", "were", "am", "are", "been", "being", "have", "has", "had", "do", "does", "did",
    "me", "him", "them", "us", "myself", "himself", "herself", "themselves", "would", "could", "should",
    "will", "can", "might", "must", "shall", "may", "than", "too", "very", "more", "most", "much", "many",
    "again", "back", "over", "into", "onto", "off", "down", "away", "about", "around", "through",
}
_SPEECH_VERBS = r"(?:said|says|asked|asks|told|tells|replied|answered|whispered|murmured|called|wrote|writes|shouted|added)"
_SPEAKER_RE = re.compile(
    rf"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+{_SPEECH_VERBS}\b|\b{_SPEECH_VERBS}\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)
_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)
_PAST_RE = re.compile(r"\b(?:was|were|had|did|[a-z]{3,}ed)\b", re.IGNORECASE)
_PRESENT_RE = re.compile(r"\b(?:is|are|am|has|does)\b", re.IGNORECASE)


def _narration(text: str) -> str:
    """Text with quoted/italic speech blanked out (offsets preserved)."""
    spans = dialogue_spans(text)
    out = list(text)
    for s, e in spans:
        for k in range(s, e):
            out[k] = " "
    return "".join(out)


def _speech(text: str) -> str:
    return " ".join(text[s:e] for s, e in dialogue_spans(text))


def _proper_nouns(text: str, known: set[str] | None = None, liberal: bool = False) -> set[str]:
    """Names: spaCy PROPN tokens, capitalized words mid-sentence, and sentence-initial capitalized
    words that are `known` names (used capitalized mid-sentence elsewhere in the scene). A bare
    sentence opener like "Morning" is never treated as a name on its own."""
    names: set[str] = set()
    nlp = _nlp()
    if nlp is not None:
        for t in nlp(text):
            if t.pos_ != "PROPN" or not t.text[:1].isupper() or len(t.text) < 2:
                continue
            # A sentence opener tagged PROPN is unreliable on its own (spaCy tags "Paragraph",
            # "Filler"...): require that the scene also uses it as a name.
            if t.is_sent_start and not liberal and not (known and t.text.lower() in known):
                continue
            names.add(t.text)
    for _s, _e, sent in split_sentence_spans(text):  # raw splitter: openers inside quotes are openers
        toks = _WORD_RE.findall(sent)
        for k, tok in enumerate(toks):
            if not tok[:1].isupper() or tok.isupper() and len(tok) > 1:
                continue
            stem = re.sub(r"['’](?:s|m|ve|d|ll|re)$", "", tok)  # I'm / It's / Dey's -> I / It / Dey
            if stem.lower() in _FUNCTION_WORDS or stem == "I":
                continue
            tok = stem
            if k == 0 and not (known and tok.lower() in known):
                continue
            names.add(tok)
    return names


def _numbers(text: str) -> set[str]:
    nums = set(re.findall(r"\b\d+(?:[.,:/-]\d+)*(?:st|nd|rd|th)?\b", text))
    for w in _WORD_RE.findall(text.lower()):
        if w in SPELLED_NUMBERS or w in _ORDINALS:
            nums.add(w)
    nlp = _nlp()
    if nlp is not None:  # "one" only where the parser reads it as a number ("one brother", not "no one")
        nums |= {t.text.lower() for t in nlp(text) if t.text.lower() == "one" and t.pos_ == "NUM"}
    return nums


_NEGATOR_RE = re.compile(r"\b(?:not|never|no|nobody|nothing|none|neither|nor|nowhere)\b|n['’]t\b", re.IGNORECASE)
_SUBJ_PRONOUNS = {"he", "she", "they"}


def _actor_sequence(text: str, known: set[str]) -> list[str]:
    """Ordered names and he/she/they in reading order: who does what, in what order."""
    names = {n.lower() for n in _proper_nouns(text, known)}
    seq = []
    for w in _WORD_RE.findall(text):
        lw = re.sub(r"['’](?:s|m|ve|d|ll|re)$", "", w).lower()
        if lw in names or lw in _SUBJ_PRONOUNS:
            seq.append(lw)
    return seq


def _polarity_changes(original: str, proposed: str) -> list[str]:
    """Sentences whose negation count changed in a replacement (or a new sentence that negates)."""
    import difflib

    a = [t for _, _, t in sentence_spans(original)]
    b = [t for _, _, t in sentence_spans(proposed)]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in {"replace", "insert"}:
            before = sum(len(_NEGATOR_RE.findall(s)) for s in a[i1:i2])
            after = sum(len(_NEGATOR_RE.findall(s)) for s in b[j1:j2])
            if before == after:
                continue
            # An inversion keeps the proposition and toggles negation; a genuinely different sentence
            # (cliché replaced, e.g. "a breath she didn't know she was holding" -> "She exhaled.") does not.
            ca = {lemma(w) for w in _WORD_RE.findall(" ".join(a[i1:i2]).lower())} - _FUNCTION_WORDS - {"not", "never", "no"}
            cb = {lemma(w) for w in _WORD_RE.findall(" ".join(b[j1:j2]).lower())} - _FUNCTION_WORDS - {"not", "never", "no"}
            overlap = len(ca & cb) / max(1, min(len(ca), len(cb)))
            if tag == "insert" or overlap >= 0.6:
                out.append((b[j1:j2] or [""])[0][:60])
    return out


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text)}


_SPEAKER_SEQ_RE = re.compile(
    rf"\b(I|he|she|they|we|you|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+{_SPEECH_VERBS}\b"
    rf"|\b{_SPEECH_VERBS}\s+(I|he|she|they|we|you|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
    re.IGNORECASE,
)


def _speaker_sequence(text: str) -> list[str]:
    return [(m.group(1) or m.group(2)).lower() for m in _SPEAKER_SEQ_RE.finditer(text)]


def _is_subsequence(sub: list[str], seq: list[str]) -> bool:
    it = iter(seq)
    return all(any(x == y for y in it) for x in sub)


def _quotes_balanced(text: str) -> bool:
    return text.count("“") == text.count("”") and text.count('"') % 2 == 0


def _content_verbs(text: str) -> set[str]:
    nlp = _nlp()
    if nlp is None:
        return set()
    return {lemma(t.text) for t in nlp(text) if t.pos_ == "VERB" and len(t.text) > 2}


def _content_nouns(text: str) -> set[str]:
    nlp = _nlp()
    if nlp is not None:
        return {lemma(t.text) for t in nlp(text) if t.pos_ == "NOUN" and len(t.text) > 2}
    # Fallback: words right after a determiner/possessive are very likely nouns (or adjectives).
    out: set[str] = set()
    for m in re.finditer(r"\b(?:a|an|the|his|her|my|their|our|your|its|this|that|these|those)\s+(?:[a-z]+\s+)?([a-z]{3,})\b",
                         text.lower()):
        w = m.group(1)
        if w not in _FUNCTION_WORDS:
            out.add(lemma(w))
    return out


def _lemmas(text: str) -> set[str]:
    return {lemma(w) for w in _WORD_RE.findall(text.lower())} | {w for w in _WORD_RE.findall(text.lower())}


def _tense_profile(text: str) -> tuple[int, int]:
    """(past, present) finite-verb counts in narration."""
    nlp = _nlp()
    if nlp is not None:
        past = present = 0
        for t in nlp(text):
            if t.pos_ in {"VERB", "AUX"} and "Fin" in t.morph.get("VerbForm"):
                tense = t.morph.get("Tense")
                if "Past" in tense:
                    past += 1
                elif "Pres" in tense:
                    present += 1
        return past, present
    return len(_PAST_RE.findall(text)), len(_PRESENT_RE.findall(text))


# ---------------------------------------------------------------------------
# The fidelity gate
# ---------------------------------------------------------------------------


def check_fidelity(
    original: str,
    proposed: str,
    scene_text: str,
    craft_notes: str = "",
    allow_new_facts: bool = False,
    strict: bool = False,
    require_spacy: bool = False,
) -> dict[str, Any]:
    """Return {"hard": [...], "warnings": [...], "new_nouns": [...], "new_verbs": [...], "backend": str}.

    strict=True (LLM submissions): facts are diffed against the ORIGINAL PARAGRAPH, not the scene —
    any name, number, or quoted span added, dropped, swapped, or altered is a hard failure, speaker
    order must be preserved, and quote marks must stay balanced.
    """
    hard: list[str] = []
    warns: list[str] = []
    if require_spacy and _nlp() is None:
        # Fail closed: a parse-based check that could not run has not passed.
        return {
            "hard": ["Fidelity check DID NOT RUN: spaCy + en_core_web_sm are required (require_spacy) but unavailable."],
            "warnings": [], "new_nouns": [], "new_verbs": [], "backend": backend_name(),
        }
    grounding = f"{scene_text}\n{craft_notes}"
    ground_low = grounding.lower()
    ground_tokens = _tokens(grounding)
    ground_lemmas = _lemmas(grounding)
    facts = warns if allow_new_facts else hard

    known = {n.lower() for n in _proper_nouns(grounding)}
    # Generous reading for what a rewrite ADDS (catch invented names even as sentence openers);
    # cautious reading for what it DROPS (a sentence opener is not proof of a name).
    orig_lib = {n.lower() for n in _proper_nouns(original, known, liberal=True)}
    prop_lib = {n.lower() for n in _proper_nouns(proposed, known, liberal=True)}
    orig_names = {n.lower() for n in _proper_nouns(original, known)}
    prop_names = prop_lib
    orig_nums, prop_nums = _numbers(original), _numbers(proposed)

    # 1. Names, numbers, time markers — whole-token grounding (never substring containment).
    pure_cut = {t for _, _, t in sentence_spans(proposed)} <= {t for _, _, t in sentence_spans(original)}
    if strict:
        # A pure cut cannot add facts (a word can only *look* like a new name once it opens the paragraph).
        added_names = [] if pure_cut else sorted(prop_lib - orig_lib)
        dropped_names = sorted(orig_names - prop_names)
        if added_names:
            hard.append(f"Name(s) not in the original paragraph: {', '.join(added_names[:5])}")
        if dropped_names:
            hard.append(f"Name(s) dropped or swapped from the original paragraph: {', '.join(dropped_names[:5])}")
        added_nums = [] if pure_cut else sorted(prop_nums - orig_nums)
        dropped_nums = sorted(orig_nums - prop_nums)
        if added_nums:
            hard.append(f"Number(s) not in the original paragraph: {', '.join(added_nums[:5])}")
        if dropped_nums:
            hard.append(f"Number(s) dropped or changed from the original paragraph: {', '.join(dropped_nums[:5])}")
    else:
        new_names = sorted(n for n in prop_lib - orig_lib if not set(n.split()) <= ground_tokens)
        if new_names:
            facts.append(f"Invented name(s) absent from the scene: {', '.join(new_names[:5])}")
        new_nums = sorted(n for n in prop_nums - orig_nums if n.lower() not in ground_tokens)
        if new_nums:
            facts.append(f"Invented number(s) absent from the scene: {', '.join(new_nums[:5])}")
    new_times = sorted({
        m.group(0).strip() for m in TIME_MARKER_RE.finditer(proposed)
        if not re.search(rf"(?<![A-Za-z]){re.escape(m.group(0).strip().lower())}(?![A-Za-z])",
                         original.lower() if strict else ground_low)
    })
    if new_times:
        facts.append(f"Invented time/calendar/frequency marker(s): {', '.join(new_times[:5])}")

    # 2. Speech: fabricated, reworded, dropped, or re-attributed dialogue.
    orig_speech = _lemmas(_speech(original))
    prop_speech_words = [w for w in _WORD_RE.findall(_speech(proposed).lower()) if w not in _FUNCTION_WORDS]
    fabricated = sorted({w for w in prop_speech_words if w not in orig_speech and lemma(w) not in orig_speech})
    if fabricated:
        facts.append(
            "Quoted speech that the original paragraph never contained (no new or reworded dialogue): "
            + ", ".join(fabricated[:6])
        )
    if len(dialogue_spans(proposed)) > len(dialogue_spans(original)):
        facts.append("Rewrite adds quoted speech spans; never convert narration into dialogue.")
    if strict:
        orig_quotes = [original[s:e] for s, e in dialogue_spans(original)]
        prop_quotes = [proposed[s:e] for s, e in dialogue_spans(proposed)]
        altered = [q for q in orig_quotes if q not in proposed]
        if altered:
            hard.append(f"Dialogue altered or removed (quotes must be kept verbatim): {altered[0][:60]!r}")
        elif prop_quotes != orig_quotes:
            hard.append("Dialogue reordered, duplicated, or dropped (quoted lines must stay in order, each once).")
        if not _is_subsequence(_actor_sequence(proposed, known), _actor_sequence(original, known)):
            hard.append("Who-does-what changed: names/pronouns swapped or reordered (role or attribution swap).")
        flips = _polarity_changes(original, proposed)
        if flips:
            hard.append(f"Negation changed in a rewritten sentence (meaning inverted?): {flips[0]!r}")
        if not _is_subsequence(_speaker_sequence(proposed), _speaker_sequence(original)):
            hard.append("Speaker attribution changed or reordered.")
        if _quotes_balanced(original) and not _quotes_balanced(proposed):
            hard.append("Unbalanced quotation marks: the edit split or orphaned a quote.")
    else:
        def speakers(t: str) -> set[str]:
            return {(m.group(1) or m.group(2)) for m in _SPEAKER_RE.finditer(t)}
        swapped = sorted(speakers(proposed) - speakers(original))
        if swapped:
            facts.append(f"Speaker attribution changed/added: {', '.join(swapped[:4])}")

    # 3. Point of view and tense of the narration.
    n_orig, n_prop = _narration(original), _narration(proposed)
    if _SECOND_PERSON_RE.search(n_prop) and not _SECOND_PERSON_RE.search(n_orig):
        hard.append("POV drift: narration now addresses 'you' where the original had no second person.")
    po, pr = _tense_profile(n_orig)
    qo, qr = _tense_profile(n_prop)
    if po + pr >= 3 and qo + qr >= 3:
        orig_past = po / (po + pr)
        prop_past = qo / (qo + qr)
        if (orig_past >= 0.7 and prop_past <= 0.3) or (orig_past <= 0.3 and prop_past >= 0.7):
            hard.append("Tense drift: the rewrite flips the narration's tense.")

    # 4. New concrete nouns and new actions: review badges (not blocked).
    new_nouns = sorted(n for n in _content_nouns(proposed) - _content_nouns(original)
                       if n not in ground_lemmas and n.rstrip("s") not in ground_lemmas)
    if new_nouns:
        warns.append(f"New noun(s) not in the scene — check they are not invented: {', '.join(new_nouns[:8])}")
    new_verbs = sorted(_content_verbs(proposed) - _content_verbs(original) - ground_lemmas)
    if new_verbs:
        warns.append(f"New action(s) not in the original — check nothing happens that didn't: {', '.join(new_verbs[:8])}")

    return {"hard": hard, "warnings": warns, "new_nouns": new_nouns, "new_verbs": new_verbs, "backend": backend_name()}


def check_delete(original: str, grounding: str = "") -> list[str]:
    """Why deleting this paragraph needs the author's eyes (dialogue, names, numbers)."""
    reasons = []
    known = {n.lower() for n in _proper_nouns(grounding)} if grounding else None
    if dialogue_spans(original):
        reasons.append("contains dialogue")
    if _proper_nouns(original, known):
        reasons.append("names a person/place")
    if _numbers(original):
        reasons.append("contains a number")
    return reasons
