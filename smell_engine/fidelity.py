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

from .nlp_utils import dialogue_spans as _all_speech_spans, lemma, split_sentence_spans


def dialogue_spans(text: str) -> list[tuple[int, int]]:
    """Marked speech only (quotes, clause italics, speech dashes): what the gate locks verbatim.
    Unquoted tagged speech is narration here and may be rephrased."""
    return _all_speech_spans(text, include_unquoted=False)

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
        nlp = spacy.load("en_core_web_sm")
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
            # A sentence opener the NER reads as a person/place/org is a name ("Rachel had left...").
            if (t.is_sent_start and not liberal and not (known and t.text.lower() in known)
                    and t.ent_type_ not in _NAME_ENTS):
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


_NUMBER_UNITS = {"year", "years", "old", "day", "days", "hour", "hours", "minute", "minutes", "week",
                 "weeks", "month", "months", "mile", "miles", "foot", "feet", "inch", "inches", "pound",
                 "pounds", "percent", "odd", "storey", "story", "room", "quarter", "quarters", "half"}


def _hyphen_number(w: str) -> bool:
    parts = w.split("-")
    is_num = [p in SPELLED_NUMBERS or (p in _ORDINALS and p not in {"zero"}) or p.isdigit() for p in parts]
    if all(is_num):
        return True
    return is_num[0] and parts[0] not in {"first", "second"} and all(
        ok or p in _NUMBER_UNITS for p, ok in zip(parts[1:], is_num[1:]))


def _numbers(text: str) -> set[str]:
    nums = set(re.findall(r"\b\d+(?:[.,:/-]\d+)*(?:st|nd|rd|th)?\b", text))
    for w in _WORD_RE.findall(text.lower()):
        if w in SPELLED_NUMBERS or w in _ORDINALS or w in _FREQUENCY_WORDS:
            nums.add(w)
        elif "-" in w and _hyphen_number(w):
            nums.add(w)  # "sixty-two", "thirty-first", "ten-year-old" (not "second-hand", "first-rate")
    # "once" is a count only in "read it once"; not "at once", "once more/again", "for once",
    # "once upon", or a clause-opening "Once she left".
    if "once" in nums and not re.search(
            r"(?<!\bat )(?<!\bfor )(?<!\bnever )(?<!\bnot )(?<![.!?;:]\s)(?<!^)\bonce\b(?!\s+(?:more|again|upon|and for all))",
            text, re.IGNORECASE):
        nums.discard("once")
    nlp = _nlp()
    if nlp is not None:  # "one" only where the parser reads it as a number ("one brother", not "no one")
        nums |= {t.text.lower() for t in nlp(text) if t.text.lower() == "one" and t.pos_ == "NUM"}
    return nums


_FREQUENCY_WORDS = {"once", "twice", "thrice"}
_NAME_ENTS = {"PERSON", "GPE", "LOC", "FAC", "ORG", "NORP"}
_PERSON_MAP = {"i": "1s", "me": "1s", "myself": "1s", "we": "1p", "us": "1p", "ourselves": "1p",
               "he": "3m", "him": "3m", "himself": "3m", "she": "3f", "her": "3f", "herself": "3f",
               "they": "3p", "them": "3p", "themselves": "3p", "you": "2", "yourself": "2"}
_THIRD = {"3m", "3f", "3p"}
_NEG_IMPLICATIVES = {
    f"{b}{s}" for b in ("refuse", "decline", "cease") for s in ("", "s", "d")
} | {f"{b}{s}" for b in ("fail", "avoid", "prevent", "neglect") for s in ("", "s", "ed", "ing")} | {
    "refusing", "declining", "ceasing", "deny", "denies", "denied", "denying",
    "forget", "forgets", "forgot", "forgotten", "forgetting", "stop", "stops", "stopped", "stopping",
    "forbid", "forbids", "forbade", "forbad", "forbidden", "forbidding",
    "prohibit", "prohibits", "prohibited", "prohibiting",
}
_NEG_ADVERBS = {"never", "hardly", "barely", "scarcely", "seldom", "rarely", "not", "n't", "n’t"}
_NEG_PRONOUNS = {"nothing", "nobody", "none", "nowhere", "no", "noone"}


def _vlemma(tok: Any) -> str:
    """spaCy's lemma for a verb ("lied" -> "lie"), falling back to the stdlib stemmer."""
    lem = (getattr(tok, "lemma_", "") or "").lower()
    return lem if lem and lem != "-pron-" else lemma(tok.text.lower())


def _participant(tok: Any) -> str | None:
    w = tok.text.lower()
    if w in _PERSON_MAP:
        return _PERSON_MAP[w]
    if tok.pos_ == "PROPN":
        return w
    if tok.pos_ == "NOUN":
        return "n:" + lemma(w)  # "the boy", "her mother": tracked for swaps, not for wording
    return None


def _clause_roles(text: str) -> list[tuple[str, str | None, str | None]]:
    """(verb lemma, agent, patient) for every verb with a person/name participant.
    Passive voice is resolved (nsubjpass = patient, by-agent = agent)."""
    nlp = _nlp()
    if nlp is None or not text.strip():
        return []
    out = []
    for t in nlp(text):
        # A predicate is a verb, or anything the parser gave a subject/object (it mis-tags "bit").
        if t.pos_ != "VERB" and not any(c.dep_ in {"nsubj", "nsubjpass", "dobj"} for c in t.children):
            continue
        if t.pos_ == "AUX" and t.dep_ in {"aux", "auxpass"}:
            continue
        agent = patient = None
        for c in t.children:
            if c.dep_ == "nsubj":
                agent = _participant(c)
            elif c.dep_ == "nsubjpass":
                patient = _participant(c)
            elif c.dep_ in {"dobj", "dative"} and patient is None:
                patient = _participant(c)
            elif c.dep_ == "agent":
                for g in c.children:
                    if g.dep_ == "pobj":
                        agent = _participant(g)
        head = t
        while agent is None and head.dep_ == "conj" and head.head is not head:
            head = head.head
            agent = next((_participant(c) for c in head.children if c.dep_ == "nsubj"), None)
        if agent or patient:
            passive = any(c.dep_ in {"nsubjpass", "auxpass"} for c in t.children)
            out.append((_vlemma(t), agent, patient, passive))
    return out


def _same_party(x: str | None, y: str | None) -> bool:
    if x is None or y is None or x == y:
        return True
    # A name/noun and a third-person pronoun can be the same person ("She nodded" -> "Helen
    # nodded"); a reworded common noun ("the man" -> "the stranger", "the man" -> "Marcus") is
    # wording, caught by the swap test if it trades roles.
    codes = set(_PERSON_MAP.values())
    if (x in _THIRD and y not in codes) or (y in _THIRD and x not in codes):
        return True
    return (x.startswith("n:") and y not in codes) or (y.startswith("n:") and x not in codes)


def _role_changes(a_text: str, b_text: str) -> list[str]:
    from collections import defaultdict

    ra, rb = defaultdict(list), defaultdict(list)
    roles_a, roles_b = _clause_roles(a_text), _clause_roles(b_text)
    for v, ag, pa, _ps in roles_a:
        ra[v].append((ag, pa))
    for v, ag, pa, _ps in roles_b:
        rb[v].append((ag, pa))
    out = []
    # Verb-agnostic: a full (agent, patient) pair reversed under any verb ("I hit Rachel" ->
    # "Rachel gave me a blow").
    pairs_a = {(ag, pa) for _v, ag, pa, _p in roles_a if ag and pa and ag != pa}
    pairs_b = {(ag, pa) for _v, ag, pa, _p in roles_b if ag and pa and ag != pa}
    if any((p, a) in pairs_b and (a, p) not in pairs_b for a, p in pairs_a):
        out.append("(agent and patient reversed)")
    # Agent erased by an agentless passive ("Helen hit Rachel" -> "Rachel was hit").
    by_a = {v: (ag, pa) for v, ag, pa, _p in roles_a}
    for v, ag, pa, ps in roles_b:
        oa = by_a.get(v)
        if ps and ag is None and oa and oa[0] and not oa[0].startswith("n:") and pa == oa[1]:
            out.append(f"{v} (agent dropped by a passive)")
    # Surface backstop for parses that miss the clause ("The dog bit Marcus" read as a compound
    # noun): the same words with the participants in a different order is a role swap.
    nlp = _nlp()
    sa = [s for _, _, s in sentence_spans(a_text)]
    sb = [s for _, _, s in sentence_spans(b_text)]
    if nlp is not None and len(sa) == len(sb):
        for x, y in zip(sa, sb):
            wx, wy = sorted(_WORD_RE.findall(x.lower())), sorted(_WORD_RE.findall(y.lower()))
            if x != y and wx == wy:
                px = [t.text.lower() for t in nlp(x) if t.pos_ in {"NOUN", "PROPN", "PRON"} and t.dep_ != "pobj"]
                py = [t.text.lower() for t in nlp(y) if t.pos_ in {"NOUN", "PROPN", "PRON"} and t.dep_ != "pobj"]
                if sorted(px) == sorted(py) and px != py:
                    out.append("(participants reordered)")
                    break
    for v in ra.keys() & rb.keys():
        if len(ra[v]) != len(rb[v]):
            continue
        for (a1, p1), (a2, p2) in zip(ra[v], rb[v]):
            swapped = (a2 is not None and a2 == p1 and a2 != a1) or (p2 is not None and p2 == a1 and p2 != p1)
            if swapped or not _same_party(a1, a2) or not _same_party(p1, p2):
                out.append(v)
                break
    return sorted(out)


def _negated_verbs(text: str) -> list[tuple[str, bool]]:
    nlp = _nlp()
    if nlp is None or not text.strip():
        return []
    out = []
    for t in nlp(text):
        if t.pos_ not in {"VERB", "AUX"} or t.dep_ in {"aux", "auxpass"}:
            continue  # main verbs and copulas ("was not afraid"), not helper auxiliaries
        neg = any(c.dep_ == "neg" or c.text.lower() in _NEG_ADVERBS for c in t.children)
        # "never once missed": the parser may hang "never" off "once"
        neg = neg or any(c.dep_ == "advmod" and c.text.lower() in {"once", "ever", "even"}
                         and any(g.dep_ == "neg" or g.text.lower() in _NEG_ADVERBS for g in c.children)
                         for c in t.children)
        neg = neg or any(c.dep_ in {"dobj", "attr", "nsubj"} and any(g.dep_ == "det" and g.text.lower() == "no"
                                                                    for g in c.children)
                         for c in t.children)
        neg = neg or any(c.dep_ in {"dobj", "nsubj", "npadvmod", "advmod"} and c.text.lower() in _NEG_PRONOUNS
                         for c in t.children)
        h = t.head
        if t.dep_ in {"xcomp", "ccomp"} and h.text.lower() in _NEG_IMPLICATIVES:
            neg = not neg
        if t.dep_ == "pcomp" and h.text.lower() == "without":
            neg = not neg
        out.append((_vlemma(t), neg))
    return out


_NEG_PREFIX_RE = re.compile(r"^(un|in|im|il|ir|dis|non)(?=[a-z]{4,})")


def _prefix_negation_flips(a_text: str, b_text: str) -> list[str]:
    """"unable" -> "able", "happy" -> "unhappy": a negating prefix added or removed on a kept stem."""
    ta = {w.lower() for w in _WORD_RE.findall(a_text)}
    tb = {w.lower() for w in _WORD_RE.findall(b_text)}
    out = []
    for src, dst in ((ta, tb), (tb, ta)):
        for w in src - dst:
            m = _NEG_PREFIX_RE.match(w)
            if m and w[m.end():] in dst and w[m.end():] not in src:
                out.append(w)
    return sorted(out)


def _kept_verb_flips(a_text: str, b_text: str) -> list[str]:
    """A verb kept by the rewrite whose instances switched polarity uniformly (all negated on one
    side, none on the other). Repeating the verb ("did not lock" -> "locked it, then locked it
    again") does not hide it; a side with mixed instances (a negated clause cut) is not a flip."""
    from collections import defaultdict

    na, nb = defaultdict(list), defaultdict(list)
    for v, n in _negated_verbs(a_text):
        na[v].append(n)
    for v, n in _negated_verbs(b_text):
        nb[v].append(n)
    return sorted(v for v in na.keys() & nb.keys()
                  if (all(na[v]) and not any(nb[v])) or (not any(na[v]) and all(nb[v])))


def _parse_polarity_changes(a_text: str, b_text: str) -> list[str]:
    """Verbs kept by the rewrite whose negation flipped; or a same-length paraphrase that drops
    every negation ("She never locked the door" -> "She left the door open")."""
    from collections import defaultdict

    na, nb = defaultdict(list), defaultdict(list)
    for v, n in _negated_verbs(a_text):
        na[v].append(n)
    for v, n in _negated_verbs(b_text):
        nb[v].append(n)
    flips = _kept_verb_flips(a_text, b_text)
    if flips:
        return flips
    prefix = _prefix_negation_flips(a_text, b_text)
    if prefix:
        return prefix
    # Backstop: the negator count changed while the content stayed the same ("was not afraid of
    # Marcus" -> "was afraid of Marcus"); a trim that drops a negated clause has low overlap.
    ca = {lemma(w) for w in _WORD_RE.findall(a_text.lower())} - _FUNCTION_WORDS - {"not", "never", "no"}
    cb = {lemma(w) for w in _WORD_RE.findall(b_text.lower())} - _FUNCTION_WORDS - {"not", "never", "no"}
    b_verbs = {v for v, _ in _negated_verbs(b_text)}
    neg_cut = [v for v, ns in na.items() if any(ns)]
    trimmed_with_clause = bool(neg_cut) and cb <= ca and all(v not in b_verbs for v in neg_cut)
    if ca and cb and not trimmed_with_clause and len(_NEGATOR_RE.findall(a_text)) != len(_NEGATOR_RE.findall(b_text)):
        if len(ca & cb) / max(len(ca), len(cb)) >= 0.6:
            return ["negation count changed with the same content"]
    a_neg = [v for v, ns in na.items() if any(ns) and v not in nb]
    b_has_neg = any(any(ns) for ns in nb.values()) or bool(_NEGATOR_RE.search(b_text))
    wa, wb = len(_WORD_RE.findall(a_text)), len(_WORD_RE.findall(b_text))
    if a_neg and not b_has_neg and not trimmed_with_clause and wa and wb / wa >= 0.6:
        return [f"{a_neg[0]} (negation dropped in a paraphrase)"]
    return []


_NEGATOR_RE = re.compile(r"\b(?:not|never|no|nobody|nothing|none|neither|nor|nowhere|hardly|barely|scarcely)\b"
                         r"|n['’]t\b|\btoo\s+(?!(?:and|but|or|much|many|few|little|well|long|soon|late|early)\b)[a-z]+(?:\s+[a-z]+ed)?\s+to\s+[a-z]+"
                         r"|\banything\s+but\b"
                         r"|\bfar\s+from\s+(?!(?:the|a|an|his|her|their|my|our|its|your|this|that|home|here|there|it|him|them|me|us)\b)",
                         re.IGNORECASE)
# Fixed phrases whose internal negation is not a claim: replacing the whole idiom is not a flip.
_NEGATION_IDIOMS = (
    "without missing a beat", "without a second thought", "without a word", "couldn't help but",
    "could not help but", "can't help but", "no doubt", "not only", "not least", "never mind",
    "no wonder", "nothing short of", "no sooner", "not to mention", "not for nothing",
)
_IDIOM_GLUE = {"not", "never", "no", "without", "n't", "a", "an", "the", "but", "to", "of", "for"}
_SUBJ_PRONOUNS = {"he", "she", "they"}


# Case-neutral person buckets: "washed over her" -> "She exhaled" is the same person, so the actor
# sequence compares people, not grammatical case.
_ACTOR_BUCKET = {"he": "he", "him": "he", "himself": "he", "she": "she", "herself": "she",
                 "they": "they", "them": "they", "themselves": "they"}


def _object_her_offsets(text: str) -> set[int]:
    """Offsets of "her" used as an object ("washed over her"), not a possessive ("her hands"):
    only the object is an actor, exactly as "him" is and "his" is not. No parser: none."""
    nlp = _nlp()
    if nlp is None:
        return set()
    return {t.idx for t in nlp(text) if t.text.lower() == "her" and t.dep_ in {"dobj", "pobj", "dative", "iobj"}}


def _actor_sequence(text: str, known: set[str]) -> list[str]:
    """Ordered names and third-person pronouns (any case) in reading order: who does what, in what order."""
    names = {n.lower() for n in _proper_nouns(text, known)}
    obj_her = _object_her_offsets(text) if re.search(r"\bher\b", text, re.IGNORECASE) else set()
    seq = []
    for m in _WORD_RE.finditer(text):
        lw = re.sub(r"['’](?:s|m|ve|d|ll|re)$", "", m.group(0)).lower()
        if lw in names:
            seq.append(lw)
        elif lw in _ACTOR_BUCKET:
            seq.append(_ACTOR_BUCKET[lw])
        elif lw == "her" and m.start() in obj_her:
            seq.append("she")
    return seq


def _changed_sides(original: str, proposed: str) -> tuple[str, str]:
    """The replaced sentences on each side (pure insertions/deletions excluded)."""
    import difflib

    a = [t for _, _, t in sentence_spans(original)]
    b = [t for _, _, t in sentence_spans(proposed)]
    sa, sb = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace":
            sa.extend(a[i1:i2])
            sb.extend(b[j1:j2])
    return " ".join(sa), " ".join(sb)


def _litotes_resolved(a_text: str, b_text: str) -> bool:
    """"not displeased" -> "pleased": a negator and a negating prefix dropped together cancel."""
    prefixed = _prefix_negation_flips(a_text, b_text)
    if not prefixed:
        return False
    na, nb = len(_NEGATOR_RE.findall(a_text)), len(_NEGATOR_RE.findall(b_text))
    ta = {w.lower() for w in _WORD_RE.findall(a_text)}
    more, side, side_text = ((na - nb, ta, a_text) if na > nb
                             else (nb - na, {w.lower() for w in _WORD_RE.findall(b_text)}, b_text))
    # The negator must govern the prefixed word itself ("not displeased", "never quite unkind"):
    # an unrelated "did not leave ... unhappy" -> "left ... happy" is two flips, not one litotes.
    return more == len(prefixed) and all(
        w in side and re.search(rf"(?:\bnot|\bnever|n['’]t)\s+(?:[a-z]+ly\s+)?{re.escape(w)}\b", side_text, re.IGNORECASE)
        for w in prefixed)


def _polarity_changes(original: str, proposed: str, flagged_phrases: list[str] | None = None) -> list[str]:
    """Sentences whose negation count changed in a replacement (or a new sentence that negates).

    Negation inside a phrase the detector flagged (a cliché like "without missing a beat" or "a
    breath she didn't know she was holding") is part of the tell being replaced, not a claim."""
    import difflib

    if _nlp() is not None:
        a_side, b_side = _changed_sides(original, proposed)
        # An idiom replaced wholesale ("without missing a beat" -> "at once") is not a flip; one
        # whose content word survives ("missed a beat") is checked as a claim.
        b_lem = {lemma(w) for w in _WORD_RE.findall(b_side.lower().replace("’", "'"))}
        for idiom in _NEGATION_IDIOMS:
            keys = {lemma(w) for w in _WORD_RE.findall(idiom)} - _IDIOM_GLUE
            if not keys & b_lem:  # "not only" -> "only" keeps "only": checked as a claim
                pat = re.escape(idiom).replace("'", "['’]")
                a_side = re.sub(rf"(?<!\w){pat}(?!\w)", " ", a_side, flags=re.IGNORECASE)
        if _litotes_resolved(a_side, b_side):
            return []
        kept_flips = _kept_verb_flips(a_side, b_side)
        if kept_flips:
            return kept_flips  # even inside a flagged cliché: "without missing a beat" -> "missed a beat"
        stripped = a_side
        for ph in sorted({p for p in flagged_phrases or [] if p and p.strip()}, key=len, reverse=True):
            stripped = re.sub(rf"(?<!\w){re.escape(ph)}(?!\w)", " ", stripped, flags=re.IGNORECASE)
        return _parse_polarity_changes(stripped, b_side)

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


# Closed-class words that carry truth conditions without being names, numbers or negators: the
# hedge of a near-miss, modality, quantity, temporal order, cause/condition, and how certain the
# narrator is. Swapping one ("almost mailed" -> "mailed", "must" -> "might", "before" -> "after",
# "knew" -> "suspected") changes what happened while every content word stays.
_OPERATOR_WORDS = {
    "almost": "near-miss", "nearly": "near-miss", "practically": "near-miss",
    "must": "necessity", "might": "possibility", "may": "possibility", "could": "possibility",
    "can": "ability", "should": "obligation", "ought": "obligation", "will": "future", "shall": "future",
    "all": "all", "every": "all", "each": "all", "everyone": "all", "everybody": "all", "everything": "all",
    "most": "most", "many": "many", "several": "many", "numerous": "many", "some": "some",
    "before": "before", "after": "after", "until": "until", "till": "until", "since": "since",
    "because": "cause", "although": "concession", "though": "concession", "despite": "concession",
    "unless": "unless", "if": "condition",
    "always": "always", "usually": "often", "often": "often", "frequently": "often", "generally": "often",
    "sometimes": "sometimes", "occasionally": "sometimes", "only": "only",
    # prior completion and scope over a pair: "had already burned it when..." is an event order,
    # "did not recognize both" is not "did not recognize either"
    "already": "already", "both": "both", "either": "either", "neither": "neither",
}
# Coordinators that can restate a subordinator's relation ("because it rained" -> "it rained, so"):
# they cancel a matching subordinator lost or gained, and never count on their own.
_COORDINATORS = {"so": "cause", "therefore": "cause", "thus": "cause", "hence": "cause",
                 "but": "concession", "yet": "concession", "then": "after", "afterwards": "after",
                 "afterward": "after", "since": "cause"}
_EPISTEMIC_GROUPS = {
    "knowledge": {"know", "realize", "realise", "discover", "learn", "notice", "understand", "prove",
                  "confirm", "establish", "remember", "recognize", "recognise", "see", "find"},
    "belief": {"think", "believe", "suspect", "guess", "assume", "suppose", "imagine", "feel", "sense",
               "expect", "figure", "reckon", "doubt", "fear", "hope", "wonder", "pretend", "wish"},
    "report": {"say", "insist", "tell", "argue", "swear", "whisper", "murmur",
               "mutter", "shout", "reply", "answer", "add", "explain", "announce", "write"},
    # Who vouches for the claim: an accusation is not a confession.
    "allegation": {"claim", "allege", "accuse", "charge"},
    "admission": {"admit", "confess", "concede", "acknowledge"},
}
_UNLEMMA_GROUPS = {"report", "allegation", "admission"}  # synonyms within these are not a shift
_PERCEPTION = {"see", "hear", "feel", "smell", "taste", "sense", "make", "tell"}  # "could see" is a filter
_OPERATOR_IDIOM_RE = re.compile(
    r"\b(?:at\s+all|after\s+all|all\s+right|all\s+the\s+same|each\s+other|"
    r"may\s+be|if\s+only|as\s+if|as\s+though|even\s+if|ever\s+since)\b"
    r"|(?:n['’]t|\bnot)\s+until\b", re.IGNORECASE)
_ASPECT_RE = re.compile(r"(?:n['’]t|\bnot|\bcannot)\s+yet\b|\bno\s+longer\b", re.IGNORECASE)
_TEMPORAL_LINKS = {"when", "before", "after", "until", "till", "by", "once", "while", "since"}
_ASPECT_RE_LABEL = {"yet": "not yet", "longer": "no longer"}
_HEDGE_RE = re.compile(r"\b(?:maybe|perhaps|probably|possibly|presumably|apparently|seemingly)\b", re.IGNORECASE)
_TIME_HEADS = {"morning", "noon", "night", "evening", "afternoon", "dawn", "dusk", "midnight", "week",
               "month", "year", "day", "hour", "minute", "time", "spring", "summer", "autumn", "winter"}


def _operators(text: str) -> list[tuple[str, str, str]]:
    """(operator label, anchor lemma): the anchor is the word the operator bears on (the verb a
    modal or hedge modifies, the noun a quantifier counts, the verb of a subordinate clause or of a
    reported complement). Cutting a whole phrase removes its anchor too; dropping or swapping only
    the operator leaves the anchor standing."""
    bounds = [(f"at {m.group(1).lower()}", "", "") for m in re.finditer(r"\bat\s+(most|least)\b", text, re.IGNORECASE)]
    text = re.sub(r"\bat\s+(?:most|least)\b", " ", text, flags=re.IGNORECASE)
    # "had not yet reached" (not so far) vs "never reached"; "no longer" (it used to)
    bounds += [(_ASPECT_RE_LABEL[m.group(0).lower().split()[-1]], "", "") for m in _ASPECT_RE.finditer(text)]
    text = _ASPECT_RE.sub(" ", text)
    text = _OPERATOR_IDIOM_RE.sub(" ", text)
    nlp = _nlp()
    if nlp is None:
        return sorted(bounds + [(_OPERATOR_WORDS[w], "", "") for w in _WORD_RE.findall(text.lower()) if w in _OPERATOR_WORDS])
    ops: list[tuple[str, ...]] = []
    for t in nlp(text):
        w = t.text.lower()
        anchor = _vlemma(t.head) if t.head is not t else _vlemma(t)
        if w in {"could", "can"} and _vlemma(t.head) in _PERCEPTION:
            continue  # "could see the harbor" -> "saw the harbor" is a filter-word cut, not modality
        if w in {"could", "would", "might", "should", "must"} and any(
                c.text.lower() == "have" and c.dep_ == "aux" for c in t.head.children):
            ops.append((f"{w} have (unrealised)", anchor))
            continue
        if w in {"few", "little"}:
            prev = t.doc[t.i - 1] if t.i > 0 else None
            if prev is not None and prev.text.lower() in {"a", "quite"}:
                ops.append((f"a {w}", anchor))
            elif w == "few" or prev is None or not (prev.pos_ in {"DET", "PRON"} or prev.dep_ == "poss"):
                ops.append((f"scarcity: {w}", anchor))  # "few came", "there was little hope" (not "his little sister")
            continue
        if w in {"some", "all", "each", "every"} and t.dep_ not in {"det", "predet", "nsubj", "dobj", "pobj", "quantmod", "amod", "nsubjpass"}:
            continue
        if w == "yet" and t.dep_ == "advmod" and any(c.dep_ == "neg" for c in t.head.children):
            ops.append(("not yet", anchor))  # "had not reached the lock yet"
            continue
        if w in {"both", "either", "neither"} and (t.dep_ in {"nsubj", "nsubjpass", "cc", "preconj"} or not any(
                x.dep_ == "neg" or x.lower_ in {"never", "hardly", "barely", "scarcely", "without", "nor"}
                for x in t.sent)) and w != "neither":
            continue  # "both tired and hungry" is a trim; scope matters only under negation
        if w == "neither" and t.dep_ in {"cc", "preconj"}:
            continue
        if w == "already" and not any(x.lower_ in _TEMPORAL_LINKS for x in t.sent):
            continue  # "was already boiling" -> "was boiling" is a filler cut; "already ... when" orders events
        if w == "only" and t.dep_ not in {"advmod", "amod", "det", "quantmod"}:
            continue  # "the only one" vs "only nodded"
        if w in _COORDINATORS and t.dep_ in {"cc", "advmod", "mark", "prep"} and w != "since":
            ops.append((f"~{_COORDINATORS[w]}", anchor))
            continue
        if w in _OPERATOR_WORDS:
            if t.dep_ == "prep":  # "before the inspector arrived" / "until noon": bears on its object
                obj = next((c for c in t.children if c.dep_ in {"pobj", "pcomp"}), None)
                anchor = _vlemma(obj) if obj is not None else anchor
            elif t.dep_ == "mark" and t.head.dep_ == "advcl" and t.head.head is not t.head:
                # "X before he set Y" relates two events: cutting the X clause removes the relation
                anchor = f"{anchor}+{_vlemma(t.head.head)}"
            ops.append((_OPERATOR_WORDS[w], anchor))
            continue
        if t.dep_ == "prep" and w in {"by", "on", "in", "at", "within"}:
            obj = next((c for c in t.children if c.dep_ == "pobj"), None)
            if obj is not None and (obj.ent_type_ in {"DATE", "TIME"} or obj.lemma_.lower() in _TIME_HEADS):
                ops.append((f"{w} (time)", _vlemma(obj)))
            continue
        comp = next((c for c in t.children if c.dep_ == "ccomp"), None)
        if t.pos_ in {"VERB", "AUX"} and comp is not None:
            lem = _vlemma(t)
            if lem in _PERCEPTION and not (any(c.dep_ == "mark" and c.text.lower() == "that" for c in comp.children)
                                           or "Fin" in comp.morph.get("VerbForm")):
                continue  # "felt the boat lurch", "sensed the room go quiet": a filter word, not a belief
            group = next((g for g, vs in _EPISTEMIC_GROUPS.items() if lem in vs), None)
            if group:
                ops.append((f"{group} ({lem})" if group not in _UNLEMMA_GROUPS else group, _vlemma(comp), lem))
    return sorted(bounds + [o if len(o) == 3 else (*o, "") for o in ops])


def _content_overlap(a_text: str, b_text: str) -> float:
    drop = _FUNCTION_WORDS | set(_OPERATOR_WORDS) | {"not", "never", "no", "anything", "but"}
    ca = {lemma(w) for w in _WORD_RE.findall(a_text.lower())} - drop
    cb = {lemma(w) for w in _WORD_RE.findall(b_text.lower())} - drop
    if not ca or not cb:
        return 0.0
    return len(ca & cb) / max(len(ca), len(cb))


def _operator_shifts(original: str, proposed: str, flagged_phrases: list[str] | None = None) -> list[str]:
    """Rewritten sentences that keep the same content but change a truth-bearing operator."""
    from collections import Counter

    # Narration only: a dialogue tag's quote parses as a clausal complement ("..." Julian whispered).
    a_side, b_side = _changed_sides(_narration(original), _narration(proposed))
    a_full = a_side  # before flagged phrases are blanked: the parse that links clauses
    for ph in sorted({p for p in flagged_phrases or [] if p and p.strip()}, key=len, reverse=True):
        a_side = re.sub(rf"(?<!\w){re.escape(ph)}(?!\w)", " ", a_side, flags=re.IGNORECASE)
    if not a_side.strip() or not b_side.strip() or _content_overlap(a_side, b_side) < 0.5:
        return []
    nlp = _nlp()
    verbs_a = {_vlemma(t) for t in nlp(a_side) if t.pos_ in {"VERB", "AUX"}} if nlp is not None else set()
    verbs_b = {_vlemma(t) for t in nlp(b_side) if t.pos_ in {"VERB", "AUX"}} if nlp is not None else set()
    # An epistemic verb kept on both sides is not added or lost, however the parser attached its
    # complement ("thought about what I would say" vs "thought about what I would say, if...").
    ops_a = [o for o in _operators(a_side) if not (o[2] and o[2] in verbs_b)]
    ops_b = [o for o in _operators(b_side) if not (o[2] and o[2] in verbs_a)]
    oa, ob = Counter(o[0] for o in ops_a), Counter(o[0] for o in ops_b)
    # "since" is temporal or causal; let it match either.
    for side in (oa, ob):
        if side.get("since"):
            side["~cause"] += side["since"]
            side["~after"] += side["since"]
    for x, y in ((oa, ob), (ob, oa)):
        for lbl in list(x):
            if lbl.startswith("~") or lbl == "since":
                continue
            k = min(x[lbl] - y.get(lbl, 0), y.get("~" + lbl, 0))
            if k > 0:  # restated with a coordinator: "because ..." -> "..., so ..."
                x[lbl] -= k
                y["~" + lbl] -= k
    for side in (oa, ob):
        for lbl in [k for k in side if k.startswith("~") or k == "since"]:
            del side[lbl]
    a_low = b_side.lower()
    for lbl, anc, _v in ops_a:  # a time phrase the parser lost on the other side but still there
        if lbl.endswith("(time)") and oa[lbl] > ob.get(lbl, 0) and re.search(
                rf"\b{lbl.split()[0]}\s+(?:the\s+)?{re.escape(anc)}", a_low):
            oa[lbl] -= 1
    # Knowledge verbs assert their complement either way ("I knew she left" ~ "She left"), so adding
    # or cutting one is not a change; what counts is belief/report appearing or disappearing.
    lost = sorted(x for x in (oa - ob).elements() if not x.startswith("knowledge"))
    gained = sorted(x for x in (ob - oa).elements() if not x.startswith("knowledge"))
    if not gained:
        # Nothing swapped in: an operator lost along with the phrase it bore on is a cut ("in all
        # his years", "because the road flooded"); one lost while its anchor stays is a change
        # ("nearly struck" -> "struck", "could have reported" -> "reported").
        b_lem = {lemma(w) for w in _WORD_RE.findall(b_side.lower())} | {
            _vlemma(t) for t in (_nlp()(b_side) if _nlp() is not None else [])}
        anchors = {}
        # (the full sentence's parse too: blanking "jaw tightened by a fraction" leaves "before"
        # hanging on the kept verb, though the event it ordered is gone)
        full = _operators(a_full) if a_full != a_side else []
        full_lbls = {o[0] for o in full}
        for lbl, anc, _verb in [o for o in ops_a if o[0] not in full_lbls] + full:
            anchors.setdefault(lbl, set()).add(anc)
        # A clause-linking operator ("before", "if") is waived with its linked clause only on a
        # pure cut: a rewrite that brings in a new verb ("stayed" -> "remained") may be restating it.
        cut_only = verbs_b <= verbs_a
        lost = [x for x in lost if any(
            not anc or (all(p in b_lem for p in anc.split("+")) if cut_only else anc.split("+")[0] in b_lem)
            for anc in anchors.get(x, {""}))]
        # A knowledge verb cut on its own leaves the fact asserted ("I knew she left" -> "She left");
        # a belief verb cut while a hedge stays keeps the doubt ("I think maybe he was right").
        # The hedge must modify the complement's own verb, not another clause of the sentence.
        hedge_heads = {_vlemma(t.head) for t in (_nlp()(b_side) if _nlp() else []) if _HEDGE_RE.fullmatch(t.text)}
        hedged = {anc for lbl, anc, _v in ops_a if lbl.startswith("belief") and anc in hedge_heads}
        if hedged:
            lost = [x for x in lost if not (x.startswith("belief") and anchors.get(x, set()) <= hedged)]
    if not lost and not gained:
        return []
    return [f"{', '.join(lost) or '(none)'} -> {', '.join(gained) or '(none)'}"]


_PRONOUN_PERSON = {"he": "3m", "him": "3m", "his": "3m", "himself": "3m", "she": "3f", "her": "3f",
                   "hers": "3f", "herself": "3f", "they": "3p", "them": "3p", "their": "3p", "theirs": "3p",
                   "themselves": "3p", "i": "1s", "me": "1s", "my": "1s", "mine": "1s", "myself": "1s",
                   "we": "1p", "us": "1p", "our": "1p", "ours": "1p", "ourselves": "1p", "you": "2",
                   "your": "2", "yours": "2", "yourself": "2", "it": "3n", "its": "3n", "itself": "3n"}
_REFLEXIVES = {w for w in _PRONOUN_PERSON if w.endswith(("self", "selves"))}
_OBJECT_ONLY = {"him", "them", "me", "us"}


def _object_pronouns(text: str) -> set[str]:
    """Persons appearing as a non-reflexive object ("blamed him", "for her")."""
    nlp = _nlp()
    if nlp is None:
        return {_PRONOUN_PERSON[w] for w in _WORD_RE.findall(text.lower()) if w in _OBJECT_ONLY}
    return {_PRONOUN_PERSON[t.text.lower()] for t in nlp(text)
            if t.text.lower() in _PRONOUN_PERSON and t.text.lower() not in _REFLEXIVES
            and t.dep_ in {"dobj", "pobj", "dative", "iobj"}}


_WEATHER_VERBS = {"rain", "snow", "hail", "drizzle", "pour", "thunder", "sleet", "storm"}
_AMBIENT_WORDS = {"cold", "hot", "warm", "cool", "chilly", "dark", "light", "bright", "dim", "late", "early",
                  "quiet", "silent", "still", "loud", "noisy", "damp", "wet", "humid", "dry", "windy", "foggy",
                  "misty", "cloudy", "sunny", "stormy", "rainy", "freezing", "muggy", "stuffy", "calm"} | _TIME_HEADS


_LINKING_VERBS = {"be", "get", "grow", "become", "turn", "feel", "seem", "look"}
_CLOCK_WORDS = {"o'clock", "o’clock", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
                "january", "february", "march", "april", "june", "july", "august", "september", "october",
                "november", "december", "past", "quarter", "half"}


def _dummy_it(text: str) -> int:
    """How many "it"s are expletive/dummy subjects ("It took her an hour to...", "It was late")."""
    nlp = _nlp()
    if nlp is None or not re.search(r"\bit\b", text, re.IGNORECASE):
        return 0
    n = 0
    for t in nlp(text):
        if t.text.lower() != "it":
            continue
        if t.dep_ == "expl" or (t.dep_ == "nsubj" and any(c.dep_ in {"xcomp", "ccomp", "csubj"} for c in t.head.children)):
            n += 1
        elif t.dep_ == "nsubj" and (t.head.lemma_.lower() in _WEATHER_VERBS or (
                t.head.lemma_.lower() in _LINKING_VERBS and any(
                    c.dep_ in {"acomp", "attr", "oprd"} and (
                        c.lemma_.lower() in _AMBIENT_WORDS or c.ent_type_ in {"TIME", "DATE"} or c.pos_ == "NUM"
                        or c.lemma_.lower() in _CLOCK_WORDS)
                    for c in t.head.children))):
            n += 1  # "It was cold in the corridor", "It was raining", "It was midnight": nobody
    return n


def _possessive_pairs(text: str) -> dict[str, Any]:
    """Possessed noun lemma -> Counter of owner persons, one per instance ("his passport" ->
    {"passport": Counter({"3m": 1})})."""
    from collections import Counter

    nlp = _nlp()
    if nlp is None:
        return {}
    out: dict[str, Counter[str]] = {}
    for t in nlp(text):
        if t.dep_ == "poss" and t.text.lower() in _PRONOUN_PERSON:
            out.setdefault(t.head.lemma_.lower(), Counter())[_PRONOUN_PERSON[t.text.lower()]] += 1
    return out


def _pronoun_swaps(original: str, proposed: str) -> bool:
    """A rewritten sentence that keeps its content but trades whose/whom: one person's pronoun lost
    and another's gained ("his passport" -> "her passport", even when another pronoun is trimmed
    alongside), or a reflexive turned into an object pronoun ("blamed himself" -> "blamed him").
    Case alone ("over her" -> "She exhaled") and a dropped reflexive ("found herself smiling" ->
    "smiled") are not swaps."""
    from collections import Counter

    a_side, b_side = _changed_sides(original, proposed)
    dummy_a, dummy_b = _dummy_it(a_side), _dummy_it(b_side)
    words_a = [w for w in _WORD_RE.findall(a_side.lower()) if w in _PRONOUN_PERSON]
    words_b = [w for w in _WORD_RE.findall(b_side.lower()) if w in _PRONOUN_PERSON]
    if not words_a or _content_overlap(a_side, b_side) < 0.6:
        return False
    pa, pb = Counter(_PRONOUN_PERSON[w] for w in words_a), Counter(_PRONOUN_PERSON[w] for w in words_b)
    # A dummy "It" ("It took Clara an hour") is nobody: cutting it is not trading a person away.
    pa["3n"] -= dummy_a
    pb["3n"] -= dummy_b
    pa, pb = +pa, +pb
    lost, gained = pa - pb, pb - pa
    # "His eyes met hers" -> "Their eyes met", "My brother and I" -> "We": a plural that merges
    # two or more people is not a trade; one person's "his ... his" becoming "their" is, and so
    # is third-person narration becoming "our". Names dropped alongside count as people merged.
    dropped_names = {n.lower() for n in _proper_nouns(a_side, set())} - {
        n.lower() for n in _proper_nouns(b_side, set())}
    people = len(set(lost)) + len(dropped_names)
    merge = bool(gained) and (
        (set(gained) == {"1p"} and "1s" in lost and (
            people >= 2 or re.search(r"\band\s+(?:I|me)\b|\b(?:I|me)\s+and\b", a_side)))
        or (set(gained) == {"3p"} and set(lost) <= {"3m", "3f", "3n", "3p"} and (
            people >= 2 or re.search(r"\b(?:he|she|him|her)\s+and\s+(?:his|her)\b|\band\s+(?:he|she)\b",
                                     a_side, re.IGNORECASE))))
    if lost and gained and not merge:
        return True
    # Owners traded between objects: "his passport ... her pocket" -> "her passport ... his
    # pocket", including when another pronoun is trimmed alongside ("before she left" ->
    # "before leaving").
    oa, ob = _possessive_pairs(a_side), _possessive_pairs(b_side)
    for noun in set(oa) & set(ob):
        # same number of owned instances but different owners; an elided repeat ("his coat" ->
        # "his") changes the count and is not a trade, nor is a real merge to "their"/"our"
        if sum(oa[noun].values()) == sum(ob[noun].values()) and oa[noun] != ob[noun] and not (
                merge and set(ob[noun]) <= {"3p", "1p"}):
            return True
    ra = Counter(_PRONOUN_PERSON[w] for w in words_a if w in _REFLEXIVES)
    rb = Counter(_PRONOUN_PERSON[w] for w in words_b if w in _REFLEXIVES)
    # "blamed himself" -> "blamed him" and "poured her a glass" -> "poured herself a glass"
    return bool(set(ra - rb) & _object_pronouns(b_side)) or bool(set(rb - ra) & _object_pronouns(a_side))


def _descriptor_pairs(text: str) -> set[tuple[str, str]]:
    """(person, descriptor) for appositives and predicate nouns: "Arthur, the retired surgeon," and
    "Arthur was a surgeon" both give ("arthur", "surgeon")."""
    nlp = _nlp()
    if nlp is None:
        return set()
    out = set()
    for t in nlp(text):
        if t.dep_ == "appos" and t.pos_ in {"NOUN", "NUM", "ADJ"}:
            who = _participant(t.head)
            if who and not who.startswith("n:"):
                out.add((who, lemma(t.text.lower())))
        if t.dep_ == "attr" and t.pos_ == "NOUN":
            subj = next((c for c in t.head.children if c.dep_ == "nsubj"), None)
            who = _participant(subj) if subj is not None else None
            if who and not who.startswith("n:"):
                out.add((who, lemma(t.text.lower())))
    return out


def _quote_attribution(text: str, known: set[str]) -> dict[tuple[str, int], frozenset[str]]:
    """Each quoted line -> who it belongs to: the names/pronouns in its own sentence (its tag), or,
    for an untagged line, the nearest actor before it (the beat it follows), else after it."""
    names = {n.lower() for n in _proper_nouns(text, known)}
    narr = _narration(text)
    actors = []
    for m in _WORD_RE.finditer(narr):
        lw = re.sub(r"['’](?:s|m|ve|d|ll|re)$", "", m.group(0)).lower()
        if lw in names or lw in _SUBJ_PRONOUNS or lw in {"i", "we"}:
            actors.append((m.start(), lw))
    sents = sentence_spans(text)
    out: dict[tuple[str, int], frozenset[str]] = {}
    seen: dict[str, int] = {}
    for s, e in dialogue_spans(text):
        line = " ".join(_WORD_RE.findall(text[s:e].lower()))
        seen[line] = seen.get(line, 0) + 1
        key = (line, seen[line])  # the nth "No." keeps its own speaker
        ss, se = next(((a, b) for a, b, _t in sents if a <= s < b), (s, e))
        own = frozenset(w for pos, w in actors if ss <= pos < se)
        if not own:
            before = [w for pos, w in actors if pos < s]
            after = [w for pos, w in actors if pos >= e]
            own = frozenset(before[-1:] or after[:1])
        out[key] = own
    return out


def _attribution_changed(original: str, proposed: str, known: set[str]) -> bool:
    qa, qb = _quote_attribution(original, known), _quote_attribution(proposed, known)
    return any(k in qb and qa[k] and qb[k] and not _same_speaker(qa[k], qb[k]) for k in qa)


def _same_speaker(x: frozenset[str], y: frozenset[str]) -> bool:
    if x & y:
        return True
    if (x | y) & {"i", "we"}:
        return False  # the narrator is never "she" or a named character
    # "Lydia said" -> "she said": a pronoun can stand for the same named speaker.
    return bool((x | y) & _SUBJ_PRONOUNS) and not (x - _SUBJ_PRONOUNS and y - _SUBJ_PRONOUNS)


def _sentence_tense_flip(original: str, proposed: str) -> bool:
    """A rewritten sentence whose narration switched wholly from past to present (or back)."""
    a_side, b_side = _changed_sides(_narration(original), _narration(proposed))
    if not a_side.strip() or not b_side.strip():
        return False
    pa, ra = _tense_profile(a_side)
    pb, rb = _tense_profile(b_side)
    # Past narration that gains present-tense verbs flips even when one matrix verb stays past
    # ("He knew the gate leaked" -> "He knew the gate leaks"); present narration may hold a
    # remembered past, so that direction needs the whole sentence to move.
    return (pa >= 1 and ra == 0 and rb >= 1) or (ra >= 1 and pa == 0 and pb >= 1 and rb == 0)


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
    flagged_phrases: list[str] | None = None,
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
    # The NER does not tag a sentence-opening name the same way in every sentence; anything the
    # original paragraph itself may name counts as known on both sides (consistent actor order).
    actor_known = known | orig_lib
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
        if not _is_subsequence(_actor_sequence(proposed, actor_known), _actor_sequence(original, actor_known)):
            hard.append("Who-does-what changed: names/pronouns swapped or reordered (role or attribution swap).")
        a_side, b_side = _changed_sides(original, proposed)
        roles = _role_changes(a_side, b_side)
        if roles:
            hard.append(f"Who-does-what changed (agent/patient swapped or replaced) for: {', '.join(roles[:4])}")
        flips = _polarity_changes(original, proposed, flagged_phrases)
        if flips:
            hard.append(f"Negation changed in a rewritten sentence (meaning inverted?): {flips[0]!r}")
        if not _is_subsequence(_speaker_sequence(proposed), _speaker_sequence(original)):
            hard.append("Speaker attribution changed or reordered.")
        elif dialogue_spans(original) and _attribution_changed(original, proposed, actor_known):
            hard.append("Speaker attribution changed: a quoted line now sits next to a different character's beat.")
        if _pronoun_swaps(original, proposed):
            hard.append("Who-does-what changed: a pronoun was swapped for another (whose/whom changed).")
        shifts = _operator_shifts(original, proposed, flagged_phrases)
        if shifts and "scarcity" in shifts[0]:
            hard.append(f"Negation changed in a rewritten sentence (few/little vs a few/a little): {shifts[0]}")
        elif shifts:
            hard.append(f"Meaning changed in a rewritten sentence (hedge/modal/quantity/time/cause/certainty): {shifts[0]}")
        new_desc = sorted(_descriptor_pairs(proposed) - _descriptor_pairs(original))
        if new_desc:
            hard.append("Description attached to a character that the original paragraph does not give: "
                        + ", ".join(f"{w} = {d}" for w, d in new_desc[:3]))
        if _sentence_tense_flip(original, proposed):
            hard.append("Tense drift: a rewritten sentence switches the narration's tense.")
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
    if _all_speech_spans(original):  # deleting is not rephrasing: unquoted tagged speech counts
        reasons.append("contains dialogue")
    if _proper_nouns(original, known):
        reasons.append("names a person/place")
    if _numbers(original):
        reasons.append("contains a number")
    return reasons
