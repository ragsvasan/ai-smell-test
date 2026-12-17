"""Fortified static grammar, usage, and line-editing craft engine (zero LLM cost).

Runs deterministically across 100k+ word manuscripts to catch mechanical errors
and flabby prose habits before the LLM ever spends a token:
  - Mechanical grammar: doubled words, a/an mismatches, comma splices on
    conjunctive adverbs, eggcorns/usage errors, stray double punctuation
  - Line-editing craft: wordy bloat ('in order to', 'due to the fact that'),
    verb-murder nominalizations ('made a decision to'), stacked crutch
    qualifiers, hedged verb chains ('started to / began to' clusters),
    passive-voice clusters, sticky/glue-heavy sentences, overloaded run-ons
    (>60w or 3+ em-dashes in one sentence), and 4+ prepositional chains.
"""
from __future__ import annotations

import re
from typing import Any

from .nlp_utils import dialogue_spans, inside_spans, split_sentence_spans

# ---------------------------------------------------------------------------
# Mechanical Grammar & Copy-Edit Patterns
# ---------------------------------------------------------------------------

DOUBLED_WORD_RE = re.compile(
    r"\b(the|a|an|to|of|in|on|at|is|was|were|and|or|for|with|from|by|he|she|it|we|they|my|his|her|our|their|not|no|be|been|as|if|but|so)\s+\1\b",
    re.IGNORECASE,
)

# Common phonetic exceptions for a/an checking
SILENT_H_RE = re.compile(r"^(?:hour|honest|honor|honour|heir|heiress|herb|homage)", re.IGNORECASE)
CONSONANT_U_RE = re.compile(
    # "uni-" sounds "yoo" (unit, union, unique) except the negative prefix un- + i-word
    # (uninterrupted, unimportant, unidentified, uninvited): those take "an".
    r"^(?:uni(?![nmdrg])[a-z]|use[a-z]*|usab|usag|user|usur|util|utop|ukulele|uranium|eu[a-z]|one(?:\b|-)|once\b|ouija)",
    re.IGNORECASE,
)
VOWEL_SOUND_ACRONYM_RE = re.compile(r"^(?:[AEFHILMNORSX][A-Z0-9]{1,5})$")
ARTICLE_RE = re.compile(r"\b(a|an)\s+([A-Za-z0-9][A-Za-z0-9'’-]{0,})\b")
# Spoken-number openings that take "an": eight, eleven, eighteen, 8x, 11, 18, 80-89, 800...
_AN_NUMBER_RE = re.compile(r"^(?:8\d*|11|18|11\d{2}|18\d{2})(?:st|nd|rd|th|s)?(?:$|[^0-9A-Za-z])")
# Interjections/onomatopoeia whose spoken form defies spelling ("an mhm", "a hmm").
_ARTICLE_SKIP = {"mhm", "mm", "mmm", "hmm", "uh", "um", "uh-huh", "mm-hm", "mm-hmm", "ok", "okay"}

_PREPOSITIONS = {"to", "of", "in", "on", "at", "for", "with", "from", "by"}
# The first preposition is the particle of the verb before it ("been looked at at a party",
# "walked in in the middle"): a closed list, so "walked to to the coast" is still a typo.
_PARTICLE_VERBS = {
    "at": r"look|laugh|stare|glance|shout|point|aim|smil|grin|yell|wink|gaz|snapp?|lash",
    "in": r"walk|com|came|get|got|step|mov|go|went|break|broke|log|check|run|ran|pull|call|drop|fill|"
          r"plug|giv|gave|cav|sink|sank|settl|tuck|turn|let|mov|chim|lock|wad",
    "on": r"turn|put|switch|get|got|carr|mov|hold|held|log|catch|caught|tak|took|sign|pass|pick|hang|hung|"
          r"cheat|walk|hold|keep|kept|carry|went|go",
    "by": r"stand|stood|com|came|drop|stopp?|pass|swing|swung",
}
_STRANDED_PREP_BEFORE_RE = {
    prep: re.compile(rf"\b(?:{stems})[a-z]{{0,4}}\s+{prep}\s*$", re.IGNORECASE)
    for prep, stems in _PARTICLE_VERBS.items()
}

COMMA_SPLICE_RE = re.compile(
    r",\s+(however|therefore|moreover|furthermore|consequently|nevertheless|nonetheless|otherwise),(?=\s+[a-z])",
    re.IGNORECASE,
)

DOUBLE_PUNCT_RE = re.compile(r"(?:,,|\s+[,;:]|(?<!\.)\.\.(?!\.))")

EGGCORN_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "grammar_eggcorn_of",
        re.compile(
            r"\b(could|should|would|might|must)\s+of\b"
            r"(?!\s+(?:anyone|anybody|someone|somebody|everyone|everybody|no\s+one|him|her|them|me|us|you|it|whom|which|a\b|an\b|the\b|my\b|his\b|their\b|our\b|your\b"
        r"|course\b|necessity\b|itself\b|himself\b|herself\b|themselves\b|late\b|old\b|right\b))",
            re.IGNORECASE,
        ),
        "Usage error: use 'have' (e.g. 'could have' / 'could've'), not 'of'.",
    ),
    ("grammar_eggcorn_idiom", re.compile(
        r"\b("
        r"for\s+all\s+intensive\s+purposes|"
        r"peak(?:ed|s|ing)?\s+(?:my|his|her|their|our)\s+interest|"
        r"irregardless|"
        r"baited\s+breath|"
        r"free\s+reign|"
        r"nip\s+it\s+in\s+the\s+butt|"
        r"alot|"
        r"wreckless(?:ly)?|"
        r"suppose\s+to\b"
        r")\b",
        re.IGNORECASE,
    ), "Usage / eggcorn error (e.g. 'intents and purposes', 'piqued', 'toe the line', 'bated breath', 'free rein', 'a lot', 'reckless', 'supposed to')."),
]


def _is_true_splice(text: str, start: int, end: int) -> bool:
    """A splice joins two independent clauses: a finite verb with its own subject on BOTH sides
    of ", however,". Without the parser, require a clause-sized stretch before the comma."""
    seg_start = max(text.rfind(c, 0, start) for c in ".;:!?") + 1
    before, after = text[seg_start:start], text[end:]
    stop = min([i for i in (after.find(c) for c in ".;:!?") if i >= 0] or [len(after)])
    after = after[:stop]
    try:
        from .fidelity import _nlp
        nlp = _nlp()
    except Exception:  # noqa: BLE001 - parser optional; fall back below
        nlp = None
    if nlp is None:
        return len(before.split()) >= 4
    def clause(s: str) -> bool:
        return any(t.dep_ in {"nsubj", "nsubjpass"} and t.head.pos_ in {"VERB", "AUX"} for t in nlp(s))
    return clause(before) and clause(after)

# ---------------------------------------------------------------------------
# Line-Editing Prose-Craft Patterns (Strunk / Dreyer / Garner)
# ---------------------------------------------------------------------------

WORDY_BLOAT_RE = re.compile(
    r"\b("
    r"in\s+order\s+to|"
    r"(?:due|owing)\s+to\s+the\s+fact\s+that|"
    r"for\s+the\s+reason\s+that|"
    r"at\s+(?:this|that)\s+point\s+in\s+time|"
    r"in\s+the\s+event\s+that|"
    r"with\s+the\s+exception\s+of|"
    r"(?:in\s+spite|despite)\s+of\s+the\s+fact\s+that|"
    r"for\s+the\s+purpose\s+of|"
    r"on\s+a\s+(?:daily|weekly|monthly|regular)\s+basis|"
    r"has\s+the\s+ability\s+to|"
    r"a\s+(?:large|significant|vast)\s+number\s+of|"
    r"in\s+the\s+near\s+future|"
    r"whether\s+or\s+not\s+it\s+is\s+true"
    r")\b",
    re.IGNORECASE,
)

VERB_MURDER_RE = re.compile(
    r"\b("
    r"mad(?:e|ing)\s+a\s+decision\s+to|"
    r"came\s+to\s+the\s+realization\s+that|"
    r"reach(?:ed|ing)?\s+an\s+agreement|"
    r"conduct(?:ed|ing)?\s+an\s+analysis|"
    r"provid(?:e|ed|ing)\s+an\s+explanation|"
    r"offer(?:ed|ing)?\s+an\s+apology|"
    r"(?:took|take|taking)\s+into\s+consideration|"
    r"gav(?:e|ing)\s+consideration\s+to|"
    r"had\s+a\s+discussion\s+(?:about|regarding)"
    r")\b",
    re.IGNORECASE,
)

STACKED_CRUTCH_RE = re.compile(
    r"\b(just|really|very|quite|actually|basically|literally|somewhat|slightly|somehow|almost|nearly)\s+"
    r"(just|really|very|quite|actually|basically|literally|somewhat|slightly|somehow|almost|nearly|kind\s+of|sort\s+of)\b",
    re.IGNORECASE,
)

HEDGED_VERB_CHAIN_RE = re.compile(
    r"\b(?:began|started|proceeded|managed|seemed|appeared|tended)\s+to\s+[a-z]{3,}\b",
    re.IGNORECASE,
)

EXPLETIVE_FILLER_RE = re.compile(
    r"\b(?:there\s+(?:was|were|is|are)\s+a\s+(?:sense|feeling|way|kind|sort|certain)\s+(?:of|that)|"
    r"it\s+(?:was|is)\s+(?:clear|obvious|evident|apparent|notable)\s+that)\b",
    re.IGNORECASE,
)

# Irregular past participles for passive-voice cluster detection
IRREGULAR_PARTICIPLES = (
    "made|given|taken|done|seen|told|shown|known|found|left|kept|held|brought|built|"
    "sent|written|spoken|broken|chosen|driven|eaten|fallen|forgotten|hidden|paid|put|"
    "run|set|shut|spent|stood|understood|worn|won|caught|taught|bought|thought|drawn|"
    "thrown|grown|blown|torn|sworn|borne|born|heard|sold|lost|met|led|fed|read|cut|hit"
)
PASSIVE_RE = re.compile(
    rf"\b(?:was|were|is|are|been|being)\s+(?:not\s+)?(?:[a-z]+ly\s+)?(?:[a-z]{{3,}}ed|{IRREGULAR_PARTICIPLES})\b",
    re.IGNORECASE,
)
# Common predicate adjectives ending in -ed that are NOT passive voice
PASSIVE_ADJ_ALLOWLIST = {
    "tired", "bored", "scared", "worried", "surprised", "excited", "confused", "married",
    "divorced", "engaged", "pregnant", "drunk", "awake", "asleep", "dressed", "undressed",
    "seated", "crowded", "finished", "closed", "opened", "locked", "unlocked", "exhausted",
    "relieved", "embarrassed", "ashamed", "annoyed", "frustrated", "disappointed", "pleased",
    "satisfied", "convinced", "determined", "prepared", "used", "supposed", "allowed",
    "interested", "involved", "related", "connected", "attached", "focused", "settled",
    "packed", "lined", "painted", "stained", "broken", "cracked", "torn", "worn", "faded",
    "needed", "wanted", "expected", "intended", "meant", "called", "named", "known",
}

PREP_CHAIN_RE = re.compile(
    r"(?:\b(?:in|on|at|of|to|for|with|by|from|under|over|into|through|across|beside|behind|near|against)\s+"
    r"(?:the|a|an|my|his|her|their|our|this|that)\s+[a-z][a-z'’-]{2,}\s+){3}"
    r"(?:in|on|at|of|to|for|with|by|from|under|over|into|through|across|beside|behind|near|against)\s+"
    r"(?:the|a|an|my|his|her|their|our|this|that)\s+[a-z][a-z'’-]{2,}\b",
    re.IGNORECASE,
)

GLUE_WORDS = {
    "the", "a", "an", "of", "to", "in", "that", "it", "is", "was", "were", "be", "been",
    "being", "for", "with", "as", "on", "at", "by", "from", "about", "into", "or", "and",
    "but", "if", "so", "than", "then", "there", "this", "these", "those", "what", "when",
    "where", "which", "who", "whom", "whose", "will", "would", "could", "should", "can",
    "may", "might", "must", "have", "has", "had", "do", "does", "did", "just", "only",
    "really", "very", "quite", "some", "any", "all", "more", "most", "much", "such", "no",
    "not", "up", "out", "down", "over", "back", "even", "still", "also", "too", "here",
    "how", "why", "because", "while", "though", "although", "whether", "about", "like",
    "just", "actually", "basically", "already", "almost", "enough", "rather", "thing",
    "things", "way", "make", "made", "get", "got", "go", "went", "going", "come", "came",
}

SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]+[.!?]?")
EM_DASH_RE = re.compile(r"—|--")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def _check_article_mismatch(text: str) -> list[tuple[int, int, str, str]]:
    bad: list[tuple[int, int, str, str]] = []
    for m in ARTICLE_RE.finditer(text):
        art = m.group(1).lower()
        nxt = m.group(2)
        nxt_low = nxt.lower()
        if nxt_low in {"and", "or", "to", "of", "in", "is", "as", "at", "it"} or nxt_low in _ARTICLE_SKIP:
            continue
        if nxt[0].isdigit():
            wants_an = bool(_AN_NUMBER_RE.match(nxt))
            if art == "a" and wants_an:
                bad.append((m.start(), m.end(), m.group(0), f"Article mismatch: expected 'an {nxt}' (spoken number starts with a vowel sound)."))
            elif art == "an" and not wants_an:
                bad.append((m.start(), m.end(), m.group(0), f"Article mismatch: expected 'a {nxt}'."))
            continue
        if len(nxt) < 2:
            continue
        # Acronyms (all caps)
        # Letter-by-letter acronyms only when short and not pronounceable as a word (FBI, MRI —
        # not HUGE, LOT, MESS, NASA); everything else falls through to the word rule.
        if nxt.isupper() and 2 <= len(nxt) <= 3 and not re.fullmatch(r"[^AEIOU][AEIOU][^AEIOU]", nxt):
            wants_an = bool(VOWEL_SOUND_ACRONYM_RE.match(nxt))
        elif nxt.isupper() and len(nxt) >= 2:
            nxt_low = nxt.lower()
            starts_vowel = nxt_low[0] in "aeiou"
            wants_an = (not bool(CONSONANT_U_RE.match(nxt_low))) if starts_vowel else bool(SILENT_H_RE.match(nxt_low))
        else:
            starts_vowel = nxt_low[0] in "aeiou"
            if starts_vowel:
                wants_an = not bool(CONSONANT_U_RE.match(nxt_low))
            else:
                wants_an = bool(SILENT_H_RE.match(nxt_low))
        if art == "a" and wants_an:
            bad.append((m.start(), m.end(), m.group(0), f"Article mismatch: expected 'an {nxt}' before vowel sound."))
        elif art == "an" and not wants_an:
            bad.append((m.start(), m.end(), m.group(0), f"Article mismatch: expected 'a {nxt}' before consonant sound."))
    return bad


def detect_grammar_and_craft(text: str, profile_name: str = "hybrid") -> list[dict[str, Any]]:
    """Run deterministic mechanical grammar and line-editing craft checks on one paragraph."""
    hits: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def add_hit(
        rule_id: str,
        rule_name: str,
        severity: str,
        start: int,
        end: int,
        match: str,
        message: str,
        allow_overlap: bool = False,
    ) -> None:
        if not allow_overlap and any(s < end and e > start for s, e in occupied):
            return
        hits.append({
            "rule_id": rule_id,
            "rule_name": rule_name,
            "category": "grammar",
            "severity": severity,
            "kind": "grammar",
            "source": "grammar",
            "start": start,
            "end": end,
            "match": match,
            "message": message,
        })
        if not allow_overlap:
            occupied.append((start, end))

    # 1. Mechanical grammar errors (severe/structural — objective bugs)
    for m in DOUBLED_WORD_RE.finditer(text):
        word = m.group(1).lower()
        if word == "her":
            continue  # "told her her hair was..." — object pronoun + possessive, grammatical
        if word in {"that", "is"} and m.start() > 0:
            continue  # "said that that was..." / "what it is is..." — grammatical doubles
        if word in {"not", "no", "so"}:
            continue  # "not not watching", "no, no", "so-so": deliberate, not typos
        if word in _STRANDED_PREP_BEFORE_RE and _STRANDED_PREP_BEFORE_RE[word].search(text[:m.start() + len(word)]):
            continue  # "looked at at one", "walked in in the rain": a verb's particle, then a new phrase
        add_hit(
            "grammar_doubled_word",
            "Doubled Word",
            "severe",
            m.start(),
            m.end(),
            m.group(0),
            f"Accidental repeated word '{m.group(0)}'. Delete the duplicate.",
        )

    for start, end, match, msg in _check_article_mismatch(text):
        if re.match(r"an\s+(?:historic|historical|hotel|habitual|heroic|hysterical|hypothesis)\b", match, re.IGNORECASE):
            continue  # elevated/British "an historic": a register choice, not an error
        add_hit("grammar_article_mismatch", "Article Mismatch (a/an)", "severe", start, end, match, msg)

    for m in COMMA_SPLICE_RE.finditer(text):
        if not _is_true_splice(text, m.start(), m.end()):
            continue  # "The clerk, however, did not look up": a parenthetical inside one clause
        add_hit(
            "grammar_comma_splice",
            "Conjunctive Comma Splice",
            "structural",
            m.start(),
            m.end(),
            m.group(0),
            f"Likely comma splice before '{m.group(1)}'. Use a semicolon or start a new sentence.",
        )

    for m in DOUBLE_PUNCT_RE.finditer(text):
        add_hit(
            "grammar_punctuation_typo",
            "Punctuation Typo",
            "severe",
            m.start(),
            m.end(),
            m.group(0),
            "Stray space or doubled punctuation mark.",
        )

    for rid, pat, msg in EGGCORN_PATTERNS:
        for m in pat.finditer(text):
            add_hit(rid, "Usage / Eggcorn Error", "severe", m.start(), m.end(), m.group(0), msg)

    # 2. Line-editing wordiness & weak constructions
    for m in WORDY_BLOAT_RE.finditer(text):
        add_hit(
            "craft_wordy_bloat",
            "Wordy Phrase",
            "structural",
            m.start(),
            m.end(),
            m.group(0),
            "Bureaucratic/wordy phrase. Tighten to one direct word (e.g. 'to', 'because', 'if', 'many', 'daily').",
        )

    for m in VERB_MURDER_RE.finditer(text):
        add_hit(
            "craft_verb_murder",
            "Nominalized Verb ('Verb Murder')",
            "structural",
            m.start(),
            m.end(),
            m.group(0),
            "Weak verb + abstract noun phrase. Replace with the direct active verb (e.g. 'decided', 'realized', 'agreed', 'explained').",
        )

    for m in STACKED_CRUTCH_RE.finditer(text):
        add_hit(
            "craft_stacked_qualifier",
            "Stacked Crutch Qualifiers",
            "structural-soft",
            m.start(),
            m.end(),
            m.group(0),
            "Two weak intensifiers/hedges stacked together. Cut at least one — usually both.",
        )

    for m in EXPLETIVE_FILLER_RE.finditer(text):
        add_hit(
            "craft_expletive_filler",
            "Expletive Wind-Up ('There was a sense...')",
            "structural-soft",
            m.start(),
            m.end(),
            m.group(0),
            "Weak expletive opener delays the real subject and verb. Start with the actor or concrete detail.",
        )

    for m in PREP_CHAIN_RE.finditer(text):
        add_hit(
            "craft_prep_chain",
            "Prepositional Pileup (4+ in a row)",
            "structural-soft",
            m.start(),
            m.end(),
            m.group(0),
            "Four or more prepositional phrases chained together. Break the clause or use a sharper noun/verb.",
        )

    # 3. Hedged verb chains ('started to', 'began to') — only flag when clustered (2+ in narration)
    speech_spans = dialogue_spans(text)
    hedged_matches = [
        m for m in HEDGED_VERB_CHAIN_RE.finditer(text)
        if not (speech_spans and inside_spans(m.start(), m.end(), speech_spans))
    ]
    if len(hedged_matches) >= 2:
        for m in hedged_matches:
            add_hit(
                "craft_hedged_verb_cluster",
                "Hedged Verb Cluster ('started/began to')",
                "structural-soft",
                m.start(),
                m.end(),
                m.group(0),
                "Clustered 'started/began/seemed to' hedges soften action. Use the direct verb where the action actually happens.",
            )

    # 4. Passive voice cluster (only flag when 2+ genuine passives appear in narration)
    passive_hits = []
    for m in PASSIVE_RE.finditer(text):
        if speech_spans and inside_spans(m.start(), m.end(), speech_spans):
            continue
        last_word = m.group(0).split()[-1].lower()
        if last_word in PASSIVE_ADJ_ALLOWLIST:
            continue
        passive_hits.append(m)
    if len(passive_hits) >= 2:
        first_m = passive_hits[0]
        add_hit(
            "craft_passive_cluster",
            f"Passive Voice Cluster ({len(passive_hits)}x in paragraph)",
            "structural-soft",
            first_m.start(),
            first_m.end(),
            first_m.group(0),
            f"{len(passive_hits)} passive constructions in this paragraph. Put the acting subject up front on at least one.",
        )

    # 5. Sentence-level craft: overloaded run-on sentences & sticky glue-word sentences (narration only)
    if speech_spans:
        chars = list(text)
        for ds, de in speech_spans:
            for k in range(max(0, ds), min(len(chars), de)):
                chars[k] = " "
        narration_text = "".join(chars)
    else:
        narration_text = text

    for s_start, s_end, sent in split_sentence_spans(text):
        if not sent:
            continue
        narr_sent = narration_text[s_start:s_end]
        words = WORD_RE.findall(narr_sent)
        wc = len(words)
        em_n = len(EM_DASH_RE.findall(narr_sent))

        # Overloaded sentence: >60 words OR 3+ em-dashes in a single sentence
        max_words = 65 if profile_name == "fiction" else 55
        if wc > max_words or em_n >= 3:
            reason = (
                f"{wc}-word overloaded sentence" if wc > max_words else f"{em_n} em-dashes packed into one sentence"
            )
            add_hit(
                "craft_overloaded_sentence",
                "Overloaded / Run-On Sentence",
                "structural-soft",
                s_start,
                min(s_end, s_start + 90),
                sent[:90] + ("…" if len(sent) > 90 else ""),
                f"{reason}. Split into two cleaner beats so the rhythm lands cleanly.",
                allow_overlap=True,
            )
        elif wc >= 24:
            glue_n = sum(1 for w in words if w.lower() in GLUE_WORDS)
            glue_ratio = glue_n / wc
            if glue_ratio >= 0.65:
                add_hit(
                    "craft_sticky_sentence",
                    f"Sticky / Glue-Heavy Sentence ({round(glue_ratio * 100)}% filler)",
                    "structural-soft",
                    s_start,
                    min(s_end, s_start + 85),
                    sent[:85] + ("…" if len(sent) > 85 else ""),
                    f"{round(glue_ratio * 100)}% of this {wc}-word sentence is function/glue words. Tighten around concrete nouns and verbs.",
                    allow_overlap=True,
                )

    hits.sort(key=lambda h: h["start"])
    return hits
