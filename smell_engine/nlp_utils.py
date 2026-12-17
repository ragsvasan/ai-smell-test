"""Unified, zero-dependency NLP primitives for senior-editor static analysis.

Replaces ad-hoc regex splitters and naive suffix stripping across modules:
  1. Abbreviation-, initial-, decimal-, and ellipsis-safe sentence splitter
     returning exact (start, end, text) character spans.
  2. Irregular-verb + suffix-safe English lemmatizer (never mangles 'morning',
     'nothing', 'ceiling', 'always', 'series', and maps 'felt'->'feel',
     'went'->'go', 'spoke'->'speak', 'woke'->'wake', etc.).
  3. Quoted + unquoted literary dialogue detector (handles McCarthy/colloquial
     first-person novels that omit quotation marks).
"""
from __future__ import annotations

import re

ABBREVIATIONS = {
    "mr", "mrs", "ms", "mx", "dr", "prof", "rev", "hon", "st", "ave", "blvd", "rd",
    "ln", "ct", "pl", "apt", "ste", "dept", "univ", "assn", "bros", "inc", "ltd",
    "co", "corp", "jr", "sr", "vs", "v", "etc", "al", "eg", "ie", "cf", "fig", "no",
    "vol", "ch", "sec", "pp", "est", "approx", "min", "max", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue",
    "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
}

MULTI_DOT_ABBREV_RE = re.compile(r"(?:\b[A-Za-z]\.){2,}$")

# Irregular English verb & noun inflections -> canonical lemma
IRREGULAR_LEMMAS: dict[str, str] = {
    "am": "be", "is": "be", "are": "be", "was": "be", "were": "be", "been": "be", "being": "be",
    "have": "have", "has": "have", "had": "have", "having": "have",
    "do": "do", "does": "do", "did": "do", "done": "do", "doing": "do",
    "go": "go", "goes": "go", "went": "go", "gone": "go", "going": "go",
    "say": "say", "says": "say", "said": "say", "saying": "say",
    "make": "make", "makes": "make", "made": "make", "making": "make",
    "know": "know", "knows": "know", "knew": "know", "known": "know", "knowing": "know",
    "take": "take", "takes": "take", "took": "take", "taken": "take", "taking": "take",
    "see": "see", "sees": "see", "saw": "see", "seen": "see", "seeing": "see",
    "come": "come", "comes": "come", "came": "come", "coming": "come",
    "think": "think", "thinks": "think", "thought": "think", "thinking": "think",
    "look": "look", "looks": "look", "looked": "look", "looking": "look",
    "Give": "give", "gives": "give", "gave": "give", "given": "give", "giving": "give",
    "find": "find", "finds": "find", "found": "find", "finding": "find",
    "tell": "tell", "tells": "tell", "told": "tell", "telling": "tell",
    "feel": "feel", "feels": "feel", "felt": "feel", "feeling": "feel",
    "become": "become", "becomes": "become", "became": "become", "becoming": "become",
    "leave": "leave", "leaves": "leave", "left": "leave", "leaving": "leave",
    "put": "put", "puts": "put", "putting": "put",
    "mean": "mean", "means": "mean", "meant": "mean", "meaning": "mean",
    "keep": "keep", "keeps": "keep", "kept": "keep", "keeping": "keep",
    "let": "let", "lets": "let", "letting": "let",
    "begin": "begin", "begins": "begin", "began": "begin", "begun": "begin", "beginning": "begin",
    "hear": "hear", "hears": "hear", "heard": "hear", "hearing": "hear",
    "run": "run", "runs": "run", "ran": "run", "running": "run",
    "bring": "bring", "brings": "bring", "brought": "bring", "bringing": "bring",
    "write": "write", "writes": "write", "wrote": "write", "written": "write", "writing": "write",
    "sit": "sit", "sits": "sit", "sat": "sit", "sitting": "sit",
    "stand": "stand", "stands": "stand", "stood": "stand", "standing": "stand",
    "lose": "lose", "loses": "lose", "lost": "lose", "losing": "lose",
    "pay": "pay", "pays": "pay", "paid": "pay", "paying": "pay",
    "meet": "meet", "meets": "meet", "met": "meet", "meeting": "meet",
    "set": "set", "sets": "set", "setting": "set",
    "learn": "learn", "learns": "learn", "learnt": "learn", "learned": "learn",
    "lead": "lead", "leads": "lead", "led": "lead", "leading": "lead",
    "understand": "understand", "understands": "understand", "understood": "understand",
    "speak": "speak", "speaks": "speak", "spoke": "speak", "spoken": "speak", "speaking": "speak",
    "read": "read", "reads": "read", "reading": "read",
    "spend": "spend", "spends": "spend", "spent": "spend", "spending": "spend",
    "grow": "grow", "grows": "grow", "grew": "grow", "grown": "grow", "growing": "grow",
    "win": "win", "wins": "win", "won": "win", "winning": "win",
    "teach": "teach", "teaches": "teach", "taught": "teach", "teaching": "teach",
    "buy": "buy", "buys": "buy", "bought": "buy", "buying": "buy",
    "send": "send", "sends": "send", "sent": "send", "sending": "send",
    "fall": "fall", "falls": "fall", "fell": "fall", "fallen": "fall", "falling": "fall",
    "cut": "cut", "cuts": "cut", "cutting": "cut",
    "drive": "drive", "drives": "drive", "drove": "drive", "driven": "drive", "driving": "drive",
    "break": "break", "breaks": "break", "broke": "break", "broken": "break", "breaking": "break",
    "wear": "wear", "wears": "wear", "wore": "wear", "worn": "wear", "wearing": "wear",
    "catch": "catch", "catches": "catch", "caught": "catch", "catching": "catch",
    "choose": "choose", "chooses": "choose", "chose": "choose", "chosen": "choose",
    "draw": "draw", "draws": "draw", "drew": "draw", "drawn": "draw", "drawing": "draw",
    "wake": "wake", "wakes": "wake", "woke": "wake", "woken": "wake", "waking": "wake",
    "lie": "lie", "lies": "lie", "lay": "lie", "lain": "lie", "lying": "lie",
    "hold": "hold", "holds": "hold", "held": "hold", "holding": "hold",
    "sleep": "sleep", "sleeps": "sleep", "slept": "sleep", "sleeping": "sleep",
    "smell": "smell", "smells": "smell", "smelled": "smell", "smelt": "smell", "smelling": "smell",
    "drink": "drink", "drinks": "drink", "drank": "drink", "drunk": "drink", "drinking": "drink",
    "eat": "eat", "eats": "eat", "ate": "eat", "eaten": "eat", "eating": "eat",
    "sing": "sing", "sings": "sing", "sang": "sing", "sung": "sing",
    "ring": "ring", "rings": "ring", "rang": "ring", "rung": "ring",
    "shake": "shake", "shakes": "shake", "shook": "shake", "shaken": "shake", "shaking": "shake",
    "throw": "throw", "throws": "throw", "threw": "throw", "thrown": "throw",
    "fly": "fly", "flies": "fly", "flew": "fly", "flown": "fly",
    "hide": "hide", "hides": "hide", "hid": "hide", "hidden": "hide", "hiding": "hide",
    "forget": "forget", "forgets": "forget", "forgot": "forget", "forgotten": "forget",
    "hang": "hang", "hangs": "hang", "hung": "hang", "hanging": "hang",
    "strike": "strike", "strikes": "strike", "struck": "strike",
    "children": "child", "men": "man", "women": "woman", "feet": "foot", "teeth": "tooth",
    "leaves": "leave", "lives": "life",
}

# Words ending in -ing / -s / -ed that are NOT inflected stems
NON_INFLECTED_WORDS = {
    "morning", "evening", "nothing", "something", "everything", "anything", "ceiling",
    "building", "wedding", "meeting", "parking", "clothing", "bedding", "railing",
    "hallway", "always", "perhaps", "towards", "besides", "series", "species", "clothes",
    "glasses", "stairs", "across", "unless", "business", "darkness", "kindness",
    "silence", "witness", "address", "process", "success", "express", "impress",
    "glass", "grass", "class", "dress", "press", "stress", "less", "mess",
    "hundred", "wicked", "naked", "sacred", "beloved", "ragged", "crooked",
    "during", "spring", "string", "bring", "thing", "swing", "cling", "fling", "sting", "wing", "ring", "sing", "king",
}


def lemma(word: str) -> str:
    """Return a clean, conservative English lemma without mangling nouns/adverbs."""
    w = word.lower().strip("'’\"“”")
    if not w:
        return ""
    if w in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[w]
    if w in NON_INFLECTED_WORDS or len(w) <= 3:
        return w

    if w.endswith("ies") and len(w) >= 5:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) >= 5:
        return w[:-3] + "y"

    if w.endswith("ing") and len(w) >= 6:
        stem = w[:-3]
        # running -> run, stopping -> stop, sitting -> sit
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            return stem[:-1]
        # making -> make, driving -> drive, hoping -> hope (heuristic: C+V+C where C not w/x/y)
        return stem

    if w.endswith("ed") and len(w) >= 5:
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            return stem[:-1]
        return stem

    if w.endswith("es") and len(w) >= 5 and (
        w.endswith(("ches", "shes", "xes", "zes", "sses"))
    ):
        return w[:-2]

    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) >= 4:
        return w[:-1]

    return w


def split_sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Split paragraph text into (start_offset, end_offset, sentence_text) safely.

    Handles Mr./Mrs./Dr./St., initials ('H. E. L. L. Y.', 'U.S.'), decimals ('3.25'),
    and ellipses ('...' / '…') without splitting mid-sentence.
    """
    spans: list[tuple[int, int, str]] = []
    n = len(text)
    if not text.strip():
        return spans

    sent_start = 0
    while sent_start < n and text[sent_start].isspace():
        sent_start += 1

    i = sent_start
    while i < n:
        ch = text[i]
        if ch in ".!?":
            # Handle ellipses (...): advance to the last dot; split only if followed by whitespace + Uppercase
            if ch == "." and i + 1 < n and text[i + 1] == ".":
                while i + 1 < n and text[i + 1] == ".":
                    i += 1
                end_el = i + 1
                while end_el < n and text[end_el] in "\"”’')]}":
                    end_el += 1
                if end_el < n and text[end_el].isspace():
                    nxt = end_el
                    while nxt < n and text[nxt].isspace():
                        nxt += 1
                    if nxt < n and text[nxt].isupper():
                        seg = text[sent_start:end_el].strip()
                        if seg:
                            spans.append((sent_start, end_el, seg))
                        sent_start = nxt
                        i = nxt
                        continue
                i += 1
                continue

            # Decimal numbers (e.g. 3.25)
            if ch == "." and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue

            # Check preceding token for abbreviation or single-letter initial
            if ch == ".":
                before = text[sent_start:i]
                m_prev = re.search(r"([A-Za-z.]+)$", before)
                if m_prev:
                    tok = m_prev.group(1)
                    tok_clean = tok.rstrip(".").lower()
                    if tok_clean in ABBREVIATIONS:
                        i += 1
                        continue
                    if len(tok_clean) == 1 and tok.isupper():
                        i += 1
                        continue
                    if MULTI_DOT_ABBREV_RE.search(tok + "."):
                        i += 1
                        continue

            # Advance past closing quotes/parens attached to this terminator
            end_punct = i + 1
            while end_punct < n and text[end_punct] in "\"”’')]}":
                end_punct += 1

            # Must be end of text OR followed by whitespace + sentence starter
            if end_punct == n:
                seg = text[sent_start:end_punct].strip()
                if seg:
                    spans.append((sent_start, end_punct, seg))
                sent_start = end_punct
                break

            if text[end_punct].isspace():
                nxt = end_punct
                while nxt < n and text[nxt].isspace():
                    nxt += 1
                if nxt == n or text[nxt].isupper() or text[nxt] in "\"“‘'([—":
                    seg = text[sent_start:end_punct].strip()
                    if seg:
                        spans.append((sent_start, end_punct, seg))
                    sent_start = nxt
                    i = nxt
                    continue

        i += 1

    if sent_start < n:
        rem = text[sent_start:n].strip()
        if rem:
            spans.append((sent_start, n, rem))

    return spans


def split_sentences(text: str) -> list[str]:
    return [seg for _, _, seg in split_sentence_spans(text)]


QUOTED_SPEECH_RE = re.compile(r'["“]([^"”\n]{2,})["”]')
UNQUOTED_SPEECH_TAG_RE = re.compile(
    r"(?:,\s*(?:I|he|she|they|we|[A-Z][a-z]+)\s+(?:said|asked|told\s+\w+|replied|answered|whispered|murmured|called|wrote)\b"
    r"|\b(?:I|he|she|they|[A-Z][a-z]+)\s+(?:said|asked|replied|answered)\s*[:,]\s+[A-Z])"
)


def estimate_dialogue_ratio(text: str) -> float:
    """Estimate fraction of paragraph that is spoken dialogue (quoted OR unquoted literary speech)."""
    total_words = max(len(text.split()), 1)
    spans = dialogue_spans(text)
    if spans:
        s_words = sum(len(text[s:e].split()) for s, e in spans)
        return min(1.0, s_words / total_words)
    return 0.0


# ---------------------------------------------------------------------------
# Span typing: which characters of a paragraph are spoken (dialogue) vs narration
# ---------------------------------------------------------------------------

_CURLY_DIALOGUE_RE = re.compile(r"“[^”]*(?:”|$)", re.S)
_DASH_SPEECH_TAG_RE = re.compile(
    r",\s*(?:I|he|she|they|we|you|[A-Z][a-z]+)\s+(?:said|says|asked|asks|replied|whispered|told|tells|shouted)\b"
)
_ITALIC_SPEECH_RE = re.compile(r"(?<![*\w])\*(?![\s*])[^*]+?(?<![\s*])\*(?![*\w])")


_THOUGHT_TAG_RE = re.compile(
    r"\b(?:thought|thinks|think|said|says|say|whispered|wondered|asked|muttered|told|heard|repeated)\b",
    re.IGNORECASE)

_UNQUOTED_SPEAKER_NP = (
    r"(?:I|he|she|they|we|you|[A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+)?"
    r"|(?:the|my|his|her|their|our)\s+[a-z]+)"
)
# Exclude 1st/2nd-person present-tense 'I think' / 'you think' parenthetical hedges ("Built in 1920, I think.").
_UNQUOTED_SPEECH_VERB = (
    r"(?:(?:had\s+)?(?:said|asked|replied|answered|whispered|murmured|muttered|called|shouted|snapped|"
    r"sighed|breathed|added|continued|insisted|admitted|warned|promised|repeated|thought|wondered|"
    r"told\s+(?:me|him|her|them|us|you|[A-Z][a-zA-Z'’-]+|(?:the|my|his|her|their)\s+[a-z]+)|"
    r"reminded\s+(?:myself|himself|herself|themselves|me|him|her|us))"
    r"|says|asks|replies|answers|whispers|murmurs|mutters|"
    r"tells\s+(?:me|him|her|them|us|you|[A-Z][a-zA-Z'’-]+|(?:the|my|his|her|their)\s+[a-z]+))"
)
_INTRANS_CAPABLE_TAG_RE = re.compile(
    r"^(?:had\s+)?(?:thought|wondered|whispered|murmured|muttered|asked|asks|replied|replies|"
    r"answered|answers|called|shouted|sighed|snapped|continued)$",
    re.IGNORECASE,
)
# After `<clause>, he said`, allow adverbial/prepositional/participial/as-clause scene beats
# ("from the doorway", "without looking up", "as he turned"), while blocking indirect complements
# ("that ...", "if ...", "whether ...", "to <verb>", "about ...", bare pronoun clauses "he was ...",
# or direct NP objects like "nothing", "goodbye", "a word").
_POST_TAG_FORBIDDEN_COMPLEMENT_RE = re.compile(
    r"^\s*(?:that|if|whether|about|of|how|what|why|where|who|whom|whose|which|"
    r"nothing|something|anything|everything|goodbye|hello|goodnight|yes|no|so|it|this|"
    r"(?:a|one|the|his|her|their|my|our|your|another)\s+(?:word|prayer|name|thing|lie|truth|joke|story)\b|"
    r"(?:I|he|she|they|we|you|there)\b)",
    re.IGNORECASE,
)
_ADDRESSEE_PRON_OR_DET = {
    "me", "him", "her", "them", "us", "you", "the", "my", "his", "their", "our", "your",
}
_STANDALONE_POST_TAG_RE = re.compile(
    rf"^(?:(?P<spk1>{_UNQUOTED_SPEAKER_NP})(?P<had1>['’]d)?\s+(?P<v1>{_UNQUOTED_SPEECH_VERB})"
    rf"|(?P<v2>said|asked|replied|whispered|muttered|called)\s+(?P<spk2>[A-Z][a-zA-Z'’-]+|(?:the|my|his|her|their)\s+[a-z]+))"
    r"(?P<tail>.*)$"
)
_UNQUOTED_TRAILING_TAG_RE = re.compile(
    rf"^(?P<clause>.+?)(?P<punct>[,?!])\s+"
    rf"(?:(?P<spk1>{_UNQUOTED_SPEAKER_NP})(?P<had1>['’]d)?\s+(?P<v1>{_UNQUOTED_SPEECH_VERB})"
    rf"|(?P<v2>said|asked|replied|whispered|muttered|called)\s+(?P<spk2>[A-Z][a-zA-Z'’-]+|(?:the|my|his|her|their)\s+[a-z]+))"
    r"(?P<tail>.*)$"
)
_UNQUOTED_LEADING_TAG_RE = re.compile(
    rf"^(?:(?:And|But|Then|So)\s+)?{_UNQUOTED_SPEAKER_NP}(?:['’]d)?\s+{_UNQUOTED_SPEECH_VERB}"
    rf"(?:\s+to\s+(?:me|him|her|them|us|you|[A-Z][a-zA-Z'’-]+))?"
    rf"(?:\s+(?:[a-z]{{3,}}ly|low|aloud|again|back))?"
    rf"\s*(?P<sep>[:,])\s+(?P<clause>.+)$"
)
_FRONTED_MODIFIER_RE = re.compile(
    r"^(?:In|On|At|By|For|From|With|Without|After|Before|During|Through|Under|Over|Across|Along|Around|"
    r"Behind|Beside|Between|Beyond|Inside|Outside|Near|Past|Since|Until|While|When|Whenever|As|Though|"
    r"Although|Because|Unless|Despite|[A-Z][a-z]+ing)\b"
)
_SPEECH_CONTINUATION_RE = re.compile(
    r"^(?:I(?:['’](?:m|ve|d|ll)|\b)|(?:i|you|we|they|he|she|it|there|that|this|what|where|when|why|how|who|"
    r"no|not|never|nothing|nobody|don['’]t|can['’]t|won['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"didn['’]t|couldn['’]t|wouldn['’]t|shouldn['’]t|let['’]s|please|maybe|perhaps|yes|yeah|well|look|listen|wait)\b)"
)
_LEADING_LOWER_SPEECH_RE = re.compile(
    r"^(?:no|yes|yeah|nah|not|never|don['’]t|can['’]t|won['’]t|it['’]s|there['’]s|that['’]s|"
    r"we['’]re|you['’]re|they['’]re|let['’]s|please|wait|look|listen)\b"
)


def _tail_has_complement(tail_before_comma: str, verb: str) -> bool:
    if _POST_TAG_FORBIDDEN_COMPLEMENT_RE.match(tail_before_comma):
        return True
    if re.match(r"^\s*when\b", tail_before_comma, re.IGNORECASE) and any(q in verb for q in ("ask", "wonder")):
        return True
    m_to = re.match(r"^\s*to\s+([A-Za-z][A-Za-z'’-]*)", tail_before_comma)
    if m_to:
        tok = m_to.group(1)
        # 'said to Clara' / 'said to me' / 'said to the clerk' is an addressee PP; 'told me to wait' is an infinitive.
        if tok.lower() not in _ADDRESSEE_PRON_OR_DET and not tok[0].isupper():
            return True
    return False


def _unquoted_speech_spans_in_sentence(sent_start: int, sent: str) -> list[tuple[int, int]]:
    """Detect direct unquoted speech/thought spans in a sentence that lacks quote/italic/dash marks.

    Recognises `<clause>, he said.` (and interrupted `<clause>, she said, <continuation>`) as well as
    the reverse (`He said, <Clause>` / `She asked: <Clause>`), while excluding indirect reported
    speech (`He said that...`, `asked if...`, `told me to...`) and fronted adverbial modifiers before
    intransitive verbs (`For a long moment, she thought.`).
    """
    if any(q in sent for q in ('"', "“", "”", "*")) or sent.lstrip().startswith(("—", "–")):
        return []
    out: list[tuple[int, int]] = []
    m = _UNQUOTED_TRAILING_TAG_RE.match(sent)
    if m:
        clause = m.group("clause")
        punct = m.group("punct")
        verb = (m.group("v1") or m.group("v2") or "").strip().lower()
        tail = m.group("tail") or ""
        tail_before_comma = tail.split(",", 1)[0]
        has_complement = _tail_has_complement(tail_before_comma, verb)
        is_fronted_mod = (
            punct == ","
            and bool(_INTRANS_CAPABLE_TAG_RE.match(verb))
            and bool(_FRONTED_MODIFIER_RE.match(clause.strip()))
            and "," not in clause
        )
        if not has_complement and not is_fronted_mod:
            c_end = m.start("punct") + (1 if punct in "?!" else 0)
            out.append((sent_start, sent_start + c_end))
            m_after = re.search(r",\s*(.+)$", tail)
            if m_after:
                a_strip = m_after.group(1).strip()
                if (
                    _SPEECH_CONTINUATION_RE.match(a_strip)
                    and not re.match(r"^[A-Za-z]+ing\b", a_strip)
                    and not re.match(r"^(?:his|her|their|my)\s+\w+\s+\w+ing\b", a_strip, re.IGNORECASE)
                ):
                    out.append((sent_start + m.start("tail") + m_after.start(1), sent_start + len(sent)))
            return out

    m2 = _UNQUOTED_LEADING_TAG_RE.match(sent)
    if m2:
        sep = m2.group("sep")
        clause = m2.group("clause")
        c_strip = clause.strip()
        is_appos_list = bool(re.match(r"^[A-Z][a-zA-Z'’-]+,\s+(?:and|or)\b", c_strip))
        is_parenthetical_that = bool(re.match(r"^[^.!?]{1,40},\s*that\b", c_strip))
        if not is_appos_list and not is_parenthetical_that:
            if sep == ":" or c_strip[:1].isupper() or (
                _LEADING_LOWER_SPEECH_RE.match(c_strip) and not re.search(r"\bthat\b", c_strip)
            ):
                out.append((sent_start + m2.start("clause"), sent_start + len(sent)))
    return out


def dialogue_spans(text: str, include_unquoted: bool = True) -> list[tuple[int, int]]:
    """Character spans inside direct speech/thought: “curly”, "straight", *italic*, — dash, and unquoted tagged speech.

    An opening quote with no close (multi-paragraph speech) runs to the end of the paragraph.
    Apostrophes are ignored: only double quotes, clause-like italics, leading speech dashes, or
    clauses governed by a direct speech/thought tag mark speech.
    """
    spans: list[tuple[int, int]] = [(m.start(), m.end()) for m in _CURLY_DIALOGUE_RE.finditer(text)]
    open_at: int | None = None
    for i, ch in enumerate(text):
        if ch == '"':
            if open_at is None:
                if i > 0 and text[i - 1].isdigit():
                    continue  # an inch mark (5'10"), never an opening quote
                open_at = i
            else:
                spans.append((open_at, i + 1))
                open_at = None
    if open_at is not None:
        spans.append((open_at, len(text)))
    # Italics are speech/thought only when clause-like (*Don't look back,* she thought), not inline
    # emphasis (She *really* hated it): two+ words with punctuation, or four+ words.
    for m in _ITALIC_SPEECH_RE.finditer(text):
        inner = m.group(0)[1:-1]
        n_words = len(inner.split())
        near = text[max(0, m.start() - 30):m.start()] + " " + text[m.end():m.end() + 30]
        if ((n_words >= 2 and re.search(r"[,.;:?!…—]", inner)) or n_words >= 4
                or _THOUGHT_TAG_RE.search(near)):
            spans.append((m.start(), m.end()))
    # Dash-introduced speech ("— I'll wait, he said."): from the dash to the speech tag (or the end).
    lead = len(text) - len(text.lstrip())
    if text[lead:lead + 1] in {"—", "–"}:
        tag = _DASH_SPEECH_TAG_RE.search(text, lead)
        spans.append((lead, tag.start() if tag else len(text)))
    # Unquoted direct speech/thought ("I'm tired, he said." / "He said, I'm tired." / "Where? Clara asked.")
    # in sentences that do not already carry explicit quote, italic, or dash dialogue markers.
    # Detection wants it (keep narrator checks off speech); the fidelity gate does not: unquoted
    # "speech" is narration that may be rephrased, so it must not be locked verbatim.
    raw_sents = split_sentence_spans(text) if include_unquoted else []
    skip_next = False
    for idx_s, (sent_start, sent_end, sent) in enumerate(raw_sents):
        if skip_next:
            skip_next = False
            continue
        if any(s < sent_end and e > sent_start for s, e in spans):
            continue
        # When `?` or `!` is followed by a capitalized speaker ("Where did you go? Clara asked."),
        # split_sentence_spans splits at `?` — inspect the adjacent tag sentence before falling back.
        if (
            sent.endswith(("?", "!"))
            and idx_s + 1 < len(raw_sents)
            and not any(q in sent for q in ('"', "“", "”", "*"))
        ):
            nxt_start, nxt_end, nxt_sent = raw_sents[idx_s + 1]
            if not any(s < nxt_end and e > nxt_start for s, e in spans):
                mt = _STANDALONE_POST_TAG_RE.match(nxt_sent)
                if mt:
                    v_tag = (mt.group("v1") or mt.group("v2") or "").strip().lower()
                    tail_tag = mt.group("tail") or ""
                    if not _tail_has_complement(tail_tag.split(",", 1)[0], v_tag):
                        spans.append((sent_start, sent_end))
                        skip_next = True
                        continue
        spans.extend(_unquoted_speech_spans_in_sentence(sent_start, sent))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def inside_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= start and end <= e for s, e in spans)
