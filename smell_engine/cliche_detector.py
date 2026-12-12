"""Cliché, tautology, pleonasm, and silly-construction detectors.

Separate from pure AI-smell rules so the Review Workbench can tag issues clearly
into human-readable buckets:
  - AI-ness       (LLM lexical/syntactic habits & cross-chapter echoes)
  - Cliché        (tired idioms, dead metaphors, worn fiction tropes)
  - Silly / Awkward (tautologies like 'he smelled like he always smelled',
                     redundant pleonasms like 'happened to actually occur',
                     lazy comparisons like 'like something out of a movie',
                     and clumsy same-sentence word echoes)
"""
from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# 1. Algorithmic Tautology / Circular-Comparison Detector
#    Catches: "he smelled like he always smelled", "she looked the way she
#    always looked", "it felt the way it always felt", "sounds like every other
#    turn signal", "a room was just a room", etc.
# ---------------------------------------------------------------------------

CIRCULAR_ALWAYS_RE = re.compile(
    r"\b([a-z]{3,})\s+(?:like|the way|as)\s+(?:he|she|they|it|i|we|you)\s+"
    r"(?:always|usually|normally|often|had always|still|had)\s+([a-z]{3,})\b",
    re.IGNORECASE,
)

CIRCULAR_NOUN_EQUIVALENCE_RE = re.compile(
    r"\b(?:a|an|the)\s+([a-z]{3,}(?:\s+[a-z]{3,})?)\s+"
    r"(?:is|was|sounds?|looks?|feels?|smells?|tastes?|acts?)\s+"
    r"(?:just\s+|only\s+)?(?:like\s+)?(?:every other|any other|another|a|an|the)\s+\1\b",
    re.IGNORECASE,
)

CIRCULAR_VERB_SELF_RE = re.compile(
    r"\b(it\s+(?:is|was)\s+what\s+it\s+(?:is|was)|what\s+happened\s+happened|"
    r"what['’]s\s+done\s+is\s+done|happened\s+to\s+actually\s+occur|"
    r"actually\s+happened\s+to\s+(?:happen|occur)|the\s+reason\s+(?:is|was)\s+because)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Silly / Redundant Constructions (Pleonasms & Lazy Shorthand Comparisons)
# ---------------------------------------------------------------------------

SILLY_PATTERNS: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "silly_pleonasm",
        "Redundant / Pleonastic Phrasing",
        re.compile(
            r"\b("
            r"shrugged\s+(?:his|her|their|my)\s+shoulders|"
            r"nodded\s+(?:his|her|their|my)\s+head|"
            r"stood\s+up\s+to\s+(?:his|her|their|my)\s+feet|"
            r"knelt\s+down\s+on\s+(?:his|her|their|my)\s+knees|"
            r"whispered\s+(?:softly|quietly)|"
            r"murmured\s+(?:softly|quietly)|"
            r"yelled\s+loudly|shouted\s+loudly|"
            r"smiled\s+happily|frowned\s+angrily|"
            r"past\s+history|future\s+plans?|end\s+result|final\s+outcome|"
            r"added\s+bonus|unexpected\s+surprise|free\s+gift|close\s+proximity|"
            r"revert\s+back|return\s+back|repeat\s+again|continue\s+on|"
            r"each\s+and\s+every|tiny\s+little|completely\s+empty|totally\s+unique|very\s+unique|"
            r"suddenly\s+without\s+warning|true\s+fact|advance\s+warning|dead\s+corpse|"
            r"visible\s+to\s+the\s+eye|audible\s+to\s+the\s+ear|new\s+innovation|"
            r"brief\s+moment\s+of\s+time|personal\s+opinion|actual\s+fact"
            r")\b",
            re.IGNORECASE,
        ),
        "Redundant phrasing — one word already carries the meaning of the other. Cut the filler word.",
    ),
    (
        "silly_lazy_comparison",
        "Lazy 'Out of a Movie' Comparison",
        re.compile(
            r"\b("
            r"like\s+something\s+out\s+of\s+a\s+(?:movie|film|dream|painting|storybook|novel|photograph|postcard|catalog|nightmare|play|fairy\s+tale)|"
            r"straight\s+out\s+of\s+a\s+(?:movie|film|dream|storybook|novel|postcard|catalog|textbook)|"
            r"like\s+a\s+scene\s+from\s+a\s+(?:movie|film|play|novel)|"
            r"as\s+if\s+(?:on\s+cue|by\s+magic|in\s+slow\s+motion)|"
            r"in\s+a\s+way\s+that\s+(?:was|felt|seemed)\s+(?:hard|impossible|difficult)\s+to\s+(?:describe|explain|name|define)"
            r")\b",
            re.IGNORECASE,
        ),
        "Lazy shorthand comparison that offloads imagery onto the reader. Describe what is actually there.",
    ),
    (
        "silly_pseudo_deep",
        "Overwrought / Pseudo-Profound Construction",
        re.compile(
            r"\b("
            r"the\s+kind\s+of\s+silence\s+that|"
            r"a\s+silence\s+so\s+(?:loud|heavy|thick|complete)\s+(?:it|that|you)|"
            r"like\s+a\s+\w+\s+that\s+had\s+forgotten\s+how\s+to|"
            r"a\s+version\s+of\s+(?:himself|herself|themselves|myself)\s+that|"
            r"the\s+ghost\s+of\s+the\s+(?:person|man|woman|boy|girl)"
            r")\b",
            re.IGNORECASE,
        ),
        "Over-crafted literary-sounding construction that rings hollow on a second read. Make it concrete.",
    ),
]

# ---------------------------------------------------------------------------
# 3. Tired Clichés & Dead Metaphors (Fiction + General Prose)
# ---------------------------------------------------------------------------

CLICHE_PATTERNS: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "cliche_dead_idiom",
        "Worn Idiom / Cliché",
        re.compile(
            r"\b("
            r"deafening\s+silence|"
            r"cut\s+the\s+tension\s+with\s+a\s+knife|thick\s+enough\s+to\s+cut\s+with\s+a\s+knife|"
            r"time\s+stood\s+still|world\s+stopped\s+spinning|"
            r"easier\s+said\s+than\s+done|tip\s+of\s+the\s+iceberg|silver\s+lining|"
            r"blessing\s+in\s+disguise|elephant\s+in\s+the\s+room|calm\s+before\s+the\s+storm|"
            r"writing\s+on\s+the\s+wall|bite\s+the\s+bullet|hit\s+the\s+nail\s+on\s+the\s+head|"
            r"the\s+last\s+straw|light\s+at\s+the\s+end\s+of\s+the\s+tunnel|"
            r"avoid\s+(?:it|him|her|them)\s+like\s+the\s+plague|"
            r"like\s+a\s+moth\s+to\s+a\s+flame|like\s+a\s+deer\s+in\s+(?:the\s+)?headlights|"
            r"cold\s+as\s+ice|white\s+as\s+a\s+sheet|quiet\s+as\s+a\s+mouse|"
            r"heart\s+of\s+gold|crystal\s+clear|bitter\s+pill\s+to\s+swallow|"
            r"read\s+between\s+the\s+lines|let\s+sleeping\s+dogs\s+lie|"
            r"caught\s+off\s+guard|without\s+missing\s+a\s+beat|in\s+the\s+blink\s+of\s+an\s+eye|"
            r"at\s+a\s+loss\s+for\s+words|too\s+good\s+to\s+be\s+true"
            r")\b",
            re.IGNORECASE,
        ),
        "Tired cliché / dead idiom. Readers skim right past it — replace with a fresh, specific image or plain statement.",
    ),
    (
        "cliche_stock_emotion",
        "Stock Fiction Cliché",
        re.compile(
            r"\b("
            r"weight\s+(?:lifted\s+)?off\s+(?:his|her|their|my)\s+shoulders|"
            r"butterflies\s+in\s+(?:his|her|their|my)\s+stomach|"
            r"heart\s+skipped\s+a\s+beat|heart\s+sank|jaw\s+dropped|"
            r"blood\s+boiled|eyes\s+bored\s+into|daggers\s+at|"
            r"frozen\s+in\s+(?:his|her|their|my)\s+tracks|rooted\s+to\s+the\s+spot|"
            r"sea\s+of\s+faces|ocean\s+of\s+(?:emotion|grief|relief)|wall\s+of\s+silence|"
            r"storm\s+of\s+emotions|whirlwind\s+of|rollercoaster\s+of|"
            r"a\s+knot\s+(?:tightened|formed)\s+in\s+(?:his|her|their|my)\s+stomach|"
            r"tears\s+welled\s+(?:up\s+)?in\s+(?:his|her|their|my)\s+eyes"
            r")\b",
            re.IGNORECASE,
        ),
        "Overused fiction shorthand for emotion. Show a specific behavior or physical detail unique to this character.",
    ),
]

# Words allowed to repeat close together without sounding silly/clumsy
CLOSE_REPEAT_IGNORE = {
    "that", "this", "with", "from", "have", "were", "been", "they", "them", "their",
    "what", "when", "where", "which", "will", "would", "could", "should", "there",
    "here", "just", "more", "some", "than", "then", "into", "over", "only", "very",
    "also", "back", "even", "much", "such", "your", "about", "after", "before",
    "never", "again", "still", "like", "know", "said", "told", "asked", "didn",
    "because", "anything", "including", "whether", "however", "someone", "everyone",
    "anyone", "someone", "nothing", "something", "everything", "another", "other",
    "other's", "either", "neither", "always", "already", "actually", "really",
    "don't", "didn't", "wasn't", "isn't", "hadn't", "couldn't", "wouldn't",
    "time", "year", "years", "days", "week", "weeks", "month", "months", "night",
    "morning", "hand", "hands", "head", "eyes", "door", "room", "house", "thing",
    "things", "other", "another", "every", "first", "last", "next", "same", "once",
    "little", "long", "good", "right", "left", "down", "away", "around", "through",
    "between", "without", "something", "nothing", "everything", "someone", "anyone",
    "myself", "himself", "herself", "people", "woman", "women", "child", "mother",
    "father", "brother", "sister", "daughter", "husband", "wife", "home", "work",
    "made", "make", "came", "come", "went", "going", "take", "took", "give", "gave",
    "look", "looked", "felt", "feel", "want", "wanted", "need", "needed", "think",
    "thought", "kept", "keep", "left", "turned", "called", "mean", "meant", "part",
    "kind", "sort", "place", "side", "point", "half", "both", "each", "many",
    "most", "almost", "already", "really", "always", "often", "might", "must",
}

TOKEN_WITH_POS_RE = re.compile(r"[A-Za-z][A-Za-z'’-]{3,}")
SENTENCE_BOUNDARY_RE = re.compile(r"[^.!?\n]+[.!?]?")


def _stem_simple(word: str) -> str:
    w = word.lower().strip("'’")
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def detect_cliches_and_silly(text: str) -> list[dict[str, Any]]:
    """Run tautology, pleonasm, cliché, lazy-comparison, and clumsy-echo checks on one paragraph."""
    hits: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def add_hit(
        rule_id: str,
        rule_name: str,
        category: str,  # "silly" | "cliche"
        severity: str,
        start: int,
        end: int,
        match: str,
        message: str,
    ) -> None:
        if any(s < end and e > start for s, e in occupied):
            return
        hits.append({
            "rule_id": rule_id,
            "rule_name": rule_name,
            "category": category,
            "severity": severity,
            "kind": category,
            "source": "craft",
            "start": start,
            "end": end,
            "match": match,
            "message": message,
        })
        occupied.append((start, end))

    # 1. Circular "he smelled like he always smelled" constructions
    for m in CIRCULAR_ALWAYS_RE.finditer(text):
        w1, w2 = m.group(1), m.group(2)
        if _stem_simple(w1) == _stem_simple(w2) and w1.lower() not in {"was", "were", "had", "did"}:
            add_hit(
                "silly_circular_always",
                "Circular / Tautological Comparison",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                f"Circular phrasing ('{w1} ... always {w2}') tells the reader nothing concrete. Name what it actually smelled/looked/sounded like.",
            )

    # 2. Circular "a turn signal sounds like every other turn signal"
    for m in CIRCULAR_NOUN_EQUIVALENCE_RE.finditer(text):
        noun = m.group(1).lower()
        if noun not in {"one", "day", "way", "time", "man", "woman"}:
            add_hit(
                "silly_tautology_noun",
                "Tautological Comparison",
                "silly",
                "structural",
                m.start(),
                m.end(),
                m.group(0),
                "Self-referential tautology ('X sounds/looks like every other X'). Tighten or replace with a specific sensory detail.",
            )

    # 3. Direct circular phrases ("happened to actually occur", "the reason is because")
    for m in CIRCULAR_VERB_SELF_RE.finditer(text):
        add_hit(
            "silly_circular_phrase",
            "Circular / Empty Construction",
            "silly",
            "structural",
            m.start(),
            m.end(),
            m.group(0),
            "Circular or empty construction. Cut the filler and state the point plainly.",
        )

    # 4. Pleonasms & lazy comparisons
    for rule_id, rule_name, pat, msg in SILLY_PATTERNS:
        for m in pat.finditer(text):
            add_hit(rule_id, rule_name, "silly", "structural", m.start(), m.end(), m.group(0), msg)

    # 5. Clichés & dead metaphors
    for rule_id, rule_name, pat, msg in CLICHE_PATTERNS:
        for m in pat.finditer(text):
            add_hit(rule_id, rule_name, "cliche", "structural", m.start(), m.end(), m.group(0), msg)

    # 6. Clumsy close-range word echo inside the same sentence (e.g. "smelled ... smelled", "confession ... confession")
    for sm in SENTENCE_BOUNDARY_RE.finditer(text):
        sent = sm.group(0)
        base = sm.start()
        tokens = list(TOKEN_WITH_POS_RE.finditer(sent))
        for i in range(len(tokens)):
            w1 = tokens[i].group(0).lower()
            if len(w1) < 5 or w1 in CLOSE_REPEAT_IGNORE or tokens[i].group(0)[0].isupper():
                continue
            stem1 = _stem_simple(w1)
            # Check within next 2..8 words (skip immediate "word word" or "X and X")
            for j in range(i + 2, min(i + 9, len(tokens))):
                w2 = tokens[j].group(0).lower()
                if len(w2) < 5 or w2 in CLOSE_REPEAT_IGNORE or tokens[j].group(0)[0].isupper():
                    continue
                if stem1 == _stem_simple(w2) and len(stem1) >= 5:
                    span_start = base + tokens[i].start()
                    span_end = base + tokens[j].end()
                    excerpt = text[span_start:span_end]
                    if len(excerpt) <= 85:
                        add_hit(
                            "silly_close_echo",
                            "Clumsy Word Echo",
                            "silly",
                            "structural-soft",
                            span_start,
                            span_end,
                            excerpt,
                            f"Awkward close repetition of '{w1}' / '{w2}' in the same sentence. Vary one or tighten the clause.",
                        )
                    break

    hits.sort(key=lambda h: h["start"])
    return hits


# ---------------------------------------------------------------------------
# 4. Machine-Like Chapter / Scene Ending Closer Detector
#    Catches "too clean" AI chapter endings:
#      - Detached 1-sentence mic-drop / aphorism closer
#      - Hindsight foreshadowing ("I didn't know then...", "That was the last time...")
#      - Tidy thesis / meaning-wrap ("That was what it meant to...", "In the end...")
#      - Neat symmetrical binary button ("not X, but Y" / "rather than" / "— not X, just Y")
#      - Stock cinematic fade-out ("turned off the light", "drove home", "went quiet")
#      - Mechanical opening-to-closing symbolic bookend echo
# ---------------------------------------------------------------------------

CLOSER_FORESHADOW_RE = re.compile(
    r"\b("
    r"(?:i|we|she|he|they)\s+(?:didn['’]t|did not)\s+know\s+(?:then|yet)|"
    r"had\s+no\s+(?:way\s+of\s+knowing|idea\s+(?:then|yet))|"
    r"it\s+would\s+be\s+(?:days|weeks|months|years)\s+before|"
    r"(?:only\s+)?later\s+(?:did|would)\s+(?:i|we|she|he|they)|"
    r"(?:i|she|he|they)\s+would\s+(?:remember|think\s+of|come\s+back\s+to)\s+(?:that|this)|"
    r"that\s+was\s+the\s+last\s+time|"
    r"this\s+was\s+not\s+the\s+end|"
    r"(?:it|that)\s+was\s+(?:only|just)\s+the\s+beginning|"
    r"what\s+came\s+next|"
    r"before\s+everything\s+(?:changed|fell\s+apart|broke)|"
    r"(?:i|we|she|he)\s+hung\s+up\s+certain\s+of\s+one\s+thing"
    r")\b",
    re.IGNORECASE,
)

CLOSER_THESIS_WRAP_RE = re.compile(
    r"\b("
    r"that\s+was\s+(?:the\s+(?:difference|point|truth|thing|trouble|problem|price|cost|measure|order|rule)|what\s+it\s+(?:meant|took|cost|was))|"
    r"which\s+(?:tells|shows|says|meant)\s+(?:you|me|us)\s+something|"
    r"what\s+(?:i|she|he|they)\s+(?:didn['’]t|did not)\s+understand\s+yet|"
    r"(?:and\s+)?somehow,?\s+that\s+was\s+enough|"
    r"nothing\s+would\s+ever\s+be\s+the\s+same|"
    r"everything\s+had\s+changed|"
    r"(?:i|she|he|they)\s+told\s+(?:myself|herself|himself|themselves)\b|"
    r"that\s+was\s+how\s+(?:it|things|we)\s+(?:worked|began|ended|went)|"
    r"in\s+the\s+end,?\s+|"
    r"whether\s+or\s+not\s+it\s+(?:happened|mattered|was\s+true)|"
    r"proves?\s+nothing\s+about"
    r")\b",
    re.IGNORECASE,
)

CLOSER_BINARY_BUTTON_RE = re.compile(
    r"(?:\bnot\s+[^.!?\n]{2,40},\s*(?:but|just|only)\s+|\brather\s+than\s+|[—–]\s*not\s+[^.!?\n]{2,40}[,;]\s*|\bneither\s+[^.!?\n]{2,35}\bnor\b)",
    re.IGNORECASE,
)

CLOSER_FADE_OUT_RE = re.compile(
    r"\b("
    r"drove\s+home|walked\s+home|went\s+home|"
    r"turned\s+off\s+the\s+light|switched\s+off\s+the\s+light|clicked\s+off\s+the\s+lamp|"
    r"closed\s+the\s+door|shut\s+the\s+door|the\s+doors?\s+closed|"
    r"went\s+quiet|go\s+quiet|fell\s+silent|the\s+room\s+was\s+quiet|"
    r"sat\s+in\s+the\s+dark|stood\s+in\s+the\s+dark|"
    r"left\s+it\s+(?:there|at\s+that|alone|unsaid)|"
    r"nothing\s+(?:else|more|left)\s+to\s+say|"
    r"said\s+nothing\s+(?:more|else|at\s+all)|"
    r"had\s+none\s+left\s+by\s+the\s+time|"
    r"by\s+the\s+time\s+(?:we|she|he|i)\s+(?:said\s+goodnight|hung\s+up|got\s+home|left)"
    r")\b",
    re.IGNORECASE,
)

BOOKEND_IGNORE = CLOSE_REPEAT_IGNORE | {
    "chapter", "morning", "evening", "afternoon", "night", "today", "tomorrow",
    "yesterday", "minute", "minutes", "second", "seconds", "hour", "hours",
    "phone", "table", "chair", "window", "kitchen", "car", "street", "building",
    "office", "water", "coffee", "voice", "face", "body", "heart", "mind", "word",
    "words", "story", "question", "answer", "moment", "start", "beginning",
}


def _last_sentences(text: str, count: int = 2) -> list[str]:
    clean = re.sub(r"\s+", " ", text.strip())
    parts = [s.strip() for s in re.split(r"(?<=[.!?])(?:[\"”’'\)\]]+)?\s+", clean) if s.strip()]
    return parts[-count:] if parts else []


def detect_chapter_ending_smells(
    last_para_text: str,
    first_para_text: str = "",
    is_chapter_end: bool = True,
) -> list[dict[str, Any]]:
    """Inspect a chapter's (or scene's) closing paragraph for 'too clean / machine-like' endings."""
    hits: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    scope_label = "Chapter" if is_chapter_end else "Scene"

    last_sents = _last_sentences(last_para_text, count=2)
    if not last_sents:
        return hits

    final_sent = last_sents[-1]
    tail_text = " ".join(last_sents)
    tail_start = max(0, last_para_text.rfind(final_sent))
    words_in_para = len(last_para_text.split())
    sents_in_para = _last_sentences(last_para_text, count=20)

    def add_closer(
        rule_id: str,
        name: str,
        severity: str,
        start: int,
        end: int,
        match: str,
        msg: str,
        allow_overlap: bool = False,
    ) -> None:
        if not allow_overlap and any(s < end and e > start for s, e in occupied):
            return
        hits.append({
            "rule_id": rule_id,
            "rule_name": name,
            "category": "closer",
            "severity": severity,
            "kind": "closer",
            "source": "craft",
            "start": start,
            "end": end,
            "match": match,
            "message": msg,
        })
        if not allow_overlap:
            occupied.append((start, end))

    # 1. Hindsight foreshadowing / knowing preview closer
    for m in CLOSER_FORESHADOW_RE.finditer(last_para_text):
        if m.start() >= max(0, len(last_para_text) - len(tail_text) - 25):
            add_closer(
                "closer_foreshadowing",
                f"{scope_label} Ending: Knowing Foreshadowing",
                "severe" if is_chapter_end else "structural",
                m.start(),
                m.end(),
                m.group(0),
                f"Classic AI {scope_label.lower()}-ending preview ('{m.group(0)}'). Cut the foreshadowing wink and end inside the live scene.",
            )

    # 2. Tidy thesis / moral wrap-up closer
    for m in CLOSER_THESIS_WRAP_RE.finditer(last_para_text):
        if m.start() >= max(0, len(last_para_text) - len(tail_text) - 25):
            add_closer(
                "closer_thesis_wrap",
                f"{scope_label} Ending: Tidy Summary / Thesis Wrap",
                "severe" if is_chapter_end else "structural",
                m.start(),
                m.end(),
                m.group(0),
                f"Wraps the {scope_label.lower()} up with an explanatory moral/bow-tie instead of trusting the preceding beat. Try ending one sentence earlier.",
            )

    # 3. Symmetrical / binary antithesis button on final sentence
    if is_chapter_end:
        m_bin = CLOSER_BINARY_BUTTON_RE.search(final_sent)
        if m_bin:
            s_idx = tail_start + m_bin.start()
            e_idx = tail_start + m_bin.end()
            add_closer(
                "closer_binary_button",
                "Chapter Ending: Neat Antithesis Button",
                "structural",
                s_idx,
                e_idx,
                last_para_text[s_idx:e_idx],
                "Chapter closes on a symmetrical contrast ('not X, but Y' / 'rather than'). Human chapters often end slightly off-balance instead of on a rhetorical flourish.",
            )

    # 4. Cinematic fade-out closer (especially on chapter ends)
    if is_chapter_end:
        m_fade = CLOSER_FADE_OUT_RE.search(final_sent)
        if m_fade:
            s_idx = tail_start + m_fade.start()
            e_idx = tail_start + m_fade.end()
            add_closer(
                "closer_cinematic_fade",
                "Chapter Ending: Stock Quiet Fade-Out",
                "structural",
                s_idx,
                e_idx,
                last_para_text[s_idx:e_idx],
                f"Stock cinematic exit ('{m_fade.group(0)}') that neatly turns off the lights on the chapter. Consider cutting mid-scene or on an unresolved gesture.",
            )

    # 5. Standalone micro-paragraph mic-drop (chapter end only, 1 sentence <= 20 words)
    if is_chapter_end and len(sents_in_para) == 1 and 3 <= words_in_para <= 20:
        add_closer(
            "closer_mic_drop",
            "Chapter Ending: Standalone Mic-Drop Line",
            "structural",
            0,
            len(last_para_text),
            last_para_text,
            f"Detached {words_in_para}-word one-sentence closing paragraph — a signature LLM 'clean button' ending. Fold it into the prior paragraph, cut it, or end on messy action.",
            allow_overlap=True,
        )

    # 6. Neat symbolic opening-to-closing bookend echo (chapter end only)
    if is_chapter_end and first_para_text:
        open_words = {
            _stem_simple(m.group(0))
            for m in TOKEN_WITH_POS_RE.finditer(first_para_text)
            if len(m.group(0)) >= 5
            and m.group(0).lower() not in BOOKEND_IGNORE
            and not m.group(0)[0].isupper()
        }
        for m in TOKEN_WITH_POS_RE.finditer(final_sent):
            w = m.group(0)
            if len(w) >= 5 and w.lower() not in BOOKEND_IGNORE and not w[0].isupper():
                if _stem_simple(w) in open_words:
                    s_idx = tail_start + m.start()
                    e_idx = tail_start + m.end()
                    add_closer(
                        "closer_bookend_echo",
                        "Chapter Ending: Neat Bookend Callback",
                        "structural-soft",
                        s_idx,
                        e_idx,
                        last_para_text[s_idx:e_idx],
                        f"Final sentence neatly echoes '{w}' from the chapter's opening paragraph — great occasionally, mechanical if repeated across chapters.",
                    )
                    break

    hits.sort(key=lambda h: h["start"])
    return hits
