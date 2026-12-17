"""High-precision cliché, hollow-sentence, tautology, pleonasm, and chapter-closer detectors.

Engineered on the 'zero cry-wolf' principle:
  - Default report surfaces ONLY high-confidence defects (circular comparisons,
    hollow verb-echo assertions, restatement tautologies, scale-flip placeholders,
    frame breaks, pleonasms, worn clichés, and genuine machine-like chapter endings).
  - Noisy stem-repetition checks (`silly_close_echo`, which cannot separate clumsy
    repeats from deliberate literary anaphora) are gated behind `include_soft=True` (`--soft`).
  - Chapter bookend callbacks require manuscript-wide rare motif lemmas (`rare_doc_lemmas`),
    never firing on common words like 'while', 'walked', 'behind', or 'particular'.
"""
from __future__ import annotations

import re
from typing import Any

from .nlp_utils import lemma, split_sentence_spans

# ---------------------------------------------------------------------------
# 1. Algorithmic Tautology, Hollow-Assertion & Restatement Detectors
# ---------------------------------------------------------------------------

CIRCULAR_ALWAYS_RE = re.compile(
    r"\b([a-z]{3,})\s+(?:like|the way|as|at the [a-z]+)\s+(?:he|she|they|it|i|we|you)\s+"
    r"(?:always|usually|normally|often|had always|still|had)\s+([a-z]{3,})\b",
    re.IGNORECASE,
)

COMPARISON_PIVOT_RE = re.compile(
    r"\b(?:a|an|the|every|any)\s+([a-z]{3,}(?:\s+[a-z]{3,}){0,2})\s+"
    r"(?:is|was|are|were|sounds?|sounded|looks?|looked|feels?|felt|smells?|smelled|tastes?|tasted|acts?|acted)\s+"
    r"(?:just\s+|only\s+|exactly\s+)?(?:like\s+|as\s+)?(?:every other|any other|another|every|any|a|an|the)\s+"
    r"([a-z]{3,}(?:\s+[a-z]{3,}){0,2})\b",
    re.IGNORECASE,
)

HOLLOW_KNOWING_RE = re.compile(
    r"\b([a-z]{4,})(?:\s+(?:it|him|her|them|up|down|out|in|back|off|away|over)){0,3},?\s+and\s+(?:she|he|they|i|we)?\s*"
    r"(?:knew|realized|realised|noticed|understood|registered|was aware|were aware)\b"
    r"([^.!?\n]{3,65})",
    re.IGNORECASE,
)

RESTATEMENT_DOING_WHAT_RE = re.compile(
    r"\b([a-z]{3,})\s+(?:is|are|was|were)\s+doing\s+what\s+(?:[a-z]+\s+){0,2}([a-z]{3,})\s+(?:do|does|did)\b",
    re.IGNORECASE,
)

RESTATEMENT_PARTICULAR_WAY_RE = re.compile(
    r"\b([a-z]{3,})(?:\s+[a-z]{3,})?\s+in\s+the\s+(?:particular\s+|exact\s+|specific\s+)?way\s+"
    r"(?:he|she|they|it|i|we)\s+([a-z]{3,})(?:\s+[a-z]{3,})?(?=[.,;—\s]|$)",
    re.IGNORECASE,
)

SCALE_FLIP_CADENCE_RE = re.compile(
    r"\b(?:nothing|empty|silent|still|nobody)\s+for\s+(?:about\s+)?(?:a\s+)?(?:second|moment|beat|minute|instant)"
    r",?\s+and\s+then\s+(?:everything|all\s+of\s+it|everyone)(?:\s+at\s+once|\s+all\s+at\s+once)?\b",
    re.IGNORECASE,
)

FRAME_BREAK_RE = re.compile(
    r"\b(?:earlier|later|elsewhere|throughout)\s+in\s+(?:this|the)\s+(?:story|novel|book|chapter|scene)\b"
    r"|\bin\s+this\s+(?:chapter|scene)\b",
    re.IGNORECASE,
)

CIRCULAR_VERB_SELF_RE = re.compile(
    # Spoken idioms ("it is what it is", "what's done is done") are voice, not defects.
    r"\b(the\s+reason\s+(?:is|was)\s+because)\b",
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
# 3. Tired Clichés & Dead Metaphors (Wrong even in dialogue!)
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
            r"tip\s+of\s+the\s+iceberg|blessing\s+in\s+disguise|calm\s+before\s+the\s+storm|"
            r"like\s+a\s+moth\s+to\s+a\s+flame|like\s+a\s+deer\s+in\s+(?:the\s+)?headlights|"
            r"white\s+as\s+a\s+sheet|quiet\s+as\s+a\s+mouse|"
            r"bitter\s+pill\s+to\s+swallow|without\s+missing\s+a\s+beat|in\s+the\s+blink\s+of\s+an\s+eye|"
            r"every\s+fib(?:er|re)\s+of\s+(?:his|her|their|my)\s+being"
            r")\b",
            re.IGNORECASE,
        ),
        "Tired cliché / dead idiom. Replace with a fresh, specific action or plain statement.",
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

PIVOT_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "but", "yet", "nor", "so", "that", "which", "who", "when", "while",
    "though", "because", "if", "as", "than", "then",
    "every", "any", "other", "another", "same", "own", "one", "day", "way", "time",
    "man", "woman", "person", "thing", "always", "usually", "often", "still",
}

CLOSE_REPEAT_IGNORE = PIVOT_STOPWORDS | {
    "that", "this", "have", "were", "been", "they", "them", "their", "what", "when",
    "where", "which", "will", "would", "could", "should", "there", "here", "just",
    "more", "some", "than", "then", "into", "over", "only", "very", "also", "back",
    "even", "much", "such", "your", "about", "after", "before", "never", "again",
    "like", "know", "said", "told", "asked", "didn", "because", "anything",
    "including", "whether", "however", "someone", "everyone", "anyone", "nothing",
    "something", "everything", "either", "neither", "already", "actually", "really",
    "don't", "didn't", "wasn't", "isn't", "hadn't", "couldn't", "wouldn't", "year",
    "years", "days", "week", "weeks", "month", "months", "night", "morning", "hand",
    "hands", "head", "eyes", "door", "room", "house", "things", "first", "last",
    "next", "once", "little", "long", "good", "right", "left", "down", "away",
    "around", "through", "between", "without", "myself", "himself", "herself",
    "people", "women", "child", "mother", "father", "brother", "sister", "daughter",
    "husband", "wife", "home", "work", "made", "make", "came", "come", "went",
    "going", "take", "took", "give", "gave", "look", "looked", "felt", "feel",
    "want", "wanted", "need", "needed", "think", "thought", "kept", "keep", "turned",
    "called", "mean", "meant", "part", "kind", "sort", "place", "side", "point",
    "half", "both", "each", "many", "most", "almost", "might", "must",
}

TOKEN_WITH_POS_RE = re.compile(r"[A-Za-z][A-Za-z'’-]{2,}")


def _content_lemmas(phrase: str) -> set[str]:
    out: set[str] = set()
    for m in TOKEN_WITH_POS_RE.finditer(phrase):
        w = m.group(0).lower()
        if w in PIVOT_STOPWORDS:
            continue
        lem = lemma(w)
        if len(lem) >= 3 and lem not in PIVOT_STOPWORDS:
            out.add(lem)
    return out


def detect_cliches_and_silly(
    text: str,
    profile_name: str = "hybrid",
    include_soft: bool = False,
) -> list[dict[str, Any]]:
    """Run high-precision tautology, hollow-clause, pleonasm, and cliché checks."""
    hits: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def add_hit(
        rule_id: str,
        rule_name: str,
        category: str,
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

    # 1. Circular "he smelled like he always smelled" / "felt the way it always feels"
    for m in CIRCULAR_ALWAYS_RE.finditer(text):
        w1, w2 = m.group(1), m.group(2)
        l1, l2 = lemma(w1), lemma(w2)
        if text[m.end():m.end() + 2].lstrip()[:1].isalpha():
            continue  # paid off: "the way he always looks crossing a room", "worked in Chicago"
        if l1 and l1 == l2 and l1 not in {"be", "have", "do"}:
            add_hit(
                "silly_circular_always",
                "Circular / Tautological Comparison",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                f"Circular phrasing ('{w1} ... {w2}') conveys zero concrete detail. Name what it actually smelled/looked/sounded/moved like.",
            )

    # 2. General comparison-pivot tautology ("a bell sounds like any other bell") — a SHAPE: often deliberate
    for m in COMPARISON_PIVOT_RE.finditer(text):
        left_lemmas = _content_lemmas(m.group(1))
        right_lemmas = _content_lemmas(m.group(2))
        if left_lemmas and left_lemmas == right_lemmas:
            add_hit(
                "silly_tautology_noun",
                "Tautological Comparison",
                "silly",
                "structural",
                m.start(),
                m.end(),
                m.group(0),
                "Same content noun(s) on both sides of a comparison ('X sounds/looks like every/any other X'). Rewrite without repeating the noun.",
            )

    # 3. Hollow verb-echo assertion ("picked it up, and knew as she picked it up that she was picking it up")
    for m in HOLLOW_KNOWING_RE.finditer(text):
        act_lem = lemma(m.group(1))
        if act_lem in {"be", "have", "do", "say", "tell", "ask", "think", "know", "feel"}:
            continue
        tail_lemmas = _content_lemmas(m.group(2))
        if act_lem in tail_lemmas:
            add_hit(
                "silly_hollow_knowing",
                "Hollow Knowing Assertion",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                f"Asserts a character 'knew/realized' the exact action ('{m.group(1)}') they just visibly performed. Cut the hollow knowing clause.",
            )

    # 4. Restatement-pivot tautology ("the engines are doing what engines do", "goes still in the particular way he goes still")
    for m in RESTATEMENT_DOING_WHAT_RE.finditer(text):
        if lemma(m.group(1)) == lemma(m.group(2)):
            add_hit(
                "silly_restatement_tautology",
                "Restatement Tautology ('doing what X does')",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                "Promises to specify an action and merely repeats the subject ('X doing what X does'). Name the actual sound or behavior.",
            )

    for m in RESTATEMENT_PARTICULAR_WAY_RE.finditer(text):
        w2_low = m.group(2).lower()
        if w2_low in {"always", "usually", "often", "never", "had", "did", "does", "would"}:
            continue  # Legitimate habitual marker ("the way she always did")
        tail = text[m.end():m.end() + 40].lower()
        if re.match(r"\s*(?:,\s*)?(?:once|when|whenever|after|before|as if|as though|that|which|whenever|every time|only)\b", tail):
            continue  # Paid off: the clause goes on to specify WHICH way ("...went quiet once she'd won")
        if lemma(m.group(1)) == lemma(m.group(2)) and lemma(m.group(1)) not in {"be", "have", "do"}:
            add_hit(
                "silly_restatement_tautology",
                "Restatement Tautology ('in the way he X')",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                "Circular restatement ('X in the particular way he X'). Supply the actual physical detail or cut the clause.",
            )

    # 5. Scale-flip placeholder ("nothing for a second and then everything at once") & metafictional frame break
    for m in SCALE_FLIP_CADENCE_RE.finditer(text):
        add_hit(
            "silly_scale_flip",
            "Scale-Flip Placeholder ('nothing... and then everything')",
            "silly",
            "structural",
            m.start(),
            m.end(),
            m.group(0),
            "Stock 'nothing for a beat and then everything at once' placeholder cadence. Show what actually arrived.",
        )

    if profile_name == "fiction":
        for m in FRAME_BREAK_RE.finditer(text):
            add_hit(
                "silly_frame_break",
                "Metafictional Frame Break",
                "silly",
                "severe",
                m.start(),
                m.end(),
                m.group(0),
                "Narrator refers to the story/chapter as an artifact. Unless deliberately metafictional, cut or ground in timeline.",
            )

    # 6. Direct circular phrases ("what happened happened", "the reason is because")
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

    # 7. Pleonasms & lazy comparisons
    for rule_id, rule_name, pat, msg in SILLY_PATTERNS:
        for m in pat.finditer(text):
            add_hit(rule_id, rule_name, "silly", "structural", m.start(), m.end(), m.group(0), msg)

    # 8. Clichés & dead metaphors
    for rule_id, rule_name, pat, msg in CLICHE_PATTERNS:
        for m in pat.finditer(text):
            add_hit(rule_id, rule_name, "cliche", "structural", m.start(), m.end(), m.group(0), msg)

    # 9. Opt-in ONLY (--soft): Close-range stem repetition inside one sentence
    if include_soft:
        for s_start, _, sent in split_sentence_spans(text):
            tokens = list(TOKEN_WITH_POS_RE.finditer(sent))
            for i in range(len(tokens)):
                w1 = tokens[i].group(0).lower()
                if len(w1) < 5 or w1 in CLOSE_REPEAT_IGNORE or tokens[i].group(0)[0].isupper():
                    continue
                lem1 = lemma(w1)
                for j in range(i + 2, min(i + 9, len(tokens))):
                    w2 = tokens[j].group(0).lower()
                    if len(w2) < 5 or w2 in CLOSE_REPEAT_IGNORE or tokens[j].group(0)[0].isupper():
                        continue
                    if lem1 == lemma(w2) and len(lem1) >= 5:
                        span_start = s_start + tokens[i].start()
                        span_end = s_start + tokens[j].end()
                        excerpt = text[span_start:span_end]
                        if len(excerpt) <= 85:
                            add_hit(
                                "silly_close_echo",
                                "Close Word Echo (soft — check for anaphora)",
                                "silly",
                                "structural-soft",
                                span_start,
                                span_end,
                                excerpt,
                                f"Close repetition of '{w1}' / '{w2}'. Keep if deliberate anaphora; vary if accidental.",
                            )
                        break

    hits.sort(key=lambda h: h["start"])
    return hits


# ---------------------------------------------------------------------------
# 4. High-Precision Machine-Like Chapter / Scene Ending Closer Detector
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
    r"that\s+(?:is|was)\s+(?:the\s+(?:whole|all)\s+of\s+it|the\s+(?:whole\s+)?(?:difference|point|truth|thing|trouble|problem|price|cost|measure|order|rule)|what\s+(?:it|that|this)\s+(?:is|was|meant|took|cost))|"
    r"which\s+(?:tells|shows|says|meant|is)\s+(?:you|me|us|the\s+(?:only|whole|part))\b|"
    r"is\s+exactly\s+what\s+(?:that|this|it)\s+(?:is|was)|"
    r"what\s+(?:i|she|he|they)\s+(?:didn['’]t|did not)\s+understand\s+yet|"
    r"(?:and\s+)?somehow,?\s+that\s+was\s+(?:enough|usually\s+all\s+it\s+took)|"
    r"nothing\s+would\s+ever\s+be\s+the\s+same|"
    r"everything\s+had\s+changed|"
    r"that\s+was\s+how\s+(?:it|things|we)\s+(?:worked|began|ended|went)|"
    r"in\s+the\s+end,?\s+|"
    r"whether\s+or\s+not\s+it\s+(?:happened|mattered|was\s+true)|"
    r"proves?\s+nothing\s+about|"
    r"the\s+best\s+outcomes\s+always\s+seem\s+to\s+take|"
    r"without\s+dragging\s+the\s+other\s+one\s+up\s+behind\s+it|"
    r"to\s+no\s+one\s+in\s+particular,?\s+including"
    r")\b",
    re.IGNORECASE,
)

CLOSER_IRONIC_DISCLAIMER_RE = re.compile(
    r"\b("
    r"which\s+i\s+would\s+never\s+(?:call|name|admit)|"
    r"never\s+(?:asked|wondered|examined)\s+myself\s+(?:why|how|what)|"
    r"(?:does|did)\s+not\s+occur\s+to\s+me\s+that|"
    r"i\s+(?:did\s+not|didn['’]t)\s+(?:notice|register|ask|wonder|examine)\s+(?:how|what|why|whether)"
    r")\b",
    re.IGNORECASE,
)

CLOSER_BINARY_BUTTON_RE = re.compile(
    r"(?:\bnot\s+[^.!?\n]{2,40},\s*(?:but|just|only)\s+|\brather\s+than\s+|[—–]\s*not\s+[^.!?\n]{2,40}[,;]\s*|\bneither\s+[^.!?\n]{2,35}\bnor\b|\bonly\s+for\s+(?:theirs|mine|his|hers)\s*$)",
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
    r"nothing\s+(?:else|more|left)\s+to\s+(?:say|return\s+to)|"
    r"said\s+nothing\s+(?:more|else|at\s+all)|"
    r"had\s+none\s+left\s+by\s+the\s+time|"
    r"by\s+the\s+time\s+(?:we|she|he|i)\s+(?:said\s+goodnight|hung\s+up|got\s+home|left)"
    r")\b",
    re.IGNORECASE,
)


def detect_chapter_ending_smells(
    last_para_text: str,
    first_para_text: str = "",
    is_chapter_end: bool = True,
    rare_doc_lemmas: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Inspect a chapter's (or scene's) closing paragraph for 'too clean / machine-like' endings."""
    hits: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    scope_label = "Chapter" if is_chapter_end else "Scene"

    sent_spans = split_sentence_spans(last_para_text)
    if not sent_spans:
        return hits

    final_start, final_end, final_sent = sent_spans[-1]
    tail_start = sent_spans[-2][0] if len(sent_spans) >= 2 else final_start
    words_in_para = len(last_para_text.split())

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
        if m.start() >= max(0, tail_start - 15):
            add_closer(
                "closer_foreshadowing",  # SHAPE: retrospective narration foreshadows legitimately
                f"{scope_label} Ending: Knowing Foreshadowing",
                "structural-soft",
                m.start(),
                m.end(),
                m.group(0),
                f"AI {scope_label.lower()}-ending preview ('{m.group(0)}'). Cut the foreshadowing clause; do not invent replacement props.",
            )

    # 2. Tidy thesis / moral wrap-up closer
    for m in CLOSER_THESIS_WRAP_RE.finditer(last_para_text):
        if m.start() >= max(0, tail_start - 15):
            add_closer(
                "closer_thesis_wrap",
                f"{scope_label} Ending: Tidy Summary / Thesis Wrap",
                "structural-soft",  # SHAPE: whether a closing reflection is earned is an intent judgment
                m.start(),
                m.end(),
                m.group(0),
                f"Explanatory bow-tie at {scope_label.lower()} end. Cut this summary clause so the scene stops on the preceding concrete beat.",
            )

    # 3. Ironic self-disclaiming closer ("never asked myself why", "didn't occur to me that")
    for m in CLOSER_IRONIC_DISCLAIMER_RE.finditer(last_para_text):
        if m.start() >= max(0, tail_start - 15):
            add_closer(
                "closer_ironic_disclaimer",
                f"{scope_label} Ending: Ironic Self-Disclaimer",
                "structural-soft",
                m.start(),
                m.end(),
                m.group(0),
                "Delivers psychological insight while grammatically disclaiming it. Cut the clause completely.",
            )

    # 4. Symmetrical / binary antithesis button on final sentence
    if is_chapter_end:
        m_bin = CLOSER_BINARY_BUTTON_RE.search(final_sent)
        if m_bin:
            s_idx = final_start + m_bin.start()
            e_idx = final_start + m_bin.end()
            add_closer(
                "closer_binary_button",
                "Chapter Ending: Neat Antithesis Button",
                "structural-soft",
                s_idx,
                e_idx,
                last_para_text[s_idx:e_idx],
                "Chapter closes on a symmetrical contrast ('not X, but Y' / 'rather than'). Cut the negated half.",
            )

    # 5. Cinematic fade-out closer
    if is_chapter_end:
        m_fade = CLOSER_FADE_OUT_RE.search(final_sent)
        if m_fade:
            s_idx = final_start + m_fade.start()
            e_idx = final_start + m_fade.end()
            add_closer(
                "closer_cinematic_fade",
                "Chapter Ending: Stock Quiet Fade-Out",
                "structural-soft",
                s_idx,
                e_idx,
                last_para_text[s_idx:e_idx],
                f"Stock cinematic exit ('{m_fade.group(0)}'). Cut one beat earlier if gratuitous, or keep only if plot-essential.",
            )

    # 6. Standalone micro-paragraph mic-drop (chapter end only, 1 sentence <= 20 words)
    if is_chapter_end and len(sent_spans) == 1 and 3 <= words_in_para <= 20:
        add_closer(
            "closer_mic_drop",
            "Chapter Ending: Standalone Mic-Drop Line",
            "structural-soft",
            0,
            len(last_para_text),
            last_para_text,
            f"Detached {words_in_para}-word 1-sentence closing paragraph. Either DELETE it (if it over-explains) or KEEP ORIGINAL (if stark understatement is earned) — NEVER invent new props to pad it.",
            allow_overlap=True,
        )

    # 7. Rare-Motif Symbolic Bookend Callback (ONLY fires on genuinely rare concrete motif words!)
    if is_chapter_end and first_para_text and rare_doc_lemmas is not None:
        open_rare = {
            lemma(m.group(0))
            for m in TOKEN_WITH_POS_RE.finditer(first_para_text)
            if len(m.group(0)) >= 5
            and not m.group(0)[0].isupper()
            and not m.group(0).lower().endswith("ly")
            and lemma(m.group(0)) in rare_doc_lemmas
        }
        if open_rare:
            for m in TOKEN_WITH_POS_RE.finditer(final_sent):
                w = m.group(0)
                if len(w) >= 5 and not w[0].isupper() and not w.lower().endswith("ly"):
                    if lemma(w) in open_rare:
                        s_idx = final_start + m.start()
                        e_idx = final_start + m.end()
                        add_closer(
                            "closer_bookend_echo",
                            "Chapter Ending: Rare-Motif Bookend Callback",
                            "structural-soft",
                            s_idx,
                            e_idx,
                            last_para_text[s_idx:e_idx],
                            f"Final sentence circles back to rare opening motif '{w}'. Great once or twice per book; mechanical if habitual.",
                        )
                        break

    hits.sort(key=lambda h: h["start"])
    return hits
