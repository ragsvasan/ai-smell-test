"""Deep static & stylometric forensics engine for novel-scale manuscripts.

Runs completely locally at zero LLM token cost, in milliseconds to ~1 second for
a 100k-word novel. Detects:
  1. Severe, structural, and soft lexical/template rules (genre-profiled)
  2. Kobak et al. (2025) excess-vocabulary corpus + clustering
  3. Antithesis / negation-pivot saturation (manuscript-wide & local)
  4. Tricolon / rule-of-three saturation
  5. Em-dash & punctuation cadence anomalies
  6. Multi-scale rhythm & burstiness flatness (paragraph + rolling scene window)
  7. Paragraph-length uniformity & repeated sentence openers
  8. Novel-scale cross-chapter echo loops (3-to-4-grams + pet literary words)
  9. Chapter opening/closing structural monotony
 10. Fiction dialogue-tag & character voice homogenization signals
 11. Non-fiction abstract nominalization saturation
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from typing import Any

from .cliche_detector import detect_chapter_ending_smells, detect_cliches_and_silly
from .grammar_craft import detect_grammar_and_craft
from .modern_tells import detect_modern_tells
from .nlp_utils import (
    dialogue_spans,
    estimate_dialogue_ratio,
    inside_spans,
    lemma,
    split_sentence_spans,
    split_sentences,
)
from .parser import Chapter, Manuscript, Paragraph, Scene
from .profiles import LoadedProfile

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")
CONTRACTION_RE = re.compile(
    r"\b\w+n['’]t\b|\b(?:I|you|we|they|he|she|it|that|there|who|what)['’](?:re|ve|ll|d|s|m)\b",
    re.IGNORECASE,
)
EM_DASH_RE = re.compile(r"—|--")
TRICOLON_RE = re.compile(
    r"\b([a-z]+(?:\s+[a-z]+){0,2}),\s+([a-z]+(?:\s+[a-z]+){0,2}),?\s+(?:and|or)\s+([a-z]+(?:\s+[a-z]+){0,2})\b",
    re.IGNORECASE,
)
ANTITHESIS_BROAD_RE = re.compile(
    r"(?:\b(?:it|this|that|she|he|they|we)\s+(?:wasn['’]t|isn['’]t|aren['’]t|weren['’]t|was not|is not)\s+[^.!?\n]{2,55}[—–,;:-]\s*(?:it|this|that|she|he|they|we)?['’]?(?:s|re| was| were)?\b"
    r"|\bnot\s+(?:just|only|merely|simply)\s+[^.!?\n]{2,50}\bbut\b"
    r"|\bless\s+about\s+[^.!?\n]{2,40}\bmore\s+about\b"
    r"|\bnot\s+because\s+[^.!?\n]{2,45}\bbut\s+because\b)",
    re.IGNORECASE,
)
DIALOGUE_SPAN_RE = re.compile(r'["“]([^"”\n]{2,})["”]')
SPEAKER_TAG_AFTER_RE = re.compile(
    r'["”]\s*(?:,)?\s*([A-Z][a-z]+)\s+(said|asked|replied|whispered|murmured|muttered|snapped|sighed|answered)\b'
)
SPEAKER_TAG_BEFORE_RE = re.compile(
    r'\b([A-Z][a-z]+)\s+(said|asked|replied|whispered|murmured|muttered|snapped|sighed|answered)\s*,?\s*["“]'
)
DIALOGUE_TAG_RE = re.compile(
    r'\b(said|asked|replied|whispered|murmured|muttered|snapped|sighed|answered|breathed|exclaimed)\b(?:\s+(\w+ly)\b)?',
    re.IGNORECASE,
)
NOMINALIZATION_RE = re.compile(
    r"\b[a-z]{4,}(?:tion|sion|ment|ness|ity|ance|ence)\b",
    re.IGNORECASE,
)
NOMINALIZATION_ALLOWLIST = {
    "moment", "station", "kitchen", "silence", "distance", "presence", "evidence",
    "sentence", "business", "darkness", "morning", "evening", "building", "government",
    "country", "community", "university", "hospital", "question", "attention", "position",
    "condition", "direction", "decision", "experience", "difference", "importance",
    "instance", "audience", "entrance", "balance", "chance", "dance", "glance", "voice",
    "surface", "office", "service", "practice", "justice", "notice", "device", "advice",
    "reality", "quality", "ability", "history", "memory", "family", "society", "security",
    "activity", "authority", "majority", "minority", "identity", "property", "capacity",
    "apartment", "department", "document", "element", "movement", "statement", "treatment",
    "payment", "comment", "garment", "basement", "pavement", "equipment", "argument",
}

# Grammatical function words excluded when counting content words in n-gram echoes
FUNCTION_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "which", "me", "when", "can", "like", "no", "just",
    "him", "into", "your", "some", "could", "them", "other", "than", "then", "now", "only",
    "its", "over", "also", "back", "after", "how", "our", "well", "even", "because", "any",
    "these", "most", "us", "was", "were", "is", "are", "been", "had", "has", "did", "does",
    "still", "more", "very", "much", "many", "such", "own", "same", "before", "through",
    "between", "under", "again", "never", "always", "often", "here", "where", "why", "while",
    "around", "down", "away", "off", "every", "each", "both", "another", "without", "within",
    "across", "against", "toward", "towards", "behind", "beside", "above", "below", "along",
    "until", "during", "since", "though", "although", "whether", "however", "perhaps", "maybe",
    "almost", "already", "enough", "really", "actually", "probably", "simply", "rather", "quite",
    "too", "don't", "didn't", "wasn't", "weren't", "isn't", "aren't", "can't", "couldn't",
    "wouldn't", "shouldn't", "won't", "haven't", "hasn't", "hadn't", "i'm", "i've", "i'll",
    "i'd", "it's", "that's", "there's", "he's", "she's", "we're", "they're", "you're", "you've",
    "you'll", "doesn't", "let's", "what's", "who's", "where's", "here's",
}

# Broader common words excluded from single-word tracking
STOPWORDS = FUNCTION_STOPWORDS | {
    "say", "get", "go", "make", "time", "know", "take", "people", "year", "good", "see",
    "look", "come", "think", "use", "two", "work", "first", "way", "new", "want", "give",
    "day", "said", "asked", "told", "made", "came", "went", "got", "took", "knew", "thought",
    "looked", "saw", "felt", "heard", "found", "kept", "left", "stood", "sat", "turned",
    "walked", "moved", "watched", "held", "put", "set", "let", "something", "nothing",
    "everything", "anything", "someone", "anyone", "everyone", "myself", "himself", "herself",
    "themselves", "itself", "once", "twice", "three", "four", "five", "ten", "hundred",
}

# Known LLM "pet" literary/analytical words that sound fine once but scream AI when echoed
LLM_PET_WORDS = {
    "palpable", "visceral", "tethered", "untethered", "fractured", "shattered", "echoed",
    "lingered", "unspoken", "weight", "heavy", "quietly", "softly", "gently", "deliberate",
    "deliberately", "subtle", "subtly", "unmistakable", "inevitable", "inevitably", "relentless",
    "relentlessly", "tapestry", "symphony", "labyrinth", "crescendo", "kaleidoscope", "mosaic",
    "obsidian", "cacophony", "ethereal", "luminous", "iridescent", "ephemeral", "mercurial",
    "resonant", "resonated", "hollow", "brittle", "stark", "bleak", "profound", "profoundly",
    "nuance", "nuanced", "intricate", "intricately", "myriad", "plethora", "dichotomy",
    "juxtaposition", "catalyst", "crucible", "reckoning", "precipice", "threshold", "anchor",
    "anchored", "etched", "carved", "woven", "unraveled", "unraveling", "flicker", "flickered",
    "ripple", "rippled", "cascade", "cascaded", "hummed", "crackled", "pulsed", "thrummed",
    "shimmered", "glistened", "gleamed", "piercing", "steely", "unwavering", "unflinching",
    "resolve", "clarity", "fragile", "fierce", "fiercely", "tender", "tenderly", "wry", "wryly",
}


def _std_dev(values: list[int | float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


# Ordinary English temporal/spatial/quantifier idioms that are NOT AI phrase echoes
ORDINARY_IDIOM_RE = re.compile(
    r"^(?:"
    r"(?:for\s+)?the\s+(?:first|second|third|last|next|same|other|only|rest\s+of)\s+(?:time|day|night|week|month|year|morning|evening|way|side|part|room|house)|"
    r"(?:a|the)\s+(?:few|couple\s+of|long|short|little)\s+(?:minutes|seconds|hours|days|weeks|months|years|times|steps|blocks|miles|feet|inches|words|moments|while)|"
    r"(?:at|by|in|on|for|from|until|after|before)\s+the\s+(?:same\s+time|end\s+of|middle\s+of|back\s+of|front\s+of|top\s+of|bottom\s+of|side\s+of|edge\s+of|rest\s+of|time|morning|afternoon|evening|night)|"
    r"the\s+rest\s+of\s+the(?:\s+\w+)?|"
    r"(?:one|some|most|all|none|any|each|both|half)\s+of\s+(?:the|them|us|it)\b.*|"
    r"(?:out|back)\s+(?:of|to|in|into|from)\s+the\s+\w+"
    r")$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Tiering: DEFECT (objective, gate-enforced) vs SHAPE (rhetorical/statistical, report-only)
# ---------------------------------------------------------------------------
# Rhetorical shapes are voice as often as they are tells; code cannot read intent, so they are
# measured and surfaced but never block a rewrite or force one.
SHAPE_RULE_IDS = {
    "fiction_soft_dash_negation", "fiction_something_closer_to", "fiction_meta_honesty",
    "fiction_dash_antithesis", "nf_dash_antithesis", "nf_soft_dash_negation", "nf_not_merely_pivot",
    "kobak_corpus", "silly_tautology_noun",
    # Base style rules whose words/constructions are routinely legitimate in human prose.
    "academic_bloat", "transition_formulae", "hedge_stacking", "binary_symmetry",
    # Style peeves, not errors: "nodded his head", "completely empty" are ordinary English.
    "silly_pleonasm",
    # Lexical proxies for a semantic judgment (does the "knowing" clause add anything?): too
    # brittle to force an edit; measured on held-out books at well under defect precision.
    "silly_hollow_knowing",
    # "X the way he always X" is paid off as often as not, by a clause after a comma or dash
    # ("went the way he always went, all at once, off the stool"): a semantic call, so a shape.
    "silly_circular_always",
}
# Line-editing craft preferences ("in order to", passive clusters, prep chains) are taste,
# not errors: always SHAPE.
SHAPE_RULE_PREFIXES = ("craft_",)
# Inside quoted/italic speech only mechanical typos count: clichés, hedges, splices and
# bloat in a character's mouth are characterization, not narrator craft defects.
DIALOGUE_ALLOWED_RULES = {"grammar_doubled_word", "grammar_article_mismatch",
                          # anachronistic clinical register is the tell wherever it is spoken
                          "fiction_therapy_speak"}
# A single high-signal shape repeated in one paragraph is a cluster on its own: two negation
# pivots, or three participial tails, queue the paragraph without two other distinct shapes.
REPEAT_SHAPE_THRESHOLDS = {
    # (staccato "It was not X. It was Y." is excluded: held-out books use it as deliberate voice)
    "fiction_dash_antithesis": 2, "fiction_soft_dash_negation": 2,
    "nf_dash_antithesis": 2, "nf_soft_dash_negation": 2, "fiction_participial_tail": 3,
}
# Closed-class openers are normal English rhythm, especially in first person.
_CLOSED_CLASS_OPENERS = {
    "i", "he", "she", "they", "we", "you", "it", "the", "a", "an", "his", "her", "my", "their",
    "our", "your", "its", "this", "that", "there", "then", "and", "but",
}
_PERSONAL_SUBJECT_OPENERS = {"i", "he", "she", "they", "we", "you", "it"}

_SUBORDINATOR_SPLIT_RE = re.compile(
    r"\b(?:when|whenever|while|if|unless|until|before|after|since|though|although|because|"
    r"where|wherever|what|whatever|who|whoever|whom|whose|which|that)\b",
    re.IGNORECASE,
)
_LEADING_SUBORDINATOR_RE = re.compile(
    r"^[\"'“‘(—–\s]*(?:when|whenever|while|if|unless|until|before|after|since|though|although|"
    r"because|where|wherever|as\s+if|as\s+though|even\s+when|even\s+if|even\s+though)\b",
    re.IGNORECASE,
)
_FINITE_AUX_OR_VERB_RE = re.compile(
    r"\b(?:am|is|are|was|were|has|have|had|do|does|did|can|could|will|would|shall|should|may|might|must|"
    r"went|goes|came|comes|saw|sees|knew|knows|took|takes|gave|gives|made|makes|said|says|told|tells|"
    r"thought|thinks|felt|feels|left|leaves|sat|sits|stood|stands|ran|runs|walked|walks|looked|looks|"
    r"turned|turns|opened|opens|closed|closes|kept|keeps|held|holds|found|finds|brought|brings|began|begins|"
    r"fell|falls|rose|rises|spoke|speaks|wrote|writes|heard|hears|meant|means|met|meets|paid|pays|"
    r"lost|loses|won|wins|built|builds|spent|spends|sent|sends|lent|lends|slept|sleeps|wept|weeps|"
    r"broke|breaks|woke|wakes|chose|chooses|froze|freezes|drove|drives|rode|rides|wore|wears|tore|tears|"
    r"threw|throws|grew|grows|blew|blows|drew|draws|flew|flies|drank|drinks|sank|sinks|rang|rings|"
    r"sang|sings|swam|swims|lay|lies|led|leads|fed|fled|bled|shot|caught|taught|bought|fought|sought|"
    r"struck|hung|clung|swung|dug|put|puts|set|sets|let|lets|cut|cuts|hit|hits|shut|shuts|"
    r"pulled|pulls|pushed|pushes|reached|reaches|stepped|steps|stopped|stops|started|starts|"
    r"waited|waits|watched|watches|moved|moves|dropped|drops|locked|locks|unlocked|unlocks|"
    r"knocked|knocks|nodded|nods|shook|shakes|stared|stares|glanced|glances|poured|pours|pocketed|pockets)\b"
    r"|\b(?:i|you|he|she|it|we|they|that|there|here|what|who)['’](?:m|re|ve|ll|d|s)\b"
    r"|\b[a-z]+n['’]t\b",
    re.IGNORECASE,
)
_NON_VERB_PREV_TOKENS = {
    "a", "an", "the", "my", "his", "her", "their", "our", "your", "its", "this", "that", "these", "those",
    "no", "not", "every", "each", "some", "any", "all", "both", "many", "few", "more", "most",
    "in", "on", "at", "by", "for", "from", "with", "without", "of", "to", "into", "onto", "under", "over",
    "through", "across", "along", "around", "behind", "beside", "between", "beyond", "after", "before",
    "and", "or", "very", "too", "so", "quite", "rather", "half",
}
_ED_NON_VERBS = {
    "red", "bed", "shed", "sled", "wed", "hundred", "wicked", "naked", "sacred", "beloved",
    "ragged", "rugged", "crooked", "jagged", "wretched",
}
_DET_SING_NOUN_3SG_RE = re.compile(
    r"\b(?:the|a|an|this|that|his|her|my|their|our|your|its)\s+[a-z]{3,}(?<!s)\s+([a-z]{4,}s)\b",
    re.IGNORECASE,
)


def _has_matrix_finite_verb(clause: str) -> bool:
    if not clause.strip():
        return False
    if _FINITE_AUX_OR_VERB_RE.search(clause):
        return True
    for m3 in _DET_SING_NOUN_3SG_RE.finditer(clause):
        v = m3.group(1).lower()
        if not v.endswith(("ss", "us", "is", "os")) and v not in STOPWORDS:
            return True
    toks = WORD_RE.findall(clause.lower())
    for idx, tok in enumerate(toks):
        if idx > 0 and tok.endswith("ed") and len(tok) >= 4 and tok not in _ED_NON_VERBS:
            if toks[idx - 1] not in _NON_VERB_PREV_TOKENS:
                return True
    return False


_NOT_QUANTIFIED_SUBJ_RE = re.compile(
    r"^[\"'“‘(\s]*not\s+(?:all|every|everyone|everything|everybody|many|much|one|a\s+single)\b",
    re.IGNORECASE,
)


def _is_anaphoric_fragment(sent: str) -> bool:
    """True when `sent` is a short verbless or subordinate-only syntactic fragment."""
    words = sent.split()
    if not words or len(words) > 14:
        return False
    # In English syntax, 'Not <phrase>.' cannot form an uninverted declarative main clause
    # (*"Not the door opened"), except with quantified subjects ("Not every clerk agreed")
    # or auxiliary inversion ("Not once did he look"). Short 'Not ...' clauses are fragments/anaphora.
    if re.match(r"^[\"'“‘(\s]*not\b", sent, re.IGNORECASE) and not _NOT_QUANTIFIED_SUBJ_RE.match(sent):
        return True
    if _LEADING_SUBORDINATOR_RE.match(sent):
        if "," not in sent:
            return True
        after_comma = sent.split(",", 1)[1]
        return not _has_matrix_finite_verb(after_comma)
    matrix = _SUBORDINATOR_SPLIT_RE.split(sent, maxsplit=1)[0]
    return not _has_matrix_finite_verb(matrix)


_ANAPHORA_QUANT_NEG_OPENERS = {
    "not", "no", "never", "nothing", "nobody", "none", "neither", "nowhere", "every", "each",
}


def _detect_anaphora_runs(
    sent_spans: list[tuple[int, int, str]],
    sent_openers: list[str],
) -> list[tuple[int, int, str]]:
    """Recognise contiguous runs of short fragments/parallel beats sharing an opener ('Not once. Not in a temper...').

    Excludes personal-pronoun narrative marches ('I went in. I sat down...') and full independent
    clauses ('Suddenly the door opened. Suddenly he was there.').
    """
    if len(sent_spans) != len(sent_openers) or len(sent_spans) < 2:
        return []
    runs: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(sent_openers) + 1):
        if i < len(sent_openers) and sent_openers[i] and sent_openers[i] == sent_openers[i - 1]:
            continue
        run_len = i - start
        word = sent_openers[start]
        base = re.sub(r"['’](?:d|s|m|ll|re|ve)$", "", word)
        if (
            word
            and run_len >= 2
            and word not in _PERSONAL_SUBJECT_OPENERS
            and base not in _PERSONAL_SUBJECT_OPENERS
        ):
            run_sents = [sent_spans[k][2] for k in range(start, i)]
            wcs = [len(s.split()) for s in run_sents]
            mean_wc = sum(wcs) / run_len
            frags = sum(1 for s in run_sents if _is_anaphoric_fragment(s))
            needed_frags = 2 if run_len == 2 else math.ceil(run_len * 0.6)
            second_words = {
                toks[1].lower()
                for s in run_sents
                for toks in [WORD_RE.findall(s)]
                if len(toks) >= 2
            }
            shared_two_word_frame = run_len >= 3 and len(second_words) == 1 and max(wcs) <= 12 and mean_wc <= 9.0
            terse_neg_quant_triad = (
                run_len >= 3 and word in _ANAPHORA_QUANT_NEG_OPENERS and max(wcs) <= 10 and mean_wc <= 7.5
            )
            if (max(wcs) <= 14 and mean_wc <= 10.0 and frags >= needed_frags) or shared_two_word_frame or terse_neg_quant_triad:
                runs.append((start, i, word))
        start = i
    return runs


# Dash/antithesis pivots count as one family: an LLM pairs "It wasn't X — it was Y" with
# "— not X, just Y" more often than it repeats one form (staccato voice stays out).
PIVOT_FAMILY = {"fiction_dash_antithesis", "fiction_soft_dash_negation", "nf_dash_antithesis",
                "nf_soft_dash_negation"}
# Plain "not only X but also Y" contrasts are ordinary expository English: they join the family
# count only alongside a dash pivot, never queue a paragraph on their own.
PIVOT_COMPANIONS = {"binary_symmetry", "antithesis_framing"}


def recompute_candidate(pr: dict[str, Any]) -> None:
    """Re-derive has_defect / shape_signal_count / repeated_shape / is_candidate from the
    paragraph's live findings and notes; every site that adds or rules out a finding calls it."""
    live = [f for f in pr.get("findings", []) if not f.get("ruled_voice")]
    shapes = ({f["rule_id"] for f in live if f.get("tier") == "shape" and f.get("category") != "closer"}
              | {n.get("code") for n in pr.get("structural_notes", [])})
    # Every scene ends somewhere, so one closer shape is ordinary; two different closer shapes on
    # the same ending paragraph count as one more signal toward the cluster.
    if len({f["rule_id"] for f in live if f.get("tier") == "shape" and f.get("category") == "closer"}) >= 2:
        shapes.add("closer_cluster")
    pr["has_defect"] = any(f.get("severity") in {"severe", "structural"} for f in live)
    pr["shape_signal_count"] = len(shapes)
    pr["repeated_shape"] = repeated_shape_signal(live)
    pr["is_candidate"] = pr["has_defect"] or len(shapes) >= 3 or pr["repeated_shape"]


def repeated_shape_signal(findings: list[dict[str, Any]]) -> bool:
    """One high-signal shape (or the pivot family) repeated past its threshold (live findings only)."""
    counts = Counter(f["rule_id"] for f in findings if f.get("tier") == "shape" and not f.get("ruled_voice"))
    dash = sum(counts[r] for r in PIVOT_FAMILY)
    if dash >= 1 and dash + sum(counts[r] for r in PIVOT_COMPANIONS) >= 2:
        return True
    if any(f.get("rule_id") == "fiction_thesis_gloss" and f.get("strong") and not f.get("ruled_voice")
           for f in findings):
        return True  # a parse-confirmed moral about an abstraction is the tell itself
    return any(counts[r] >= n for r, n in REPEAT_SHAPE_THRESHOLDS.items())


def apply_tiers(findings: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Drop non-mechanical hits inside dialogue, demote shape rules, tag each finding's tier."""
    spans = dialogue_spans(text)
    # The speech the fidelity gate locks verbatim: a defect inside it is the author's call only.
    locked = dialogue_spans(text, include_unquoted=False)
    kept: list[dict[str, Any]] = []
    for f in findings:
        if spans and f["rule_id"] not in DIALOGUE_ALLOWED_RULES and inside_spans(f["start"], f["end"], spans):
            continue
        if locked and inside_spans(f["start"], f["end"], locked):
            f = {**f, "in_locked_speech": True}
        is_shape_rule = f["rule_id"] in SHAPE_RULE_IDS or f["rule_id"].startswith(SHAPE_RULE_PREFIXES)
        if is_shape_rule and f["severity"] in {"severe", "structural"}:
            f = {**f, "severity": "structural-soft"}
        f["tier"] = "defect" if f["severity"] in {"severe", "structural"} else "shape"
        kept.append(f)
    return kept


def analyze_paragraph(
    para: Paragraph,
    profile: LoadedProfile,
    include_soft: bool = False,
    scene_past: bool | None = None,
) -> dict[str, Any]:
    """Run rule, corpus, and local stylometric checks on a single paragraph.

    `scene_past`: whether the paragraph's scene is past-tense narration (None = unknown)."""
    text = para.text
    findings: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    # 1. Profile + base regex rules (sorted severe -> structural -> soft)
    for rule in profile.rules:
        for m in rule.regex.finditer(text):
            start, end = m.start(), m.end()
            if any(s < end and e > start for s, e in occupied):
                continue
            findings.append({
                "rule_id": rule.id,
                "rule_name": rule.name,
                "category": "ai_tell",
                "severity": rule.severity,
                "kind": "rule",
                "source": rule.source,
                "start": start,
                "end": end,
                "match": m.group(0),
                "message": rule.message,
            })
            occupied.append((start, end))

    # 2. Cliché, tautology, pleonasm, and silly-construction checks
    for hit in detect_cliches_and_silly(text, profile_name=profile.name, include_soft=include_soft):
        start, end = hit["start"], hit["end"]
        if any(s < end and e > start for s, e in occupied):
            continue
        findings.append(hit)
        occupied.append((start, end))

    # 3. Fortified static grammar, usage, and line-editing craft checks
    for hit in detect_grammar_and_craft(text, profile_name=profile.name):
        start, end = hit["start"], hit["end"]
        is_sentence_level = hit["rule_id"] in {"craft_overloaded_sentence", "craft_sticky_sentence"}
        if not is_sentence_level and any(s < end and e > start for s, e in occupied):
            continue
        findings.append(hit)
        if not is_sentence_level:
            occupied.append((start, end))

    # 3b. Modern LLM fiction tells (micro-fraction beats, sensory/abstract zeugma, therapy-speak, gloss)
    for hit in detect_modern_tells(text, profile_name=profile.name, scene_past=scene_past):
        start, end = hit["start"], hit["end"]
        if any(s < end and e > start for s, e in occupied):
            continue
        findings.append(hit)
        occupied.append((start, end))

    # 4. Kobak et al. 2025 excess-vocabulary corpus
    corpus_hits = 0
    if profile.corpus_regex:
        for m in profile.corpus_regex.finditer(text):
            start, end = m.start(), m.end()
            if any(s < end and e > start for s, e in occupied):
                continue
            corpus_hits += 1
            findings.append({
                "rule_id": "kobak_corpus",
                "rule_name": "Corpus (Kobak et al. 2025)",
                "category": "ai_tell",
                "severity": "structural",
                "kind": "corpus",
                "source": "corpus",
                "start": start,
                "end": end,
                "match": m.group(0),
                "message": "Statistically overrepresented in LLM prose. Isolated hits are fine; clusters or cross-chapter echoes are diagnostic.",
            })
            occupied.append((start, end))

    findings = apply_tiers(findings, text)

    # 3. Algorithmic local signals (narration only, recognising deliberate fragment-anaphora runs first)
    speech_spans = dialogue_spans(text)
    structural_notes: list[dict[str, Any]] = []
    sent_spans = split_sentence_spans(text)
    sentences = [s for _, _, s in sent_spans]
    sent_openers: list[str] = []
    for s_start, _s_end, s in sent_spans:
        m_op = re.match(r'^["“‘\']?\s*([A-Za-z][A-Za-z\'’-]*)', s)
        if m_op and not (speech_spans and inside_spans(s_start + m_op.start(1), s_start + m_op.end(1), speech_spans)):
            sent_openers.append(m_op.group(1).lower())
        else:
            sent_openers.append("")
    openers = [w for w in sent_openers if w]

    anaphora_runs = _detect_anaphora_runs(sent_spans, sent_openers)
    anaphora_ranges = {(s, e) for s, e, _ in anaphora_runs}
    anaphora_char_spans = [(sent_spans[s][0], sent_spans[e - 1][1]) for s, e, _ in anaphora_runs]
    if anaphora_char_spans:
        # An anaphoric 'Not once. Not in a temper...' run is rhetorical anaphora, not a binary 'Not X. Y.' tic.
        # Note: fiction_staccato_negation's regex includes the preceding sentence's `[.!?]\s+`, so check span overlap.
        findings = [
            f for f in findings
            if not (
                f["rule_id"] == "fiction_staccato_negation"
                and any(f["start"] < ce and f["end"] > cs for cs, ce in anaphora_char_spans)
            )
        ]

    corpus_hits = sum(1 for f in findings if f["rule_id"] == "kobak_corpus")
    findings.sort(key=lambda f: f["start"])

    sent_lengths = [len(s.split()) for s in sentences if s.split()]
    # For burstiness (RHY), coalesce each contiguous fragment-anaphora run into a single rhetorical unit
    # so deliberate short parallel fragments are not misflagged as monotone sentence rhythm.
    if anaphora_runs:
        rhy_lengths: list[int] = []
        idx_s = 0
        run_map = {s: e for s, e, _ in anaphora_runs}
        while idx_s < len(sentences):
            if idx_s in run_map:
                end_s = run_map[idx_s]
                combined_wc = sum(len(sentences[k].split()) for k in range(idx_s, end_s))
                if combined_wc:
                    rhy_lengths.append(combined_wc)
                idx_s = end_s
            else:
                wc_s = len(sentences[idx_s].split())
                if wc_s:
                    rhy_lengths.append(wc_s)
                idx_s += 1
    else:
        rhy_lengths = sent_lengths

    # Burstiness (flat rhythm)
    burst_min = float(profile.thresholds.get("burstiness_std_dev_min", 3.8))
    sent_std = round(_std_dev(rhy_lengths), 2) if len(rhy_lengths) >= 5 else None
    if sent_std is not None and sent_std < burst_min:
        structural_notes.append({
            "code": "RHY",
            "severity": "soft",
            "label": f"Flat rhythm (σ={sent_std}, {len(rhy_lengths)} sentences)",
            "detail": "Sentence lengths in this paragraph sit in a narrow band; vary short punches with longer turns.",
        })

    # Content-word openers repeated in 2+ consecutive sentences (excluding deliberate fragment anaphora),
    # or closed-class openers (I/He/She/The...) only when 4+ consecutive sentences share them,
    # or a non-closed-class opener repeated 3+ times non-consecutively across the paragraph.
    repeated_consec: list[str] = []
    start_idx = 0
    for i in range(1, len(sent_openers) + 1):
        if i < len(sent_openers) and sent_openers[i] and sent_openers[i] == sent_openers[i - 1]:
            continue
        run = i - start_idx
        word = sent_openers[start_idx] if sent_openers else ""
        if word and (start_idx, i) not in anaphora_ranges:
            base = re.sub(r"['’](?:d|s|m|ll|re|ve)$", "", word)  # she'd / I'm / it's -> pronoun
            needed = 4 if (word in _CLOSED_CLASS_OPENERS or base in _CLOSED_CLASS_OPENERS) else 2
            if run >= needed and word not in repeated_consec:
                repeated_consec.append(word)
        start_idx = i

    anaphora_indices = {k for s, e, _ in anaphora_runs for k in range(s, e)}
    non_anaphora_counts: Counter[str] = Counter(
        w for idx_w, w in enumerate(sent_openers) if w and idx_w not in anaphora_indices
    )
    for word, cnt in non_anaphora_counts.items():
        base = re.sub(r"['’](?:d|s|m|ll|re|ve)$", "", word)
        if (
            cnt >= 3
            and cnt >= math.ceil(len(sentences) * 0.4)
            and word not in _CLOSED_CLASS_OPENERS
            and base not in _CLOSED_CLASS_OPENERS
            and word not in repeated_consec
        ):
            repeated_consec.append(word)

    if repeated_consec:
        structural_notes.append({
            "code": "RPT",
            "severity": "soft",
            "label": f"Repeated opener ({', '.join(repeated_consec[:3])})",
            "detail": "Consecutive or clustered sentences open with the same word.",
        })

    # Participial sentence openers ("Walking down...", "Realizing that...") clustered
    ing_openers = sum(1 for w in openers if len(w) >= 6 and w.endswith("ing"))
    if ing_openers >= 2:
        structural_notes.append({
            "code": "ING",
            "severity": "soft",
            "label": f"Participial opener stack ({ing_openers}x)",
            "detail": "Multiple sentences open with '-ing' participial clauses — a common AI cadence.",
        })

    # Em-dash burst in a single paragraph (narration only)
    em_dashes = sum(
        1 for m in EM_DASH_RE.finditer(text)
        if not (speech_spans and inside_spans(m.start(), m.end(), speech_spans))
    )
    if em_dashes >= 3 and (em_dashes / max(para.word_count, 1) * 1000) >= 25:
        structural_notes.append({
            "code": "DSH",
            "severity": "soft",
            "label": f"Em-dash cluster ({em_dashes} in {para.word_count}w)",
            "detail": "Heavy em-dash concentration in one paragraph.",
        })

    # Tricolon / rule-of-three count (narration only)
    tricolons = [
        m.group(0) for m in TRICOLON_RE.finditer(text)
        if not (speech_spans and inside_spans(m.start(), m.end(), speech_spans))
    ]
    if len(tricolons) >= 2:
        structural_notes.append({
            "code": "TRI",
            "severity": "soft",
            "label": f"Tricolon cluster ({len(tricolons)} rule-of-three beats)",
            "detail": f"Multiple 3-beat rhythmic lists in one paragraph (e.g. '{tricolons[0][:50]}').",
        })

    # Antithesis count (for manuscript-wide rate + local alert)
    antithesis_hits = len(ANTITHESIS_BROAD_RE.findall(text))

    # Non-fiction abstract nominalization saturation
    nom_ratio = 0.0
    if profile.name in {"nonfiction", "hybrid"} and para.word_count >= 45:
        noms = [
            m.group(0).lower()
            for m in NOMINALIZATION_RE.finditer(text)
            if m.group(0).lower() not in NOMINALIZATION_ALLOWLIST
        ]
        nom_ratio = round(len(noms) / max(para.word_count, 1), 3)
        nom_warn = float(profile.thresholds.get("nominalization_ratio_warn", 0.085))
        if nom_ratio >= nom_warn and len(noms) >= 5:
            structural_notes.append({
                "code": "NOM",
                "severity": "soft",
                "label": f"Abstract nominalization density ({round(nom_ratio * 100, 1)}%)",
                "detail": "Heavy stack of abstract -tion/-ment/-ity nouns; swap in concrete actors and active verbs.",
            })

    # Counts
    severe_n = sum(1 for f in findings if f["severity"] == "severe")
    structural_n = sum(1 for f in findings if f["severity"] == "structural")
    soft_n = sum(1 for f in findings if f["severity"] == "structural-soft")
    cliche_n = sum(1 for f in findings if f.get("category") == "cliche")
    silly_n = sum(1 for f in findings if f.get("category") == "silly")
    grammar_n = sum(1 for f in findings if f.get("category") == "grammar")
    ai_tell_n = sum(1 for f in findings if f.get("category", "ai_tell") == "ai_tell")

    # Transparent Edit Priority Score (0-100); echo boosts added at manuscript level.
    # Defects drive the score; shapes add a little so clusters still rise in the queue.
    score = (
        severe_n * 24
        + structural_n * 12
        + min(soft_n, 4) * 4
        + min(len(structural_notes), 3) * 4
        + (3 * (corpus_hits - 1) if corpus_hits >= 2 else 0)
    )
    score = min(100, score)
    shape_signals = {f["rule_id"] for f in findings if f["tier"] == "shape"} | {n["code"] for n in structural_notes}
    repeated_shape = repeated_shape_signal(findings)

    return {
        "paragraph_id": para.id,
        "chapter_id": para.chapter_id,
        "scene_id": para.scene_id,
        "file_path": para.file_path,
        "line_start": para.line_start,
        "line_end": para.line_end,
        "char_start": para.char_start,
        "char_end": para.char_end,
        "word_count": para.word_count,
        "content_hash": para.content_hash,
        "is_dialogue_heavy": para.is_dialogue_heavy,
        "findings": findings,
        "structural_notes": structural_notes,
        "metrics": {
            "severe": severe_n,
            "structural": structural_n,
            "structural_soft": soft_n,
            "ai_tells": ai_tell_n,
            "cliches": cliche_n,
            "silly": silly_n,
            "grammar_craft": grammar_n,
            "chapter_closers": 0,
            "corpus_hits": corpus_hits,
            "em_dashes": em_dashes,
            "tricolons": len(tricolons),
            "antithesis": antithesis_hits,
            "sentence_count": len(sent_lengths),
            "sentence_std_dev": sent_std,
            "nominalization_ratio": nom_ratio,
        },
        "echo_hits": [],
        "priority_score": score,
        # A paragraph enters the LLM queue as a CANDIDATE only for an objective defect or a
        # cluster of 3+ distinct shape signals, or one high-signal shape repeated (two negation
        # pivots); a single shape never does.
        "has_defect": (severe_n + structural_n) > 0,
        "shape_signal_count": len(shape_signals),
        "repeated_shape": repeated_shape,
        "is_candidate": (severe_n + structural_n) > 0 or len(shape_signals) >= 3 or repeated_shape,
    }


def _detect_cross_chapter_echoes(
    manuscript: Manuscript,
    profile: LoadedProfile,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    """Detect repeated phrases (3-4 grams) and pet/corpus words echoed across chapters.

    Returns (phrase_echoes, word_echoes, para_id -> list of echoed labels).
    """
    num_chapters = len(manuscript.chapters)
    min_chapters = min(int(profile.thresholds.get("echo_min_chapters", 3)), max(num_chapters, 1))
    if num_chapters <= 2:
        min_chapters = max(num_chapters, 1)
    min_count = int(profile.thresholds.get("echo_min_count", 4))
    if num_chapters == 1:
        min_count = max(3, min_count - 1)

    ngram_chapters: dict[str, set[str]] = defaultdict(set)
    ngram_counts: Counter[str] = Counter()
    ngram_paras: dict[str, list[str]] = defaultdict(list)

    word_chapters: dict[str, set[str]] = defaultdict(set)
    word_counts: Counter[str] = Counter()
    word_paras: dict[str, list[str]] = defaultdict(list)

    # Track capitalized-only words to avoid flagging character/place proper nouns as pet words
    word_lower_seen: set[str] = set()

    for ch in manuscript.chapters:
        for para in ch.paragraphs:
            raw_tokens = WORD_RE.findall(para.text)
            tokens: list[str] = []
            for idx, tok in enumerate(raw_tokens):
                low = tok.lower()
                if tok.islower() or idx > 0 and not tok[0].isupper():
                    word_lower_seen.add(low)
                tokens.append(low)

            # Pet/corpus words (skip dialogue-neutral stopwords)
            seen_words_in_para: set[str] = set()
            for tok in tokens:
                if len(tok) < 5 or tok in STOPWORDS:
                    continue
                is_tracked = (tok in LLM_PET_WORDS) or (tok in profile.corpus_words)
                if is_tracked:
                    word_counts[tok] += 1
                    word_chapters[tok].add(ch.id)
                    if tok not in seen_words_in_para:
                        word_paras[tok].append(para.id)
                        seen_words_in_para.add(tok)

            # 3-grams, 4-grams, and 5-grams with at least 2 meaningful content tokens
            seen_ngrams_in_para: set[str] = set()
            for n in (3, 4, 5):
                for i in range(len(tokens) - n + 1):
                    gram = tokens[i : i + n]
                    # Trim leading/trailing pure function words if n >= 4? Keep exact spans that start or end meaningfully
                    if gram[0] in FUNCTION_STOPWORDS and gram[-1] in FUNCTION_STOPWORDS:
                        continue
                    content_tokens = [w for w in gram if w not in FUNCTION_STOPWORDS and len(w) >= 3]
                    if len(content_tokens) < 2:
                        continue
                    phrase = " ".join(gram)
                    if ORDINARY_IDIOM_RE.match(phrase):
                        continue
                    ngram_counts[phrase] += 1
                    ngram_chapters[phrase].add(ch.id)
                    if phrase not in seen_ngrams_in_para:
                        ngram_paras[phrase].append(para.id)
                        seen_ngrams_in_para.add(phrase)

    total_words = max(manuscript.word_count, 1)

    # Filter phrase echoes (suppress 3-grams fully contained in a higher/equal-count 4-gram)
    raw_phrases = [
        {
            "phrase": phrase,
            "count": count,
            "chapter_count": len(ngram_chapters[phrase]),
            "chapters": sorted(ngram_chapters[phrase]),
            "rate_per_10k": round(count / total_words * 10000, 2),
            "sample_paragraphs": ngram_paras[phrase][:8],
        }
        for phrase, count in ngram_counts.items()
        if count >= min_count and len(ngram_chapters[phrase]) >= min_chapters
    ]
    raw_phrases.sort(key=lambda r: (-r["chapter_count"], -r["count"], -len(r["phrase"])))

    kept_phrases: list[dict[str, Any]] = []
    for item in raw_phrases:
        if any(
            item["phrase"] in longer["phrase"] and longer["count"] >= item["count"] - 1
            for longer in kept_phrases
            if len(longer["phrase"]) > len(item["phrase"])
        ):
            continue
        kept_phrases.append(item)
        if len(kept_phrases) >= 40:
            break

    # Filter pet/corpus word echoes
    word_echoes: list[dict[str, Any]] = []
    for word, count in word_counts.items():
        if word not in word_lower_seen:
            continue  # proper noun
        ch_n = len(word_chapters[word])
        rate_10k = round(count / total_words * 10000, 2)
        if count >= min_count and ch_n >= min_chapters and rate_10k >= 1.5:
            word_echoes.append({
                "word": word,
                "count": count,
                "chapter_count": ch_n,
                "chapters": sorted(word_chapters[word]),
                "rate_per_10k": rate_10k,
                "in_kobak_corpus": word in profile.corpus_words,
                "in_pet_words": word in LLM_PET_WORDS,
                "sample_paragraphs": word_paras[word][:8],
            })
    word_echoes.sort(key=lambda r: (-r["chapter_count"], -r["count"]))
    word_echoes = word_echoes[:40]

    # Map back to paragraphs so high-echo paragraphs get boosted in priority
    para_echo_map: dict[str, list[str]] = defaultdict(list)
    for item in kept_phrases[:25]:
        for pid in ngram_paras[item["phrase"]]:
            para_echo_map[pid].append(f"phrase '{item['phrase']}' ({item['count']}x/{item['chapter_count']}ch)")
    for item in word_echoes[:20]:
        for pid in word_paras[item["word"]]:
            para_echo_map[pid].append(f"pet-word '{item['word']}' ({item['count']}x/{item['chapter_count']}ch)")

    return kept_phrases, word_echoes, dict(para_echo_map)


def _analyze_dialogue_and_voices(manuscript: Manuscript, profile: LoadedProfile) -> dict[str, Any]:
    """Analyze dialogue tag habits and speaker-attributed voice distinctiveness."""
    total_tags = 0
    adverb_tags = 0
    tag_verbs: Counter[str] = Counter()
    speaker_sent_lens: dict[str, list[int]] = defaultdict(list)
    speaker_vocab: dict[str, Counter[str]] = defaultdict(Counter)
    dialogue_words = 0.0

    for para in manuscript.paragraphs:
        dialogue_words += para.word_count * estimate_dialogue_ratio(para.text)
        quotes = DIALOGUE_SPAN_RE.findall(para.text)

        for m in DIALOGUE_TAG_RE.finditer(para.text):
            total_tags += 1
            tag_verbs[m.group(1).lower()] += 1
            if m.group(2):
                adverb_tags += 1

        # Best-effort speaker attribution for voice homogenization check
        if quotes:
            speaker = None
            m_after = SPEAKER_TAG_AFTER_RE.search(para.text)
            m_before = SPEAKER_TAG_BEFORE_RE.search(para.text)
            if m_after:
                speaker = m_after.group(1)
            elif m_before:
                speaker = m_before.group(1)
            if speaker and speaker.lower() not in {"he", "she", "they", "the", "it", "but", "and"}:
                for q in quotes:
                    q_sents = split_sentences(q)
                    for qs in q_sents:
                        speaker_sent_lens[speaker].append(len(qs.split()))
                    for w in WORD_RE.findall(q.lower()):
                        if w not in STOPWORDS and len(w) >= 3:
                            speaker_vocab[speaker][w] += 1

    adverb_ratio = round(adverb_tags / total_tags, 3) if total_tags else 0.0
    speaker_profiles: list[dict[str, Any]] = []
    for spk, lens in sorted(speaker_sent_lens.items(), key=lambda kv: -len(kv[1])):
        if len(lens) < 5:
            continue
        mean_l = round(sum(lens) / len(lens), 1)
        std_l = round(_std_dev(lens), 1)
        vocab = speaker_vocab[spk]
        total_v = sum(vocab.values())
        ttr = round(len(vocab) / max(total_v, 1), 2)
        speaker_profiles.append({
            "speaker": spk,
            "dialogue_sentences": len(lens),
            "mean_sentence_words": mean_l,
            "std_dev": std_l,
            "lexical_diversity": ttr,
        })

    voice_homogenization_flag = False
    if len(speaker_profiles) >= 3:
        means = [sp["mean_sentence_words"] for sp in speaker_profiles[:6]]
        if _std_dev(means) < 1.6:
            voice_homogenization_flag = True

    return {
        "dialogue_word_ratio": round(dialogue_words / max(manuscript.word_count, 1), 3),
        "dialogue_tags_total": total_tags,
        "adverb_tags_total": adverb_tags,
        "adverb_tag_ratio": adverb_ratio,
        "adverb_tag_warning": total_tags >= 10 and adverb_ratio >= float(profile.thresholds.get("adverb_tag_ratio_warn", 0.20)),
        "top_tag_verbs": tag_verbs.most_common(6),
        "speaker_profiles": speaker_profiles[:8],
        "voice_homogenization_warning": voice_homogenization_flag,
    }


def _analyze_chapter_arc_patterns(manuscript: Manuscript) -> list[dict[str, Any]]:
    """Detect repetitive chapter opening/closing structural templates across a novel."""
    if len(manuscript.chapters) < 3:
        return []

    short_punchy_endings = 0
    question_endings = 0
    weather_or_time_openings = 0
    opening_re = re.compile(
        r"\b(morning|evening|rain|snow|wind|sunlight|moonlight|fog|mist|dawn|dusk|autumn|winter|summer|spring|shadows?)\b",
        re.IGNORECASE,
    )

    for ch in manuscript.chapters:
        paras = ch.paragraphs
        if not paras:
            continue
        first_sent = (split_sentences(paras[0].text) or [""])[0]
        if opening_re.search(first_sent):
            weather_or_time_openings += 1

        last_para = paras[-1].text.strip()
        last_sents = split_sentences(last_para)
        if last_sents:
            last_s = last_sents[-1]
            if len(last_s.split()) <= 10 and len(last_sents) == 1:
                short_punchy_endings += 1
            if last_s.rstrip('"\'”’').endswith("?"):
                question_endings += 1

    notes: list[dict[str, Any]] = []
    n_ch = len(manuscript.chapters)
    if short_punchy_endings >= max(3, int(n_ch * 0.5)):
        notes.append({
            "signal": "repetitive_chapter_closers",
            "detail": f"{short_punchy_endings}/{n_ch} chapters end on a standalone short one-sentence punchline — a classic LLM chapter-ending habit.",
        })
    if weather_or_time_openings >= max(3, int(n_ch * 0.5)):
        notes.append({
            "signal": "repetitive_chapter_openers",
            "detail": f"{weather_or_time_openings}/{n_ch} chapters open with weather/time-of-day scene-setting.",
        })
    if question_endings >= max(3, int(n_ch * 0.4)):
        notes.append({
            "signal": "rhetorical_chapter_closers",
            "detail": f"{question_endings}/{n_ch} chapters end on a rhetorical question.",
        })
    return notes


def _rolling_scene_burstiness(scene: Scene, threshold: float) -> tuple[bool, float | None]:
    """Detect monotone cadence across a 10-sentence rolling window in a scene."""
    all_lens: list[int] = []
    for p in scene.paragraphs:
        if p.is_dialogue_heavy:
            continue
        for s in split_sentences(p.text):
            wc = len(s.split())
            if wc > 0:
                all_lens.append(wc)
    if len(all_lens) < 10:
        return False, None
    min_std = min(_std_dev(all_lens[i : i + 10]) for i in range(len(all_lens) - 9))
    min_std = round(min_std, 2)
    return min_std < threshold, min_std


def _compute_rare_doc_lemmas(manuscript: Manuscript) -> set[str]:
    """Find genuinely rare, distinctive content lemmas (2..8 occurrences book-wide) for motif checks."""
    counts: Counter[str] = Counter()
    for p in manuscript.paragraphs:
        for tok in WORD_RE.findall(p.text):
            if len(tok) < 6 or tok[0].isupper() or tok.lower().endswith("ly"):
                continue
            low = tok.lower()
            if low in STOPWORDS:
                continue
            lem = lemma(low)
            if len(lem) >= 5 and lem not in STOPWORDS:
                counts[lem] += 1
    max_occ = max(4, min(10, manuscript.word_count // 8000 + 3))
    return {lem for lem, cnt in counts.items() if 2 <= cnt <= max_occ}


def _detect_voice_outliers(manuscript: Manuscript) -> dict[str, Any]:
    """Compare each scene (>=250w) against the BOOK'S OWN median voice fingerprint.

    Catches unedited LLM-generated scenes dropped into a human manuscript (e.g. a
    scene where contraction rate suddenly drops >65% below the book's own median,
    or sentence-length variance collapses far below neighboring scenes).
    """
    scene_stats: list[dict[str, Any]] = []
    for sc in manuscript.scenes:
        wc = sc.word_count
        if wc < 250:
            continue
        full_txt = "\n".join(p.text for p in sc.paragraphs)
        contr = len(CONTRACTION_RE.findall(full_txt))
        contr_rate = round(contr / wc * 1000, 1)
        sent_lens = [len(s.split()) for p in sc.paragraphs for s in split_sentences(p.text) if s.split()]
        s_std = round(_std_dev(sent_lens), 2) if len(sent_lens) >= 5 else 0.0
        scene_stats.append({
            "scene_id": sc.id,
            "chapter_id": sc.chapter_id,
            "word_count": wc,
            "contraction_per_1000w": contr_rate,
            "sentence_std_dev": s_std,
        })

    if len(scene_stats) < 5:
        return {"median_contraction_per_1000w": None, "median_sentence_std_dev": None, "outliers": []}

    med_contr = round(statistics.median(s["contraction_per_1000w"] for s in scene_stats), 1)
    stds = [s["sentence_std_dev"] for s in scene_stats if s["sentence_std_dev"] > 0]
    med_std = round(statistics.median(stds), 2) if stds else 0.0

    outliers: list[dict[str, Any]] = []
    for s in scene_stats:
        reasons: list[str] = []
        if med_contr >= 10.0 and s["contraction_per_1000w"] <= med_contr * 0.32:
            reasons.append(
                f"contraction rate dropped to {s['contraction_per_1000w']}/1k (book median {med_contr}/1k)"
            )
        if med_std >= 5.0 and 0 < s["sentence_std_dev"] <= med_std * 0.48:
            reasons.append(
                f"sentence-length σ collapsed to {s['sentence_std_dev']} (book median {med_std})"
            )
        if reasons:
            outliers.append({
                "scene_id": s["scene_id"],
                "chapter_id": s["chapter_id"],
                "word_count": s["word_count"],
                "reasons": reasons,
            })

    return {
        "median_contraction_per_1000w": med_contr,
        "median_sentence_std_dev": med_std,
        "scenes_evaluated": len(scene_stats),
        "outliers": outliers,
    }


def analyze_manuscript(
    manuscript: Manuscript,
    profile: LoadedProfile,
    include_soft: bool = False,
) -> dict[str, Any]:
    """Full manuscript-scale static forensics report."""
    para_results: dict[str, dict[str, Any]] = {}
    from .modern_tells import scene_is_past

    past_by_scene = {sc.id: scene_is_past([p.text for p in sc.paragraphs])
                     for ch in manuscript.chapters for sc in ch.scenes}
    for para in manuscript.paragraphs:
        para_results[para.id] = analyze_paragraph(para, profile, include_soft=include_soft,
                                                  scene_past=past_by_scene.get(para.scene_id))

    # Book-relative voice outliers (one shape signal, never a defect)
    from .stylometry import apply_outliers

    apply_outliers(para_results, {p.id: p.text for p in manuscript.paragraphs})

    # Cross-chapter echoes
    phrase_echoes, word_echoes, para_echo_map = _detect_cross_chapter_echoes(manuscript, profile)
    for pid, labels in para_echo_map.items():
        if pid in para_results:
            para_results[pid]["echo_hits"] = labels[:6]
            para_results[pid]["priority_score"] = min(
                100, para_results[pid]["priority_score"] + min(18, len(labels) * 6)
            )

    # Rare motif lemmas for zero-noise chapter bookend detection
    rare_doc_lemmas = _compute_rare_doc_lemmas(manuscript)

    # Machine-like chapter & scene ending ("too clean closer") analysis
    chapters_with_closer_flags = 0
    for ch in manuscript.chapters:
        ch_paras = ch.paragraphs
        if not ch_paras:
            continue
        first_text = ch_paras[0].text
        chapter_flagged = False
        for sc_idx, sc in enumerate(ch.scenes):
            if not sc.paragraphs:
                continue
            last_p = sc.paragraphs[-1]
            is_ch_end = sc_idx == len(ch.scenes) - 1
            closer_hits = detect_chapter_ending_smells(
                last_p.text,
                first_para_text=first_text if is_ch_end else "",
                is_chapter_end=is_ch_end,
                rare_doc_lemmas=rare_doc_lemmas if is_ch_end else None,
            )
            if not closer_hits:
                continue
            pr = para_results[last_p.id]
            added_here = 0
            for h in closer_hits:
                h = dict(h)
                h["tier"] = "defect" if h["severity"] in {"severe", "structural"} else "shape"
                pr["findings"].append(h)
                added_here += 1
                if h["severity"] == "severe":
                    pr["metrics"]["severe"] += 1
                elif h["severity"] == "structural":
                    pr["metrics"]["structural"] += 1
                else:
                    pr["metrics"]["structural_soft"] += 1
            if added_here:
                pr["findings"].sort(key=lambda f: f["start"])
                pr["metrics"]["chapter_closers"] += added_here
                pr["is_chapter_ending"] = is_ch_end
                defects_here = sum(1 for h in closer_hits if h["severity"] in {"severe", "structural"})
                pr["priority_score"] = min(
                    100, pr["priority_score"] + defects_here * (18 if is_ch_end else 12) + (added_here - defects_here) * 4
                )
                recompute_candidate(pr)  # closer shapes count toward the 3-shape cluster too
                if is_ch_end:
                    chapter_flagged = True
        if chapter_flagged:
            chapters_with_closer_flags += 1

    # Scene-wide repeated-opener tic: anaphora exempts a local rhetorical run inside one paragraph,
    # but if the same non-closed-class opener recurs across 3+ paragraphs of a scene (either via
    # repeated anaphora devices or repeated paragraph openers), surface RPT on those paragraphs.
    for ch in manuscript.chapters:
        for sc in ch.scenes:
            anaphora_by_word: dict[str, list[str]] = defaultdict(list)
            first_opener_by_word: dict[str, list[str]] = defaultdict(list)
            non_diag_paras = 0
            for p in sc.paragraphs:
                sp = split_sentence_spans(p.text)
                s_ops = []
                for _, _, s_txt in sp:
                    m_op = re.match(r'^["“‘\']?\s*([A-Za-z][A-Za-z\'’-]*)', s_txt)
                    s_ops.append(m_op.group(1).lower() if m_op else "")
                for _, _, a_word in _detect_anaphora_runs(sp, s_ops):
                    if p.id not in anaphora_by_word[a_word]:
                        anaphora_by_word[a_word].append(p.id)
                if not p.is_dialogue_heavy:
                    non_diag_paras += 1
                    first_w = next((w for w in s_ops if w), "")
                    if first_w:
                        base_w = re.sub(r"['’](?:d|s|m|ll|re|ve)$", "", first_w)
                        if first_w not in _CLOSED_CLASS_OPENERS and base_w not in _CLOSED_CLASS_OPENERS:
                            first_opener_by_word[first_w].append(p.id)

            scene_tic_pids: dict[str, list[str]] = defaultdict(list)
            for w, pids in anaphora_by_word.items():
                if len(pids) >= 3:
                    for pid in pids:
                        scene_tic_pids[pid].append(w)
            for w, pids in first_opener_by_word.items():
                if len(pids) >= 4 or (len(pids) >= 3 and len(pids) >= math.ceil(max(non_diag_paras, 1) * 0.4)):
                    for pid in pids:
                        if w not in scene_tic_pids[pid]:
                            scene_tic_pids[pid].append(w)

            for pid, tic_words in scene_tic_pids.items():
                pr = para_results.get(pid)
                if not pr or any(n["code"] == "RPT" for n in pr["structural_notes"]):
                    continue
                if len(pr["structural_notes"]) < 3:
                    pr["priority_score"] = min(100, pr["priority_score"] + 4)
                pr["structural_notes"].append({
                    "code": "RPT",
                    "severity": "soft",
                    "label": f"Repeated opener across scene ({', '.join(tic_words[:3])})",
                    "detail": "The same opener recurs across multiple paragraphs in this scene.",
                })
                recompute_candidate(pr)

    # Aggregate scene & chapter metrics
    burst_min = float(profile.thresholds.get("burstiness_std_dev_min", 3.8))
    para_cv_thresh = float(profile.thresholds.get("paragraph_uniformity_cv", 0.30))

    chapter_summaries: list[dict[str, Any]] = []
    scene_summaries: list[dict[str, Any]] = []

    total_severe = 0
    total_structural = 0
    total_soft = 0
    total_corpus = 0
    total_em_dashes = 0
    total_tricolons = 0
    total_antithesis = 0
    total_rhy = 0
    total_rpt = 0

    for ch in manuscript.chapters:
        ch_severe = ch_struct = ch_soft = ch_corpus = 0
        ch_em = ch_tri = ch_anti = 0
        ch_scores: list[int] = []

        for sc in ch.scenes:
            sc_paras = [para_results[p.id] for p in sc.paragraphs]
            sc_severe = sum(r["metrics"]["severe"] for r in sc_paras)
            sc_struct = sum(r["metrics"]["structural"] for r in sc_paras)
            sc_soft = sum(r["metrics"]["structural_soft"] for r in sc_paras)
            sc_corpus = sum(r["metrics"]["corpus_hits"] for r in sc_paras)
            sc_em = sum(r["metrics"]["em_dashes"] for r in sc_paras)
            sc_tri = sum(r["metrics"]["tricolons"] for r in sc_paras)
            sc_anti = sum(r["metrics"]["antithesis"] for r in sc_paras)
            sc_lexical = sc_severe + sc_struct
            sc_density = round(sc_lexical / max(sc.word_count, 1) * 1000, 1)

            roll_flat, roll_min_std = _rolling_scene_burstiness(sc, burst_min)

            # Scene priority score: weighted blend of peak paragraph pain + scene density + rhythm
            p_scores = sorted((r["priority_score"] for r in sc_paras), reverse=True)
            top3_avg = sum(p_scores[:3]) / max(len(p_scores[:3]), 1)
            flagged_ratio = sum(1 for s in p_scores if s >= 12) / max(len(p_scores), 1)
            sc_priority = min(
                100,
                round(top3_avg * 0.65 + min(30, sc_density * 2.5) + flagged_ratio * 15 + (8 if roll_flat else 0)),
            )

            scene_summaries.append({
                "scene_id": sc.id,
                "chapter_id": ch.id,
                "chapter_title": ch.title,
                "scene_title": sc.title,
                "file_path": sc.file_path,
                "word_count": sc.word_count,
                "paragraph_count": len(sc.paragraphs),
                "paragraph_ids": [p.id for p in sc.paragraphs],
                "severe": sc_severe,
                "structural": sc_struct,
                "structural_soft": sc_soft,
                "corpus_hits": sc_corpus,
                "lexical_density": sc_density,
                "rolling_flat_rhythm": roll_flat,
                "rolling_min_std_dev": roll_min_std,
                "flagged_paragraphs": sum(1 for r in sc_paras if r["priority_score"] >= 12),
                "priority_score": sc_priority,
            })

            ch_severe += sc_severe
            ch_struct += sc_struct
            ch_soft += sc_soft
            ch_corpus += sc_corpus
            ch_em += sc_em
            ch_tri += sc_tri
            ch_anti += sc_anti
            ch_scores.extend(p_scores)

        # Chapter paragraph-length uniformity (non-dialogue prose)
        narration_lens = [p.word_count for p in ch.paragraphs if not p.is_dialogue_heavy and p.word_count >= 12]
        ch_para_cv = None
        ch_para_uniform = False
        if len(narration_lens) >= 5:
            mean_len = sum(narration_lens) / len(narration_lens)
            if mean_len >= 25:
                ch_para_cv = round(_std_dev(narration_lens) / mean_len, 2)
                ch_para_uniform = ch_para_cv < para_cv_thresh

        ch_lexical = ch_severe + ch_struct
        ch_density = round(ch_lexical / max(ch.word_count, 1) * 1000, 1)
        chapter_summaries.append({
            "chapter_id": ch.id,
            "index": ch.index,
            "title": ch.title,
            "file_path": ch.file_path,
            "word_count": ch.word_count,
            "scene_count": len(ch.scenes),
            "paragraph_count": len(ch.paragraphs),
            "severe": ch_severe,
            "structural": ch_struct,
            "structural_soft": ch_soft,
            "corpus_hits": ch_corpus,
            "lexical_density": ch_density,
            "density_label": _density_label(ch_density, profile),
            "em_dash_per_1000w": round(ch_em / max(ch.word_count, 1) * 1000, 1),
            "antithesis_per_1000w": round(ch_anti / max(ch.word_count, 1) * 1000, 2),
            "tricolon_per_1000w": round(ch_tri / max(ch.word_count, 1) * 1000, 2),
            "paragraph_uniformity": ch_para_uniform,
            "paragraph_cv": ch_para_cv,
            "max_priority": max(ch_scores) if ch_scores else 0,
            "mean_priority": round(sum(ch_scores) / max(len(ch_scores), 1), 1),
        })

        total_severe += ch_severe
        total_structural += ch_struct
        total_soft += ch_soft
        total_corpus += ch_corpus
        total_em_dashes += ch_em
        total_tricolons += ch_tri
        total_antithesis += ch_anti

    for r in para_results.values():
        for note in r["structural_notes"]:
            if note["code"] == "RHY":
                total_rhy += 1
            elif note["code"] == "RPT":
                total_rpt += 1

    # Manuscript-level rates & macro alerts
    total_words = manuscript.word_count
    total_lexical = total_severe + total_structural
    density = round(total_lexical / max(total_words, 1) * 1000, 1)
    em_rate = round(total_em_dashes / max(total_words, 1) * 1000, 1)
    anti_rate = round(total_antithesis / max(total_words, 1) * 1000, 2)
    tri_rate = round(total_tricolons / max(total_words, 1) * 1000, 2)

    all_narration_lens = [p.word_count for p in manuscript.paragraphs if not p.is_dialogue_heavy and p.word_count >= 12]
    doc_para_cv = None
    doc_para_uniform = False
    if len(all_narration_lens) >= 6:
        m_len = sum(all_narration_lens) / len(all_narration_lens)
        if m_len >= 25:
            doc_para_cv = round(_std_dev(all_narration_lens) / m_len, 2)
            doc_para_uniform = doc_para_cv < para_cv_thresh

    macro_warnings: list[dict[str, str]] = []
    if em_rate >= float(profile.thresholds.get("em_dash_per_1000w_warn", 13.0)) and total_em_dashes >= 8:
        macro_warnings.append({
            "signal": "em_dash_overuse",
            "detail": f"Em-dash rate is {em_rate}/1000w ({total_em_dashes} total) — above the {profile.thresholds['em_dash_per_1000w_warn']}/1000w baseline.",
        })
    if anti_rate >= float(profile.thresholds.get("antithesis_per_1000w_warn", 1.8)) and total_antithesis >= 4:
        macro_warnings.append({
            "signal": "antithesis_addiction",
            "detail": f"Negation-pivot/antithesis rate is {anti_rate}/1000w ({total_antithesis} total: 'not X, but Y' / 'wasn't X—it was Y').",
        })
    if tri_rate >= float(profile.thresholds.get("tricolon_per_1000w_warn", 2.5)) and total_tricolons >= 5:
        macro_warnings.append({
            "signal": "tricolon_saturation",
            "detail": f"Rule-of-three list/clause rate is {tri_rate}/1000w ({total_tricolons} total).",
        })
    if doc_para_uniform:
        macro_warnings.append({
            "signal": "paragraph_uniformity",
            "detail": f"Prose paragraph lengths are unusually uniform (CV={doc_para_cv} < {para_cv_thresh}).",
        })
    macro_warnings.extend(_analyze_chapter_arc_patterns(manuscript))
    if len(manuscript.chapters) >= 3 and chapters_with_closer_flags >= max(3, int(len(manuscript.chapters) * 0.4)):
        macro_warnings.append({
            "signal": "machine_like_chapter_endings",
            "detail": (
                f"{chapters_with_closer_flags}/{len(manuscript.chapters)} chapters end on a 'too clean' "
                "closer (mic-drop line, foreshadowing wink, thesis wrap, binary button, or stock fade-out)."
            ),
        })

    voice_outliers = _detect_voice_outliers(manuscript)
    outlier_scene_ids = {o["scene_id"] for o in voice_outliers.get("outliers", [])}
    for sc_sum in scene_summaries:
        if sc_sum["scene_id"] in outlier_scene_ids:
            sc_sum["voice_outlier"] = True
            sc_sum["priority_score"] = min(100, sc_sum["priority_score"] + 15)
    if voice_outliers.get("outliers"):
        sample_ids = ", ".join(o["scene_id"] for o in voice_outliers["outliers"][:5])
        macro_warnings.append({
            "signal": "voice_outlier_scenes",
            "detail": (
                f"{len(voice_outliers['outliers'])} scene(s) deviate sharply from this book's own median voice "
                f"(contraction/rhythm drop: {sample_ids})."
            ),
        })

    dialogue_report = _analyze_dialogue_and_voices(manuscript, profile)
    if dialogue_report["adverb_tag_warning"]:
        macro_warnings.append({
            "signal": "adverbial_dialogue_tags",
            "detail": f"{dialogue_report['adverb_tags_total']}/{dialogue_report['dialogue_tags_total']} dialogue tags use '-ly' adverbs ({round(dialogue_report['adverb_tag_ratio']*100, 1)}%).",
        })
    if dialogue_report["voice_homogenization_warning"]:
        macro_warnings.append({
            "signal": "character_voice_homogenization",
            "detail": "Major speakers have nearly identical average sentence lengths in dialogue — inspect character voice differentiation.",
        })

    # Top rule frequency table
    rule_counts: Counter[str] = Counter()
    for r in para_results.values():
        for f in r["findings"]:
            rule_counts[f"{f['rule_name']} [{f['severity']}]"] += 1

    flagged_para_count = sum(1 for r in para_results.values() if r["priority_score"] >= 12)
    total_ai_tells = sum(r["metrics"]["ai_tells"] for r in para_results.values())
    total_cliches = sum(r["metrics"]["cliches"] for r in para_results.values())
    total_silly = sum(r["metrics"]["silly"] for r in para_results.values())
    total_grammar = sum(r["metrics"]["grammar_craft"] for r in para_results.values())
    total_closers = sum(r["metrics"]["chapter_closers"] for r in para_results.values())

    return {
        "profile": profile.name,
        "root_path": manuscript.root_path,
        "files": manuscript.files,
        "summary": {
            "word_count": total_words,
            "chapter_count": len(manuscript.chapters),
            "scene_count": len(scene_summaries),
            "paragraph_count": len(para_results),
            "flagged_paragraphs": flagged_para_count,
            "clean_paragraphs": len(para_results) - flagged_para_count,
            "severe": total_severe,
            "structural": total_structural,
            "structural_soft": total_soft,
            "ai_tells": total_ai_tells,
            "cliches": total_cliches,
            "silly_constructions": total_silly,
            "grammar_craft": total_grammar,
            "chapter_ending_flags": total_closers,
            "chapters_with_clean_closers": chapters_with_closer_flags,
            "corpus_hits": total_corpus,
            "lexical_density": density,
            "density_label": _density_label(density, profile),
            "em_dash_per_1000w": em_rate,
            "antithesis_per_1000w": anti_rate,
            "tricolon_per_1000w": tri_rate,
            "flat_rhythm_paragraphs": total_rhy,
            "repeated_opener_paragraphs": total_rpt,
            "paragraph_uniformity": doc_para_uniform,
            "paragraph_cv": doc_para_cv,
            "cross_chapter_phrase_echoes": len(phrase_echoes),
            "cross_chapter_word_echoes": len(word_echoes),
            "top_rules": [{"rule": k, "count": v} for k, v in rule_counts.most_common(15)],
        },
        "macro_warnings": macro_warnings,
        "voice_outliers": voice_outliers,
        "dialogue_analysis": dialogue_report,
        "cross_chapter_echoes": {
            "phrases": phrase_echoes,
            "words": word_echoes,
        },
        "chapters": chapter_summaries,
        "scenes": scene_summaries,
        "paragraphs": para_results,
    }


def _density_label(density: float, profile: LoadedProfile) -> str:
    mod = float(profile.thresholds.get("density_moderate", 3.0))
    high = float(profile.thresholds.get("density_high", 8.0))
    if density < mod:
        return "within human baseline"
    if density < high:
        return "moderate — examine clusters"
    return "high — strong signal"
