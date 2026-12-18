"""Modern (2025–26) LLM fiction tells the stock-phrase rules miss.

Four families, each written from the general shape of the tell (not from any eval scene):
  - micro-fraction body beats: "his jaw tightened by a fraction", "almost imperceptibly";
  - sensory/abstract zeugma: "the room smelled of bleach and old regret";
  - therapy-speak: "hold space", "emotional bandwidth", "honor that boundary" (fires in dialogue
    too: anachronistic register is the tell, wherever it is spoken);
  - thesis gloss: a generic present-tense moral closing a past-tense paragraph
    ("Grief has a way of rearranging a house.").
"""
from __future__ import annotations

import re
from typing import Any

from .nlp_utils import dialogue_spans, inside_spans, split_sentence_spans

_BODY = (r"(?:jaw|jaws|shoulders?|mouth|lips?|eyes?|brows?|eyebrows?|chin|head|fingers?|hands?|grip|smile|"
         r"expression|nostrils|throat|posture|spine|gaze|face|features|knuckles|neck|breath|breathing)")
_FRACTION_STRICT = (r"(?:(?:by\s+)?(?:a|the\s+(?:barest|smallest|tiniest|slightest))\s+(?:fraction(?:\s+of\s+an?\s+"
                    r"(?:inch|degree|centimet(?:er|re)|millimet(?:er|re)))?|millimet(?:er|re)|hair(?:['’]s\s+breadth)?))")
_FRACTION_LOOSE = r"(?:half\s+an\s+inch|a\s+quarter[\s-]inch|an\s+inch|a\s+degree|a\s+notch)"
_MOVE = (r"(?:tighten(?:ed|s)?|drop(?:ped|s)?|lift(?:ed|s)?|rais(?:ed|es)|narrow(?:ed|s)?|soften(?:ed|s)?|"
         r"stiffen(?:ed|s)?|shift(?:ed|s)?|tilt(?:ed|s)?|curl(?:ed|s)?|twitch(?:ed|es)?|flex(?:ed|es)?|eas(?:ed|es)|"
         r"harden(?:ed|s)?|loosen(?:ed|s)?|dip(?:ped|s)?|sank|sinks|sag(?:ged|s)|rose|rises|lower(?:ed|s)?|"
         r"clench(?:ed|es)?|unclench(?:ed|es)|tens(?:ed|es)|relax(?:ed|es)|thin(?:ned|s)|part(?:ed|s)|flar(?:ed|es)|"
         r"hitch(?:ed|es)|jerk(?:ed|s)|bob(?:bed|s)|tick(?:ed|s)|stilled|shrank|cool(?:ed|s)|warm(?:ed|s))")
# Defect: the measured-fraction formula itself ("tightened by a fraction", "almost imperceptibly",
# a gaze held "a fraction of a second too long").
_MICRO_RE = re.compile(
    rf"\b{_BODY}\s+(?:\w+\s+){{0,1}}?{_MOVE}\s+(?:\w+\s+){{0,2}}?{_FRACTION_STRICT}\b"
    r"|\b(?:almost|nearly|barely|all\s+but)\s+imperceptibl[ey]\b"
    r"|\b(?:held|holds|holding|hold|met|meets|stayed|lingered|kept)\b[^.!?]{0,40}?\ba\s+fraction\s+of\s+a\s+"
    r"(?:second|beat|heartbeat|moment)\s+(?:too\s+(?:long|soon)|longer)\b",
    re.IGNORECASE,
)
# Shape: a bare distance ("his chin lifted an inch") is often a real, sized movement.
_MICRO_SOFT_RE = re.compile(
    rf"\b(?:jaw|jaws|shoulders?|mouth|lips?|brows?|eyebrows?|chin|nostrils|gaze|expression)\s+(?:\w+\s+){{0,1}}?"
    rf"{_MOVE}\s+(?:\w+\s+){{0,2}}?{_FRACTION_LOOSE}\b",
    re.IGNORECASE,
)

_ABSTRACT = (r"(?:regrets?|apolog(?:y|ies)|grief|longing|promises?|secrets?|loss|guilt|shame|memor(?:y|ies)|fear|"
             r"hope|betrayal|resignation|disappointment|despair|loneliness|nostalgia|failure|sorrow|exhaustion|"
             r"defeat|goodbyes?|lies|intentions?|possibilit(?:y|ies)|endings?|decisions?|consequences?|dread|"
             r"anticipation|accusations?|forgiveness|heartbreak|desperation|mortality|unease|finality|"
             r"things\s+(?:unsaid|left\s+unsaid)|everything\s+(?:unsaid|left\s+unsaid)|words\s+unsaid)")
_SENSE_RE = re.compile(
    r"\b(?:smell(?:ed|s|ing)?|smelt|tast(?:ed|es|e|ing)|reek(?:ed|s|ing)?|stank|stink(?:s|ing)?|"
    r"(?:the\s+)?(?:smell|taste|scent|tang|odou?r|aftertaste)|scented)\s+(?:of|like|with)\s+",
    re.IGNORECASE,
)
_ABSTRACT_RE = re.compile(rf"\b{_ABSTRACT}\b", re.IGNORECASE)
_PREP = r"(?:with|of|about|for|in|at|on|to|from|over|by|into)"
# A list continues through ", and of"; a new clause (", and she", ", but") ends it.
_STOP_RE = re.compile(r"[.;:!?—–]|,\s+and\s+(?!of\b)|,\s+(?:but|so|while|as|when|because|he|she|they|i|we|"
                      r"it|his|her|their)\b"
                      r"|\s+and\s+(?:he|she|they|i|we|it|there|everything|everyone|nothing)\b"
                      # "and the house ached": a new clause, unless the phrase reaches an abstraction
                      # without crossing a preposition ("and the regret of years", "and his own despair")
                      rf"|\s+and\s+(?:the|his|her|their)\b(?!(?:\s+(?!{_PREP}\b)[\w'’-]+){{0,3}}?\s+{_ABSTRACT}\b)"
                      # a trailing relative/contact clause ends the list ("regret that had settled")
                      r"|\s+(?:that|which|who|whom|whose|he|she|they|i|we|you)\b",
                      re.IGNORECASE)
_FINITE_RE = re.compile(r"\b(?:was|were|is|are|had|has|felt|knew|thought|seemed|wore|could|would|did)\b",
                        re.IGNORECASE)
_LIST_SPLIT_RE = re.compile(r",|\band\b|\bwith\b", re.IGNORECASE)
_ZEUGMA_STOP = {"and", "with", "of", "the", "a", "an", "old", "something", "like", "faint", "stale", "unspoken",
                "unsaid", "quiet", "bitter", "fresh", "forgotten", "lingering", "cold", "deep", "heavy", "silent",
                "long", "new", "dull", "thin", "sweet", "sour", "sharp", "warm", "damp", "left"}

_THERAPY_STRONG = {
    "hold_space": r"hold(?:ing|s)?\s+space",
    "emotional_capacity": r"emotional\s+(?:bandwidth|labou?r|capacity|availability)",
    "unpack": r"unpack(?:ing|s)?\s+(?:that|this|what)",
    "boundary": r"(?:honou?r|respect|hold)(?:ing|s)?\s+(?:that|this|your|my|the)\s+boundar(?:y|ies)|set(?:ting)?\s+(?:a\s+)?boundar(?:y|ies)\s+(?:with|around|for)",
    "process_feelings": r"process(?:ing)?\s+(?:my|your|our|their|these|those)\s+(?:feelings|emotions|grief|trauma)",
    "seen_heard": r"(?:feel|felt)\s+(?:seen|heard|validated)\b",
    "validate": r"validat(?:e|es|ed|ing)\s+(?:my|your|her|his|their)\s+feelings",
    "trauma": r"trauma\s+response|trauma[\s-]bond(?:ed|ing)?",
    "attachment": r"attachment\s+style",
    "sit_discomfort": r"sit(?:ting)?\s+with\s+the\s+discomfort",
    "inner_work": r"do(?:ing)?\s+the\s+(?:inner\s+)?work\s+on\s+(?:myself|yourself|ourselves)",
    "gaslight": r"gaslight(?:ing|ed)\b|gaslit",
    "name_feeling": r"nam(?:e|ing)\s+what\s+(?:I|you|we)['’]?\w*\s+(?:feel|felt|feeling|am\s+feeling|are\s+feeling)",
    "lean_in": r"lean(?:ing)?\s+into\s+(?:the|that|this)\s+(?:discomfort|feeling|grief)",
    "hold_a_lot": r"a\s+lot\s+to\s+hold",
    "center_needs": r"center(?:ing)?\s+(?:my|your)\s+(?:needs|feelings)",
    "regulate": r"regulat(?:e|ing)\s+(?:my|your)self|co-?regulat\w*",
    "valid_feelings": r"(?:my|your)\s+(?:needs|feelings)\s+(?:are|were)\s+valid",
}
# Plain English too often to escalate on their own: shown, never counted toward the 2-term defect.
_THERAPY_WEAK = {
    "my_truth": r"(?:my|your)\s+truth",
    "safe_space": r"safe\s+space",
    "self_care": r"self-care",
    "bandwidth_for": r"(?:the\s+)?bandwidth\s+for\s+(?:this|that|me|you|him|her|them|it)\b",
}
_THERAPY_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in {**_THERAPY_STRONG, **_THERAPY_WEAK}.items()) + r")",
    re.IGNORECASE,
)

_GLOSS_FRAME_RE = re.compile(
    r"^(?:that|this)\s+(?:was|is)\s+the\s+thing\s+about\b"
    r"|^(?:that|this)['’]?s\s+the\s+thing\s+about\b"
    r"|^some\s+\w+(?:\s+\w+)?\s+(?:never|don['’]t|do\s+not|can['’]t|cannot|aren['’]t|won['’]t)\b"
    r"|^\w+(?:\s+\w+)?\s+(?:has|have)\s+a\s+way\s+of\b"
    r"|^it['’]s\s+(?:funny|strange|odd)\s+how\b"
    r"|^nobody\s+tells\s+you\b"
    r"|^(?:that|this)['’]?s\s+what\s+\w+\s+(?:does|do|is)\b"
    r"|^there\s+is\s+no\s+\w+\s+like\b",
    re.IGNORECASE,
)
_THOUGHT_TAG_RE = re.compile(
    r",\s+(?:[A-Z][\w'’-]+|he|she|they|I|we)\s+(?:realized|realised|thought|reflected|knew|decided|understood|"
    r"supposed|figured|mused|considered|remembered|suspected|noted|guessed)\b[^,]{0,40},")
_FRAME_PAST_RE = re.compile(r"(?<!\bare\s)(?<!\bis\s)(?<!\baren)(?<!\bisn)\b(?:never|n[o'’]t|cannot)\s+(?:\w{3,}ed|came|went|saw|took|left|stood|sat|knew|"
                            r"felt|told|said|gave|got|made|found|kept|held|grew|fell|ran|let|shut)\b", re.IGNORECASE)
_PAST_RE = re.compile(r"\b(?:\w{3,}ed|was|were|had|did|said|went|came|saw|knew|felt|told|took|left|stood|sat)\b",
                      re.IGNORECASE)
_GENERIC_DETS = {"some", "every", "no", "all", "most", "any"}
_ABSTRACT_SUBJECTS = {"grief", "love", "memory", "time", "silence", "home", "loss", "fear", "hope", "guilt",
                      "shame", "truth", "forgiveness", "anger", "regret", "loneliness", "family", "history",
                      "distance", "absence", "waiting", "habit", "habits", "people", "houses", "men", "women",
                      "children", "fathers", "mothers", "sons", "daughters", "families", "secrets", "lies",
                      "promises", "words", "doors", "rooms", "towns", "cities", "wounds", "goodbyes", "endings"}


def _hit(rule_id: str, name: str, severity: str, start: int, end: int, text: str, message: str) -> dict[str, Any]:
    return {"rule_id": rule_id, "rule_name": name, "category": "ai_tell", "severity": severity, "kind": "rule",
            "source": "modern_tells", "start": start, "end": end, "match": text[start:end], "message": message}


_COORD_VERB_RE = re.compile(r"\s+and\s+(?:[a-z]{2,}ed|shook|stood|wept|went|came|turned|sat|fell|ran|ate|drank|"
                            r"spoke|swore|slept|woke|rose|bit|hid|held|kept|left|lay|took|threw|tore|hung)\b",
                            re.IGNORECASE)


def _cut_at_coordinated_verb(text: str, offset: int, span: str) -> str:
    """End the list where "and" starts a second verb phrase ("smelled of brandy and shook with
    shame"): the abstraction after it belongs to another verb, not to the smell."""
    ands = [a for a in re.finditer(r"\s+and\s+", span)]
    if not ands:
        return span
    from .fidelity import _nlp

    nlp = _nlp()
    if nlp is not None:
        doc = nlp(text)
        for a in ands:
            pos = offset + a.end()
            tok = next((t for t in doc if t.idx == pos), None)
            if tok is not None and tok.tag_ in {"VBD", "VBZ", "VBP"} and tok.dep_ == "conj":
                return span[:a.start()]
        return span
    v = _COORD_VERB_RE.search(span)
    return span[:v.start()] if v else span


def _sensory_zeugma(text: str) -> list[tuple[int, int]]:
    """A smell/taste list that yokes a concrete thing to an abstraction ("bleach and old regret")."""
    out = []
    for m in _SENSE_RE.finditer(text):
        tail = text[m.end():m.end() + 90]
        stop = _STOP_RE.search(tail)
        span = tail[:stop.start()] if stop else tail
        words = span.split()
        span = _cut_at_coordinated_verb(text, m.end(), span)
        words = span.split()
        if len(words) > 12 or not re.search(r"\b(?:and|with)\b", span) or _FINITE_RE.search(span):
            continue
        ab = _ABSTRACT_RE.search(span)
        if not ab:
            continue
        # Concrete + abstract: some list item's head word must be a concrete thing ("bleach"), not
        # another abstraction or a modifier ("lingering grief and quiet defeat").
        items = [re.findall(r"[a-z'’-]+", it.lower()) for it in _LIST_SPLIT_RE.split(span)]
        items = [t for t in items if t]
        concrete = False
        for k, toks in enumerate(items):
            h = toks[-1]
            if _ABSTRACT_RE.fullmatch(h):
                continue
            if h not in _ZEUGMA_STOP:
                concrete = True
            # "damp and regret": a lone stop-word item is a bare noun, unless it modifies the next
            # item ("damp and ancient grief")
            elif len(toks) == 1 and h not in {"and", "with", "of", "the", "a", "an", "something", "like", "left"} \
                    and not (k + 1 < len(items) and len(items[k + 1]) >= 2):
                concrete = True
        if concrete:
            out.append((m.start(), m.end() + len(span)))
    return out


def _generic_gloss(text: str) -> tuple[int, int] | None:
    """The paragraph's last narration sentence is a generic present-tense moral in a past-tense paragraph."""
    sents = split_sentence_spans(text)
    if len(sents) < 2:
        return None
    start, end, sent = sents[-1]
    span_start, span_end = start, end
    speech = dialogue_spans(text)
    if speech and inside_spans(start, end, speech):
        return None
    # A past-tense thought tag inside the moral (", Nadia realized while turning the sheet,") is
    # narration around the claim, not part of it: judge the claim without it.
    sent = _THOUGHT_TAG_RE.sub("", sent)
    words = sent.split()
    if not 4 <= len(words) <= 22:
        return None
    if _GLOSS_FRAME_RE.search(sent.strip().lstrip("\"'“‘")):
        # the frame is a moral only in the present, after past narration ("Some doors never
        # opened from the courtyard side" is an event)
        stripped = sent.strip().lstrip("\"'“‘")
        if not _PAST_RE.search(text[:start]) or (
                not re.match(r"(?i)(?:that|this)\s+was\s+the\s+thing", stripped) and _FRAME_PAST_RE.search(stripped)):
            return None
        return start, end
    # Cheap lexical gate before any parse: a generic subject up front, no past tense in the
    # sentence, and a past-tense paragraph before it. Ordinary paragraphs never reach spaCy.
    head = [w.lower().strip("\"'“‘,") for w in words[:2]]
    bare_plural_who = len(head) > 1 and head[1] == "who" and head[0].endswith("s") and not head[0].endswith("ss")
    if not (head[0] in _GENERIC_DETS or head[0] in _ABSTRACT_SUBJECTS or bare_plural_who
            or (len(head) > 1 and head[1] in _ABSTRACT_SUBJECTS and head[0] in {"old", "new", "real", "true"})):
        return None
    # (the relative clause of "Printers who set type ... learn" may be past; the claim may not)
    if _PAST_RE.search(re.sub(r"^\S+\s+who\s+[^,]*?(?=\s+(?:learn|know|come|find|understand|discover)\b)", "", sent)
                       if bare_plural_who else sent):
        return None
    if not _PAST_RE.search(text[:start]):
        return None
    from .fidelity import _nlp

    nlp = _nlp()
    if nlp is None:
        return None
    last = nlp(sent)
    root = next((t for t in last if t.dep_ == "ROOT"), None)
    if root is None or root.tag_ not in {"VBZ", "VBP", "VB"}:
        return None
    subj = next((c for c in root.children if c.dep_ in {"nsubj", "nsubjpass"}), None)
    if subj is None or subj.pos_ != "NOUN":
        return None
    if root.tag_ == "VB" and (subj.tag_ != "NNS" or any(c.dep_ in {"aux", "neg"} for c in root.children)):
        # a bare VB root counts as present only with a plural subject and no modal/do-support
        # ("Printers ... learn", never "Most men didn't stay" / "would stop")
        return None
    if not any(t.tag_ == "VBD" for t in nlp(text[:start])):
        return None  # the paragraph before must really be past-tense narration, not "-ed" adjectives
    det = next((c.text.lower() for c in subj.children if c.dep_ == "det"), None)
    generic_plural = det is None and subj.tag_ == "NNS" and any(c.dep_ == "relcl" for c in subj.children)
    if det in _GENERIC_DETS or (det is None and subj.text.lower() in _ABSTRACT_SUBJECTS) or generic_plural:
        return span_start, span_end
    return None


def detect_modern_tells(text: str, profile_name: str = "fiction") -> list[dict[str, Any]]:
    if profile_name not in {"fiction", "hybrid"}:
        return []
    hits: list[dict[str, Any]] = []
    for m in _MICRO_SOFT_RE.finditer(text):
        hits.append(_hit("fiction_micro_fraction_beat", "Micro-Fraction Body Beat", "structural-soft", m.start(),
                         m.end(), text, "A measured micro-movement ('jaw dropped half an inch'). Fine if the size "
                         "matters; a tic if every gesture is metered."))
    for m in _MICRO_RE.finditer(text):
        hits.append(_hit("fiction_micro_fraction_beat", "Micro-Fraction Body Beat", "structural", m.start(), m.end(),
                         text, "Measured micro-movement ('tightened by a fraction', 'almost imperceptibly'): the "
                         "modern stand-in for the held breath. Cut it, or give the gesture its real size."))
    for s, e in _sensory_zeugma(text):
        hits.append(_hit("fiction_sensory_abstract_zeugma", "Sensory/Abstract Zeugma", "structural", s, e, text,
                         "A smell or taste yoked to an abstraction ('bleach and old regret'). Keep the concrete "
                         "smell; cut the abstraction."))
    therapy = list(_THERAPY_RE.finditer(text))
    strong = {m.lastgroup for m in therapy if m.lastgroup in _THERAPY_STRONG}
    # Two distinct strong terms make it a defect in fiction; memoir/psychology nonfiction (hybrid)
    # may use the vocabulary straight, so there it stays a shape.
    sev = "structural" if len(strong) >= 2 and profile_name == "fiction" else "structural-soft"
    for m in therapy:
        hits.append(_hit("fiction_therapy_speak", "Therapy-Speak Register", sev, m.start(), m.end(), text,
                         "Clinical self-help register ('hold space', 'bandwidth', 'boundary'). Unless the character "
                         "talks like this on purpose, use their own words; rule it voice if intended."))
    gloss = _generic_gloss(text)
    if gloss:
        hits.append(_hit("fiction_thesis_gloss", "Mid-Scene Thesis Gloss", "structural-soft", gloss[0], gloss[1], text,
                         "A generic present-tense moral closing a past-tense paragraph tells the reader what the "
                         "scene already showed. Cut it."))
    return hits
