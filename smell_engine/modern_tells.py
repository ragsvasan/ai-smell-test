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


_NARR_PAST_RE = re.compile(r"\b(?:was|were|had|did|said|asked|looked|turned|went|came|\w{3,}ed)\b", re.IGNORECASE)
_NARR_PRES_RE = re.compile(r"\b(?:is|are|am|has|does|says|asks|looks|turns|goes|comes)\b", re.IGNORECASE)
_PRESENT_CUE_RE = re.compile(r"\b(?:is|are|has|have|does|do|don['’]t|doesn['’]t|never|always|\w{3,}s)\b",
                             re.IGNORECASE)
_PERSONAL_OPENER_RE = re.compile(r"^(?:I|he|she|they|we|you|his|her|their|my|our|your|it)\b", re.IGNORECASE)
_COGNITIVE_FRAME_RE = re.compile(r"^(?:I|he|she|they|we)\s+(?:\w+\s+)?(?:knew|realized|realised|understood|thought|"
                                 r"saw|learned|learnt|decided|supposed|figured)\b", re.IGNORECASE)
_COGNITIVE = {"think", "realize", "realise", "reflect", "know", "understand", "muse", "suppose", "figure",
              "decide", "remember", "learn", "see", "consider"}
_GNOMIC_ADV = {"always", "never", "rarely", "seldom", "eventually", "usually", "often", "sooner", "only"}


_IRREGULAR_PAST = {"rang", "sang", "ran", "began", "swam", "drank", "sank", "shrank", "stank", "sprang", "came",
                   "became", "gave", "forgave", "ate", "lay", "sat", "spat", "stood", "understood", "knew", "grew",
                   "threw", "flew", "drew", "blew", "wore", "tore", "swore", "bore", "rode", "rose", "wrote", "drove",
                   "strode", "spoke", "broke", "woke", "froze", "chose", "stole", "fell", "held", "told", "sold",
                   "felt", "kept", "slept", "wept", "swept", "left", "meant", "went", "saw", "took", "shook", "made",
                   "said", "paid", "laid", "found", "bound", "wound", "fought", "thought", "brought", "bought",
                   "caught", "taught", "sought", "won", "spun", "hung", "clung", "stung", "swung", "struck", "stuck"}


def scene_is_past(texts: list[str]) -> bool | None:
    """A past-tense scene: its narration (quoted speech removed) leans clearly on past forms.
    None when the scene is too short to tell."""
    narrs = []
    for t in texts:
        narr = t
        for a, b in reversed(dialogue_spans(t, include_unquoted=False)):
            narr = narr[:a] + " " + narr[b:]
        narrs.append(narr)
    from .fidelity import _nlp

    nlp = _nlp()
    if nlp is not None:
        # spec: >= 70% of the narration's main finite verbs are VBD (participles and "-ed"
        # adjectives never count; the parse is capped per scene)
        vbd = vbp = 0
        for t in nlp(" ".join(narrs)[:3000]):
            if t.dep_ in {"ROOT", "conj", "ccomp", "advcl"}:
                # an irregular past the tagger calls VBP ("rang", lemma "ring") is still past
                if t.tag_ == "VBD" or (t.tag_ == "VBP" and (t.lower_ in _IRREGULAR_PAST or (
                        t.lower_ != t.lemma_.lower() and t.lower_ not in {"am", "are"}))):
                    vbd += 1
                elif t.tag_ in {"VBZ", "VBP"}:
                    vbp += 1
        if vbd + vbp < 3:
            return None
        return vbd >= 0.7 * (vbd + vbp)
    past = sum(len(_NARR_PAST_RE.findall(n)) for n in narrs)
    pres = sum(len(_NARR_PRES_RE.findall(n)) for n in narrs)
    if past + pres < 3:
        return None
    return past >= 2.5 * max(pres, 1)


_CHARACTER_PRONOUNS = {"i", "me", "my", "mine", "myself", "he", "him", "his", "himself", "she", "her", "hers",
                       "herself", "we", "us", "our", "ours"}
_ABSTRACT_MORPH_RE = re.compile(r"(?:ness|tion|sion|ity|ment|ance|ence|dom|hood|ship|ism)s?$")


# Real abstractions only: concrete plurals ("houses", "doors", "women") describe a place, not a moral.
_ABSTRACT_STRONG = {"grief", "love", "memory", "memories", "time", "silence", "loss", "fear", "hope", "guilt",
                    "shame", "truth", "forgiveness", "anger", "regret", "loneliness", "history", "absence",
                    "waiting", "habit", "habits", "grudge", "grudges", "pride", "courage", "kindness", "cruelty",
                    "debt", "debts", "patience", "faith", "doubt", "longing", "sorrow", "joy", "happiness",
                    "love", "desire", "envy", "jealousy", "mercy", "justice", "loyalty", "betrayal"}
_CONCRETE_MORPH = {"ship", "ships", "fence", "fences", "pavement", "pavements", "garment", "garments", "instrument",
                   "instruments", "station", "stations", "mansion", "mansions", "basement", "basements", "apartment",
                   "apartments", "monument", "monuments", "ambulance", "ambulances", "city", "cities", "prison",
                   "prisons", "kingdom", "kingdoms", "neighbourhood", "neighborhood", "cement", "lighthouse",
                   "residence", "evidence", "audience", "entrance", "equipment", "settlement", "department"}


def _abstract_noun(tok: Any) -> bool:
    w, lem = tok.lower_, tok.lemma_.lower()
    if w in _CONCRETE_MORPH or lem in _CONCRETE_MORPH:
        return False
    return w in _ABSTRACT_STRONG or lem in _ABSTRACT_STRONG or (len(w) >= 7 and bool(_ABSTRACT_MORPH_RE.search(w)))


def _gnomic_claim(sent: str) -> str | None:
    """spaCy: the sentence's proposition is present-tense with a non-deictic generic subject.

    "strong": a moral about an abstraction, a universal ("every house"), or a free relative
    ("What salt water teaches..."); "weak": a concrete generic ("Onions die after one damp
    August"), which can be craft knowledge as easily as a moral. None: not a generic claim."""
    from .fidelity import _nlp

    nlp = _nlp()
    if nlp is None:
        return False
    doc = nlp(sent)
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None:
        return False
    p = root
    if root.tag_ == "VBD":
        # "..., Mateo reflected" / "She knew that grief keeps its own hours": the claim is the
        # complement of a past cognitive verb; any other past root is narration, not a moral
        comp = next((c for c in root.children if c.dep_ == "ccomp"), None)
        if comp is None or root.lemma_.lower() not in _COGNITIVE:
            return None
        p = comp
    aux = [c for c in p.children if c.dep_ in {"aux", "auxpass"}]
    if any(a.tag_ in {"VBD", "MD"} and a.lower_ not in {"can", "will"} for a in aux):
        return None
    present = p.tag_ in {"VBZ", "VBP"} or any(a.tag_ in {"VBZ", "VBP"} for a in aux)
    subj = next((c for c in p.children if c.dep_ in {"nsubj", "nsubjpass"}), None)
    csubj = next((c for c in p.children if c.dep_ == "csubj"), None)
    if p.tag_ == "VB" and not aux and subj is not None and subj.tag_ == "NNS":
        present = True
    if not present:
        return None
    # A universal moral names no one in particular and stays out of the story's time: a character
    # pronoun, a proper noun, or a coordinated past clause makes it narration
    # about this world ("..., and the denials went out", "but he might have", "the Registry's").
    # (judged on the claim itself, not on a cognitive frame around it: "She knew that ...")
    claim = list(p.subtree)
    subj_toks = {t.i for t in (subj or csubj).subtree} if (subj or csubj) is not None else set()
    if any(t.lower_ in _CHARACTER_PRONOUNS or (t.pos_ == "PROPN" and not (t.i == 0 and _abstract_noun(t)))
           for t in claim):
        return None  # a sentence-initial "Grief" may be tagged PROPN; a real name may not
    if any(t.tag_ == "VBD" and t.dep_ in {"ROOT", "conj", "ccomp", "advcl", "parataxis"} and t.i not in subj_toks
           and t is not root and t is not p for t in claim):
        return None
    if csubj is not None:  # "What salt water teaches a man is patience."
        return "strong" if any(t.lower_ in {"what", "whoever", "whatever"} for t in csubj.subtree) else None
    if subj is None or any(c.dep_ == "poss" for c in subj.children):
        return None
    if subj.pos_ != "NOUN" and not (subj.pos_ == "PROPN" and subj.i == 0 and _abstract_noun(subj)):
        return None
    det = next((c.lower_ for c in subj.children if c.dep_ in {"det", "predet"}), None)
    if det == "that" and p is not root:
        det = None  # "knew that loneliness teaches": the complementizer misparsed as a determiner
    if det in {"what", "whatever"}:
        return "strong"  # "What salt water teaches a man is ..." parsed as a determiner
    if det in _GENERIC_DETS:
        if _abstract_noun(subj):
            return "strong"
        # "Every ledger is a polite fiction" (a definition) is a moral; "Every window faces the yard" is not
        copular = p.lemma_ == "be" and any(c.dep_ in {"attr", "acomp"} for c in p.children)
        return "strong" if copular and det != "some" else "weak"
    if det is None and subj.tag_ in {"NNS", "NN", "NNP"}:
        # bare plural ("Old debts keep...") or bare mass/abstract ("Glass remembers...")
        return "strong" if _abstract_noun(subj) else "weak"
    if det in {"a", "an"} and any(t.lower_ in _GNOMIC_ADV for t in p.subtree if t.dep_ == "advmod"):
        return "strong" if _abstract_noun(subj) else "weak"
    return None


_LEAD_RE = re.compile(r"^(?:(?:but|and|yet|still|so|perhaps|maybe|after\s+all|in\s+the\s+end)\b[,\s]*)+", re.IGNORECASE)


def _cheap_head(claim: str) -> bool:
    """A sentence can only be a generic moral if its subject could be generic: a generic
    determiner, a/an, a free relative, a cognitive frame, an abstraction, or a bare plural."""
    if _COGNITIVE_FRAME_RE.match(claim):
        return True
    c = _LEAD_RE.sub("", claim)
    c = re.sub(r"^[^,]{1,40},\s+", "", c) if "," in c[:42] and not c.lower().startswith(("what", "whoever")) else c
    words = [w.lower().strip("\"'“‘,") for w in c.split()[:3]]
    if not words:
        return False
    w0 = words[0]
    if w0 in _GENERIC_DETS | {"a", "an", "what", "whatever", "whoever", "nobody", "there", "nothing"}:
        return True
    if w0 in {"old", "new", "real", "true", "most", "few", "small", "big", "young"} and len(words) > 1:
        w0 = words[1]
    return w0 in _ABSTRACT_STRONG or bool(_ABSTRACT_MORPH_RE.search(w0)) or (
        w0.endswith("s") and not w0.endswith("ss") and len(w0) > 3)


def _generic_gloss(text: str, scene_past: bool | None = None) -> tuple[int, int, bool] | None:
    """The paragraph's last narration sentence is a generic present-tense moral in past-tense narration.

    `scene_past` (from the analyzer) lets a one-sentence aphorism paragraph count; without it the
    paragraph itself must carry the past-tense narration before the moral.
    """
    sents = split_sentence_spans(text)
    if not sents:
        return None
    start, end, sent = sents[-1]
    speech = dialogue_spans(text)
    if speech and inside_spans(start, end, speech):
        return None
    if len(sents) < 2 and not scene_past:
        return None
    if scene_past is False:
        return None
    if scene_past is None and not _PAST_RE.search(text[:start]):
        return None
    bare = sent.strip()
    # speech the quote finder missed: single quotes, a continuation paragraph's stray closer, _italics_
    if bare[:1] in "‘’“”\"'" or (bare.rstrip(".!?…")[-1:] in "”’\"" and not any(q in text[:start] for q in "“‘\"'")) \
            or (bare.startswith("_") and bare.rstrip(".!?…").endswith("_")):
        return None
    claim = _THOUGHT_TAG_RE.sub("", sent).strip().lstrip("\"'“‘")
    words = claim.split()
    if not 4 <= len(words) <= 36:
        return None
    if _GLOSS_FRAME_RE.search(claim):
        if re.match(r"(?i)(?:that|this)\s+was\s+the\s+thing", claim) or not _FRAME_PAST_RE.search(claim):
            return start, end, True
        return None
    # cheap lexical gate before any parse: a present-tense cue and no personal-pronoun opener
    if not _PRESENT_CUE_RE.search(claim) or (_PERSONAL_OPENER_RE.match(claim) and not _COGNITIVE_FRAME_RE.match(claim)):
        return None
    if not _cheap_head(claim):
        return None  # ordinary "The ..."/name-led sentences never reach the parser
    strength = _gnomic_claim(claim)
    if not strength:
        return None
    if scene_past is None:
        from .fidelity import _nlp

        nlp = _nlp()  # the paragraph before must really be past narration, not "-ed" adjectives
        if nlp is None or not any(t.tag_ == "VBD" for t in nlp(text[:start])):
            return None
    return start, end, strength == "strong"


def detect_modern_tells(text: str, profile_name: str = "fiction",
                        scene_past: bool | None = None) -> list[dict[str, Any]]:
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
    gloss = _generic_gloss(text, scene_past)
    if gloss:
        h = _hit("fiction_thesis_gloss", "Mid-Scene Thesis Gloss", "structural-soft", gloss[0], gloss[1], text,
                 "A generic present-tense moral closing a past-tense paragraph tells the reader what the "
                 "scene already showed. Cut it.")
        h["strong"] = gloss[2]  # a moral about an abstraction queues on its own
        hits.append(h)
    return hits
