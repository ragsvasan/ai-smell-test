"""TRIM_CLAUSE: delete a clause inside a sentence, adding zero new words.

Many AI tells hang a bad clause off a good sentence (", something quiet rearranging itself
between them", "—not out of anger, but a quiet resolve", "Before his jaw could tighten by a
fraction, "). CUT_SPAN would lose the whole sentence and SURGICAL_REWRITE invites the LLM to
rewrite it; TRIM_CLAUSE deletes only the named span. The tool rebuilds the sentence: every
surviving character is the author's, except boundary punctuation and the capital of a sentence
whose opening clause was cut.
"""
from __future__ import annotations

import re
from typing import Any

from .fidelity import _nlp, rebuild_paragraph, sentence_spans
from .nlp_utils import dialogue_spans

MIN_WORDS = 3
MIN_CHARS = 12
_CLAUSE_PUNCT = set(",—–;:()")
_CONSTITUENT_DEPS = {"advcl", "relcl", "appos", "prep", "acl", "npadvmod", "advmod", "ccomp", "conj", "parataxis",
                     "oprd", "attr", "dep"}
_BARE_OPERATORS = {"not", "never", "no", "hardly", "barely", "scarcely", "nothing", "nobody", "none", "all",
                   "every", "some", "only", "almost", "nearly", "before", "after", "until", "because", "if",
                   "unless", "although", "though"}
# A clause that states an exception, condition or limit carries the truth of the rest of the
# sentence ("never opened the door except when...", "did not leave until she came back").
_CONDITION_OPENERS = {"unless", "until", "till", "except", "if", "lest", "whether", "provided", "providing",
                      "only", "otherwise", "save", "excepting", "apart", "aside", "other", "besides", "barring",
                      "excluding", "bar", "short", "unlike", "had", "were", "should"}
_NOT_PAIRS = {"until", "before", "unless", "till", "while", "as", "if", "when", "after", "since", "once"}
_SCOPE_OPENERS = {"before", "because", "since", "though", "although", "after", "when", "once", "while",
                  "whenever", "wherever", "as", "whereas", "so"}
_COORD = {"and", "but", "or", "nor", "yet", "so"}
_SEAM_DANGLE_RE = re.compile(r"\b(?:the|a|an|of|to|with|in|on|at|by|for|from|his|her|their|my|our|your|its)\s*[,;:!?—–.]",
                             re.IGNORECASE)
_DOUBLE_COORD_RE = re.compile(r"\b(?:and|but|or|nor|yet)\b[\s,;—–]*\b(?:and|but|or|nor|yet)\b", re.IGNORECASE)
_TERMINAL_RE = re.compile(r"[.!?…]+[\"”’)\]]*\s*$")
_NEGATOR_MODAL_RE = re.compile(r"\b(?:not|never|no|n['’]t|cannot|would|could|should|might|must|will|shall|may|can)\b",
                               re.IGNORECASE)
_FUNCTION_WORDS = {"and", "or", "but", "nor", "so", "yet", "the", "a", "an", "to", "of", "in", "on", "at", "by",
                   "for", "from", "with", "that", "which", "who", "if", "when", "while", "as", "than", "only",
                   "even", "just", "not", "never", "into", "onto", "upon", "its", "his", "her", "their", "my",
                   "our", "your"}
_BAD_FIRST = {"and", "or", "nor", "to", "of", "that", "which", "who", "whom", "than"}  # never open a sentence
_SUBORDINATORS = {"when", "while", "as", "after", "before", "because", "since", "if", "though", "although",
                  "once", "until", "whenever", "where", "wherever"}
_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_END_CLOSERS_RE = re.compile(r"^[\"”’)\]]*[.!?…]*[\"”’)\]]*\s*$")


def _same_word(new: str, old: str) -> bool:
    """`new` is `old`, or `old` with only its first letter capitalised (a lead cut)."""
    return new == old or (bool(old) and old[0].islower() and new == old[0].upper() + old[1:])


def is_pure_deletion(original: str, proposed: str) -> bool:
    """Every word of `proposed` appears in `original`, in order, unchanged (bar a lead-cut capital)."""
    it = iter(_WORD_RE.findall(original))
    return all(any(_same_word(w, x) for x in it) for w in _WORD_RE.findall(proposed))


class TrimError(ValueError):
    """A TRIM_CLAUSE item the tool cannot apply exactly and safely."""


def _capitalise_first(right: str) -> str:
    """Capitalise the first word only if it is a plain lowercase word ("he set" -> "He set");
    "40 men", "iPhone" and "élan" stay as written."""
    m = re.match(r"([\"'“‘(\[]*)([^\W_]+(?:['’-][^\W_]+)*)", right)
    if not m:
        return right
    tok = m.group(2)
    if re.fullmatch(r"[a-z][a-z'’-]*", tok):
        return right[:m.start(2)] + tok[0].upper() + right[m.start(2) + 1:]
    return right


def heal_trimmed_sentence(before: str, after: str, deleted: str = "") -> str:
    """Join what is left of a sentence around a deleted span and repair the seam.

    The surviving punctuation is always a neighbour's own mark; the span's edge punctuation only
    tells an interrupter (", which had boiled for an hour," between "The kettle" and "sang")
    from a tail or an opening clause.
    """
    left, right = before.rstrip(), after.lstrip()
    if not _WORD_RE.search(left):  # the span opened the sentence: keep "…" / “ and recapitalise
        right = right.lstrip(",;:—– ")
        return (left + _capitalise_first(right)).strip()
    unmatched_straight = left.count('"') % 2 == 1
    if not right or right[0] in ".!?…”’)]" or (right[0] == '"' and (unmatched_straight or _END_CLOSERS_RE.match(right))):
        return left.rstrip(",;:—– ") + right  # tail cut: the sentence ends at the seam
    d = deleted.strip()
    lp = left[-1] if left[-1] in _CLAUSE_PUNCT else ""
    rp = right[0] if right[0] in _CLAUSE_PUNCT else ""
    l_mark = lp or (d[:1] if d[:1] in _CLAUSE_PUNCT else "")
    r_mark = rp or (d[-1:] if d[-1:] in _CLAUSE_PUNCT else "")
    core_l = left.rstrip(",;:—–( ").rstrip() if lp else left
    core_r = right.lstrip(",;:—–) ").lstrip() if rp else right
    dashes = {"—", "–"}
    pair = bool(l_mark and r_mark) and (l_mark == r_mark or {l_mark, r_mark} <= dashes or (l_mark, r_mark) == ("(", ")"))
    if pair:
        if l_mark in ";:":
            return f"{core_l}{l_mark} {core_r}"  # "gate; [cut]; he left" keeps one semicolon
        first = _WORD_RE.search(core_l)
        intro = (l_mark == "," and first is not None and first.group(0).lower() in _SUBORDINATORS
                 and "," not in core_l)
        if intro or (l_mark == "," and core_r[:1] in "\"“"):
            return f"{core_l}, {core_r}"  # "When he arrived, [cut], she left" keeps the intro comma
        return f"{core_l} {core_r}"
    # only a neighbour's own mark survives, or the span's own trailing series comma
    # ("the letter (twice, slowly), folded it" -> "the letter, folded it")
    keep = rp or lp or ("," if d[-1:] == "," and d[:1] not in ",;:—–" else "")
    if not keep:
        return f"{core_l} {core_r}"
    if keep in dashes:
        spaced = bool(re.search(r"\s[—–]|[—–]\s", before[-2:] + deleted + after[:2]))
        return f"{core_l} {keep} {core_r}" if spaced else f"{core_l}{keep}{core_r}"
    if keep in "()":
        return f"{core_l} {core_r}"
    return f"{core_l}{keep} {core_r}"


def _finite(tok: Any) -> bool:
    return (tok.pos_ in {"VERB", "AUX"} and "Fin" in tok.morph.get("VerbForm")) or any(
        c.dep_ in {"aux", "auxpass"} and "Fin" in c.morph.get("VerbForm") for c in tok.children)


def _main_clause(text: str) -> bool | None:
    """Is the sentence's ROOT a finite, unsubordinated verb? None without spaCy."""
    nlp = _nlp()
    if nlp is None:
        return None
    root = next((t for t in nlp(text) if t.dep_ == "ROOT"), None)
    if root is None:
        return False
    return _finite(root) and not any(c.dep_ == "mark" for c in root.children)


def _finite_verbs(text: str) -> int | None:
    nlp = _nlp()
    if nlp is None:
        return None
    return sum(1 for t in nlp(text) if t.pos_ in {"VERB", "AUX"} and "Fin" in t.morph.get("VerbForm"))


def _aligns_with_constituent(sentence: str, start: int, end: int) -> bool | None:
    """Does sentence[start:end] cover one subordinate constituent (>= 85% token overlap both ways)?"""
    nlp = _nlp()
    if nlp is None:
        return None
    doc = nlp(sentence)
    span_toks = {t.i for t in doc if t.idx >= start and t.idx + len(t.text) <= end and not t.is_punct}
    if not span_toks:
        return False
    for t in doc:
        if t.dep_ not in _CONSTITUENT_DEPS:
            continue
        sub = [x for x in t.subtree if not x.is_punct]
        # the whole constituent, give or take a leading conjunction/subordinator
        while sub and sub[0].dep_ in {"cc", "mark"} and sub[0].i not in span_toks:
            sub = sub[1:]
        if {x.i for x in sub} == span_toks:
            return True
    return False


def _inside_word(sent: str, pos: int) -> bool:
    return any(m.start() < pos < m.end() for m in _WORD_RE.finditer(sent))


def _balanced(t: str) -> dict[str, bool]:
    return {"()": t.count("(") == t.count(")"), "[]": t.count("[") == t.count("]"),
            "“”": t.count("“") == t.count("”"), "*": t.count("*") % 2 == 0, "_": t.count("_") % 2 == 0}


def resolve_trim_clause(text: str, trims: Any) -> tuple[str, list[int]]:
    """Apply TRIM_CLAUSE items to paragraph `text` -> (proposed_text, touched sentence indices).

    Raises TrimError for anything that is not an exact, unique, clause-shaped deletion outside
    quoted speech that leaves a real sentence behind and keeps every condition it stood under.
    """
    if not isinstance(trims, list) or not trims:
        raise TrimError('TRIM_CLAUSE needs \'trims\': [{"sentence": i, "delete_span": "<exact text>"}].')
    spans = sentence_spans(text)
    locked = dialogue_spans(text, include_unquoted=False)
    cuts: dict[int, list[tuple[int, int]]] = {}
    for k, tr in enumerate(trims):
        if not isinstance(tr, dict):
            raise TrimError(f"trim {k} must be an object.")
        i, span, occ = tr.get("sentence"), tr.get("delete_span"), tr.get("occurrence")
        if not isinstance(i, int) or isinstance(i, bool) or not (0 <= i < len(spans)):
            raise TrimError(f"trim {k}: 'sentence' must be an index 0..{len(spans) - 1}.")
        if not isinstance(span, str) or not span.strip():
            raise TrimError(f"trim {k}: 'delete_span' must be the exact text to delete.")
        s0, _s1, sent = spans[i]
        hits = [m.start() for m in re.finditer(re.escape(span), sent)]
        if not hits:
            raise TrimError(f"trim {k}: delete_span is not verbatim in sentence {i}.")
        if len(hits) > 1 and occ is None:
            raise TrimError(f"trim {k}: delete_span occurs {len(hits)} times in sentence {i}; give 'occurrence'.")
        if occ is not None and (not isinstance(occ, int) or isinstance(occ, bool) or not (0 <= occ < len(hits))):
            raise TrimError(f"trim {k}: 'occurrence' must be 0..{len(hits) - 1}.")
        a = hits[occ or 0]
        b = a + len(span)
        words = _WORD_RE.findall(span)
        if len(words) < MIN_WORDS and len(span.strip()) < MIN_CHARS:
            raise TrimError(f"trim {k}: span too short to be a clause ({len(words)} words); "
                            "single words are SURGICAL_REWRITE territory.")
        low = [w.lower() for w in words]
        if set(low) <= _BARE_OPERATORS:
            raise TrimError(f"trim {k}: deleting a bare negator/quantifier/connective changes meaning.")
        core = list(low)
        while core and core[0] in _COORD:
            core.pop(0)  # ", and only if he apologised" hides its opener behind the coordinator
        if core and (core[0] in _CONDITION_OPENERS or core[:3] == ["so", "long", "as"]
                     or (core[0] == "not" and len(core) > 1 and core[1] in _NOT_PAIRS)
                     or (core[0] == "only" and len(core) > 1 and core[1] in {"then", "when", "if"})):
            raise TrimError(f"trim {k}: the span is an exception/condition/limit clause ('{' '.join(words[:3])}...'); "
                            "cutting it changes what the rest of the sentence asserts.")
        if core and core[0] in _SCOPE_OPENERS and _NEGATOR_MODAL_RE.search(sent[:a] + sent[b:]):
            raise TrimError(f"trim {k}: a '{core[0]}' clause under a negation or modal sets its scope; "
                            "cutting it changes the claim.")
        if _inside_word(sent, a) or _inside_word(sent, b):
            raise TrimError(f"trim {k}: delete_span cuts through a word.")
        abs_a, abs_b = s0 + a, s0 + b
        if any(ds < abs_b and abs_a < de for ds, de in locked):
            raise TrimError(f"trim {k}: delete_span touches quoted speech, which is locked.")
        rest = sent[b:].lstrip(" ,;:—–")
        if not sent[:a].strip(" \"'“‘([…") and rest and any(ds <= s0 + len(sent) - len(rest) < de for ds, de in locked):
            raise TrimError(f"trim {k}: cutting the opening clause would recapitalise quoted speech.")
        # clause-shaped: a clause boundary at BOTH edges, or exactly one parsed constituent
        stripped = span.strip()
        pre, post = sent[:a].rstrip(), sent[b:].lstrip()
        left_ok = (not pre.strip(" \"'“‘([…") or stripped[:1] in _CLAUSE_PUNCT or pre[-1:] in _CLAUSE_PUNCT)
        right_ok = (stripped[-1:] in _CLAUSE_PUNCT or post[:1] in _CLAUSE_PUNCT
                    or bool(_END_CLOSERS_RE.match(post)))
        if not (left_ok and right_ok) and not _aligns_with_constituent(sent, a, b):
            raise TrimError(f"trim {k}: delete_span is not a clause (it needs a clause boundary at both edges, "
                            "or must match one parsed phrase).")
        for x, y in cuts.get(i, []):
            if x < b and a < y:
                raise TrimError(f"trim {k}: overlaps another trim in sentence {i}.")
        cuts.setdefault(i, []).append((a, b))
    out: dict[int, str] = {}
    for i, rng in cuts.items():
        sent = spans[i][2]
        new = sent
        for a, b in sorted(rng, reverse=True):
            new = heal_trimmed_sentence(new[:a], new[b:], new[a:b])
        new = re.sub(r"[ \t]{2,}", " ", new).strip()
        toks = _WORD_RE.findall(new)
        kept, orig = len(toks), len(_WORD_RE.findall(sent))
        if kept < 5 and kept < 0.4 * orig:
            raise TrimError(f"sentence {i}: the trim leaves {kept} of {orig} words; that is a cut, use CUT_SPAN.")
        # a span that took the sentence's end mark gives it back
        term = _TERMINAL_RE.search(sent)
        if term and not _TERMINAL_RE.search(new):
            new = new.rstrip(",;:—– ") + term.group(0).strip()
            toks = _WORD_RE.findall(new)
        first_orig = _WORD_RE.search(sent)
        orig_toks = _WORD_RE.findall(sent)
        new_first = bool(toks) and first_orig is not None and toks[0].lower() != first_orig.group(0).lower()
        new_last = bool(toks) and bool(orig_toks) and toks[-1].lower() != orig_toks[-1].lower()
        if toks and ((new_last and toks[-1].lower() in _FUNCTION_WORDS) or (new_first and toks[0].lower() in _BAD_FIRST)):
            raise TrimError(f"sentence {i}: the trim leaves the sentence dangling ('{toks[0]} ... {toks[-1]}').")
        before_bal, after_bal = _balanced(sent), _balanced(new)
        broken = [k2 for k2, ok in before_bal.items() if ok and not after_bal[k2]]
        if broken or "()" in new.replace(" ", "") or "[]" in new.replace(" ", ""):
            raise TrimError(f"sentence {i}: the trim leaves unbalanced or empty brackets/quotes/emphasis {broken}.")
        if len(_SEAM_DANGLE_RE.findall(new)) > len(_SEAM_DANGLE_RE.findall(sent)) or \
                len(_DOUBLE_COORD_RE.findall(new)) > len(_DOUBLE_COORD_RE.findall(sent)):
            raise TrimError(f"sentence {i}: the trim leaves a broken seam (a dangling article/preposition or "
                            "two conjunctions in a row).")
        mo, mn = _main_clause(sent), _main_clause(new)
        if mo and mn is False:
            raise TrimError(f"sentence {i}: the trim leaves no main clause (only a subordinate or relative clause, "
                            "or no finite verb); the sentence would not stand.")
        if not _WORD_RE.search(new):
            raise TrimError(f"sentence {i}: nothing readable left.")
        if not is_pure_deletion(sent, new):
            raise TrimError(f"sentence {i}: the rebuilt sentence is not a pure deletion.")
        out[i] = new
    return rebuild_paragraph(text, out), sorted(out)
