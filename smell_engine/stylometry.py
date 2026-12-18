"""Book-relative stylometric outlier score (v4 Phase 4b).

Global thresholds treat every book alike. This measures each narration paragraph against the
same book's own median and MAD (median absolute deviation, so a few contaminated chapters cannot
shift the baseline) on four features that separate machine-smoothed prose from the author's:

  sent_cv               sentence-length coefficient of variation (machine prose: unusually even)
  abstract_ratio        abstract-morphology / psychological-state nouns per word
  hedge_rate            -ing adjuncts and epistemic hedges per 100 words
  terminal_drop         last sentence length / mean sentence length (machine prose: punchy button)

The signed composite `voice_outlier_z` adds ONE shape signal toward the 3-signal CANDIDATE cluster
when it is extreme. It never makes a paragraph a candidate on its own and never blocks an edit.
"""
from __future__ import annotations

import re
import statistics
from typing import Any

from .nlp_utils import dialogue_spans, split_sentence_spans

MIN_WORDS = 40
MAX_DIALOGUE_SHARE = 0.35
MIN_BASELINE = 30          # paragraphs needed before a book has a baseline
OUTLIER_Z = 2.2
Z_CLIP = 3.0
FEATURE_Z = 1.5

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_ABSTRACT_RE = re.compile(r"(?:ness|tion|sion|ity|ment|ance|ence|ism|ship|hood|dom)s?$")
_PSYCH = {"grief", "guilt", "shame", "fear", "hope", "longing", "regret", "relief", "resolve", "tension",
          "weight", "silence", "understanding", "vulnerability", "intimacy", "connection", "trust", "doubt",
          "acceptance", "loss", "absence", "presence", "warmth", "distance", "peace", "anger", "sorrow"}
_HEDGE_RE = re.compile(r"\b(?:almost|somehow|perhaps|maybe|as if|as though|seemed to|something like|"
                       r"a kind of|a sort of)\b|,\s+\w+ing\b", re.IGNORECASE)


# concrete nouns that happen to wear an abstract suffix
_CONCRETE = {"station", "stations", "question", "questions", "sentence", "sentences", "position", "section",
             "direction", "portion", "fraction", "government", "apartment", "basement", "department",
             "equipment", "instrument", "monument", "pavement", "settlement", "entrance", "ambulance",
             "audience", "evidence", "residence", "community", "university", "electricity", "lighthouse",
             "friendship", "battleship", "township", "kingdom", "neighborhood", "neighbourhood"}


def _is_abstract(w: str) -> bool:
    return w in _PSYCH or (len(w) >= 8 and w not in _CONCRETE and bool(_ABSTRACT_RE.search(w)))


def _narration(text: str) -> str:
    out = text
    for a, b in reversed(dialogue_spans(text, include_unquoted=False)):
        out = out[:a] + " " + out[b:]
    return out


def paragraph_features(text: str) -> dict[str, float] | None:
    """Features for a narration-heavy paragraph, or None when it is too short or mostly speech."""
    words = _WORD_RE.findall(text)
    if len(words) < MIN_WORDS:
        return None
    narr = _narration(text)
    if 1 - len(_WORD_RE.findall(narr)) / len(words) > MAX_DIALOGUE_SHARE:
        return None
    lens = [len(_WORD_RE.findall(s)) for _, _, s in split_sentence_spans(text)]
    lens = [n for n in lens if n]
    if len(lens) < 2:
        return None
    mean = statistics.fmean(lens)
    nw = _WORD_RE.findall(narr)
    return {
        "sent_cv": statistics.pstdev(lens) / mean if mean else 0.0,
        "abstract_ratio": sum(1 for w in nw if _is_abstract(w.lower())) / max(len(nw), 1),
        "hedge_rate": 100 * len(_HEDGE_RE.findall(narr)) / max(len(nw), 1),
        "terminal_drop": lens[-1] / mean if mean else 1.0,
    }


# sign: +1 when a HIGH value is machine-like, -1 when a LOW value is
_SIGNS = {"sent_cv": -1, "abstract_ratio": +1, "hedge_rate": +1, "terminal_drop": -1}


_MAD_FLOOR = {"sent_cv": 0.05, "abstract_ratio": 0.01, "hedge_rate": 0.5, "terminal_drop": 0.1}


def _robust(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values]) * 1.4826
    return med, mad


def score_book(texts: dict[str, str]) -> dict[str, float]:
    """paragraph id -> voice_outlier_z (signed mean of robust z-scores; higher = less like this book).
    Empty when the book has fewer than MIN_BASELINE eligible paragraphs."""
    feats = {pid: f for pid, t in texts.items() if (f := paragraph_features(t))}
    if len(feats) < MIN_BASELINE:
        return {}
    base = {k: _robust([f[k] for f in feats.values()]) for k in _SIGNS}
    out = {}
    for pid, f in feats.items():
        zs = []
        for k, sign in _SIGNS.items():
            med, mad = base[k]
            # floor: a feature most paragraphs never show (no hedges at all) still has a scale;
            # clip: one extreme feature cannot carry the composite by itself
            zs.append(max(-Z_CLIP, min(Z_CLIP, sign * (f[k] - med) / max(mad, _MAD_FLOOR[k]))))
        # an outlier must differ on two features at once, not one
        if sum(z >= FEATURE_Z for z in zs) < 2:
            out[pid] = round(min(sum(zs) / len(zs), OUTLIER_Z - 0.01), 2)
        else:
            out[pid] = round(sum(zs) / len(zs), 2)
    return out


def apply_outliers(para_results: dict[str, dict[str, Any]], texts: dict[str, str]) -> int:
    """Add the VOX shape note to extreme outliers; returns how many were marked."""
    from .static_analyzer import recompute_candidate

    marked = 0
    for pid, z in score_book(texts).items():
        pr = para_results.get(pid)
        if pr is None:
            continue
        pr["voice_outlier_z"] = z
        if z >= OUTLIER_Z and not any(n.get("code") == "VOX" for n in pr.get("structural_notes", [])):
            pr.setdefault("structural_notes", []).append({
                "code": "VOX", "severity": "soft",
                "label": f"Reads unlike the rest of this book (voice outlier z={z})",
                "detail": "Evener sentences, more abstract nouns and hedges, or a punchier ending than this "
                          "book's own paragraphs. One signal toward a cluster, never a defect.",
            })
            pr["voice_outlier"] = True
            recompute_candidate(pr)
            marked += 1
    return marked
