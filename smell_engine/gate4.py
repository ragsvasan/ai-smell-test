"""Gate 4 blind author trial (v4 Upgrade 5): does the queue agree with the author's ear?

`gate4-sample` draws a stratified, shuffled set of passages from the book: CANDIDATES (what the
tool would send for editing), near-threshold passages (two shape signals, or an unverified
audit), and clean controls. The author sees only the text — no flags, no scores — and marks each
[F]ix (smells machine-made / wants an edit), [V]oice (leave it), or [U]nsure. `gate4-report` then
computes per-tier agreement, the miss rate on controls, Cohen's kappa between the tool's queue and
the author, and, once the [F]ix passages have been through triage, Accept-Without-Edit.

Labels are the author's judgments. They are recorded with where they came from (`terminal` or a
relayed `chat` answer); an agent must never invent one.
"""
from __future__ import annotations

import random
from typing import Any

from .parser import Manuscript
from .state import ProjectState, atomic_write_json, read_json, utc_now_iso

TIERS = ("candidate", "near", "control")
LABELS = {"F": "fix", "V": "voice", "U": "unsure"}


def _path(state: ProjectState):
    return state.dir / "gate4_trial.json"


def load_trial(state: ProjectState) -> dict[str, Any] | None:
    return read_json(_path(state), default=None)


def archive_trial(state: ProjectState) -> str | None:
    """Keep a copy of the current trial (labels are the author's work) before it is replaced."""
    trial = load_trial(state)
    if not trial:
        return None
    dest = state.dir / f"gate4_trial.{utc_now_iso().replace(':', '').replace('-', '')}.json"
    atomic_write_json(dest, trial)
    return str(dest)


def build_sample(state: ProjectState, manuscript: Manuscript, count: int = 30, seed: int | None = None,
                 min_words: int = 25) -> dict[str, Any]:
    """Stratify ~count/3 per tier, shuffle, and save. Refuses to overwrite a trial in progress."""
    cur = load_trial(state)
    if cur and any(i.get("label") for i in cur.get("items", [])) and not cur.get("closed"):
        raise ValueError("A Gate 4 trial is in progress; finish it or pass --restart.")
    report = state.load_scan()
    paras = report.get("paragraphs", {})
    from .queue_builder import needs_triage

    audits = state.load_audits()
    pools: dict[str, list[str]] = {t: [] for t in TIERS}
    for p in manuscript.paragraphs:
        pr = paras.get(p.id)
        if not pr or p.word_count < min_words:
            continue
        audit = audits.get(p.id)
        verified = bool(audit) and any(i.get("verified") for i in audit.get("issues", []))
        if needs_triage(pr, audit if verified else None):  # what next-batch would serve for editing
            pools["candidate"].append(p.id)
        elif pr.get("shape_signal_count", 0) == 2 or audit:
            pools["near"].append(p.id)
        elif not pr.get("findings"):
            pools["control"].append(p.id)
    rng = random.Random(seed)
    per = max(1, count // 3)
    picked: list[tuple[str, str]] = []
    for t in TIERS:
        pool = pools[t][:]
        rng.shuffle(pool)
        picked += [(pid, t) for pid in pool[:per]]
    rng.shuffle(picked)
    pmap = manuscript.paragraph_map()
    trial = {
        "created_at": utc_now_iso(), "seed": seed, "pool_sizes": {t: len(v) for t, v in pools.items()},
        "items": [{"n": i + 1, "paragraph_id": pid, "content_hash": pmap[pid].content_hash, "tier": t,
                   "text": pmap[pid].text, "label": None, "label_source": None} for i, (pid, t) in enumerate(picked)],
    }
    atomic_write_json(_path(state), trial)
    return trial


def passage_tag(item: dict[str, Any]) -> str:
    return str(item["content_hash"])[:6]


def blind_view(item: dict[str, Any]) -> str:
    """What the author sees: the passage number, a tag binding a label to this text, and the text."""
    return (f"--- Passage {item['n']} (tag {passage_tag(item)}) ---\n{item['text']}\n"
            "[F]ix (smells machine-made) · [V]oice (leave it) · [U]nsure")


def mark(state: ProjectState, n: int, label: str, source: str, tag: str | None = None) -> dict[str, Any]:
    trial = load_trial(state)
    if not trial:
        raise ValueError("No Gate 4 trial; run gate4-sample first.")
    key = label.strip().upper()[:1]
    if key not in LABELS:
        raise ValueError("Label must be F, V or U.")
    item = next((i for i in trial["items"] if i["n"] == n), None)
    if item is None:
        raise ValueError(f"No passage {n} in the trial.")
    if source != "terminal" and (tag or "") != passage_tag(item):
        raise ValueError(f"Tag does not match passage {n}: relay the tag shown with the text the author judged.")
    if source != "terminal" and item.get("label_source") == "terminal":
        raise ValueError(f"Passage {n} was labelled by the author at a terminal; a relayed label cannot replace it.")
    item.update({"label": LABELS[key], "label_source": source, "labelled_at": utc_now_iso()})
    atomic_write_json(_path(state), trial)
    return item


def _kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def report(state: ProjectState) -> dict[str, Any]:
    """Metrics from labels the author typed at a terminal; labels relayed through chat are reported
    beside them (`including_relayed`), never silently mixed in."""
    trial = load_trial(state)
    if not trial:
        raise ValueError("No Gate 4 trial; run gate4-sample first.")
    out = _metrics(state, trial["items"], {"terminal"})
    out["including_relayed"] = _metrics(state, trial["items"], {"terminal", "chat"})
    out["relayed_unverified"] = sum(1 for i in trial["items"] if i.get("label_source") == "chat")
    return out


def _metrics(state: ProjectState, items: list[dict[str, Any]], sources: set[str]) -> dict[str, Any]:
    labelled = [i for i in items if i.get("label") in {"fix", "voice"} and i.get("label_source") in sources]
    by_tier = {}
    for t in TIERS:
        ti = [i for i in labelled if i["tier"] == t]
        by_tier[t] = {"labelled": len(ti), "author_fix": sum(i["label"] == "fix" for i in ti),
                      "fix_rate": round(sum(i["label"] == "fix" for i in ti) / len(ti), 3) if ti else None}
    pairs = [(i["tier"] == "candidate", i["label"] == "fix") for i in labelled]
    rewrites = state.load_rewrites()
    fixed = [i for i in labelled if i["label"] == "fix"]
    outcomes = {"accepted_as_is": 0, "author_rewrote": 0, "kept_original": 0, "undecided": 0}
    for i in fixed:
        rec = rewrites.get(i["paragraph_id"]) or {}
        if rec.get("original_hash") not in {None, i["content_hash"]} and rec.get("status") != "applied":
            rec = {}
        if rec.get("status") in {"approved", "applied", "dismissed"} and rec.get("decided_by") not in {"terminal", "workbench"}:
            rec = {}  # a decision nobody present made is not the author's verdict
        st, src = rec.get("status"), rec.get("source", "llm")
        if st in {"approved", "applied"} and src == "llm":
            outcomes["accepted_as_is"] += 1
        elif st in {"approved", "applied"}:
            outcomes["author_rewrote"] += 1
        elif st == "dismissed":
            outcomes["kept_original"] += 1
        else:
            outcomes["undecided"] += 1
    decided = len(fixed) - outcomes["undecided"]
    return {
        "labelled": len(labelled), "unsure": sum(i.get("label") == "unsure" for i in items),
        "unlabelled": sum(not i.get("label") for i in items), "by_tier": by_tier,
        "queue_precision": by_tier["candidate"]["fix_rate"],
        "control_miss_rate": by_tier["control"]["fix_rate"],
        "cohens_kappa": _kappa(pairs),
        "triage_outcomes_on_fix": outcomes,
        "accept_without_edit": round(outcomes["accepted_as_is"] / decided, 3) if decided else None,
        "label_sources": sorted({i.get("label_source") for i in labelled if i.get("label_source")}),
    }
