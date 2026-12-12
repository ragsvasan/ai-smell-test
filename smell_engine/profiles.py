"""Genre profile and rule/corpus loader.

Shares rules.json and corpus.json from the repo root so the legacy lint.py CLI,
web SPA, and novel-scale hybrid engine stay aligned on one transparent ruleset.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "profiles"

DEFAULT_THRESHOLDS: dict[str, float | int] = {
    "density_moderate": 3.0,
    "density_high": 8.0,
    "em_dash_per_1000w_warn": 13.0,
    "antithesis_per_1000w_warn": 1.8,
    "tricolon_per_1000w_warn": 2.5,
    "burstiness_std_dev_min": 3.8,
    "paragraph_uniformity_cv": 0.30,
    "adverb_tag_ratio_warn": 0.20,
    "nominalization_ratio_warn": 0.085,
    "echo_min_chapters": 3,
    "echo_min_count": 4,
}


@dataclass(frozen=True)
class CompiledRule:
    id: str
    name: str
    severity: str  # "severe" | "structural" | "structural-soft" | "custom"
    regex: re.Pattern[str]
    message: str
    source: str = "base"


@dataclass
class LoadedProfile:
    name: str
    description: str
    rules: list[CompiledRule]
    corpus_regex: re.Pattern[str] | None
    corpus_words: set[str]
    thresholds: dict[str, float | int] = field(default_factory=dict)


def _compile_rule(raw: dict[str, Any], source: str) -> CompiledRule:
    flags = re.IGNORECASE if "i" in raw.get("flags", "gi") else 0
    if "m" in raw.get("flags", ""):
        flags |= re.MULTILINE
    return CompiledRule(
        id=raw["id"],
        name=raw["name"],
        severity=raw["severity"],
        regex=re.compile(raw["pattern"], flags),
        message=raw["message"],
        source=source,
    )


def _load_profile_json(name: str, seen: set[str]) -> tuple[dict[str, Any], list[CompiledRule]]:
    if name in seen:
        return {}, []
    seen.add(name)

    path = PROFILES_DIR / f"{name}.json"
    if not path.exists():
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []
        raise FileNotFoundError(
            f"Unknown profile '{name}'. Expected {path}. Available: {', '.join(available) or 'none'}"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    rules: list[CompiledRule] = []
    thresholds: dict[str, Any] = {}

    for parent in data.get("extends", []):
        parent_meta, parent_rules = _load_profile_json(parent, seen)
        thresholds.update(parent_meta.get("thresholds", {}))
        rules.extend(parent_rules)

    thresholds.update(data.get("thresholds", {}))
    for r in data.get("rules", []):
        rules.append(_compile_rule(r, source=name))

    meta = {
        "description": data.get("_description", ""),
        "include_base_rules": data.get("include_base_rules", True),
        "exclude_base_rule_ids": data.get("exclude_base_rule_ids", []),
        "thresholds": thresholds,
    }
    return meta, rules


def load_corpus_data(root: Path = REPO_ROOT) -> tuple[re.Pattern[str] | None, set[str]]:
    path = root / "corpus.json"
    if not path.exists():
        return None, set()
    data = json.loads(path.read_text(encoding="utf-8"))
    words = [w.strip().lower() for w in data.get("words", []) if w.strip()]
    if not words:
        return None, set()
    pattern = "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))
    return re.compile(r"\b(" + pattern + r")\b", re.IGNORECASE), set(words)


def load_profile(
    profile_name: str = "hybrid",
    custom_rules_path: Path | None = None,
    root: Path = REPO_ROOT,
) -> LoadedProfile:
    """Load rules + Kobak corpus + thresholds for fiction, nonfiction, or hybrid."""
    meta, profile_rules = _load_profile_json(profile_name, set())
    excluded = set(meta.get("exclude_base_rule_ids", []))

    combined: list[CompiledRule] = []
    seen_ids: set[str] = set()

    if meta.get("include_base_rules", True):
        base_path = root / "rules.json"
        if base_path.exists():
            base_data = json.loads(base_path.read_text(encoding="utf-8"))
            for r in base_data.get("rules", []):
                if r["id"] in excluded or r["id"] in seen_ids:
                    continue
                combined.append(_compile_rule(r, source="base"))
                seen_ids.add(r["id"])

    for r in profile_rules:
        if r.id in seen_ids:
            continue
        combined.append(r)
        seen_ids.add(r.id)

    if custom_rules_path and custom_rules_path.exists():
        cdata = json.loads(custom_rules_path.read_text(encoding="utf-8"))
        for r in cdata.get("rules", []):
            if r["id"] in seen_ids:
                continue
            combined.append(_compile_rule(r, source="custom"))
            seen_ids.add(r["id"])

    # Sort so severe rules claim overlapping spans before structural/soft rules
    sev_order = {"severe": 0, "structural": 1, "custom": 2, "structural-soft": 3}
    combined.sort(key=lambda r: sev_order.get(r.severity, 9))

    corpus_regex, corpus_words = load_corpus_data(root)
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(meta.get("thresholds", {}))

    return LoadedProfile(
        name=profile_name,
        description=meta.get("description", ""),
        rules=combined,
        corpus_regex=corpus_regex,
        corpus_words=corpus_words,
        thresholds=thresholds,
    )
