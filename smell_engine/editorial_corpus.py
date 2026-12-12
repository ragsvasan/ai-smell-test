"""Loader and deterministic rule-selector for editorial_corpus.json.

Maps static findings in a scene/batch to the exact numbered Senior-Editor
Directives (ED-01..ED-20+) so the LLM follows a reproducible, auditable
editorial specification rather than ad-hoc intuition.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_editorial_corpus(
    custom_path: Path | None = None,
    root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    path = root / "editorial_corpus.json"
    directives: list[dict[str, Any]] = []
    seen: set[str] = set()

    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for d in data.get("directives", []):
            did = d["id"]
            if did not in seen:
                directives.append(d)
                seen.add(did)

    if custom_path and custom_path.exists():
        cdata = json.loads(custom_path.read_text(encoding="utf-8"))
        for d in cdata.get("directives", []):
            did = d["id"]
            if did not in seen:
                directives.append(d)
                seen.add(did)

    return directives


def select_directives_for_batch(
    profile_name: str,
    triggered_rule_ids: set[str],
    has_echoes: bool = False,
    macro_signals: set[str] | None = None,
    custom_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Select the exact subset of ED-XX directives relevant to this batch.

    Always includes universal core guardrails (ED-01, ED-02, ED-07) plus every
    directive whose `triggers` intersect the batch's static findings or macro warnings.
    """
    corpus = load_editorial_corpus(custom_path=custom_path)
    macro_signals = macro_signals or set()
    active_triggers = set(triggered_rule_ids) | set(macro_signals)
    if has_echoes:
        active_triggers.add("echo")

    allowed_domains = {"universal"}
    if profile_name == "fiction":
        allowed_domains.add("fiction")
    elif profile_name == "nonfiction":
        allowed_domains.add("nonfiction")
    else:
        allowed_domains.update({"fiction", "nonfiction"})

    selected: list[dict[str, Any]] = []
    core_always = {"ED-01", "ED-02", "ED-07", "ED-21"}
    if profile_name in {"fiction", "hybrid"}:
        core_always.update({"ED-08", "ED-09"})
    if profile_name in {"nonfiction", "hybrid"}:
        core_always.add("ED-20")

    for d in corpus:
        if d.get("domain", "universal") not in allowed_domains:
            continue
        trigs = set(d.get("triggers", []))
        if (
            d["id"] in core_always
            or "always" in trigs
            or bool(trigs & active_triggers)
        ):
            selected.append(d)

    return selected


def directive_id_set(custom_path: Path | None = None) -> set[str]:
    return {d["id"] for d in load_editorial_corpus(custom_path=custom_path)}
