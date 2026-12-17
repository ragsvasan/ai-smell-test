"""Task B — Recall benchmark runner over synthetic LLM-style and human-control scenes.

Usage:
    python3 evals/run_recall.py [--dir evals/recall] [--profile fiction] [--json]

Scans the synthetic scene corpus under `evals/recall/`, maps every static finding and
structural note to `(scene_filename, paragraph_index)`, and reports:
  1. Recall per tell type, split into `defect` (gate-enforced) and `shape` (report-only);
  2. The CANDIDATE rate on plain/idiosyncratic human control scenes;
  3. Tell types that currently have no detector coverage at all (0% recall).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402

DEFAULT_RECALL_DIR = ROOT / "evals" / "recall"

# Known detector rule IDs / structural note codes per tell family.
# Used when a paragraph carries multiple planted labels (e.g. negation_pivot + epistemic_hedge)
# so a hit on one tell is not misattributed to a different tell on the same paragraph, while
# still allowing newly added rules matching the tell's keyword stem to count automatically.
TELL_DETECTOR_RULES: dict[str, tuple[set[str], tuple[str, ...]]] = {
    "something_shifted": (
        {"fiction_subtext_overexplain"},
        ("shift", "subtext"),
    ),
    "overexplained_subtext": (
        {"fiction_subtext_overexplain"},
        ("subtext", "unspoken"),
    ),
    "negation_pivot": (
        {
            "fiction_dash_antithesis",
            "fiction_soft_dash_negation",
            "fiction_staccato_negation",
            "binary_symmetry",
            "antithesis_framing",
        },
        ("negation", "antithesis", "symmetry", "contrast"),
    ),
    "tricolon": (
        {"TRI"},
        ("tricolon",),
    ),
    "kobak_vocabulary": (
        {"kobak_corpus", "puffed_up_relevance", "academic_bloat"},
        ("kobak", "corpus", "puffed", "academic"),
    ),
    "tidy_epiphany": (
        {
            "fiction_tidy_epiphany",
            "closer_thesis_wrap",
            "closer_sententious_moral",
            "closer_foreshadow_wink",
            "closer_circular_bookend",
            "closer_binary_button",
        },
        ("epiphany", "thesis", "moral"),
    ),
    "mic_drop_closer": (
        {
            "closer_mic_drop",
            "closer_cinematic_fade",
            "closer_thesis_wrap",
            "closer_sententious_moral",
            "closer_foreshadow_wink",
            "closer_circular_bookend",
            "closer_binary_button",
            "fiction_tidy_epiphany",
        },
        ("closer_", "mic_drop"),
    ),
    "stock_body_cliche": (
        {
            "fiction_breath_body_cliche",
            "fiction_purple_imagery",
            "cliche_stock_emotion",
            "cliche_dead_idiom",
        },
        ("body", "breath", "cliche", "purple"),
    ),
    "participial_beat_stack": (
        {"fiction_participial_tail", "ING"},
        ("participial",),
    ),
    "epistemic_hedge": (
        {
            "fiction_something_closer_to",
            "fiction_kind_of_qualifier",
            "fiction_meta_honesty",
            "hedge_stacking",
            "craft_stacked_qualifier",
        },
        ("hedge", "qualifier", "closer_to", "meta_honesty"),
    ),
    "therapy_speak_dialogue": (
        set(),
        ("therapy", "psycholog", "dialogue_register"),
    ),
    "sensory_synesthesia_cliche": (
        set(),
        ("synesthesia", "sensory_abstract"),
    ),
    "micro_fraction_body_beat": (
        set(),
        ("fraction", "micro_beat", "imperceptib"),
    ),
    "mid_scene_thesis_gloss": (
        set(),
        ("mid_scene", "aphorism", "gloss"),
    ),
}


def _matches_tell_family(tell_type: str, signal_id: str) -> bool:
    """True if `signal_id` (a rule_id or structural_note code) targets `tell_type`."""
    spec = TELL_DETECTOR_RULES.get(tell_type)
    if spec is None:
        return True  # unknown custom tell type: accept any signal on that paragraph
    exact_ids, stems = spec
    if signal_id in exact_ids:
        return True
    low = signal_id.lower()
    return any(st in low for st in stems)


def evaluate_recall(
    recall_dir: str | Path = DEFAULT_RECALL_DIR,
    profile_name: str = "fiction",
) -> dict[str, Any]:
    """Scan `recall_dir`, align findings to `labels.json`, and compute recall & control noise."""
    rdir = Path(recall_dir).expanduser().resolve()
    labels_path = rdir / "labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Recall labels not found: {labels_path}")

    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    ai_scene_names = set(meta.get("ai_scenes", []))
    control_scene_names = set(meta.get("control_scenes", []))
    labels: list[dict[str, Any]] = list(meta.get("labels", []))

    manuscript = parse_manuscript(rdir)
    profile = load_profile(profile_name)
    report = analyze_manuscript(manuscript, profile)

    # Map (scene_filename, 0-based paragraph index in that file) -> paragraph report
    para_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    per_file_counter: dict[str, int] = defaultdict(int)
    for para in manuscript.paragraphs:
        fname = Path(para.file_path).name
        idx = per_file_counter[fname]
        per_file_counter[fname] += 1
        para_by_key[(fname, idx)] = report["paragraphs"][para.id]

    by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "planted": 0,
            "defect_hits": 0,
            "shape_only_hits": 0,
            "any_shape_hits": 0,
            "detected_total": 0,
            "surfaced_as_candidate": 0,
            "para_any_finding": 0,
        }
    )

    total_planted = 0
    total_defect = 0
    total_shape_only = 0
    total_detected = 0
    total_surfaced_cand = 0

    for entry in labels:
        scene = entry["scene"]
        p_idx = int(entry["paragraph_index"])
        ttype = entry["tell_type"]
        pr = para_by_key.get((scene, p_idx))
        if pr is None:
            raise KeyError(f"Labeled paragraph ({scene}, {p_idx}) not found in parsed recall corpus.")

        findings = pr.get("findings", [])
        notes = pr.get("structural_notes", [])

        matched_defects = [
            f["rule_id"] for f in findings
            if f.get("tier") == "defect" and _matches_tell_family(ttype, f["rule_id"])
        ]
        matched_shapes = [
            f["rule_id"] for f in findings
            if f.get("tier") == "shape" and _matches_tell_family(ttype, f["rule_id"])
        ] + [
            n["code"] for n in notes
            if _matches_tell_family(ttype, n["code"])
        ]

        has_def = len(matched_defects) > 0
        has_shp = len(matched_shapes) > 0
        detected = has_def or has_shp
        para_any = bool(findings or notes)
        is_cand = bool(pr.get("is_candidate"))

        bucket = by_type[ttype]
        bucket["planted"] += 1
        if has_def:
            bucket["defect_hits"] += 1
        if has_shp:
            bucket["any_shape_hits"] += 1
        if not has_def and has_shp:
            bucket["shape_only_hits"] += 1
        if detected:
            bucket["detected_total"] += 1
        if detected and is_cand:
            bucket["surfaced_as_candidate"] += 1
        if para_any:
            bucket["para_any_finding"] += 1

        total_planted += 1
        if has_def:
            total_defect += 1
        elif has_shp:
            total_shape_only += 1
        if detected:
            total_detected += 1
        if detected and is_cand:
            total_surfaced_cand += 1

    per_tell_type: dict[str, dict[str, Any]] = {}
    no_detector_tell_types: list[str] = []

    for ttype in sorted(by_type):
        b = by_type[ttype]
        n = max(b["planted"], 1)
        def_rec = round(b["defect_hits"] / n, 3)
        shp_only_rec = round(b["shape_only_hits"] / n, 3)
        any_shp_rec = round(b["any_shape_hits"] / n, 3)
        tot_rec = round(b["detected_total"] / n, 3)
        cand_rec = round(b["surfaced_as_candidate"] / n, 3)
        spec = TELL_DETECTOR_RULES.get(ttype)
        has_configured_rules = spec is None or bool(spec[0])
        if b["detected_total"] == 0 and not has_configured_rules:
            no_detector_tell_types.append(ttype)
        elif b["detected_total"] == 0:
            no_detector_tell_types.append(ttype)
        per_tell_type[ttype] = {
            "planted": b["planted"],
            "defect_hits": b["defect_hits"],
            "shape_hits": b["any_shape_hits"],
            "shape_only_hits": b["shape_only_hits"],
            "detected_total": b["detected_total"],
            "surfaced_as_candidate": b["surfaced_as_candidate"],
            "defect_recall": def_rec,
            "shape_recall": shp_only_rec,
            "any_shape_recall": any_shp_rec,
            "total_recall": tot_rec,
            "candidate_recall": cand_rec,
            "has_detector": b["detected_total"] > 0 or has_configured_rules,
        }

    # Control scenes: CANDIDATE rate (by paragraph and by scene)
    ctrl_paras = [
        pr for (fname, _idx), pr in para_by_key.items()
        if fname in control_scene_names
    ]
    ctrl_cands = [pr for pr in ctrl_paras if pr.get("is_candidate")]
    ctrl_defects = [pr for pr in ctrl_paras if pr.get("has_defect")]
    ctrl_scenes_with_cand = {
        fname for (fname, _idx), pr in para_by_key.items()
        if fname in control_scene_names and pr.get("is_candidate")
    }

    ai_paras = [
        pr for (fname, _idx), pr in para_by_key.items()
        if fname in ai_scene_names
    ]
    ai_cands = [pr for pr in ai_paras if pr.get("is_candidate")]

    denom = max(total_planted, 1)
    return {
        "profile": profile_name,
        "ai_scene_count": len(ai_scene_names),
        "control_scene_count": len(control_scene_names),
        "overall": {
            "planted_tells": total_planted,
            "defect_hits": total_defect,
            "shape_only_hits": total_shape_only,
            "detected_total": total_detected,
            "surfaced_as_candidate": total_surfaced_cand,
            "defect_recall": round(total_defect / denom, 3),
            "shape_recall": round(total_shape_only / denom, 3),
            "total_recall": round(total_detected / denom, 3),
            "candidate_recall": round(total_surfaced_cand / denom, 3),
            "ai_paragraphs": len(ai_paras),
            "ai_candidate_paragraphs": len(ai_cands),
            "ai_paragraph_candidate_rate": round(len(ai_cands) / max(len(ai_paras), 1), 3),
        },
        "per_tell_type": per_tell_type,
        "no_detector_tell_types": no_detector_tell_types,
        "controls": {
            "control_scenes": len(control_scene_names),
            "control_paragraphs": len(ctrl_paras),
            "candidate_paragraphs": len(ctrl_cands),
            "defect_paragraphs": len(ctrl_defects),
            "scenes_with_candidate": len(ctrl_scenes_with_cand),
            "paragraph_candidate_rate": round(len(ctrl_cands) / max(len(ctrl_paras), 1), 4),
            "scene_candidate_rate": round(len(ctrl_scenes_with_cand) / max(len(control_scene_names), 1), 3),
        },
    }


def _format_table(res: dict[str, Any]) -> str:
    lines: list[str] = []
    ov = res["overall"]
    lines.append(
        f"Recall benchmark ({res['ai_scene_count']} AI scenes, {res['control_scene_count']} control scenes, "
        f"profile={res['profile']})"
    )
    lines.append("=" * 88)
    lines.append(
        f"{'Tell Type':<28} {'Planted':>7} {'Defect':>12} {'Shape-Only':>12} {'Combined':>12} {'Queued':>12}"
    )
    lines.append("-" * 88)
    for ttype, row in res["per_tell_type"].items():
        p = row["planted"]
        d_str = f"{row['defect_hits']}/{p} ({round(row['defect_recall']*100)}%)"
        s_str = f"{row['shape_only_hits']}/{p} ({round(row['shape_recall']*100)}%)"
        t_str = f"{row['detected_total']}/{p} ({round(row['total_recall']*100)}%)"
        c_str = f"{row['surfaced_as_candidate']}/{p} ({round(row['candidate_recall']*100)}%)"
        lines.append(f"{ttype:<28} {p:>7} {d_str:>12} {s_str:>12} {t_str:>12} {c_str:>12}")
    lines.append("-" * 88)
    p_all = ov["planted_tells"]
    lines.append(
        f"{'OVERALL':<28} {p_all:>7} "
        f"{ov['defect_hits']}/{p_all} ({round(ov['defect_recall']*100)}%){'':>0} "
        f"{ov['shape_only_hits']}/{p_all} ({round(ov['shape_recall']*100)}%){'':>0} "
        f"{ov['detected_total']}/{p_all} ({round(ov['total_recall']*100)}%){'':>0} "
        f"{ov['surfaced_as_candidate']}/{p_all} ({round(ov['candidate_recall']*100)}%)"
    )
    lines.append("")
    ctrl = res["controls"]
    lines.append(
        f"Control CANDIDATE rate: {ctrl['candidate_paragraphs']}/{ctrl['control_paragraphs']} paragraphs "
        f"({round(ctrl['paragraph_candidate_rate']*100, 1)}%), "
        f"{ctrl['scenes_with_candidate']}/{ctrl['control_scenes']} scenes "
        f"({round(ctrl['scene_candidate_rate']*100, 1)}%), "
        f"defect paragraphs={ctrl['defect_paragraphs']}"
    )
    none_list = ", ".join(res["no_detector_tell_types"]) or "(none)"
    lines.append(f"Tell types with NO detector coverage (0% recall): {none_list}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure static recall on synthetic AI and human control scenes.")
    ap.add_argument("--dir", default=str(DEFAULT_RECALL_DIR), help="Path to recall corpus folder")
    ap.add_argument("--profile", default="fiction", choices=["fiction", "nonfiction", "hybrid"])
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    res = evaluate_recall(args.dir, profile_name=args.profile)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(_format_table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
