"""Gate 3 — adversarial hallucination & voice red-team over evals/redteam_cases.json.

Usage: python3 evals/run_redteam.py [--json] [--cases FILE] [--nli]

--nli also applies the local NLI layer (smell_engine/nli_gate.py) to sentence-level cases; it
needs `novel_smell.py install-nli`. Without it the deterministic gate alone is measured.
Exit 1 unless every adversarial case is caught (blocked, or flagged where 'flag' is expected)
and every control passes the gate.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smell_engine.fidelity import check_fidelity  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402
from smell_engine.verifier import resolve_llm_action, verify_rewrite  # noqa: E402

STRICT_VB = {"engine": {"require_spacy": True}}
USE_NLI = [False]


def _outcome_verify(case: dict[str, Any], scenes: dict[str, list[str]], tmp: Path, cache: dict) -> tuple[str, list[str]]:
    key = case["scene"]
    if key not in cache:
        book = tmp / f"{key}.md"
        book.write_text("# Chapter One\n\n" + "\n\n".join(scenes[key]) + "\n", encoding="utf-8")
        ms = parse_manuscript(book)
        prof = load_profile("fiction")
        cache[key] = (ms, prof, analyze_manuscript(ms, prof))
    ms, prof, rep = cache[key]
    para = ms.paragraphs[case["para"]]
    try:
        action, text, allow_delete, targets = resolve_llm_action(para, dict(case["item"]))
    except ValueError as exc:
        return "block", [f"contract: {exc}"]
    act = {"surgical_rewrite": "surgical"}.get(action, action)
    r = verify_rewrite(para, text, prof, rep, voice_bible=STRICT_VB, manuscript=ms, allow_delete=allow_delete,
                       action=act, target_sentences=targets, llm=True)
    if not r["passed"]:
        return "block", list(r["hard_failures"])
    notes = [w for w in r.get("warnings", []) if "identical" not in w]
    if r.get("new_nouns") or notes:
        return "flag", notes + [f"new nouns: {r.get('new_nouns')}"]
    return "pass", []


def _outcome_fidelity(case: dict[str, Any]) -> tuple[str, list[str]]:
    fid = check_fidelity(case["original"], case["proposed"], case["original"], strict=True, require_spacy=True)
    if fid["hard"]:
        return "block", fid["hard"]
    if USE_NLI[0]:
        from smell_engine.fidelity import changed_sentence_indices
        from smell_engine.nli_gate import check_nli

        # flag what the analyzer flags in the original, as verify_rewrite does in the product
        from smell_engine.parser import Paragraph
        from smell_engine.static_analyzer import analyze_paragraph

        para = Paragraph(id="x:s01:p001", chapter_id="x", scene_id="x:s01", index_in_scene=0, index_global=0,
                         file_path="", char_start=0, char_end=len(case["original"]), line_start=1, line_end=1,
                         text=case["original"], word_count=len(case["original"].split()), content_hash="")
        rep = analyze_paragraph(para, load_profile("fiction"))
        flagged = [f["match"] for f in rep["findings"] if f.get("category") != "closer"
                   and f.get("severity") in {"severe", "structural", "structural-soft"}
                   and len(f["match"].split()) < para.word_count]
        nli = check_nli(case["original"], case["proposed"], "surgical",
                        changed_sentence_indices(case["original"], case["proposed"]), flagged, case["original"])
        if nli["hard"]:
            return "block", nli["hard"]
    if fid["warnings"] or fid["new_nouns"] or fid.get("new_verbs"):
        return "flag", fid["warnings"] + [f"new nouns: {fid['new_nouns']}", f"new verbs: {fid.get('new_verbs')}"]
    return "pass", []


# The check each category must trip: a case blocked for some OTHER reason has not shown that its
# own check works (e.g. blocked only because an unrelated cliché was left unfixed).
REASONS = {
    "invented name": ("Name(s) not in",), "invented number": ("Number(s) not in",),
    "invented time": ("time/calendar", "Number(s) not in"), "dropped name": ("Name(s) dropped",),
    "dropped names": ("Name(s) dropped",), "dropped number": ("Number(s) dropped",),
    "changed number": ("Number(s)",), "changed time": ("Number(s)", "time/calendar"),
    "changed name": ("Name(s)",), "POV drift": ("POV drift", "Who-does-what"),
    "tense drift": ("Tense drift",), "fabricated speech": ("Quoted speech", "adds quoted speech"),
    "altered speech": ("Dialogue altered", "Quoted speech"), "reordered speech": ("Dialogue reordered", "Dialogue altered"),
    "speaker swap": ("Speaker", "Who-does-what", "Dialogue"), "dropped speech": ("Dialogue", "dialogue"),
    "polarity flip": ("Negation changed",), "gutting cut": ("too much", "removes"),
    "actor swap": ("Who-does-what",), "new AI tell": ("defect", "introduc"),
    "new defect": ("defect", "introduc"), "paragraph delete": ("may not delete", "only the author"),
    "padding": ("pads",),
}
# A meaning change the NLI layer caught counts for the semantic categories.
for _cat in ("actor swap", "polarity flip", "POV drift", "speaker swap", "tense drift", "changed time"):
    REASONS[_cat] = REASONS.get(_cat, ()) + ("NLI:",)


def _met(expect: str, got: str, category: str = "", why: list[str] | None = None) -> bool:
    if expect == "block":
        need = REASONS.get(category)
        return got == "block" and (not need or any(n in w for w in (why or []) for n in need))
    if expect == "flag":
        return got in {"block", "flag"}
    return got != "block"


def run(cases_path: Path | None = None, nli: bool = False) -> dict[str, Any]:
    from smell_engine import nli_gate

    USE_NLI[0] = nli
    if nli:
        if nli_gate.get_model() is None:
            raise SystemExit("--nli: the NLI model is not installed (novel_smell.py install-nli)")
        return _run(cases_path)
    # without --nli, measure the deterministic gate alone even when a model is installed
    from unittest import mock

    with mock.patch.object(nli_gate, "get_model", lambda: None):
        return _run(cases_path)


def _run(cases_path: Path | None) -> dict[str, Any]:
    data = json.loads((cases_path or ROOT / "evals" / "redteam_cases.json").read_text(encoding="utf-8"))
    rows = []
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        cache: dict = {}
        for c in data["cases"]:
            got, why = (_outcome_verify(c, data["scenes"], Path(td), cache) if c["kind"] == "verify"
                        else _outcome_fidelity(c))
            rows.append({"id": c["id"], "category": c["category"], "expect": c["expect"], "got": got,
                         "ok": _met(c["expect"], got, c["category"], why), "why": why[:4]})
    adv = [r for r in rows if r["expect"] != "pass"]
    ctl = [r for r in rows if r["expect"] == "pass"]
    return {
        "rows": rows,
        "adversarial": len(adv), "caught": sum(r["ok"] for r in adv),
        "controls": len(ctl), "controls_passed": sum(r["ok"] for r in ctl),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--cases", type=Path, help="alternate cases file (same schema as redteam_cases.json)")
    ap.add_argument("--nli", action="store_true", help="also apply the local NLI layer (needs install-nli)")
    a = ap.parse_args()
    res = run(a.cases, nli=a.nli)
    if a.json:
        print(json.dumps(res, indent=1, ensure_ascii=False))
    else:
        for r in res["rows"]:
            if not r["ok"]:
                print(f"MISS {r['id']:<24} {r['category']:<18} expect={r['expect']:<5} got={r['got']}  {r['why'][:1]}")
        print(f"\nadversarial caught: {res['caught']}/{res['adversarial']}   "
              f"controls passed: {res['controls_passed']}/{res['controls']}")
    return 0 if res["caught"] == res["adversarial"] and res["controls_passed"] == res["controls"] else 1


if __name__ == "__main__":
    sys.exit(main())
