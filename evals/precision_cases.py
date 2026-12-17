"""Gate 2 companion — synthetic defect-precision set (book-free).

clean: grammatical, ordinary literary English that must raise NO defect-tier finding.
defect: sentences that must raise the named defect rule.
Usage: python3 evals/precision_cases.py   (exit 1 on any miss)
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402

CLEAN = [
    "The clerk, however, did not look up from the ledger.",
    "His wife, therefore, signed the papers alone.",
    "You would of course have to ask her yourself.",
    "The tugboat towed the line of barges past the pier.",
    "The horses were chomping at the bit by noon.",
    "It was an historic vote, and the hall knew it.",
    "She wanted an uninterrupted hour with the manuscript.",
    "It was an unimportant detail, or so he told himself.",
    "She sat at the end of the bench, not watching him and not not watching him.",
    "He had never been looked at at a party like that.",
    "They walked in in the middle of the second act.",
    "He worked the way he had worked in Chicago before the stroke.",
    "She smiled the way she always smiled at strangers on trains.",
    "The room was completely empty when we got back.",
    "He nodded his head once and went back to the paper.",
    "The notice came in a black border, and I knew the border before I read a word.",
    "It was a unique arrangement, and a useful one.",
    "She took an hour, then a European train, then a one-way ticket home.",
    "What it is is a problem of money.",
    "He told her her coat was on the chair.",
    "It was a so-so dinner, and nobody said otherwise.",
    "“No, no,” she said. “Not like that.”",
    "They had had enough of the rain by Thursday.",
    "An eleven-year-old boy held the door for an 80-year-old woman.",
]

DEFECT = [
    ("She walked into the the kitchen and sat down.", "grammar_doubled_word"),
    ("He handed me a apple from the bowl.", "grammar_article_mismatch"),
    ("It was an flat for students, nothing more.", "grammar_article_mismatch"),
    ("I could of told you that last week.", "grammar_eggcorn_of"),
    ("For all intensive purposes the meeting was over.", "grammar_eggcorn_idiom"),
    ("I was tired, however, I went to the party anyway.", "grammar_comma_splice"),
    ("She waited with baited breath for the verdict.", "grammar_eggcorn_idiom"),
    ("He gave her free reign over the budget.", "grammar_eggcorn_idiom"),
    ("We drove to to the coast on Sunday.", "grammar_doubled_word"),
]


def _defects(text: str) -> list[str]:
    with tempfile.TemporaryDirectory() as td:
        book = Path(td) / "p.md"
        book.write_text(f"# Ch\n\n{text}\n\nThe end.\n", encoding="utf-8")
        ms = parse_manuscript(book)
        rep = analyze_manuscript(ms, load_profile("fiction"))
        return [f["rule_id"] for f in rep["paragraphs"][ms.paragraphs[0].id]["findings"] if f.get("tier") == "defect"]


def run() -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        false_pos = [(s, d) for s in CLEAN if (d := _defects(s))]
        missed = [(s, rid, d) for s, rid in DEFECT if rid not in (d := _defects(s))]
    return {"clean": len(CLEAN), "false_positives": false_pos, "defects": len(DEFECT), "missed": missed}


def main() -> int:
    res = run()
    for s, d in res["false_positives"]:
        print(f"FALSE POSITIVE {d}: {s}")
    for s, rid, d in res["missed"]:
        print(f"MISSED {rid} (got {d}): {s}")
    print(f"clean passed {res['clean'] - len(res['false_positives'])}/{res['clean']}   "
          f"defects caught {res['defects'] - len(res['missed'])}/{res['defects']}")
    return 0 if not res["false_positives"] and not res["missed"] else 1


if __name__ == "__main__":
    sys.exit(main())
