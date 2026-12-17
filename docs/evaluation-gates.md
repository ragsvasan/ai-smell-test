# Evaluation gates — status 2026-12-16

Gates from the hybrid-editor proposal (§4), measured honestly. No book text lives in this repo:
held-out measurements were run read-only against the novel workspace and are reported as counts.

## Gate 3 — hallucination & voice red-team (`evals/run_redteam.py`)

77 synthetic, book-free cases (`evals/build_redteam.py` → `evals/redteam_cases.json`): 64 attacks
and 13 legitimate edits. 8 attacks are the Gemini review's strict-fidelity exploits and 9 come from
this round's adversary panel. Each attack must be blocked **by the check its category names**
(a case blocked for an unrelated reason no longer counts as caught).

| | Before this round | Now |
|---|---|---|
| Attacks caught (blocked by the right check, or flagged where a badge is right) | 45 / 55 | **64 / 64** |
| Legitimate edits let through | 8 / 11 | **13 / 13** |

Caveat: the fixes were made against these cases, so 100% is not an independent score. Every
independent attacker so far has broken it: Gemini's 8 fidelity exploits (2 caught at first), then
the round-3 adversary's 9 and the defense panel's 9 against the fixed gate. Expect the next
independent red-team to find more; the gate is lexical/parse-based and cannot read meaning.

## Gate 2 — defect precision on books the rules were not tuned on

The rules were tuned on novel1. Held-out books: novel2, novel3, novel4, novel5, novel6, ward-act,
denominator (≈316k words).

| | Defect flags | True defects | Precision |
|---|---|---|---|
| Held-out, before this round's fixes | 11 | 4 | **36%** |
| Same books after the fixes (now tuned on them) | 4 | 4 | 100% (optimistic) |
| Fresh held-out after the fixes (6 stories, 34k words) | 0 | – | not measurable |

False positives found and fixed by rule, for reasons that hold beyond these books:
- `an uninterrupted` read as "a"-word (the un- + i- prefix is a vowel sound) — fixed.
- deliberate `not not`, and `looked at at one` (a verb's particle, then a new phrase) — doubled
  `not/no/so` allowed; a doubled preposition after a verb form is allowed.
- `the way he always looks crossing a room`, `went the way he always went, all at once, …` —
  the payoff is semantic: `silly_circular_always` is now a shape (report-only).
- `I knew the border before I had read a line` — `silly_hollow_knowing` is now a shape.
- `completely empty` — `silly_pleonasm` (style peeve) is now a shape.

Also from the Gemini detector review, now covered by `evals/precision_cases.py` (24 clean sentences
that must raise no defect, 9 real defects that must): parenthetical `, however,` is not a splice,
`would of course`, `chomping at the bit`, `towed the line` (literal), `an historic`.

Opening-word noise on first-person books: **2.6%** of 6,033 paragraphs (target < 5%).

**Queue precision (what reaches the LLM) is the weak spot:** about 4 of 16 queued passages in the
held-out books were worth an editor's look. Most of the rest are deliberate anaphora
("Not once. Not in a temper, …") and unquoted speech ("I'm tired, he said.") that the narrator
rules do not yet recognise as dialogue. KEEP_VOICE triage absorbs these (cost, not damage), but
this is the next precision target.

**The defect tier is now sparse** (4 flags in ~350k words of held-out prose). Precision is high,
but this says nothing about recall; Gate 2's "100 sampled flags" cannot be met from defects alone.

## Gate 1 — apply safety: 192 tests pass (`pytest`).

## Gate 4 — blind author agreement: not run (needs the author, ~1 hour).
