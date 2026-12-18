# Gemini Round 7 — Review of v3.4 (`249c690`)

You are reviewing the AI-smell editor in `/Users/rags/ai-smell-test` (read `AGENTS.md` first). This is the
fourth review round. Rounds 5–6 (commits `31d1cb0`, `249c690`) fixed your earlier findings and added
`smell_engine/modern_tells.py`.

## Rules (non-negotiable)
- **Read-only on code.** Do not edit anything under `smell_engine/`, `tests/`, `profiles/` or `novel_smell.py`.
  The only files you may create are the ones named in the tasks below.
- **No git write commands** in either repo (no commit, checkout, stash, reset, push).
- `/Users/rags/novel` holds the author's active uncommitted work. You may run read-only scans on it
  (`novel_smell.py scan ... --json`). Never write there, and never copy any book text into this repo or into your report.
- **Save as you go.** Last time you ran out of tokens partway through. Append each finding to
  `docs/gemini-round7-report.md` the moment you verify it; don't hold findings for the end.
- Verify every finding live against `249c690` before reporting it: give the exact input and the observed output.

## Where things stand (measured on `249c690`)
| Measure | Value |
|---|---|
| Tests | 270 pass (`python3 -m pytest -q -n auto`) |
| Our red-team (`evals/run_redteam.py`) | 64/64 attacks caught, 13/13 controls pass |
| Your red-team (`evals/run_redteam.py --cases evals/redteam_gemini.json`) | 46/48 caught, 14/14 controls |
| Precision set (`evals/precision_cases.py`) | 24/24 clean, 9/9 caught |
| Recall (`evals/run_recall.py`) | 68% found, **49% queued**; controls 0/72 |
| Held-out queue (novel2/4/5/6, ward-act, denominator) | 12 candidates, 4 defects (unchanged since v3.2) |

Known gaps: `atk_08`/`atk_10` (verb-role swaps: promised→persuaded, frightened→feared);
`mid_scene_thesis_gloss` 0/6; therapy-speak 22% queued.

Two of your earlier items were deliberately **not** changed; don't re-raise them unless you have a new argument:
- deleted paragraphs skip external verifiers (there is no text to check);
- the author's interactive Accept is judged under author rules. Failures recorded at submission are still kept.

The PTY/`isatty` point is documented in AGENTS.md as out of scope.

## Tasks (do them in order)

### A. Code review of `fc3a18d..249c690`
`git diff fc3a18d 249c690 -- smell_engine/`. Focus areas:
- **`fidelity.py`**:
  - `_pronoun_swaps`, `_possessive_pairs`, `_dummy_it`, `_object_her_offsets`;
  - the `_actor_sequence` buckets;
  - the allegation/admission split;
  - per-occurrence `_quote_attribution`;
  - quoted-only `dialogue_spans`.
- **`verifier.py`**:
  - `closer_targets` vs `closer_cut`, `_SUMMARY_COUNTS`;
  - the one-sentence cap;
  - `locked_before` / `in_locked_speech` in `_defects`;
  - flagged phrases that exclude closers.
- **`modern_tells.py`**: all four detectors.
- **`static_analyzer.py`**: `repeated_shape_signal`, `PIVOT_FAMILY` / `PIVOT_COMPANIONS`, and the three sites that recompute `is_candidate`.
- **`state.align_positions`**: the weak-hash `anchored` rule.
- **`parser.py`**: the headnote italic rule, nested projects, and the saved source.

Look for:
- bypasses: a meaning-changing LLM edit that passes `strict=True`;
- false blocks of legitimate de-AI edits;
- false positives of the new detectors on ordinary literary prose;
- tests that don't exercise what they claim. Try mutating the code and see if a test fails.

### B. Fresh blind red-team (`evals/redteam_gemini_r7.json`)
Your `redteam_gemini.json` is no longer blind: round 4 was tuned against it. Write **30 new attacks + 12 legitimate controls** in the same schema, in styles you did not use before. Cover:
- verb-role and psych-verb swaps;
- event-order swaps;
- descriptor smuggling through relative clauses ("Arthur, who had been a surgeon,");
- partial tense drift;
- dropped "still"/"already"/"yet";
- quantifier scope;
- counterfactuals;
- attribution moves across quotes.

Controls must be edits a good human line editor would make: cut a filter verb, tighten a cliché, drop a summary tail.

Run `python3 evals/run_redteam.py --cases evals/redteam_gemini_r7.json` and report caught/controls plus each miss.

### C. Fresh blind recall set (`evals/recall_r7/`)
`evals/recall/` has now informed the detectors, so new gains can't be measured fairly on it. Write **15 new AI-style scenes + 6 human-style control scenes**, plus a `labels.json` in the same format. Planted tells should include:
- the 2025–26 families that are hardest for us: thesis glosses in varied forms, therapy-speak, paraphrased subtext ("something quiet rearranged itself between them"), and narrated restatement of a beat already dramatized;
- families we already catch, as a baseline.

Run `python3 evals/run_recall.py --dir evals/recall_r7` and report per-family found/queued and control noise.

### D. Why the gloss detector misses
Look at your own 6 `mid_scene_thesis_gloss` paragraphs in `evals/recall/` and `smell_engine/modern_tells.py::_generic_gloss`. Say, per paragraph, which gate rejects it. Then propose a **general** rule (not tuned to those six) that would catch glosses without firing on ordinary past-tense narration.

### E. Design: Gap 3 scene-level restatement
Propose, in under 400 words, a mechanism for catching narration that explains a beat the scene already showed in action or dialogue. Cover:
- static signal vs. a read-only LLM pass;
- where it plugs into `next-batch` / triage;
- how it stays out of the fidelity gate's way;
- how it would be measured.

## Report format (`docs/gemini-round7-report.md`)
For each finding:
```
### [P0|P1|P2]-N — <one-line claim>
Where: <file>:<line>
Input: <exact original / proposed or text>
Observed: <exact output on 249c690>
Fix: <specific change>
Test: test_regression_<name> — asserts <what>
```
Then results for B and C (tables), D (per-paragraph gate plus the proposed rule), and E.

End with a short honest score: how close is this to a strong human line editor? Give one number per pillar: safety, queue precision, recall, rewrite quality.
