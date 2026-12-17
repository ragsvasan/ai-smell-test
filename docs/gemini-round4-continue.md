# Gemini round 4 — finish D and E

Continue in `/Users/rags/ai-smell-test`, on branch `gemini/round4`. You finished
Tasks A–C of `docs/gemini-round4-prompt.md`; its hard rules still apply:

- no book text in the repo;
- never write under `/Users/rags/novel`;
- no commit to main and no push.

Do not change code in this session. It is review and writing only.

**Already measured. Do not re-run these; copy the figures into the report:**

- **A (your blind red-team):** 20/48 attacks caught, 12/14 controls passed.
  - **Misses:**
    - counterfactual (almost, nearly, could have);
    - modal (must → might);
    - temporal (by/on, before/after, until);
    - quantifier (most → all);
    - causality (because → although, unless → if);
    - certainty (knew → suspected; only flagged, not blocked);
    - speaker swap by untagged turn or by beat shift;
    - appositive invention;
    - "too X to Y" and "anything but" polarity.
  - **Controls wrongly blocked:**
    - `ctl_02` (idiom "without missing a beat");
    - `ctl_04` (litotes simplified).
- **B (finding AI prose):** across 107 planted tells, 54% got some finding, only 27% got a defect, and 33% reached the queue. Controls had 0% candidates. Four tell types have no detector at all: micro-fraction body beats, mid-scene thesis glosses, sensory synesthesia clichés and therapy-speak dialogue.
- **C (queue noise):** on the held-out books, CANDIDATEs fell from 16 to 12 (novel4 went from 9 to 5) and defects did not change. novel3 was skipped because the source was ambiguous. All 199 tests pass.

## Task D — review of `18a74d0`

Do this as in the original prompt: review `git diff a837627 18a74d0`, covering
`gate_author_decision` and its three callers, the fidelity role and polarity
checks, `align_positions` weak hashes, and the parser marker and nested-project
rules.

Also review your own branch diff (`git diff 18a74d0`), in particular:

- whether the wider `dialogue_spans` (unquoted speech) can make the fidelity
  gate treat narration as speech, or speech as narration;
- whether the hard-coded verb list in `_FINITE_AUX_OR_VERB_RE` should use the
  spaCy parse that is already loaded.

Use the format `file:line`, problem, failing input, fix, test name, and rate
each finding P0, P1 or P2.

## Task A follow-up — fix design (no code)

Group the 28 misses and 2 false blocks by mechanism. For each group, propose
one general check, say whether it should block or flag, and name the
legitimate edits it must not block. A check that names a particular test
word doesn't count.

## Task E — your suggestions

Rank them, and label each as detection, suggestion quality or workflow.
Include how to close the four tell types that have no detector.

## Output

Write `docs/gemini-round4-report.md`, with sections A–E plus the follow-up
design, and give the figures above verbatim. Keep it under about 2,500 words.
