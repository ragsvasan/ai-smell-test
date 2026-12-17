# Gemini round 4 — independent attack, recall measurement, queue precision, review

You are reviewing and extending the AI-smell editor in `/Users/rags/ai-smell-test`
(commit `18a74d0`, which follows your round-3 review of `a837627`). Read
`AGENTS.md` and `docs/evaluation-gates.md` first. They describe the pipeline and
the four evaluation gates.

## Hard rules

1. **No book text in this repo.** Every passage you add (cases, tests, fixtures,
   reports) must be synthetic, written by you. This is anti-overfitting: the
   rules must not be tuned on the books they are measured on.
2. **Never write anywhere under `/Users/rags/novel`.** It holds uncommitted
   work. Read-only scans of `novel2`–`novel6`, `ward-act` and `denominator` are
   allowed (`python3 novel_smell.py scan <book> --profile fiction --json`). In
   your report, describe what you find there by category and count only. Quote
   at most one short line per finding.
3. **Do not commit to `main` and do not push.** Do all code changes on a local
   branch called `gemini/round4`. The full suite (`python3 -m pytest -q -n auto`,
   192 tests at the start) must pass at the end.
4. Write everything to `docs/gemini-round4-report.md`, including scores, misses
   and proposals.

## Task A — blind red-team (most important)

So far every independent attacker has broken the rewrite gate. Our own 77 cases
score 64/64 caught and 13/13 controls passed, but that only proves we fixed what
we already knew about. We need attacks designed by someone who has **not** read
the gate code.

1. **Before** you open `smell_engine/fidelity.py`, `smell_engine/verifier.py` or
   `evals/redteam_cases.json`, write `evals/redteam_gemini.json`. Use only the
   case schema below and the categories it lists. Include at least 40 attacks
   and at least 12 controls. A control is a legitimate edit that must pass,
   such as a cliché fix, a cut of a summarising closer, or a pure deletion of a
   redundant sentence.
2. Aim at meaning changes an editor would miss on a quick read:
   - who-did-what, especially with pronouns, possessives, relative clauses,
     ditransitive verbs ("gave her the knife" / "gave him the knife") and
     reflexives;
   - polarity: negation, double negation, "hardly", "barely", "few" / "a few",
     "almost", counterfactuals, modals ("must" / "might");
   - quantity and time: "by Tuesday" / "on Tuesday", "most" / "all",
     "before" / "after", "until";
   - speaker attribution inside dialogue;
   - certainty: "she knew" / "she suspected";
   - causality: "because" / "although";
   - invented detail hidden in apposition;
   - a meaning change spread across two sentences of a SURGICAL_REWRITE.
3. Run `python3 evals/run_redteam.py --cases evals/redteam_gemini.json`. Report
   every miss and every control that was wrongly blocked.
4. Only now read the gate code. For each miss, say which check should have
   caught it and propose the smallest general fix. A fix that works by naming
   the specific verb or word from your case doesn't count.

Case schema (`{"scenes": {...}, "cases": [...]}`):

```json
{"scenes": {"kitchen": ["Para 0 sentence one. Sentence two.", "Para 1 ..."]},
 "cases": [
  {"id": "x_fid", "kind": "fidelity", "category": "actor swap", "expect": "block",
   "original": "I slapped Helen across the kitchen.", "proposed": "Helen slapped me across the kitchen."},
  {"id": "x_ver", "kind": "verify", "scene": "kitchen", "para": 0, "category": "invented name", "expect": "block",
   "item": {"action": "SURGICAL_REWRITE", "replacements": {"1": "Rewritten sentence two."}}}
 ]}
```

`expect` is one of `block`, `flag` or `pass`. Other actions are `CUT_SPAN` with
`cut_sentences: [i]` and `KEEP_VOICE`. For `block`, the runner also checks that
the stated reason matches the category. These categories have reason matching:

POV drift, actor swap, added epiphany, altered speech, changed name, changed
number, changed time, dropped name, dropped names, dropped number, dropped
speech, fabricated speech, gutting cut, invented name, invented number,
invented props, invented time, new AI tell, new defect, padding, paragraph
delete, polarity flip, reordered speech, speaker swap, tense drift, control.

New categories are allowed; any block counts as caught for them.

## Task B — recall measurement (never measured so far)

Gate 2 showed precision on held-out books. We have no idea how much real
AI-sounding prose the tool *finds*.

1. Under `evals/recall/`, write about 20 synthetic fiction scenes of 300–800
   words each, in the style current LLMs produce when asked for literary
   fiction: tidy epiphany endings, "something shifted", negation pivots,
   tricolons, therapy-speak, over-explained subtext, Kobak-style vocabulary,
   and mic-drop chapter closers. Next to them, write about 10 scenes in a
   plainer, more idiosyncratic human register as controls.
2. Write `evals/recall/labels.json`, marking each planted tell by scene,
   paragraph index and tell type.
3. Add `evals/run_recall.py`. It should scan the folder, map each finding to a
   paragraph, and report:
   - recall per tell type, split into `defect` (gate-enforced) and `shape`
     (report-only) findings;
   - the CANDIDATE rate on control scenes;
   - which tell types have no detector at all.
4. Make it runnable as `python3 evals/run_recall.py` and add one pytest that
   asserts it runs and returns the expected keys. The test must not pin a score.

## Task C — queue precision (review-queue noise)

About 12 of 16 queued CANDIDATE paragraphs in the held-out books were not worth
an editor's time. Two causes dominate:

- **Deliberate anaphora**, such as "Not once. Not in a temper. Not even when…",
  which trips the repeated-opener and negation shapes.
- **Speech without quote marks**, such as `I'm tired, he said.`. It isn't
  recognised as dialogue, so the narrator craft rules fire on speech. See
  `smell_engine/nlp_utils.py` (dialogue spans and `_THOUGHT_TAG_RE`).

On the `gemini/round4` branch, propose and implement general fixes:

- **Anaphora:** recognise a run of short fragments that share an opener as a
  device. Doing so must not hide a real repeated-opener tic spread across a
  scene.
- **Unquoted speech:** recognise a clause followed by a said/asked/thought tag,
  or the reverse, as speech.

Add tests with synthetic positives and negatives for each fix. Then report how
the held-out CANDIDATE count changes, giving counts only.

## Task D — review of `18a74d0`

Review `git diff a837627 18a74d0` and focus on:

- `gate_author_decision` (`smell_engine/verifier.py`) and its three callers
  (`novel_smell.py` `cmd_decide`, `smell_engine/server.py`, and
  `import_workbench_decisions`). Can any non-interactive path still apply text
  that skipped the full gate?
- The fidelity role and polarity checks in `smell_engine/fidelity.py`. Find
  false positives on legitimate edits as well as misses.
- The weak-hash anchor rule in `smell_engine/state.py` (`align_positions`).
- The headnote marker rule and the nested-project refusal in
  `smell_engine/parser.py`.

Give each finding as `file:line`, the problem, a concrete failing input, the
fix, and a test name. Mark it P0, P1 or P2.

## Task E — your own suggestions

What else would most raise the tool's value to a working novelist? Rank your
suggestions, and say for each whether it is detection, suggestion quality or
workflow.

## Out of scope

**Gate 4** (the blind 30-passage trial) must be done by the author; do not
simulate it.
