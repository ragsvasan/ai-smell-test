---
name: edit
description: The full editor for the active book. It works the way a human editor does, in order. First a developmental read (what each scene is for, what changes, stakes, repeated beats, sag points, arcs, plot holes, motivation that does not track, where the reader lacks context, threads never paid off), ending in an editorial letter. Then the line edit (AI-prose tells, edits behind the fidelity and meaning gate), a line-craft pass (filter verbs, tag adverbs, walls of text, semicolon clots), and a copyedit against the book's own style sheet (spelling convention, names, hyphenation, numbers, punctuation). It serves ONE next step at a time and rescans on its own. Use it whenever the user says "/edit", "edit the book", "be my editor", "what's next", "next", "keep editing", "give me the editorial letter", "copyedit this", "line edit", "developmental edit", or wants editorial feedback on the active project. Do NOT use it for drafting new scenes (/new-scene), for real-world facts (/fact-check), timeline arithmetic (/chronology-audit), internal contradictions (/continuity-audit) or drift from the notes (/fidelity-audit). /edit points to those passes at the end, and it never replaces them.
---

# Skill: edit

One command, one next step. Every edit is still the author's: nothing reaches a draft until they
say accept. The engine is `/Users/rags/ai-smell-test/novel_smell.py`. A workspace root resolves to
the active project (`tools/.active-project` / `NOVEL_PROJECT`).

## The loop

1. Run:
   ```
   python3 /Users/rags/ai-smell-test/novel_smell.py edit /Users/rags/novel
   ```
   It rescans if the text changed, prints a status line, and gives ONE step with what to do. If it
   exits with SOURCE AMBIGUOUS, ask the author which copy is canonical, then run
   `scan /Users/rags/novel --source drafts` once.
2. Do that step (below), then run `edit` again. Keep going until the author stops you or the step is
   `done`. Do not ask permission between steps that need no decision from the author; just continue.

## The steps

- **read_scenes (developmental).** Read the scene in the packet whole, as a critical
  acquisitions-grade editor: no praise and no padding, and an empty list when nothing applies.
  Fill one card per scene exactly as the packet's schema says, quoting verbatim. Submit it with
  `submit-devcards /Users/rags/novel --input /tmp/cards.json` (exit 2 = some quotes were not
  verbatim and were dropped; fix and resubmit if they mattered). Do not show cards to the author one
  by one; keep reading.
- **letter_ready.** The editorial letter has been written to `<project>/notes/editorial-letter.md`.
  Walk the author through it, highest severity first, one point at a time. It is advice: structure
  is the author's to change, and you never rewrite scenes from it unasked.
- **triage_packet (line edit) / craft_packet (line craft).** Triage every CANDIDATE with one action,
  in this order of preference:
  1. `KEEP_VOICE` (+defense)
  2. `CUT_SPAN`
  3. `TRIM_CLAUSE` (delete the exact clause; zero new words)
  4. `SURGICAL_REWRITE`, last resort.

  Submit with `submit-rewrites`. Most flagged shapes in good fiction are voice: KEEP_VOICE is a
  real answer, not a failure.
- **review_one.** Show the author ONE passage:
  `review-one /Users/rags/novel --filter suggested --index 0`. Wait for their word, then
  `decide --id <pid> --action accept|custom|keep --apply`. Never decide for them. `rule-voice` and
  `--force` are theirs to run at a terminal.
- **style_question (copyedit).** Ask the author the one question, for example "Rachael (1) vs
  Rachel (41): a misspelling or a second person?". Record it with
  `copyedit-name /Users/rags/novel --variant X --as Y` (or `--as distinct`).
- **copy_fix (copyedit).** Show the author the fix in its sentence. On their word, run
  `copyedit-decide /Users/rags/novel --id <id> --action accept` (applied at once) or `--action keep`.
  When the author says "all of those", add `--all-like --expect N`, where N is the count `edit` showed.
  Bulk accept works only for mechanical kinds (typo, spelling, name, hyphenation, ellipsis, dash,
  spacing); numbers, grammar and doubled words are decided one at a time. Copyedit never touches
  quoted speech (single-quoted too, in books that write speech that way) or a preserved term.
- **done.** Suggest the workspace's own audits before an outside read: `/continuity-audit`,
  `/chronology-audit`, `/fact-check`, `/fidelity-audit`.

## Controls the author may ask for

- "Skip the developmental read" → `edit ... --skip develop`; bring it back with `--unskip develop`.
  The same works for `line`, `craft` and `copy`.
- "Just copyedit" → `edit ... --pass copy`. "Just the letter" → `letter /Users/rags/novel`.
- "How am I doing?" → the status line on every `edit` run.

## Why it is built this way

AI editors with a whole manuscript in view are good at the big picture: plot holes, pacing,
motivation and missing context. They are bad in a specific way at the line: they rewrite far more
than asked and flatten the author's voice into their own rhythm. So the developmental read is
advice that quotes the text, and line edits prefer keeping, cutting and trimming to rewriting.
Line and craft edits pass the fidelity and meaning gate (no invented facts, speech, speakers, tense
or meaning). Copyedit fixes are exact substitutions the tool generates, checked by the project's
external verifiers. They enforce only the book's own conventions, never an outside house style.
Once the editorial letter exists, later edits do not send the editor back to re-read those scenes
(`edit --pass develop` re-reads on request), and a letter file of the author's own is never
overwritten.
