# Skill: ai-smell-test

Line-edit a work for AI-writing tells, one passage at a time, without letting an editor (human or
model) damage voice or invent anything. Runs `/Users/rags/ai-smell-test/novel_smell.py` against the
active work.

## Why this exists (read before running anything)

The first pass of this tool on novel1 produced 20 "clean" edits that the author then had to revert:
it gutted a chapter's thematic close, cut the narrator's performed candor (his characterization),
invented props (a hallway, a crescent bruise, a tablecloth) and put words in a character's mouth. Every
one of those passed the old gate. The rebuild is organized around the workspace rule **SHAPE vs
INTENT**: the detector only measures; every verdict that a construction is voice is the book's, and
lives in `<project>/notes/ai-smell-allow.json` with its `why`.

> **For a full edit of a book, use `/edit`**: developmental letter, line edit, line craft, copyedit,
> one step at a time. This skill is the line-edit engine inside it, and is still usable on its own.

## One-time setup (per machine)

- `python3 /Users/rags/ai-smell-test/novel_smell.py install-nli` installs the local meaning-check model
  (pinned, hash-checked, about 255 MB, CPU only). Once installed it adds blocks to edits that contradict
  or change the original, such as a swapped role ("bought from" becoming "sold to"), a dropped
  "already" or "not yet", or a backstory clause the scene never supports. It never waives a block.
  Check it with `install-nli --status`.

## Steps

1. **Scan the active work** (a workspace root resolves to `tools/.active-project` / `NOVEL_PROJECT`):
   ```
   python3 /Users/rags/ai-smell-test/novel_smell.py scan /Users/rags/novel --profile fiction
   ```
   - With `notes/presented-order-source.json` it reads `drafts/` in reading order and strips headnotes.
   - Without one (novel1) it exits 2: ask the author which copy is canonical, then pass
     `--source drafts|manuscript` once. Never edit `full-manuscript.md`, which is a build artifact.
   - Report the summary. **Defects** are objective; **shapes** are report-only and usually voice.
     Do not propose fixing a shape the author has not asked about; that is how the novel1 damage happened.
     Two signals can queue a paragraph on their own: a moral stated mid-scene about an abstraction
     ("Grief keeps its own hours…"), and a paragraph that reads unlike the rest of this book (`VOX`).
     Treat both as questions for the author, not verdicts.
2. **Read scenes for what rules cannot see (optional, read-only).** These are a narrator re-explaining
   a beat the scene already showed, tension translated into psychology nouns, a mid-scene moral, and
   a tidy closing bow:
   ```
   python3 /Users/rags/ai-smell-test/novel_smell.py next-batch <path> --mode scene-audit --scenes 1
   python3 /Users/rags/ai-smell-test/novel_smell.py submit-audit <path> --input /tmp/scene-audit.json
   ```
   - `issues: []` is the expected answer for a clean scene.
   - Every `quote` must be copied word for word from narration, never from speech.
   - A restatement must cite the earlier paragraph that already showed it.
   - Echo the packet's `scenes_read`. Exit 2 means some findings were rejected: fix or drop them and
     resubmit.
   - A kept finding queues its paragraph for step 4.
3. **Pull a packet**: `next-batch <path> --scenes 1 --format md`. Obey each scene's craft notes and
   `notes/hard-constraints.md` (both are in the packet). The packet also lists the **author's own past
   decisions** on similar passages (accepted, rewritten, kept, ruled voice). Match that ear.
4. **Triage every CANDIDATE with one action, in this order of preference**:
   1. `KEEP_VOICE` (+defense)
   2. `CUT_SPAN` (`cut_sentences`): drop whole sentences.
   3. `TRIM_CLAUSE` (`trims`: the exact clause to delete inside a sentence, such as a tail, a lead-in or
      an aside). It adds zero new words, and the tool repairs the punctuation.
   4. `SURGICAL_REWRITE` (`replacements` by sentence index), last resort.

   The tool rebuilds the paragraph; untouched sentences stay byte-identical. Submit with
   `submit-rewrites`. Never reword dialogue, and never add a name, number, time or prop: the gate
   blocks it, and trying wastes a round. A trim may not cut a condition or exception clause
   ("unless…", "except when…", "not until…").
5. **Show the author ONE passage at a time**: `review-one <path> --filter suggested --index 0` shows
   only the change, with deleted words struck through, plus amber **new nouns / new actions** to check
   for invention. Wait for their word, then `decide --action accept|custom|keep [--apply]`.
   - `rule-voice` (keep it AND stop flagging it book-wide) and `--force` are the author's own act:
     they only work from an interactive terminal or the live workbench. Ask the author to run them.
   - Decisions you record without the author at a terminal are marked `noninteractive`. They never
     teach the packets' "author's decisions" section.
6. **After apply**: the configured post-apply hook rebuilds the manuscript; then run
   `bash tools/check_scene.sh <draft>` on each patched draft. A check that only runs when someone
   remembers it is a diagnostic, not a guard.

## Measuring the editor against the author (Gate 4, ~25 minutes, author only)

1. Run `gate4-sample <path>`. It draws 30 passages, unlabelled and with no flags or scores: some the
   tool would queue, some near the threshold, some clean.
2. The author marks each one [F]ix, [V]oice or [U]nsure, either at a terminal with
   `gate4-sample <path> --interactive`, or by answering in chat while you relay each answer with
   `gate4-mark <path> --n N --label F|V|U --relayed-from-author --tag <tag shown with the passage>`.
3. `gate4-report <path>` gives agreement per tier, Cohen's kappa and Accept-Without-Edit. Only labels
   typed at a terminal count as verified; relayed ones are reported separately.

**Never label a passage yourself.**

## Per-project config (`<project>/.ai-smell/config.json`)
```json
{"require_spacy": true,
 "require_nli": false,
 "external_verifiers": [{"name": "restatement", "cmd": ["python3", "/Users/rags/novel/tools/check_restatement.py", "{file}"], "mode": "block"}],
 "post_apply_hook": {"cmd": ["python3", "tools/build_manuscript.py"], "cwd": "/Users/rags/novel"}}
```
- `require_spacy` keeps the workspace's dependency rule: if spaCy cannot load, the fidelity check exits
  as DID NOT RUN instead of degrading to a pass.
- `require_nli: true` does the same for the meaning-check model. Without it, an edit judged without
  the model carries a "Semantic (NLI) check not run" warning.

## Not this skill
The write-time AI-prose linter inside `tools/check_scene.sh` is still `tools/ai-smell-test/lint.py`
(lexical scoring per scene). This skill is the line editor; the linter stays as it is.
