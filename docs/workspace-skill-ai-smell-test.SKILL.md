# Skill: ai-smell-test (DRAFT replacement for /Users/rags/novel/.claude/skills/ai-smell-test/SKILL.md)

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

## Steps

1. **Scan the active work** (a workspace root resolves to `tools/.active-project` / `NOVEL_PROJECT`):
   ```
   python3 /Users/rags/ai-smell-test/novel_smell.py scan /Users/rags/novel --profile fiction
   ```
   - With `notes/presented-order-source.json` it reads `drafts/` in reading order and strips headnotes.
   - Without one (novel1) it exits 2: ask the author which copy is canonical, then pass
     `--source drafts|manuscript` once. Never edit `full-manuscript.md` — it is a build artifact.
   - Report the summary. **Defects** are objective; **shapes** are report-only and usually voice.
     Do not propose fixing a shape the author has not asked about — that is how the novel1 damage happened.
2. **Pull a packet** — `next-batch <path> --scenes 1 --format md`. Obey each scene's craft notes and
   `notes/hard-constraints.md` (both are in the packet).
3. **Triage every CANDIDATE with one action, KEEP_VOICE first** — `KEEP_VOICE` (+defense),
   `CUT_SPAN` (`cut_sentences`), or `SURGICAL_REWRITE` (`replacements` by sentence index). The tool
   rebuilds the paragraph; untouched sentences stay byte-identical. Submit with `submit-rewrites`.
   Never reword dialogue, never add a name/number/time/prop: the gate blocks it, and trying wastes a round.
4. **Show the author ONE passage at a time** — `review-one <path> --filter suggested --index 0` shows
   only the change (cuts struck through) and amber **new nouns / new actions** to check for invention.
   Wait for their word, then `decide --action accept|custom|keep [--apply]`.
   - `rule-voice` (keep it AND stop flagging it book-wide) and `--force` are the author's own act:
     they only work from an interactive terminal or the live workbench. Ask the author to run them.
5. **After apply**: the configured post-apply hook rebuilds the manuscript; then run
   `bash tools/check_scene.sh <draft>` on each patched draft. A check that only runs when someone
   remembers it is a diagnostic, not a guard.

## Per-project config (`<project>/.ai-smell/config.json`)
```json
{"require_spacy": true,
 "external_verifiers": [{"name": "restatement", "cmd": ["python3", "/Users/rags/novel/tools/check_restatement.py", "{file}"], "mode": "block"}],
 "post_apply_hook": {"cmd": ["python3", "tools/build_manuscript.py"], "cwd": "/Users/rags/novel"}}
```
`require_spacy` keeps the workspace's dependency rule: if spaCy cannot load, the fidelity check exits as
DID NOT RUN instead of degrading to a pass.
