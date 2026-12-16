# Fitting the editor into the novel workspace

Findings from reading `/Users/rags/novel` (CLAUDE.md, tools/, .claude/skills/). Nothing in that repo was changed.

## Where it already fits
- **SHAPE vs INTENT** is the workspace's own rule (CLAUDE.md): shape detectors stay judgement-free and shared;
  verdicts live per book in `<project>/notes/voice-tics.json` and `*-allow.json`. The editor's defect/shape tiers and
  "Rule as author voice" are the same split.
- **drafts/ is canonical**, compiled by `tools/build_manuscript.py` from `notes/presented-order-source.json`
  (novel2, novel4, novel5, novel6). The editor's auto source mode reads exactly that and strips headnotes the same way.
- **novel1 has no source manifest**; its `manuscript/` chapters were hand-assembled with bridging text, so it needs
  `scan novel1 --source manuscript` (and drafts/ must be synced by hand afterwards), or a manifest added first.
- **check_restatement.py** (spaCy) is the workspace's dependency-parse restatement gate; wire it as an external verifier.

## Gaps to close
1. **Rulings should live in the book, not the tool's state dir.** Read `<project>/notes/voice-tics.json`,
   `hollow-allow.json`, `restatement-allow.json`, `echo-allow.json` as ruled_voice sources; have `rule-voice`
   write to a new `<project>/notes/ai-smell-allow.json` (with a `why`, as the workspace requires) instead of
   `.ai-smell/voice_bible.json`.
2. **spaCy must fail closed** (workspace rule: exit 2, never degrade to a pass). Add `require_spacy: true` in
   config so `fidelity.py` refuses instead of using the stdlib fallback.
3. **Replace the stale workspace skill.** `.claude/skills/ai-smell-test/SKILL.md` and `tools/ai-smell-test/` still run
   the old single-file `lint.py`. Point the skill at `novel_smell.py` with the triage contract, and add the editor
   to HOWTO.md's author-facing list.
4. **Active project.** Resolve the default target from `tools/.active-project` / `NOVEL_PROJECT`
   (as `tools/_paths.py` does) so `/ai-smell-test` with no path edits the active book.
5. **Gate after apply.** Run `bash tools/check_scene.sh <draft>` on every patched draft as a post-apply hook,
   then `build_manuscript.py` (which itself runs the restatement gate) — so an applied edit is checked at the
   moment it is made, per the workspace's "a check that only runs when remembered is a diagnostic" rule.

## Suggested per-project config (`<project>/.ai-smell/config.json`)
```json
{
  "require_spacy": true,
  "external_verifiers": [
    {"name": "restatement", "cmd": ["python3", "/Users/rags/novel/tools/check_restatement.py", "{file}"], "mode": "block"}
  ],
  "post_apply_hook": {"cmd": ["python3", "tools/build_manuscript.py"], "cwd": "/Users/rags/novel"}
}
```
## Status
- Built in the engine (tested): book-owned rulings in `<project>/notes/ai-smell-allow.json` (item 1), `require_spacy`
  fail-closed (item 2), workspace root -> active project via `NOVEL_PROJECT` / `tools/.active-project`, failing closed
  on a bad marker (item 4), hooks run with `NOVEL_PROJECT` pinned to the edited book, a failing post-apply hook exits 2
  loudly, `*Ends. N words.*` tallies are not prose (as build_manuscript.py strips them).
- Installed 2026-12-16: `/Users/rags/novel/.claude/skills/ai-smell-test/SKILL.md` replaced (old lint.py skill backed up
  to the session scratchpad; `tools/check_scene.sh` still uses `tools/ai-smell-test/lint.py`), `/ai-smell-test` added to
  HOWTO.md, and `<book>/.ai-smell/config.json` written for denominator, heat1, novel1-6 and ward-act (gitignored, local).
  Smoke test on novel4 via `NOVEL_PROJECT`: scan, config load and the restatement verifier all ran.
