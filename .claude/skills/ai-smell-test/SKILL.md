# Skill: ai-smell-test

Hybrid (fortified static forensics + deterministic Senior-Editor Rules Corpus + active-session LLM) prose linter and novel-scale de-AI workflow. Works identically in **Claude Code** and **Antigravity** with **zero separate API keys** — uses your active session tokens.

Repo root on this machine: `/Users/rags/ai-smell-test`

## Three Modes

### Mode A: Quick Single-File Lint
`/ai-smell-test [flags] [file-path or inline text]`
- `python3 /Users/rags/ai-smell-test/lint.py <file>` — terminal output
- `python3 /Users/rags/ai-smell-test/lint.py --json <file>` — structured JSON
- `python3 /Users/rags/ai-smell-test/lint.py --html <file>` — annotated HTML
- `python3 /Users/rags/ai-smell-test/lint.py --aggregate <dir>` — cross-file corpus scan

### Mode B: Live Local Visual Workbench (One-at-a-Time Browser UI + Direct File Apply)
When the user wants a visual side-by-side UI that writes directly back to their manuscript:
```bash
/Users/rags/ai-smell-test/review.sh <path-to-file-or-drafts-folder> [fiction|nonfiction|hybrid] [port]
```
Stop when done with `/Users/rags/ai-smell-test/stop-review.sh`.

### Mode C: Step-by-Step One-at-a-Time Review Directly in Chat (Claude Code / Antigravity)
When the user asks to de-AI a novel, chapter, or document and review **one passage at a time**:

1. **Full Static Scan** (catches AI-ness, modern literary-LLM tells, machine-like chapter endings, clichés, tautologies/hollow knowing assertions, grammar/usage bugs, voice-outlier scenes, and idiom-filtered cross-chapter echoes at 0 LLM token cost; add `--soft` only if you want soft same-sentence stem-echo checks):
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py scan <path> --profile <fiction|nonfiction|hybrid>
   ```
2. **Calibrate Author Voice Bible** (once per manuscript; include any book-specific house rules via `--note` and protected character/place names via `--preserve`):
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py calibrate <path> --preserve "Name1,Name2"
   ```
3. **Pull a Deterministic Corpus-Guided Batch**:
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py next-batch <path> --scenes 2 --max-words 2500 --format md
   ```
   - Follow EVERY **Mandatory Editorial Rules Corpus (`ED-01`..`ED-22`)** directive injected into the packet (see `/Users/rags/ai-smell-test/editorial_corpus.json` or `novel_smell.py rules`).
   - **Cut First, Never Invent (`ED-21`)**: Never introduce new props, scenery, clock times, frequencies, or numbers absent from the scene. Prefer cutting redundant summary tails (or deleting pure-summary paragraphs with `"proposed_text": "", "allow_delete": true`, or splitting dense paragraphs with `\n\n`).
   - Draft surgical, voice-faithful rewrites and cite `rules_applied: ["ED-XX", ...]`.
4. **Verify Through the Anti-Regression Gate**:
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py submit-audit <path> --input <audit.json>
   python3 /Users/rags/ai-smell-test/novel_smell.py submit-rewrites <path> --input <rewrites.json>
   ```
   If `needs_revision > 0`, fix any flagged regression and re-submit until `needs_revision == 0`.
5. **Present ONE Passage at a Time to the User** (clean, easy to comprehend — NEVER dump 10 diffs at once!):
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py review-one <path> --filter suggested --index 0
   ```
   Present ONLY that single passage cleanly:
   - **Where:** Chapter & line
   - **Why it's flagged:** 1–2 crisp bullets (plain English)
   - **Original** vs **Suggested Rewrite** (plus rules applied)
   - Ask simply: **Accept**, **Give your own rewrite**, or **Keep original**?
6. **Apply Immediately on User Approval**:
   - Accept & patch straight to disk (with automatic backup + re-scan):
     ```bash
     python3 /Users/rags/ai-smell-test/novel_smell.py decide <path> --id <pid> --action accept --apply
     ```
   - User's custom rewrite (verified + patched straight to disk):
     ```bash
     python3 /Users/rags/ai-smell-test/novel_smell.py decide <path> --id <pid> --action custom --text "..." --apply
     ```
   - Delete pure-summary paragraph cleanly:
     ```bash
     python3 /Users/rags/ai-smell-test/novel_smell.py decide <path> --id <pid> --action delete --apply
     ```
   - Keep original:
     ```bash
     python3 /Users/rags/ai-smell-test/novel_smell.py decide <path> --id <pid> --action keep
     ```
   - Immediately show the next passage (`review-one --index 0`).
   - **Never run `git commit`** unless the user explicitly asks to commit.
