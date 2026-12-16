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
   python3 /Users/rags/ai-smell-test/novel_smell.py scan <path> --profile <fiction|nonfiction|hybrid> [--source drafts|manuscript|compiled]
   ```
   For a project folder holding several copies (drafts/, manuscript/, full-manuscript.md) with no `notes/presented-order-source.json`, scan exits 2 until you ask the author which copy is canonical and pass `--source` once. Findings come in two tiers: **defect** (gate-enforced) and **shape** (report-only, often voice). Never "fix" a shape the author has not asked about.
2. **Calibrate Author Voice Bible** (once per manuscript; include any book-specific house rules via `--note` and protected character/place names via `--preserve`):
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py calibrate <path> --preserve "Name1,Name2"
   ```
3. **Pull a Deterministic Corpus-Guided Batch**:
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py next-batch <path> --scenes 2 --max-words 2500 --format md
   ```
   - Triage EVERY `[CANDIDATE]` with one action, **KEEP_VOICE first**: `KEEP_VOICE` (+`defense`), `CUT_SPAN` (`cut_sentences: [i]`), or `SURGICAL_REWRITE` (`replacements: {"i": "..."}`). Sentences are numbered `[i]` in the packet; the tool rebuilds the paragraph so untouched sentences stay byte-identical. Obey the scene's craft notes and the project's hard constraints in the packet.
   - Follow the **Editorial Rules Corpus (`ED-01`..`ED-22`)** directives in the packet and cite `rules_applied`.
   - **Cut First, Never Invent (`ED-21`)**: the gate blocks new names, numbers, times, quoted speech, speaker changes, second-person or tense drift, and badges any new noun for the author.
4. **Verify Through the Anti-Regression Gate**:
   ```bash
   python3 /Users/rags/ai-smell-test/novel_smell.py submit-audit <path> --input <audit.json>
   python3 /Users/rags/ai-smell-test/novel_smell.py submit-rewrites <path> --input <rewrites.json>
   ```
   If `needs_revision > 0`, fix any flagged regression and re-submit until `needs_revision == 0`.
5. **Present ONE Passage at a Time to the User** (clean, easy to comprehend — NEVER dump 10 diffs at once!):
   **Only author-approved rewrites are ever written to disk.** `submit-rewrites` stores gate-passed suggestions as `verified` (unreviewed) and failures as `needs_revision`; `apply`, the workbench Apply button and `apply-decisions` write only records the author approved via `decide` (accept/custom/delete) or the workbench. A suggestion that failed the gate can be approved only by the author: `decide ... --force --reason "..."` typed in an interactive terminal, or the live workbench. Non-interactive runs (agents, scripts, `apply-decisions` files) always get the full gate: `--force` is refused and custom text gets no relaxed fact-check. Every workbench/import decision must carry the paragraph's `original_hash` and `anchor` (from `review-one --json` or the page export); otherwise it is rejected. Records follow their paragraph across edits by diff alignment; text repeated in a file (e.g. `"Yeah."`) only follows when unchanged unique neighbours pin it, otherwise the record is orphaned and reported (`orphaned_approvals` / `unplaceable_approvals`) and must be re-made. These gates are guardrails against mistakes, rule-following agents and hostile web pages — not a security boundary against a local process that deliberately bypasses them (it could edit the file directly). Agents must never wrap the CLI in a pty, scrape the workbench token, or otherwise impersonate the author.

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
