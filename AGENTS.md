# Agent Workflow Guide — Hybrid Novel-Scale AI-Smell Removal

This file enables **Antigravity**, **Claude Code**, or any coding agent to run the full **hybrid (Static Forensics + Session-LLM)** de-AI pipeline on novel-sized manuscripts (50,000–150,000+ words) using **your active session tokens — zero separate API keys or API billing required**.

## Core Principle

Never dump a 100k-word novel into a single LLM prompt. Instead:
1. **Static scripts (`novel_smell.py`)** scan the entire manuscript locally in <1s, finding lexical rules, Kobak corpus clusters, rhythm flatness, em-dash/antithesis/tricolon abuse, dialogue voice homogenization, AND **cross-chapter echo loops** (phrases/pet words repeated across chapters).
2. **You (the active LLM session)** only receive tight, prioritized 1,500–2,500 word Review Packets (`next-batch`) containing flagged passages + ±2 context paragraphs + the scene's opening paragraph anchor + the author's Voice Bible + the Cross-Chapter Echo Banlist.
3. **Every rewrite you propose passes through `submit-rewrites` (Anti-Regression & Anti-Invention Gate)** — which re-lints your output automatically and rejects any rewrite that leaves the target severe/structural defect unresolved, invents props/times/numbers/entities absent from the scene (`ED-21`), injects a new AI tell or machine-like chapter closer, introduces a banned echo word, or drops a preserved term!

---

## Step-by-Step Protocol When the User Asks to De-AI a Document / Novel

### 1. Scan the Manuscript
Pick the right profile (`fiction`, `nonfiction`, or `hybrid`):
```bash
python3 novel_smell.py scan <path-to-file-or-chapter-dir> --profile <fiction|nonfiction|hybrid> [--soft]
```
Share the executive summary with the user: lexical density, chapter-ending tells, clichés/tautologies, voice-outlier scenes, and cross-chapter echo loops. (`--soft` optionally enables high-recall soft stem-echo signals.)

**Project folders (drafts/ + manuscript/ + full-manuscript.md):** the tool never mixes copies of a book. With `notes/presented-order-source.json` it reads `drafts/` in that order and strips each scene's craft headnote (above the first `---`) as metadata. Without a manifest it refuses (exit 2) until the author picks the canonical copy once: `scan <dir> --source drafts|manuscript|compiled` (saved for later commands). Writes into generated files (`full-manuscript*.md`, built chapters) are refused unless `--allow-compiled`.

**Two tiers of findings:** `defect` (objective: mechanical errors, stock AI phrases, dead clichés, true tautologies — gate-enforced) and `shape` (rhetorical/statistical signals such as negation pivots, "something closer to", narrator meta-candor, closer shapes, hedges — report-only, often deliberate voice). Only a defect, or a cluster of 3+ distinct shapes, makes a paragraph a CANDIDATE. Narrator craft rules never fire inside quoted or italic speech.

### 2. Calibrate the Author's Voice Bible (Recommended Once Per Book)
```bash
python3 novel_smell.py calibrate <path> [--samples ch01:s01:p002,ch02:s01:p005] [--preserve "Term1,Term2"]
```
If the user has favorite human-written paragraphs, pass them via `--samples`; otherwise auto-calibration extracts rhythm targets from the cleanest paragraphs.

### 3. Work Through Prioritized Batches (Using Active Session Tokens)
Pull the next highest-smell packet:
```bash
python3 novel_smell.py next-batch <path> --scenes 2 --max-words 2500 --format md
```
For every scene in the packet (obey the scene's **craft notes** and the project's **hard constraints** included in the packet):
1. **Deep LLM Audit** (catch what static scripts CANNOT see):
   - *Fiction*: subtext over-explaining, tidy chapter/scene epiphanies, homogenized character voices, sanitized/therapy-speak conflict, generic sensory clichés, flat pacing.
   - *Non-fiction*: throat-clearing, manufactured binary contrasts, abstract Latinate inflation, performative hedging, symmetrical 3-beat padding, mic-drop closers.
2. **Triage every `[CANDIDATE]` with exactly one action** (KEEP_VOICE first — most flagged shapes in good fiction are voice):
   - `KEEP_VOICE` + one-sentence `defense` (optional `suggest_rule_as_voice`): no text change; the author confirms.
   - `CUT_SPAN` + `cut_sentences: [i, ...]` (or `delete_paragraph: true`): pure deletion of whole sentences by index — zero new words by construction.
   - `TRIM_CLAUSE` + `trims: [{"sentence": i, "delete_span": "<exact text>", "occurrence": n?}]`: deletes one clause inside a sentence (a participial tail, a dash pivot, a lead-in, an interrupter) — zero new words; the tool heals punctuation and capitalisation. The span must be verbatim, unique (or carry `occurrence`), outside quoted speech, 3+ words, and bounded by clause punctuation or match one parsed phrase.
   - `SURGICAL_REWRITE` + `replacements: {"i": "new text"}`: last resort; only those sentence indices change; the tool copies every other sentence byte-for-byte.
   Free-form `proposed_text` is legacy: it is capped (no silent cut of >35% of a multi-sentence paragraph).
3. **Surgical Voice-Preserving Rewrites (Deterministic Corpus-Driven)**:
   - Follow every **Mandatory Editorial Rules Corpus (`ED-01`..`ED-22`)** directive included in the packet (and inspect all rules via `novel_smell.py rules` / `editorial_corpus.json`).
   - **Cut First, Never Invent (`ED-21`)**: When fixing a chapter closer (`ED-08`), hollow knowing assertion (`ED-22`), or summary tail, **cut** the redundant clause/sentence (or delete a pure-summary paragraph with `"proposed_text": "", "allow_delete": true`) instead of inventing new scenery, props, clock times, frequencies, or numbers. Never introduce concrete nouns or numbers absent from the scene!
   - Cite the exact rule IDs applied in `rules_applied` (e.g., `["ED-08", "ED-21"]`) on every rewrite.
   - Rewrite `[TARGET]` paragraphs (plus any `[CONTEXT ONLY]` paragraph where your deep audit found a glaring subtle AI tell).
   - Obey the **Voice Bible** and **Cross-Chapter Echo Banlist**.
   - **Never** substitute one LLM tell for another (watch out for `"It wasn't X—it was Y"`, em-dash sprawl, tricolons, and Kobak words!).
   - Keep all plot facts, chronology, character names, and numbers intact.

### 4. Submit Through the Anti-Regression Gate
Write your JSON payload (matching `submission_schemas` from `next-batch --format json`) to a temporary file or pipe via stdin:
```bash
python3 novel_smell.py submit-audit <path> --input /tmp/audit.json
python3 novel_smell.py submit-rewrites <path> --input /tmp/rewrites.json
```
- **If `submit-rewrites` exits with code 2 (`needs_revision > 0`)**: read the exact `hard_failures` / `warnings` returned for each failed paragraph, fix the rewrite immediately, and re-submit until `needs_revision == 0`!

### 5. Present ONE Passage at a Time (or Launch Live Workbench) & Apply
**Only author-approved rewrites are ever written to disk.** `submit-rewrites` stores gate-passed suggestions as `verified` (unreviewed) and failures as `needs_revision`; `apply`, the workbench Apply button and `apply-decisions` write only records the author approved via `decide` (accept/custom/delete) or the workbench. A suggestion that failed the gate can be approved only by the author: `decide ... --force --reason "..."` typed in an interactive terminal, or the live workbench. Non-interactive runs (agents, scripts, `apply-decisions` files) always get the full gate: `--force` is refused and custom text gets no relaxed fact-check. Every workbench/import decision must carry the paragraph's `original_hash` and `anchor` (from `review-one --json` or the page export); otherwise it is rejected. Records follow their paragraph across edits by diff alignment; text repeated in a file (e.g. `"Yeah."`) only follows when unchanged unique neighbours pin it, otherwise the record is orphaned and reported (`orphaned_approvals` / `unplaceable_approvals`) and must be re-made. These gates are guardrails against mistakes, rule-following agents and hostile web pages — not a security boundary against a local process that deliberately bypasses them (it could edit the file directly). Agents must never wrap the CLI in a pty, scrape the workbench token, or otherwise impersonate the author.

Never silently overwrite the user's manuscript, and when reviewing in chat, **show ONE passage at a time** so it is effortless to read and decide:
```bash
python3 novel_smell.py review-one <path> --filter suggested --index 0
```
Each card shows the verifier's amber **new nouns** badge (nouns the rewrite introduced that the scene never mentions — check them for invention). Wait for the user's decision (`accept`, their own custom rewrite, `keep original`, or `rule as author voice` book-wide), then immediately record & apply that single edit straight to disk (with automatic backup + re-scan):
```bash
python3 novel_smell.py decide <path> --id <pid> --action accept --apply
# or custom rewrite:
python3 novel_smell.py decide <path> --id <pid> --action custom --text "..." --apply
# or delete a pure-summary paragraph cleanly:
python3 novel_smell.py decide <path> --id <pid> --action delete --apply
# or keep original:
python3 novel_smell.py decide <path> --id <pid> --action keep
# or keep it AND stop flagging this phrase anywhere in the book (author voice ruling):
python3 novel_smell.py decide <path> --id <pid> --action rule-voice
```
Alternatively, launch the live browser Review Workbench (One-at-a-Time Focus Mode + one-click direct file apply):
```bash
./review.sh <path> <fiction|nonfiction|hybrid>
```
**Never run `git commit`** unless the user explicitly asks to check changes in.

### Optional project hooks (`<state dir>/config.json`)
```json
{"external_verifiers": [{"name": "restatement", "cmd": ["python3", "/path/tools/check_restatement.py", "{file}"], "mode": "block"}],
 "post_apply_hook": {"cmd": ["python3", "tools/build_manuscript.py"], "cwd": "/path/to/project"}}
```
External verifiers run on every LLM candidate (exit 1 = finding, blocked or warned per `mode`; other exits = "did not run", never a pass). The post-apply hook runs after files are patched (e.g. to rebuild the compiled manuscript from `drafts/`).

### 5b. Scene Reader (read-only semantic pass)
Static rules cannot see a narrator re-explaining a beat the scene already showed. Read whole scenes:
```bash
python3 novel_smell.py next-batch <path> --mode scene-audit [--full-sweep] --scenes 1
python3 novel_smell.py submit-audit <path> --input /tmp/scene-audit.json   # exit 2 = some issues rejected
```
Report only `narrated_restatement` (with `evidence_pid` + verbatim `evidence_quote` from an EARLIER paragraph), `paraphrased_subtext`, `mid_scene_thesis_gloss`, `thematic_scene_button`; `issues: []` is the expected answer for a clean scene. The tool keeps an issue only with the live `content_hash` and a verbatim narrator `quote` (5+ words). A kept issue queues its paragraph; cutting (CUT_SPAN/TRIM_CLAUSE) the cited sentence is treated like a closer cut.

### 5c. Semantic fidelity layer (optional, local)
`python3 novel_smell.py install-nli` downloads a pinned DeBERTa-v3 NLI model (~255 MB, ONNX, CPU). Once installed it adds blocks to LLM edits that contradict or change the original (never removes one). `"require_nli": true` in `<state dir>/config.json` makes verification fail closed without it.

### 5d. Gate 4 blind trial (the author's ear)
`gate4-sample <path>` stratifies 30 passages (candidates / near-threshold / clean), shown blind; the AUTHOR marks each `gate4-mark <path> --n N --label F|V|U` (or `gate4-sample --interactive` at a terminal); `gate4-report` gives per-tier agreement, Cohen's kappa and Accept-Without-Edit. Never mark passages yourself.

Packets also carry **the author's nearest past decisions** (accepted / rewritten / kept / ruled voice): match them.

### 5e. The full editor (`edit`)
`python3 novel_smell.py edit <path>` runs the book through an editor's passes in order and prints ONE next step:
1. **develop**: read each scene whole and fill a card (`submit-devcards`, quotes verbatim). The cards cover purpose, change, stakes, repeats, sags, arcs, threads, plot holes, motivation and missing context. The editorial letter (`<project>/notes/editorial-letter.md`) follows.
2. **line**: the AI-tell triage above.
3. **craft**: filter verbs, tag adverbs, ornate tags, "began to", adverb pile-ups, hedges, walls of text, semicolon clots (`next-batch --mode craft`).
4. **copy**: the book's style sheet (its `notes/spelling.json`, majority ellipsis/dash/number/hyphen forms, the author's answers on name variants). Exact fixes go through `copyedit-decide --action accept|keep [--all-like]`, never inside quoted speech.

Suggestions awaiting the author always come first. `--skip/--unskip/--pass` control the passes.

### 6. Export Interactive HTML Heatmap (Optional)
```bash
python3 novel_smell.py report <path> --html manuscript-smell-report.html
```
