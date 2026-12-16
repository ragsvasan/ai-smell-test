# ai-smell-test

**An explainable prose-quality lens and novel-scale hybrid (static forensics + session-LLM) de-AI workflow that runs on your own machine.**

Not a black-box "98% AI" detector — it shows you *which spans, structural habits, rhythm patterns, and cross-chapter echoes* read as machine-generated, and pairs fast static scripts with your active **Antigravity** or **Claude Code** session tokens (zero extra API cost) to revise novel-sized manuscripts while verifying no new AI tells sneak back in.

Three modalities, one transparent corpus:
- **Novel-Scale Hybrid CLI** (`novel_smell.py`) — fiction, non-fiction, and hybrid profiles; cross-chapter echo loops; incremental state; token-efficient LLM batches; anti-regression rewrite verifier; safe diff & patch apply; interactive HTML heatmap
- **Quick CLI** (`lint.py`) — single-file headless linter + `--aggregate` directory scan
- **Web SPA** (`index.html`) — interactive browser highlighter

---

## Novel-Scale Hybrid Workflow (50k–150k+ words, $0 extra API cost)

Requires Python 3.10+ (standard library only — zero `pip install` needed).

```bash
# 1. Full static forensics across a novel file or folder of chapter .md/.txt files
python3 novel_smell.py scan path/to/novel/ --profile fiction      # or nonfiction | hybrid

# 2. Build an Author Voice Bible (rhythm, sentence variance, em-dash budget, preserved terms)
python3 novel_smell.py calibrate path/to/novel/ --preserve "CharacterName,DomainTerm"

# 3. Pull the next prioritized, token-efficient Review Packet for Antigravity or Claude Code
python3 novel_smell.py next-batch path/to/novel/ --scenes 2 --max-words 2500 --format md

# 4. In Antigravity or Claude Code, audit subtle smells + draft surgical rewrites,
#    then pass them through the Anti-Regression Verification Gate:
python3 novel_smell.py submit-audit path/to/novel/ --input audit.json
python3 novel_smell.py submit-rewrites path/to/novel/ --input rewrites.json

# 5. Review each suggestion and approve it (only author-approved rewrites are ever written),
#    then apply atomically (with automatic backups + re-scan) and check progress
python3 novel_smell.py diff path/to/novel/
python3 novel_smell.py review-one path/to/novel/ --filter suggested --index 0
python3 novel_smell.py decide path/to/novel/ --id <pid> --action accept   # or custom / delete / keep / rule-voice
python3 novel_smell.py apply path/to/novel/
python3 novel_smell.py status path/to/novel/

# 6. Export a self-contained offline interactive HTML heatmap report
python3 novel_smell.py report path/to/novel/ --html manuscript-report.html
```

**Why hybrid beats LLM-only or static-only on novels:**
- **Static layer (0 LLM tokens, <1s on 100k words):** catches exact lexical/template rules (`profiles/fiction.json`, `profiles/nonfiction.json`, `profiles/hybrid.json` + `rules.json` + Kobak et al. 2025 `corpus.json`), antithesis/negation-pivot density, tricolon saturation, em-dash rate, multi-scale burstiness, dialogue-tag & speaker-voice homogenization, nominalization bloat, chapter opening/closing monotony, and **cross-chapter echo loops** (phrases & pet words echoed across 3+ chapters).
- **Session-LLM layer (uses your existing Antigravity / Claude Code tokens):** receives only prioritized high-smell scenes + ±1 context paragraph + your Voice Bible + the manuscript-wide Echo Banlist, focusing its judgment on subtle tells static code can't see (subtext over-explaining, tidy epiphanies, sanitized conflict, generic sensory imagery, voice flattening).
- **Anti-Regression Verification Gate:** re-lints every proposed LLM rewrite automatically and blocks any edit that injects a new severe AI tell, raises lexical flags, introduces a banned cross-chapter echo word, or drops a protected term.
- **Optional unattended runner:** `novel_smell.py auto-batch --provider ollama|gemini|openai|anthropic` is also included (stdlib-only) if you ever want headless runs.

See [AGENTS.md](AGENTS.md) for the exact agent protocol used by Antigravity and Claude Code.

---

## What this is — and isn't

It is **not a detector** and **not a humanizer**. Those are different jobs, and this tool is deliberately neither:

| | What it does | This tool |
|---|---|---|
| **Detectors** (GPTZero, Grammarly's detector) | Output a probability verdict — "98% AI" | ✗ — gives no verdict, no score |
| **Humanizers** (Grubby, Dripwriter, Duey, Typeflo, Comet) | Rewrite text to *evade* detectors | ✗ — never rewrites for you |
| **ai-smell-test** | Surface span-level evidence with a reason, for a human to act on | ✓ |

**Why it's built this way:**

- **Explainable, not a black box.** A detector tells a student "98% AI" with no recourse. This shows the *evidence* — every flagged span, the rule that caught it, and why — and leaves the judgment to you.
- **Local, private, free, no account.** Paste a draft; nothing leaves your machine. Every SaaS competitor ingests your text. If you can't paste a confidential draft into a website, this is the point.
- **For writers who want to sound less like a machine** — to write *better*, not to cheat a detector. Same person who'd hire an editor; opposite intent from a humanizer user.
- **Transparent, forkable rules.** The entire detection logic is `corpus.json` + `rules.json` — auditable and editable. No competitor lets you see, let alone tune, theirs.

**What it deliberately does not try to do:** win a detection-accuracy benchmark, or beat "humanizer" tools. Both are adversarial arms races against a published ruleset, and a transparent open-source tool can't win them. Its lane is human-in-the-loop revision, which doesn't overlap with the evasion race at all.

**Philosophy:** signals, not verdicts. Lexical density matters more than presence. A single "moreover" in a 2000-word essay is noise; fifteen corpus hits in 300 words is a cluster worth examining. Good human writers trigger some rules.

> ⚠️ The static ruleset decays as model output styles shift. What keeps it useful is the community-editable corpus — PRs to `corpus.json` and `rules.json` are the lifeblood, not a benchmark score.

---

## Corpus

Excess-vocabulary word list from [Kobak et al. 2025, *Science Advances*](https://www.science.org/doi/10.1126/sciadv.adq5686) — words statistically overrepresented in AI-assisted text vs. pre-2022 human baseline. Style-only terms; common stopwords removed. Stored in `corpus.json` — edit freely to tune for your domain.

## Rules

Rules in `rules.json`:

| Rule | Severity | What it catches |
|---|---|---|
| Meta-Announcement | severe | Throat-clearing openers ("it is important to note that", "let's dive in") |
| Grandiosity Puffery | severe | Scope inflation ("transformative", "groundbreaking", "paradigm shift") |
| Section Sign | severe | The `§` character — rare in ordinary prose, often leaked LLM section-referencing (normal in legal/academic citation) |
| PNAS Corpus Markers | structural | LLM padding terms ("robust", "leverage", "facilitate", "nuanced") |
| Formulaic Transition | structural | Sentence-opening connectives ("Furthermore,", "Moreover,", "In conclusion,") |
| Hedge Stack | structural | Doubled qualifiers ("may potentially", "could possibly") |
| Symmetrical Contrast | structural | Manufactured binary framing ("not just X, but also Y") |
| Sweeping Range | structural-soft | "From X to Y" breadth-gesturing ("from startups to enterprises") |
| Antithesis Framing | structural-soft | "It's not about X, it's about Y" manufactured contrast |
| Wrap-Up Opener | structural-soft | Formulaic conclusion openers ("Ultimately,", "Overall,", "At the end of the day,") |

Plus three structure/rhythm signals:
- **Paragraph-length uniformity** — paragraph word-counts with coefficient of variation < 0.30 (AI produces suspiciously even paragraphs); document-level, soft signal
- **Flat rhythm** — sentence-length std dev below 3.8 (labeled "softest signal"; can be human style)
- **Repeated opener** — consecutive sentences starting with the same word

### Lexical density vs. soft signals

**`severe` + `structural`** rules feed the **lexical density** metric (flags per 1000 words) — the headline number.

**`structural-soft`** rules, paragraph uniformity, flat rhythm, and repeated openers are **soft signals**: noisier shape/structure tells that good human writers also trigger. They are flagged and labeled, but **deliberately excluded from the density count** so they can't inflate the headline number or trip false positives. Treat them as context, not evidence.

---

## Web SPA

```bash
./start.sh        # serves on http://localhost:3131
./stop.sh
```

Paste or upload a draft. Flagged spans are highlighted inline. Navigate between paragraphs with `j`/`k`. Lexical density (`flags per 1000 words`) is shown in the header.

---

## CLI

Requires Python 3.10+. No dependencies beyond the standard library.

```bash
# Lint a file
python3 lint.py draft.md

# From stdin
cat draft.md | python3 lint.py

# JSON output (for chaining / scripting)
python3 lint.py --json draft.md
```

### Output format

```
19 flags across 3 paragraphs · 79 words
lexical density: 227.8/1000w — high — strong signal
  ● 7 severe
  ● 11 structural / corpus
  ...

¶1
  [SEV] Meta-Announcement: "It is important to note that" — AI throat clearing. ...
  [STR] PNAS Corpus Markers: "leverages" — High-probability LLM padding term ...
  [STR] Corpus (Kobak et al. 2025): "integration" — Overrepresented in AI-assisted text ...
```

Finding codes: `[SEV]` severe · `[STR]` structural/corpus · `[RHY]` flat rhythm · `[RPT]` repeated opener

### Density thresholds

| Density | Label |
|---|---|
| < 3 / 1000w | within human baseline |
| 3–8 / 1000w | moderate — examine clusters |
| > 8 / 1000w | high — strong signal |

---

## Claude Code skill

Use `/ai-smell-test` as a slash command inside any Claude Code session.

**Install:**

```bash
# 1. Clone the repo (lint.py, corpus.json, rules.json live here)
git clone https://github.com/ragsvasan/ai-smell-test ~/ai-smell-test

# 2. Install the skill globally (skills must be a directory with SKILL.md inside)
mkdir -p ~/.claude/skills/ai-smell-test
curl -fsSL https://raw.githubusercontent.com/ragsvasan/ai-smell-test/main/.claude/skills/ai-smell-test/SKILL.md \
  -o ~/.claude/skills/ai-smell-test/SKILL.md
```

Then in any Claude Code session:
```
/ai-smell-test path/to/draft.md
/ai-smell-test --html draft.md    # annotated HTML export to send to a writer
/ai-smell-test --json draft.md    # structured JSON for scripting
```

---

## Extending

**Add corpus words:** edit `corpus.json` → add to the `words` array. Both the web SPA and CLI pick up changes on reload/next run.

**Add rules:** edit `rules.json` → add an object with `id`, `name`, `severity` (`severe` or `structural`), `pattern` (JS-compatible regex string), `flags`, and `message`. The same file drives both modalities.

---

## License

MIT — see [LICENSE](LICENSE).
