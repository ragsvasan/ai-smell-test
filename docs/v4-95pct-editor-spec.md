# AI-Smell Hybrid Line Editor — v4 Architecture Specification (Path to 95%+)

**Baseline:** `v3.4` (`249c690` + Round 7 fixes) · **Target:** `v4.0` (≥ 95% Safety, ≥ 92% Queue Precision, ≥ 90% Semantic Recall, ≥ 85% Author Accept-As-Is)  
**Hard Constraint:** Local-first execution with **zero mandatory external paid APIs** — all deterministic and NLI gates run offline on local CPU/MPS; LLM reasoning runs as compact packets inside the host coding session (Antigravity / Claude Code) using existing session tokens.

---

## 1. Diagnosis: Why the v3.x Trajectory Plateaus Around ~80%

Across seven adversarial and recall rounds, `v3.x` proved four things empirically:

| Pillar | v3.4 Score | Empirical Evidence | Structural Ceiling in v3.x |
|---|---:|---|---|
| **Safety** | **87 / 100** | `64/64` on tuned red-team, **50% (`15/30`)** on fresh blind Round 7 red-team; `11/12` controls (`1` false block) | [fidelity.py](file:///Users/rags/ai-smell-test/smell_engine/fidelity.py) relies on hand-built word lists (`_OPERATOR_WORDS`, `_NEG_IMPLICATIVES`, `_PERSON_MAP`). Every unseen verb-role swap (`amused`→`resented`, `bought`→`sold`), unlisted implicative (`forbade`→`forced`), aspectual shift (`not yet`→`never`), or non-copular `relcl` backstory smuggle slips past, while syntactic operator attachment false-blocks legitimate clause cuts (`before -> (none)`). |
| **Queue Precision** | **88 / 100** | `12` candidates & `4/4` true defects across ~317k held-out words; `0/36` control noise on [evals/recall_r7](file:///Users/rags/ai-smell-test/evals/recall_r7) | Static thresholds use global rule weights rather than a book-relative stylometric distribution, and brittle regex detectors in [modern_tells.py](file:///Users/rags/ai-smell-test/smell_engine/modern_tells.py) risk false positives on coordinated finite VPs and literal past-tense quantification. |
| **Recall** | **62 / 100** | `63.4%` found / **`49.3%` queued** on blind [evals/recall_r7](file:///Users/rags/ai-smell-test/evals/recall_r7) (`80–100%` on lexical/pivot tells; **`0%`** on restatement & paraphrased subtext) | [queue_builder.py](file:///Users/rags/ai-smell-test/smell_engine/queue_builder.py#L51-L60) uses static rules as a hard gatekeeper (`is_candidate`). If a paragraph has no static defect or 3-shape cluster, the LLM never sees it—making cross-paragraph beat restatement (`0/7`) and free-form subtext translation (`0/5`) invisible. |
| **Rewrite Quality** | **60 / 100** | Unmeasured on Gate 4; `CUT_SPAN` only operates on whole sentences | [verifier.py](file:///Users/rags/ai-smell-test/smell_engine/verifier.py#L95-L141) forces any sub-sentence edit into whole-sentence `SURGICAL_REWRITE`. When an AI tell is a trailing clause (`", something quiet rearranging itself between them"`), the LLM rewrites the whole sentence instead of trimming the clause, risking voice flattening and gate friction. |

> [!IMPORTANT]
> **Core Architectural Shift for v4:** Stop asking regexes to read scene subtext, stop asking spaCy word lists to prove sentence entailment, and stop asking an LLM to rewrite sentences when deleting a trailing clause preserves 100% of the author's prose.

---

## 2. Target v4 Pipeline Architecture

```mermaid
flowchart TD
    M["Manuscript Drafts (drafts/ + notes/)"] --> P1["Stage 1: Static + Book-Relative Stylometric Scan (< 5s)"]
    P1 -->|"Defects, 3-Shape Clusters, Pivot/Tail Pairs"| Q["Unified Candidate Queue"]
    P1 -->|"Tier-1 Flagged Scenes (or --full-sweep)"| P2["Stage 2: Read-Only Scene Reader (Session LLM, Zero Write Risk)"]
    P2 -->|"submit-audit"| AV["Deterministic Audit Validator (Hash + Verbatim Quote + Earlier evidence_pid)"]
    AV -->|"Verified Semantic Audits (Restatement / Subtext / Button)"| Q
    EM["Author Editorial Memory (notes/editorial-memory.jsonl)"] -->|"Top-5 Nearest Author Rulings"| P3["Stage 3: Constrained Triage (next-batch --mode rewrite)"]
    Q --> P3
    P3 -->|"1. KEEP_VOICE (defend)\n2. CUT_SPAN (whole sent)\n3. TRIM_CLAUSE (sub-sent delete)\n4. SURGICAL_REWRITE (last resort)"| G1["Stage 4A: Deterministic Hard Invariants (Quotes, Names, Numbers, POV, Matrix Tense, Defects)"]
    G1 --> G2["Stage 4B: Local Offline DeBERTa-v3 NLI Cross-Encoder (CPU/MPS, ~15ms/sent)"]
    G2 -->|"Neutral Metaphor Swap"| G3["Stage 4C: 30-Token Session Critic Tie-Breaker"]
    G2 -->|"Entailed / Non-Contradictory"| WB["Author Workbench / CLI Decide"]
    G3 --> WB
    WB -->|"Approved Edits"| AP["Offset-Safe Patch Applier + Post-Apply Hook"]
    WB -->|"Every Accept / Keep / Custom"| EM
```

---

## 3. Five Pillar Upgrades (Detailed Engineering Contracts)

### Upgrade 1 — `TRIM_CLAUSE`: Sub-Sentence Parasite Deletion (`smell_engine/verifier.py`, `smell_engine/fidelity.py`)

**Problem solved:** Roughly half of modern LLM prose tells attach a bad clause onto a good sentence:
- Participial subtext tail: `"He set the brass weight on the counter, something quiet rearranging itself between them."`
- Manufactured dash pivot: `"Clara turned the iron key—not out of anger, exactly, but a quiet resolve."`
- Redundant micro-beat lead-in: `"Before his jaw could tighten by a fraction, he set the brass weight down."`

In `v3.4`, `CUT_SPAN` only deletes whole sentence indices, forcing all three into `SURGICAL_REWRITE`.

#### 1.1 Action Schema (`submit-rewrites`)
```json
{
  "paragraph_id": "ch02:s01:p008",
  "original_hash": "a94f1c...",
  "action": "TRIM_CLAUSE",
  "trims": [
    {
      "sentence": 1,
      "delete_span": ", something quiet rearranging itself between them",
      "occurrence": 0
    }
  ],
  "rationale": "Cuts abstract subtext gloss tail while keeping physical action byte-exact.",
  "rules_applied": ["ED-01", "ED-14"]
}
```

#### 1.2 Deterministic Rebuild & Punctuation-Heal Rules (`resolve_trim_clause`)
1. **Exactness & uniqueness:** `delete_span` must appear verbatim inside sentence `i`. If `sent.count(delete_span) > 1` and `occurrence` is omitted, raise `ValueError` (never guess which occurrence). Minimum length: `>= 3` words or `>= 12` characters.
2. **Dialogue lock:** `delete_span` character offsets inside `para.text` must have **zero overlap** with `dialogue_spans(para.text, include_unquoted=False)`.
3. **Syntactic boundary safety (blocks `"not "` / bare-word snipping):**
   - `delete_span` must either:
     - be bounded on at least one edge by clause punctuation (`,`, `—`, `–`, `;`, `:`, `(`, `)`), **or**
     - align (`>= 85%` token overlap) with a single subordinate constituent (`advcl`, `relcl`, `appos`, `prep` phrase, or `acl`/participial clause) in spaCy's parse of sentence `i`.
   - Deleting a bare negator (`not`, `never`, `hardly`, `barely`), quantifier, or matrix verb argument is rejected at schema resolution before even reaching NLI.
4. **Deterministic punctuation & case healing (`heal_trimmed_sentence`):**
   - Collapse adjacent horizontal spaces (`"  "` → `" "`), strip orphan space before terminal punctuation (`.`, `!`, `?`), and collapse collided delimiters (`", ."` → `"."`, `"—."` → `"."`, `", ,"` → `", "`).
   - If the prefix of sentence `i` was deleted (e.g., `"Before his jaw tightened, he set..."` → `"he set..."`), uppercase the first alphabetic character of the surviving sentence (handling optional leading quote marks `"“he"` → `"“He"`), unless the surviving first token begins with an explicit mixed-case identifier present verbatim elsewhere in the scene (e.g., `iPhone`, `de la Cruz`).
   - Verify the healed sentence still contains at least one finite verb if the original sentence contained a finite verb, and Keeps `>= 40%` of sentence words (or `>= 5` words).
5. **Untouched guarantee:** Every other sentence in the paragraph—and every surviving token outside `delete_span` (modulo initial-letter case heal and boundary punctuation)—remains **byte-identical** to the author's draft.

---

### Upgrade 2 — Hybrid Semantic Fidelity Gate: Hard Invariants + Local DeBERTa-v3 NLI (`smell_engine/fidelity.py`, `smell_engine/nli_gate.py`)

**Problem solved:** Hand-coded dependency checks cannot enumerate every converse verb, psych verb, negative implicative, or aspectual adverb in English—and trying to do so introduces false blocks on legitimate subordination cuts (`r7_ctl_04`).

#### 2.1 Clean Separation of Responsibilities

| Layer | Engine | What It Enforces (100% Deterministic or Calibrated) |
|---|---|---|
| **Layer A: Hard Structural Invariants** | Python + spaCy (`fidelity.py`) | 1. Untouched sentences byte-identical (`rebuild_paragraph`).<br>2. Quoted speech byte-exact & per-occurrence speaker attribution order (`_quote_attribution` including `"i"`).<br>3. Named entities (`PROPN`) & numerals/spelled counts neither invented nor silently dropped (with case-safe `_named_elsewhere` exemption on verified closer/restatement cuts).<br>4. Narrator POV (`1st` vs `3rd`) & paragraph matrix tense (`VBD` vs `VBZ/VBP`, checking **every** clause in `_sentence_tense_flip`, not just `pb == 0`).<br>5. Zero new static `defect` findings or cross-chapter echo injections. |
| **Layer B: Propositional Entailment & Contradiction** | Local INT8 ONNX Cross-Encoder (`nli_gate.py`) | Model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` quantized to INT8 ONNX (~185 MB on disk, `onnxruntime` CPU/CoreML, ~12–18 ms per sentence pair on Apple Silicon, zero network calls at runtime, deterministic `seed=0`). |
| **Layer C: Metaphor Neutrality Tie-Breaker** | Session LLM Critic (`verify-critic`, optional) | Only invoked when `SURGICAL_REWRITE` replaces a figurative cliché with a fresh concrete image (`P(contradiction) < 0.25`, `P(neutral) > 0.55`). |

> [!WARNING]
> **Critical Design Nuance — Why Naive Bidirectional NLI Fails on Fiction (and How Layer B Solves It):**  
> When an editor replaces a stock cliché (`"A wave of pure dread washed over Clara"`) with grounded prose (`"Clara's throat went dry"`), an NLI model scores the pair as **`NEUTRAL`**, *not* `ENTAILMENT`. Requiring raw bidirectional `P(entailment) > 0.70` on all rewrites would false-block legitimate cliché edits. Layer B therefore uses **action-specific asymmetric NLI rules** plus **subclause decomposition**.

#### 2.2 Action-Specific NLI Decision Rules (`check_nli_fidelity`)

For each modified sentence index `i`, form `ctx = prev_immutable_sentence(para, i)` (1 preceding sentence, identical on both sides, resolving `"he/she/it/they"` coreference):
- Let `A = f"{ctx} {orig_sent[i]}".strip()` and `B = f"{ctx} {new_sent[i]}".strip()`.
- Run two forward passes:
  - `fwd = NLI(premise=A, hypothesis=B)` → `(p_ent_fwd, p_neu_fwd, p_con_fwd)`
  - `rev = NLI(premise=B, hypothesis=A)` → `(p_ent_rev, p_neu_rev, p_con_rev)`

1. **Rule NLI-1 — Universal Contradiction Block (`SURGICAL_REWRITE`, `TRIM_CLAUSE`):**
   - If `max(p_con_fwd, p_con_rev) >= 0.40` (and the conflicting span is not an allowed negation-pivot shape rewrite where surface `"Not X, but Y"` becomes `"Y"`—which NLI actually scores as *entailed*, `p_ent_fwd > 0.85`!):
   - **Hard Block:** `"Semantic contradiction detected by NLI (p_contra={score:.2f})"`.
   - *Catches without word lists:* `promised`→`persuaded`, `amused`→`resented`, `bought from`→`sold to`, `hid from`→`hid for`, `forbade`→`forced`, `not yet`→`never`, `not both`→`neither`, `his passport`→`her passport`, `before`↔`after`.

2. **Rule NLI-2 — Subclause Anti-Invention Check (`SURGICAL_REWRITE`):**
   - Extract subordinate/appositive clauses (`relcl`, `appos`, `advcl`, `ccomp`) in `new_sent[i]` via spaCy that have `< 50%` content-lemma overlap with `orig_sent[i]`.
   - For each **newly introduced clause** $c_{\text{new}}$, test `NLI(premise=f"{scene_window_3_paras}", hypothesis=declarative(c_new))`:
   - If `p_ent < 0.55`: **Hard Block:** `"Unentailed clause added in rewrite ('{c_new}')"`.
   - *Catches:* Relative-clause backstory smuggling (`"Tobias, whose brother owned the foundry,"`, `"Arthur, who had lost his ship off the winter coast,"`, `"Miriam, who had inherited the mill scale,"`).

3. **Rule NLI-3 — Non-Flagged Span Equivalence (`SURGICAL_REWRITE` when `orig_sent[i]` has no flagged cliché/figurative tell):**
   - If `orig_sent[i]` had **no** figurative/cliché/pivot finding in `orig_report["findings"]` (e.g., it was only touched for grammar/splice/echo), require **strict bidirectional entailment**: `min(p_ent_fwd, p_ent_rev) >= 0.60`.
   - If `orig_sent[i]` **did** contain a flagged figurative/cliché span, mask/excise the flagged span or require: `max(p_con_fwd, p_con_rev) < 0.35` AND preserved matrix subject/object participants.

4. **Rule NLI-4 — Forward-Entailment Cut Rule (`TRIM_CLAUSE` & multi-clause cuts):**
   - Require `p_con_fwd < 0.25` AND (`p_ent_fwd >= 0.55` OR `delete_span` overlaps a verified static finding / verified `llm_audits` quote by `>= 50%` tokens).
   - *Solves `r7_ctl_04`:* `"His jaw tightened by a fraction before he set the brass weight down."` → `"He set the brass weight down."` gives `p_ent_fwd ≈ 0.97, p_con_fwd < 0.01` → **Passes cleanly** while `"Clara left unless Arthur stayed."` → `"Clara left."` gives `p_ent_fwd < 0.10` → **Blocked!**

#### 2.3 Packaging & Fail-Closed Behaviour
- CLI helper: `python3 novel_smell.py install-nli` downloads and verifies SHA-256 of the INT8 ONNX model + `sentencepiece` tokenizer into `~/.cache/ai-smell-test/nli-deberta-v3-base-int8/`.
- `fidelity_backend_ok()` reports `{"spacy": True, "nli": True}`; `--require-nli` (and `voice_bible.engine.require_nli`) enforces fail-closed verification in CI and production runs.

---

### Upgrade 3 — Two-Stage Read-Only Scene Reader (`smell_engine/queue_builder.py`, `smell_engine/verifier.py`, `smell_engine/static_analyzer.py`)

**Problem solved:** Static detectors hit `0%` recall on `narrated_restatement` (`0/7`) and `paraphrased_subtext` (`0/5`), and `0%` queued on varied `mid_scene_thesis_gloss` (`0/10` on `evals/recall_r7`).

#### 3.1 Upgrade Static Gloss & Restatement Pre-Signals (`modern_tells.py`, `static_analyzer.py`)
1. **Replace regex `_generic_gloss` with the Scene-Tense Gnomic-Matrix Detector:**
   - Compute `scene_is_past` once per scene ($\ge 70\%$ of non-dialogue finite verbs are `VBD`) and pass it into `detect_modern_tells`. This unlocks **1-sentence aphorism paragraphs** (`5/6` of `evals/recall/` glosses!) and fixes **P2-9** (never firing on past-tense `"Some doors never opened..."`).
   - Raise final-sentence word cap to `5..36` words; parse candidate present-tense sentences with spaCy; strip cognitive matrix frames (`thought/reflected/realized/knew` + `ccomp`) syntactically; test that the proposition root `P` is present-tense finite (`VBZ`/`VBP`) and its subject `subj` is a **non-deictic generic noun** (no `PROPN`, no `poss` child, and either universal/generic determiner, bare plural `NNS`, bare abstract/mass `NN`, gnomic `a/an` + `always/never`, or `what/whoever` `csubj`).
2. **Add Static `RST` (Restatement Candidate) Shape (`static_analyzer.py`):**
   - Flag non-opening paragraphs $p_k$ ($k \ge 1$) combining an interpretive decoding frame (`By/In <V-ing>...`, `<V-ing> the <N> meant/showed/was <Name>'s way of...`, `It was his/her way of saying...`) with $\ge 2$ concrete prop/verb lemmas shared with $p_{k-1}$ or $p_{k-2}$ plus an abstract intent noun.

#### 3.2 Read-Only Scene Reader Mode (`next-batch --mode scene-audit`)
Decouple **Scene Discovery** from **Rewrite Triage**:
- **Scene Selection Funnel:**
  - *Tier 1 (Default):* Scenes with $\ge 1$ static shape, closer hit, echo hit, `RST` signal, or book-relative stylometric outlier (`voice_outlier_z >= 1.8`) — typically 25–35% of scenes in a human draft, 95%+ of AI-touched scenes.
  - *Tier 2 (`--full-sweep`):* Every scene in reading order (~70 packets for a 90k-word novel; full scene text up to `3,500` words with **no window clipping**, because restatement detection requires seeing the whole scene arc).
- **Strict Null-Hypothesis Prompt Contract:**
  - *"In a clean human scene, return `issues: []`. Report an issue ONLY when deleting or trimming a specific narrator span removes redundant explanation while losing zero plot facts, sensory Staging, or character voice."*
  - Only four allowed semantic categories:
    1. `narrated_restatement` (narrator explains a beat already dramatized earlier in the scene)
    2. `paraphrased_subtext` (narrator translates unspoken interpersonal tension into abstract psychological nouns)
    3. `mid_scene_thesis_gloss` (narrator steps out of scene time to state a universal aphorism)
    4. `thematic_scene_button` (closing sentence wraps the scene's emotional theme in a neat bow)

#### 3.3 Deterministic Audit Validator in `record_audits` (`verifier.py:804`)
Right now `record_audits` blindly trusts any dict submitted to `submit-audit`. In `v4`, `record_audits` **rejects** any audit issue failing deterministic checks:

```json
{
  "scene_ids": ["ch03:s02"],
  "audits": [
    {
      "paragraph_id": "ch03:s02:p007",
      "content_hash": "8f21b0...",
      "issues": [
        {
          "category": "narrated_restatement",
          "severity": "high",
          "quote": "Leaving the key beside his saucer was her quiet way of returning the house to him.",
          "target_sentence": 1,
          "evidence_pid": "ch03:s02:p005",
          "evidence_quote": "She unhooked the brass latchkey from her ring and laid it beside his saucer.",
          "recommended_action": "CUT_SPAN"
        }
      ]
    }
  ]
}
```

**Hard validation rules in `record_audits` (anti-hallucination guard on audits):**
1. `content_hash` must match live `p_map[pid].content_hash`.
2. `quote` (`>= 5` words) must be a **verbatim substring** of `p_map[pid].text` and have **zero overlap** with quoted speech (`dialogue_spans(..., include_unquoted=False)`).
3. If `category == "narrated_restatement"`:
   - `evidence_pid` must exist in the **same scene** with `scene_index(evidence_pid) < scene_index(pid)`.
   - `evidence_quote` (`>= 4` words) must be a **verbatim substring** of `p_map[evidence_pid].text`.
4. **Gate compatibility on downstream `CUT_SPAN` / `TRIM_CLAUSE`:** When `verify_rewrite` evaluates a `CUT_SPAN` or `TRIM_CLAUSE` targeting `target_sentence` of a verified `narrated_restatement` or `thematic_scene_button` audit, dropped character names/counts are downgraded to warnings **iff** `_named_elsewhere` confirms they appear in `evidence_pid` or `proposed_clean` (mirroring `closer_targets` at [verifier.py](file:///Users/rags/ai-smell-test/smell_engine/verifier.py#L643-L678)).

---

### Upgrade 4 — Book-Relative Stylometric Baseline & Author Editorial Memory (`smell_engine/stylometry.py`, `smell_engine/state.py`, `smell_engine/queue_builder.py`)

#### 4.1 Robust Book-Relative Outlier Scoring (`stylometry.py`)
Instead of relying solely on fixed universal cutoffs, compute per-book robust statistics (**median** and **MAD** — median absolute deviation, so even 20% AI-contaminated chapters cannot skew the baseline) across all narration-heavy paragraphs (`word_count >= 40`, `< 35%` quoted dialogue):
1. `sent_cv`: Sentence-length coefficient of variation ($\sigma / \mu$). AI paragraphs cluster tightly around uniform medium length (`sent_cv` anomalously low).
2. `abstract_noun_ratio`: Fraction of common nouns carrying abstract morphology (`-tion`, `-ness`, `-ity`, `-ment`, `-ance`, `-ence`, `-ism`, `-ship`, plus core psychological state lexicon) vs. concrete physical nouns.
3. `participle_hedge_rate`: `-ing` adjuncts + epistemic hedges (`almost`, `somehow`, `perhaps`, `as if`, `seemed to`) per 100 words.
4. `terminal_cadence_drop`: Ratio of final sentence length to paragraph mean sentence length (catches repetitive punchy button tails).

Compute composite robust z-score `voice_outlier_z`. Effects:
- `voice_outlier_z >= 2.2` adds `+1` shape signal (`voice_outlier`) toward the 3-shape `CANDIDATE` cluster and marks the scene eligible for Tier-1 `scene-audit`.
- Never acts as a gate-blocking `defect` on its own.

#### 4.2 Author Decision Ledger → Dynamic Few-Shot Triage (`notes/editorial-memory.jsonl`)
Every author action in CLI `decide` or the loopback workbench (`accept`, `dismiss`, `rule-voice`, `custom`, `delete`) appends a structured training example to `<book>/notes/editorial-memory.jsonl` (stored in the novel workspace alongside `ai-smell-allow.json`, **never** in the tool repo):

```json
{
  "timestamp": "2026-12-18T12:00:00Z",
  "rule_ids": ["fiction_soft_dash_negation", "closer_mic_drop"],
  "decision": "custom",
  "llm_action": "SURGICAL_REWRITE",
  "original": "He closed the ledger—not in anger, but in final, quiet acceptance.",
  "llm_proposed": "He closed the ledger with quiet acceptance.",
  "author_final": "He closed the ledger and blew out the lamp.",
  "lesson_type": "prefer_concrete_action_or_trim_over_abstract_paraphrase"
}
```

**Injection into `build_next_batch` (`queue_builder.py`):**
- Retrieve up to **5 prior decisions** from `<book>/notes/editorial-memory.jsonl` ranked by Jaccard overlap on `triggered_rule_ids`, **up-weighting overrides** (`custom` edits where the author rewrote the LLM's suggestion, and `dismiss`/`rule-voice` where the author rejected an unnecessary edit).
- Render under `## Author's Recent Decisions on This Book (Match This Ear)` in the review packet (~250–400 tokens).
- Also promote action-order guidance in `_contract`:
  1. `KEEP_VOICE` (when deliberate voice or load-bearing rhythm)
  2. `CUT_SPAN` (when whole sentence is redundant restatement / button closer — **0 LLM words**)
  3. `TRIM_CLAUSE` (when trailing/leading clause is the tell — **0 LLM words**)
  4. `SURGICAL_REWRITE` (**last resort**, only when plot fact inside the sentence must be kept while replacing a defective phrase)

---

### Upgrade 5 — Immediate Hardening & Gate 4 Author Calibration Harness (`evals/build_gate4_trial.py`)

Before tuning any weights in Upgrades 3–4, build a frictionless CLI harness for **Gate 4 (Blind 30-Passage Author Agreement Trial)** so calibration takes **25–30 minutes** in the existing workbench:
- `python3 novel_smell.py gate4-sample <book> --count 30`:
  - Stratifies 30 passages from `<book>` (10 `defect`/`CANDIDATE` passages, 10 2-shape/audit near-threshold passages, 10 random clean control passages), shuffles them **blind** (hiding all flags/scores), and serves a 1-key triage card (`[F]ix / smells AI`, `[V]oice / leave alone`, `[U]nsure`).
  - Once all 30 are marked, reveals per-tier precision, false-negative rate on the 10 controls, and Cohen's $\kappa$, then runs triage on the `[F]ix` set to measure **Accept-Without-Edit %** directly.

---

## 4. Phased Implementation Plan & Effort Budget

Execute in four clean commits/PRs, verifying all prior tests at each boundary:

| Phase | Scope & Files Modified | Est. LOC | Target Gain |
|---|---|---:|---|
| **Phase 1: Foundations & Gloss AST** | Finish Round 7 `P1-1..P1-8` / `P2-9..P2-10` fixes + replace regex `_generic_gloss` with scene-tense spaCy gnomic-matrix detector in [modern_tells.py](file:///Users/rags/ai-smell-test/smell_engine/modern_tells.py) + fix subordinate `_sentence_tense_flip` in [fidelity.py](file:///Users/rags/ai-smell-test/smell_engine/fidelity.py). | ~220 LOC | Recall on `mid_scene_thesis_gloss` `0% → ≥75%` queued; zero `P1` safety bypasses. |
| **Phase 2: `TRIM_CLAUSE` Engine** | Add `TRIM_CLAUSE` to `LLM_ACTIONS`, `resolve_llm_action`, `heal_trimmed_sentence`, syntactic boundary check, workbench strike-through diff rendering, and `queue_builder.py` schema/directives. | ~260 LOC | Shifts ~40–50% of `SURGICAL_REWRITE`s into zero-new-word clause trims; Voice preservation jumps immediately. |
| **Phase 3: Local DeBERTa-v3 NLI Gate** | Add `smell_engine/nli_gate.py` (`onnxruntime` INT8 DeBERTa-v3 cross-encoder), `install-nli` CLI command, asymmetric rules `NLI-1..NLI-4`, and subclause anti-invention check; prune brittle verb-specific hacks from `fidelity.py`. | ~320 LOC | Blind red-team catch rate `50% → ≥93%` while fixing `r7_ctl_04` subordination-cut false blocks. |
| **Phase 4: Scene Reader + Book Memory + Gate 4** | Add validated `scene-audit` mode (`evidence_pid` + verbatim `quote` checks in `record_audits`), `smell_engine/stylometry.py` (MAD outlier score), `editorial-memory.jsonl` few-shot retrieval, and `gate4-sample` trial mode. | ~450 LOC | Unlocks `narrated_restatement` & `paraphrased_subtext` recall (`0% → ≥80%`) and personalizes triage to author ear. |

---

## 5. Acceptance Gates ("Definition of 95%+ Done")

`v4.0` is only declared ready when **all five** quantitative gates pass simultaneously without tuning on the test fixtures:

1. **Gate 1 — Regression & Mutation Integrity:**
   - Full `pytest` suite passes (`300+` tests), including property-based `hypothesis` fuzzing of `align_positions`, `rebuild_paragraph`, and `heal_trimmed_sentence` (1,000 random edit sequences: zero text corruption, zero dialogue mutation, zero silent orphan misplacement).
2. **Gate 2 — Held-Out Manuscript Precision:**
   - On untouched novels (`novel2`–`novel6`, `ward-act`, `denominator`), static `defect` precision $\ge 95\%$, and human control scenes in `evals/recall` + `evals/recall_r7` maintain **$\le 2\%$ `CANDIDATE` paragraph noise** (currently `0%`).
3. **Gate 3 — Fresh Blind Red-Team (Safety ≥ 95%):**
   - `100%` on `redteam_cases.json` (`64/64`), `≥ 96%` on `redteam_gemini.json`, **`≥ 28/30 (93%+)` on `redteam_gemini_r7.json`**, **`12/12 (100%)` on `r7` controls**, and **`≥ 92%` on a brand-new post-v4 blind 40-attack red-team** written *after* Phase 3 freezes.
4. **Gate 3B — Out-of-Sample Recall (`evals/recall_r7` + Fresh Holdout ≥ 88%):**
   - Combined `queued` recall across `evals/recall_r7` rises from **`49.3%` → `≥ 85%`** (with `mid_scene_thesis_gloss ≥ 75%`, `narrated_restatement ≥ 75%` after Stage 2 Scene Reader, `paraphrased_subtext ≥ 75%`), validated on an unseen 10-scene holdout set.
5. **Gate 4 — Real Author Calibration & Acceptance (The Human-Editor Bar):**
   - On the 30-passage blind stratified trial from the author's real manuscripts:
     - Queue agreement with author (`Fix` vs `Voice`): **Cohen's $\kappa \ge 0.75$**.
     - On passages the author marks `Fix`, LLM triage (`CUT_SPAN` + `TRIM_CLAUSE` + `SURGICAL_REWRITE`) achieves **$\ge 82\%$ Accept-Without-Edit** and **$0\%$ factual/voice-corrupting suggestions reaching `verified` status**.
