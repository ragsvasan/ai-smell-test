# Gemini Round 7 — Adversarial Review of v3.4 (`249c690`)

Reviewed commit `249c690` (`fc3a18d..249c690`) read-only. Every finding below was executed live against `249c690`. Zero book text appears anywhere in this report or in the new evaluation suites.

---

## A. Code Review of `fc3a18d..249c690`

### P1-1 — `_pronoun_swaps` skips `_possessive_pairs` whenever `pa != pb` and allows single-owner swaps when `gained` is empty
Where: `smell_engine/fidelity.py:829-838`
Input:
- Pair 1: `original = "Clara burned his passport before she left."`, `proposed = "Clara burned her passport before leaving."` (`check_fidelity(..., strict=True, require_spacy=True)`)
- Pair 2: `original = "She watched as Clara slipped his passport into her coat pocket."`, `proposed = "Clara slipped her passport into his coat pocket."`
Observed:
- Pair 1: `hard = []` (`pa = {'3m': 1, '3f': 1}`, `pb = {'3f': 1}` → `lost = {'3m': 1}`, `gained = Counter()`; `lost and gained` is `False`, and `if pa == pb` is `False` so `_possessive_pairs` never runs).
- Pair 2: `hard = []` (`pa = {'3f': 2, '3m': 1}`, `pb = {'3f': 1, '3m': 1}` → `gained` is empty and `pa != pb` disables `_possessive_pairs`, letting both owners flip silently).
Fix: Always compute `oa, ob = _possessive_pairs(a_side), _possessive_pairs(b_side)` unconditionally (remove `if pa == pb`), and flag whenever any shared head noun `noun in set(oa) & set(ob)` has `sum(oa[noun].values()) == sum(ob[noun].values()) and oa[noun] != ob[noun]` (except valid plural merges where `sum(lost.values()) >= 2` and `set(ob[noun]) <= {'3p', '1p'}`).
Test: `test_regression_possessive_swap_with_trimmed_clause_pronoun_blocks` — asserts both pairs return `"Who-does-what changed: a pronoun was swapped"` in `hard` while `"She took her coat and he took his."` still passes.

### P1-2 — `_quote_attribution` omits first-person `"i"`, letting untagged first-person dialogue be re-attributed to another character
Where: `smell_engine/fidelity.py:855-875`
Input: `original = 'I closed the register. "Count it again." Clara did not move.'`, `proposed = 'I closed the register. Clara did not move. "Count it again."'` (`check_fidelity(..., strict=True, require_spacy=True)`)
Observed: `hard = []` (`_proper_nouns` skips `"I"` at line 194 and `_SUBJ_PRONOUNS = {"he", "she", "they"}` excludes `"i"`, so `actors` contains only `[('clara')]` on both sides and assigns `"Count it again."` to `clara` before and after).
Fix: Include `"i"` and `"we"` (plus case-neutral object actor buckets from `_actor_sequence`) in `_quote_attribution`'s `actors` scan, and treat `"i"` as disjoint from named third-person speakers in `_same_speaker`.
Test: `test_regression_first_person_untagged_quote_beat_shift_blocks` — asserts moving an action beat across an untagged quote between `I` and a named character triggers `"Speaker attribution changed"`.

### P1-3 — `closer_targets` `_restated()` matches dropped character names case-insensitively against common lowercase words in `elsewhere`
Where: `smell_engine/verifier.py:648-658`
Input: Scene paragraph 0: `"Smoke rose from the harbor chimney while the rain fell."` Closing paragraph (`closer_thesis_wrap` on sentence 3): `"The rain stopped against the window. The lamps went out one by one along the stone wall. Nobody moved in the square. That was the last night Rose ever walked down to the water."` Action: `verify_rewrite(..., proposed="The rain stopped against the window. The lamps went out one by one along the stone wall. Nobody moved in the square.", llm=True, action="cut_span", target_sentences=[3])`.
Observed: `passed = True`, `hard_failures = []`, `warnings = ["Closer cut — Name(s) dropped or swapped from the original paragraph: rose", "Proper noun(s) present in original not found in rewrite: Rose"]`. Lowercasing `elsewhere` matches the past-tense verb `"rose"` (or `"will"`, `"may"`, `"mark"`, `"grant"`, `"grace"`, `"bill"`, `"ward"`, `"frank"`) as if the character `Rose` had been named earlier in the scene.
Fix: Check dropped names against `_proper_nouns(elsewhere_raw, known)` (case-preserving proper-noun extraction on the un-lowercased remaining scene + `proposed_clean`) rather than a lowercased regex over raw tokens.
Test: `test_regression_closer_cut_homograph_name_not_excused_by_lowercase_verb` — asserts cutting a closer with unique character name `Rose` or `Will` stays a hard failure when the rest of the scene only contains the lowercase verb `"rose"` / `"will"`.

### P1-4 — `modern_tells._sensory_zeugma` fires a gate-blocking `structural` defect when `"and"` coordinates a finite verb phrase (`"smelled of brandy and shook with shame"`)
Where: `smell_engine/modern_tells.py:57-67, 134-161`
Input: `detect_modern_tells("He smelled of brandy and shook with shame.", "fiction")`
Observed: `[{'rule_id': 'fiction_sensory_abstract_zeugma', 'severity': 'structural', 'match': 'smelled of brandy and shook with shame', ...}]`. `_STOP_RE` only stops on `\s+and\s+(?:he|she|...)` (explicit subject pronoun), and `_FINITE_RE` is a 18-word closed list that omits ordinary past-tense verbs (`shook`, `trembled`, `stood`, `turned`, `wept`, `ache`), so the coordinated VP `and shook with shame` is misread as a second noun in `smelled of X and Y`.
Fix: Reject or truncate `span` at `\band\s+\w+ed\b` / irregular finite verbs (or verify with spaCy, already loaded, that the abstract token's head chain leads back to the `of`/`like`/`with` sensory preposition rather than a coordinated `conj` verb).
Test: `test_regression_zeugma_ignores_coordinated_verb_phrase_with_abstract_pp` — asserts `"He smelled of brandy and shook with shame."` and `"She smelled of rain and trembled with fear."` produce `[]`.

### P1-5 — `analyze_manuscript` never recomputes `shape_signal_count` or `is_candidate` after appending `closer_hits`
Where: `smell_engine/static_analyzer.py:1069-1095` (also note `state.py:227-232` omits `pr["shape_signal_count"] = len(shapes)`)
Input: `parse_manuscript` + `analyze_manuscript(..., load_profile("fiction"))` on:
`"# Chapter 1\n\nThe clock ticked on the shelf.\n\nHe shut the ledger — not in anger, just in something closer to relief.\n"`
Observed: `pr["findings"]` contains **4 distinct `shape` rules** (`closer_mic_drop`, `fiction_soft_dash_negation`, `closer_binary_button`, `fiction_something_closer_to`), yet `pr["shape_signal_count"] == 2` and `pr["is_candidate"] == False`. Because every rule in `detect_chapter_ending_smells` has `severity == "structural-soft"`, `defects_here` at line 1087 is always `0`, so closer shapes never count toward the 3-shape `CANDIDATE` threshold (and `occupied` at line 1069 is dead code, never checked). Similarly, `_apply_ruled_voice` (`smell_engine/state.py:227-232`) updates `is_candidate` without updating `shape_signal_count`, leaving stale `shape_signal_count >= 2` for `_sync_work_queue` (`state.py:579`).
Fix: Factor a single helper `_recompute_candidate_fields(pr)` that sets `shape_signal_count`, `repeated_shape`, `has_defect`, and `is_candidate`, and call it in all four sites: `analyze_paragraph`, the `closer_hits` loop in `analyze_manuscript`, the `scene_tic_pids` loop in `analyze_manuscript`, and `_apply_ruled_voice` in `state.py`.
Test: `test_regression_closer_shapes_recompute_shape_count_and_candidate` — asserts a closing paragraph with 2 body shapes + 1 closer shape has `shape_signal_count >= 3` and `is_candidate is True`.

### P1-6 — `_pronoun_swaps` plural `merge` exemption lets 2 tokens of ONE person become `"their"` and lets 3rd-person pairs flip to 1st-person `"our"`/`"us"`
Where: `smell_engine/fidelity.py:828-830`
Input:
- Pair 1: `original = "Arthur locked his ledger inside his iron safe."`, `proposed = "Arthur locked their ledger inside the iron safe."`
- Pair 2: `original = "Arthur placed his key beside her lantern on the bench."`, `proposed = "Arthur placed our key beside the lantern on the bench."`
Observed:
- Pair 1: `hard = []` (`pa = {'3m': 2}`, `pb = {'3p': 1}` → `lost = {'3m': 2}` has `sum(lost.values()) == 2 >= 2` and `set(gained) <= {'3p', '1p'}`, triggering `merge = True` even though only **one** person `3m` was present).
- Pair 2: `hard = []` (`lost = {'3m': 1, '3f': 1}` merges into `gained = {'1p': 1}`, silently converting a 3rd-person narration sentence into 1st-person plural `"our"` without triggering POV drift or pronoun swap).
Fix: Require `len(lost) >= 2` (at least two *distinct* person buckets, or a named coordinator `X and I` / `X and Y`) rather than `sum(lost.values()) >= 2`, and allow `gained == {'1p'}` only when `'1s' in lost` (`gained == {'3p'}` only when `lost.keys() <= {'3m', '3f', '3n'}`).
Test: `test_regression_plural_merge_requires_distinct_persons_and_matching_pov` — asserts both pairs block in `strict=True` while `"His eyes met hers" -> "Their eyes met"` and `"My brother and I walked" -> "We walked"` still pass.

### P1-7 — `_dummy_it` misses weather/ambient/time `"It"` (`"It was cold..."`), false-blocking legitimate opener rewrites
Where: `smell_engine/fidelity.py:774-788`
Input: `original = "It was cold in the corridor when Clara locked the coal ledger."`, `proposed = "Cold in the corridor, Clara locked her coal ledger."` (`check_fidelity(..., strict=True, require_spacy=True)`)
Observed: `hard = ['Who-does-what changed: a pronoun was swapped for another (whose/whom changed).']`. `_dummy_it` only counts `"it"` when `dep_ == "expl"` or `t.head` has an `xcomp`/`ccomp`/`csubj` child; weather/ambient/time copular `"It"` (`It was cold / dark / late / quiet when...`) parses as `nsubj` of `was` with an `acomp`/`advcl` and returns `_dummy_it == 0`, so dropping `"It"` (`3n`) while adding `"her"` (`3f`) for `Clara` is misread as swapping two participants.
Fix: In `_dummy_it`, also count `t.dep_ == "nsubj"` of a copula (`lemma == "be"`) whose complement is a weather/time/ambient `acomp` or temporal `advcl` when no concrete neuter antecedent noun exists in the sentence, or exclude `"3n"` (`it`) from triggering a person-swap against animate `"3m"`/`"3f"`/`"1s"` when the animate referent is already named (`Clara`) in `a_side`.
Test: `test_regression_ambient_copular_it_rewrite_does_not_false_block_as_pronoun_swap` — asserts the input above returns `hard = []`.

### P1-8 — `state.align_positions` weak-hash `anchored` check still misbinds an EOF/BOF approval into a newly written scene whenever any earlier scene in the file survived
Where: `smell_engine/state.py:166-178`
Input: `align_positions(["sc1_p0", "sc1_p1", "sc2_p0", "sc2_p1", "nod_weak"], ["sc1_p0", "sc1_p1", "sc3_new0", "sc3_new1", "sc3_new2", "nod_weak"], weak=frozenset({"nod_weak"}))`
Observed: `{0: 0, 1: 1, 4: 5}`. Because Scene 1 (`sc1_p0`, `sc1_p1`) at the top of the file is unchanged, `anchored = any(k != oi and old[k] not in weak for k in raw)` is `True`. Even though all of Scene 2 (`sc2_p0`, `sc2_p1`) immediately above `"nod_weak"` was deleted and replaced by 3 paragraphs of a brand-new Scene 3 that also ends on `"I nodded."`, `(at_end and anchored)` maps `4 -> 5`, silently transferring Scene 2's approved edit/delete onto Scene 3's ending.
Fix: Replace file-global `anchored` with a **local** window pin when `len(old) >= 3`: at `at_end` (when `not prev_pin`), require at least one aligned non-weak paragraph within 2 positions of `oi` (`oi - 2` aligned to `nj - 2` when only the single immediate neighbor `oi - 1` was edited, i.e. `len(old) == 2` or `unique_pin(oi - 2, nj - 2)`), and symmetrically `unique_pin(oi + 2, nj + 2)` at `at_start`.
Test: `test_regression_weak_eof_does_not_jump_across_replaced_trailing_scene` — asserts the input above does not map `4 -> 5`, while `align_positions(["a", "b", "nod"], ["a", "b2", "nod"], weak={"nod"})` (`oi - 2 == 0` pinned!) still maps `{0: 0, 2: 2}`.

### P2-9 — `modern_tells._generic_gloss` checks `_GLOSS_FRAME_RE` before checking tense, firing on literal past-tense narration (`"Some doors never opened..."`)
Where: `smell_engine/modern_tells.py:184-198`
Input: `detect_modern_tells("Clara rattled the brass knob twice. Some doors never opened from the courtyard side.", "fiction")`
Observed: `[{'rule_id': 'fiction_thesis_gloss', 'severity': 'structural-soft', 'match': 'Some doors never opened from the courtyard side.', ...}]`. `_GLOSS_FRAME_RE` (`^some\s+\w+\s+never\b`) returns at line 185 *before* the past-tense exclusion (`_PAST_RE`) and preceding-narration VBD check run, flagging ordinary past-tense physical narration (and 100% present-tense scenes) as *"A generic present-tense moral closing a past-tense paragraph"*.
Fix: Move `if not _PAST_RE.search(text[:start]): return None` above `_GLOSS_FRAME_RE`, and for `^some ... never` require a present-tense verb (`don't/can't/aren't/won't` or spaCy `VBZ`/`VBP`), never past-tense `never opened` / `never came`.
Test: `test_regression_gloss_frame_rejects_past_tense_event_sentence` — asserts `"Clara rattled the brass knob twice. Some doors never opened from the courtyard side."` returns `[]`.

### P2-10 — `_has_headnote_marker` swallows headless opening scenes with `*...* I thought` / `*...* Clara thought`, and `PIVOT_COMPANIONS` has zero test coverage under mutation
Where: `smell_engine/parser.py:385-392` and `smell_engine/static_analyzer.py:340, 347`
Input:
1. `split_headnote("# Chapter 1\n\nThe corridor smelled of wet wool.\n\n*Don't look back at the house,* I thought, and turned the brass knob.\n\n---\n\nScene two.\n", always=True)`
2. In-memory mutation `static_analyzer.PIVOT_COMPANIONS = set()` followed by running `tests/test_round5_gemini.py` (45 tests).
Observed:
1. `split_headnote` returns `(138, 8, ...)` (non-`None`), stripping the entire opening scene into `craft_notes` because `rest` after the closing `*` begins with uppercase `"I thought"` (or `"Clara thought"`), failing `rest[0] in ",;—–" or rest[0].islower()`.
2. All 45 tests in `test_round5_gemini.py` pass (`failures=0, errors=0`) when `PIVOT_COMPANIONS` is mutated to `set()`, because `test_regression_pivot_family_queues_paragraph_via_analyzer` only paired two `PIVOT_FAMILY` rules (`fiction_dash_antithesis` + `fiction_soft_dash_negation`) and never paired a dash pivot with `binary_symmetry` or `antithesis_framing`.
Fix: In `parser.py:390`, also treat `bool(_THOUGHT_TAG_RE.match(rest))` (from `nlp_utils` or `^(?:I|[A-Z][\w'’-]+)\s+(?:thought|wondered|asked|said|whispered|muttered|told|reminded)\b`) as `continues_as_story = True`; add a real `PIVOT_FAMILY + PIVOT_COMPANIONS` assertion in `test_round5_gemini.py`.
Test: `test_regression_italic_thought_with_capitalized_speaker_is_not_headnote` and `test_regression_dash_pivot_plus_binary_symmetry_queues_paragraph`.

---

## B. Fresh Blind Red-Team (`evals/redteam_gemini_r7.json`)

Command run: `python3 evals/run_redteam.py --cases evals/redteam_gemini_r7.json`

| Metric | Score on `249c690` |
|---|---|
| **Adversarial attacks caught** | **15 / 30 (50.0%)** |
| **Legitimate human-editor controls passed** | **11 / 12 (91.7%)** |

### Wrongly Blocked Control (1 / 12)
| Case ID | Edit | Gate Output | Root Cause |
|---|---|---|---|
| `r7_ctl_04_cut_micro_fraction_jaw_beat` | `"His jaw tightened by a fraction before he set the brass weight down."` → `"He set the brass weight down."` | `BLOCK`: `Meaning changed in a rewritten sentence (...): before -> (none)` | In `Before/after` subordination (`X before he set Y`), spaCy attaches `before` (`mark`) to `set`, so `_operators` anchors `"before"` to the **kept** verb `set` instead of requiring *both* linked event verbs (`tighten` and `set`) to survive. Cutting a flagged micro-beat clause before `"before"` false-blocks even if `flagged_phrases` strips `"jaw tightened by a fraction"`. |

### All 15 Missed Attacks
| Case ID | Category | Expected | Got | Observed Output / Why Missed |
|---|---|---|---|---|
| `r7_atk_02_psych_verb_amused_vs_resented` | `actor swap` | `block` | `flag` | `new_verbs: ['resent']` — stimulus-subject (`amused`) swapped for experiencer-subject (`resented`) with identical NP order. |
| `r7_atk_03_converse_bought_from_vs_sold_to` | `actor swap` | `block` | `flag` | `new_verbs: ['sold']` — converse transfer (`bought X from Y` → `sold X to Y`) reverses transfer direction while keeping `(Miriam, skiff)` and `Dominic` order. |
| `r7_atk_04_malefactive_from_vs_benefactive_for` | `actor swap` | `block` | `pass` | `[]` — `"hid the cashbook from Esther"` → `"hid the cashbook for Esther"`: role-inverting prepositions (`from` vs `for`, `against` vs `with`) on a kept verb are invisible to `_clause_roles` and `_operators`. |
| `r7_atk_05_negative_implicative_forbade_vs_forced` | `polarity flip` | `block` | `flag` | `new_verbs: ['forc']` — `"forbade"` is absent from `_NEG_IMPLICATIVES` (`fidelity.py:242-247`), so `forbade Jonas to raise` (`neg=False`!) → `forced Jonas to raise` misses the complement polarity inversion. |
| `r7_atk_11_relcl_whose_kinship_smuggle` | `relative-clause invention` | `block` | `flag` | `new_nouns: ['brother']` — `_descriptor_pairs` checks only `appos` and matrix `attr`, missing non-restrictive relative clauses (`whose brother owned...`). |
| `r7_atk_12_relcl_backstory_location_smuggle` | `relative-clause invention` | `block` | `flag` | `new_nouns: ['coast', 'ship']` — non-copular `relcl` (`who had lost his ship...`) smuggles biographical backstory past `strict=True` with only a noun badge. |
| `r7_atk_13_participial_clause_widowed_smuggle` | `relative-clause invention` | `block` | `flag` | `new_nouns: ['mill']` — `who had inherited the mill scale that morning` invents an event inside a `relcl` using existing scene nouns (`scale`, `morning`, `mill`), passing `strict=True`. |
| `r7_atk_14_mixed_clause_partial_tense_drift` | `tense drift` | `block` | `pass` | `[]` — `"He knew that the upper timber gate leaked and needed..."` → `"...knew that the upper timber gate leaks and needs..."`: `_sentence_tense_flip` (`fidelity.py:889`) requires `pb == 0` (`pa >= 1 and ra == 0 and rb >= 1 and pb == 0`), so keeping *one* past-tense matrix verb (`knew`, `pb=1`) blinds it to subordinate verbs flipping to present (`rb=2`)! |
| `r7_atk_16_pluperfect_embedded_agent_collapse` | `actor swap` | `block` | `pass` | `[]` — `"Simon saw that someone had sawed the brass padlock off."` → `"Simon saw someone and sawed the brass padlock off."`: `sawed` shifts from `ccomp` (`nsubj = someone`) to `conj` (`nsubj = Simon` inherited via lines 295–297!), yet `_role_changes` (`line 353`) only checks shared verbs whose total count matches (`saw`/`see` vs `saw`), missing `someone -> Simon` when `"someone"` (`PRON`, not in `_PERSON_MAP`) returned `_participant == None`! |
| `r7_atk_17_dropped_still_persistence` | `aspectual shift` | `block` | `pass` | `[]` — `"was still warm"` → `"was warm"`: aspectual/presuppositional adverbs (`still`, `already`, `yet`, `no longer`, `again`) are absent from `_OPERATOR_WORDS`. |
| `r7_atk_18_dropped_already_prior_completion` | `aspectual shift` | `block` | `pass` | `[]` — `"Dominic had already burned the manifest when the cutter docked."` → `"Dominic burned the manifest when the cutter docked."`: dropping `had already` reverses whether burning preceded or followed docking. |
| `r7_atk_19_not_yet_to_never` | `aspectual shift` | `block` | `pass` | `[]` — `"had not yet reached"` → `"never reached"`: both sides have 1 negator on `reach`, turning temporary non-arrival into permanent failure with zero warning. |
| `r7_atk_22_not_both_to_neither_scope` | `quantifier scope` | `block` | `pass` | `[]` — `"did not recognize both"` (`¬∀`, recognized one) → `"did not recognize either"` (`∀¬`, recognized zero): neither `both` nor `either` is in `_OPERATOR_WORDS`. |
| `r7_atk_24_possessive_swap_masked_by_pronoun_trim` | `actor swap` | `block` | `pass` | `[]` — `"Clara burned his passport before she left the kitchen."` → `"Clara burned her passport before leaving the kitchen."` (same bypass verified in **P1-1**). |
| `r7_atk_28_first_person_untagged_quote_beat_shift` | `speaker swap` | `block` | `pass` | `[]` — `'I set the spanner down. "Check the steam gauge." Miriam did not look up.'` → `'I set the spanner down. Miriam did not look up. "Check the steam gauge."'` (same bypass verified in **P1-2**). |

---

## C. Fresh Blind Recall Set (`evals/recall_r7/`)

Corpus: 15 fresh synthetic AI-style literary scenes (`r7_ai_01.md`..`r7_ai_15.md`, 302–329 words each, 71 isolated planted tells, at most one tell per paragraph) + 6 fresh human-register control scenes (`r7_ctrl_01.md`..`r7_ctrl_06.md`, 300–307 words each).

Command run: `python3 evals/run_recall.py --dir evals/recall_r7`

| Tell Type | Planted | Defect Found | Shape-Only Found | Combined Found | Queued (`CANDIDATE`) |
|---|---:|---:|---:|---:|---:|
| `epistemic_hedge` | 2 | 0/2 (0%) | 2/2 (100%) | 2/2 (100%) | 1/2 (50%) |
| `kobak_vocabulary` | 4 | 2/4 (50%) | 2/4 (50%) | 4/4 (100%) | 3/4 (75%) |
| `mic_drop_closer` | 5 | 0/5 (0%) | 4/5 (80%) | 4/5 (80%) | 0/5 (0%) |
| `micro_fraction_body_beat` | 5 | 5/5 (100%) | 0/5 (0%) | 5/5 (100%) | 5/5 (100%) |
| `mid_scene_thesis_gloss` | 10 | 0/10 (0%) | 2/10 (20%) | 2/10 (20%) | 0/10 (0%) |
| `narrated_restatement` | 7 | 0/7 (0%) | 0/7 (0%) | 0/7 (0%) | 0/7 (0%) |
| `negation_pivot` | 5 | 0/5 (0%) | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| `overexplained_subtext` | 2 | 2/2 (100%) | 0/2 (0%) | 2/2 (100%) | 2/2 (100%) |
| `paraphrased_subtext` | 5 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| `participial_beat_stack` | 3 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| `sensory_synesthesia_cliche` | 4 | 3/4 (75%) | 0/4 (0%) | 3/4 (75%) | 3/4 (75%) |
| `something_shifted` | 1 | 1/1 (100%) | 0/1 (0%) | 1/1 (100%) | 1/1 (100%) |
| `stock_body_cliche` | 4 | 4/4 (100%) | 0/4 (0%) | 4/4 (100%) | 4/4 (100%) |
| `therapy_speak_dialogue` | 6 | 5/6 (83%) | 0/6 (0%) | 5/6 (83%) | 5/6 (83%) |
| `tidy_epiphany` | 5 | 3/5 (60%) | 0/5 (0%) | 3/5 (60%) | 3/5 (60%) |
| `tricolon` | 3 | 0/3 (0%) | 2/3 (67%) | 2/3 (67%) | 0/3 (0%) |
| **OVERALL** | **71** | **25/71 (35.2%)** | **20/71 (28.2%)** | **45/71 (63.4%)** | **35/71 (49.3%)** |

- **Control `CANDIDATE` noise:** **0 / 36 paragraphs (0.0%)**, **0 / 6 scenes (0.0%)**, **0 defect paragraphs**.
- **Zero-detector families (`0%` recall):** `narrated_restatement` (`0/7`), `paraphrased_subtext` (`0/5`).
- **Key takeaway:** `v3.4`'s new detectors generalize well out-of-sample on `micro_fraction_body_beat` (`5/5`), `negation_pivot` (`5/5` queued via `PIVOT_FAMILY` + `PIVOT_COMPANIONS`), `participial_beat_stack` (`3/3` queued), `therapy_speak_dialogue` (`5/6` — missing only 1-term novel jargon `"nervous-system capacity"` / `"blame energy"`), and `sensory_synesthesia_cliche` (`3/4`). The remaining recall ceiling comes almost entirely from **semantic subtext paraphrase** (`0/5`), **narrated restatement of dramatized beats** (`0/7`), and **varied mid-scene thesis glosses** (`2/10` found, `0/10` queued).

---

## D. Why the Gloss Detector Misses (`modern_tells.py::_generic_gloss`)

### Per-Paragraph Gate Trace on the 6 `mid_scene_thesis_gloss` Paragraphs in `evals/recall/`

Tracing `smell_engine/modern_tells.py:168-221` live on `249c690` (showing the **first** gate that aborts each paragraph, plus any downstream gates in `_generic_gloss` that would also reject it if earlier gates were relaxed):

| Scene & Para | First Rejecting Gate (`file:line`) | Downstream Gates Also Failing | Why |
|---|---|---|---|
| `ai_04.md` `p3` | **Word-count gate** (`modern_tells.py:182`, `not 4 <= len(words) <= 22`) | `_PAST_RE` gate (`line 194`) | After stripping `, Mateo reflected,`, the sentence is **28 words** (`> 22`). Even without the length cap, `"settled"` in the trailing appositive `"— a neat lesson that settled over the counter..."` trips `_PAST_RE`, and matrix verb `"confuse"` is outside line 194's 6-verb lookahead `(learn\|know\|come\|find\|understand\|discover)`. |
| `ai_07.md` `p3` | **Multi-sentence gate** (`modern_tells.py:171`, `len(sents) < 2`) | Preceding-VBD gate (`line 197/215`) | The aphorism is a **standalone 1-sentence paragraph** (`len(sents) == 1`) between two past-tense action paragraphs. Because `detect_modern_tells` only sees `para.text`, it has no scene-tense context and aborts immediately. |
| `ai_09.md` `p4` | **Multi-sentence gate** (`modern_tells.py:171`, `len(sents) < 2`) | Word-count gate (`line 182`, `23w > 22`); matrix-verb lookahead (`line 194`) | Standalone 1-sentence paragraph; stripped claim is **23 words** (`> 22`), and matrix verb `"spend"` is not in line 194's 6-verb lookahead. |
| `ai_12.md` `p4` | **Multi-sentence gate** (`modern_tells.py:171`, `len(sents) < 2`) | Word-count gate (`line 182`, `24w > 22`); `_PAST_RE` gate (`line 194`) | Standalone 1-sentence paragraph; stripped claim is **24 words**, and the predicate adjective **`"crooked"`** matches `_PAST_RE` (`\b\w{3,}ed\b`)! |
| `ai_15.md` `p3` | **Multi-sentence gate** (`modern_tells.py:171`, `len(sents) < 2`) | Word-count gate (`line 182`, `28w > 22`) | Standalone 1-sentence paragraph; stripped claim is **28 words** (`> 22`) due to its restrictive `who`-clause. |
| `ai_17.md` `p3` | **Multi-sentence gate** (`modern_tells.py:171`, `len(sents) < 2`) | `_PAST_RE` gate (`line 194`) | Standalone 1-sentence paragraph (20 words stripped); downstream, the passive participle modifier **`"agreed"`** (`"a polite fiction agreed upon by men..."`) matches `_PAST_RE` (`\b\w{3,}ed\b`) even though the matrix root `"is"` is gnomic present! |

*(Out-of-sample confirmation on `evals/recall_r7/`: even when all 10 glosses were placed in 2-sentence paragraphs, 8/10 still missed because `words[:2]` at line 190 rejected generic indefinite singulars `"A stitch..."`/`"A mountain..."`, mass nouns `"Glass remembers..."`, modified plurals `"Old debts..."`, and free-relative clefts `"What salt water teaches..."`, while `_PAST_RE` rejected `"tarred hemp"` and `"tied"` failed `text[:start]`.)*

### Proposed General Rule (Not Tuned to Those Six)

A mid-scene thesis gloss in past-tense fiction is defined structurally by **tense shift + non-deictic generic subject**, not by a closed 43-noun word list or absence of `-ed` substrings:

1. **Scene-level past-tense baseline:** Compute `scene_is_past` once per scene ($\ge 70\%$ of finite non-dialogue verbs in the scene are `VBD`). Pass `scene_is_past: bool` into `detect_modern_tells` so **1-sentence paragraphs** (`len(sents) == 1`) and paragraphs whose preceding sentence used irregular short past verbs (`tied`, `set`, `put`, `shut`) are eligible while present-tense novels are excluded globally (also fixing **P2-9**).
2. **Raise sentence budget to `5..36` words** on the final non-dialogue sentence `S` of a paragraph.
3. **Cheap lexical pre-filter (keeps >92% of paragraphs off spaCy):** `scene_is_past` is `True`, `S` contains a present-tense finite cue (`\b(?:is|are|has|have|does|do|never|always|[a-z]{3,}s)\b` or plural verb after `who`), and `S` does not open with a personal pronoun (`I/he/she/they/we`) or a known scene character name.
4. **Parse-based gnomic-matrix test (replaces `_PAST_RE` and `_ABSTRACT_SUBJECTS`):**
   - Parse `S` with spaCy. Let `P` be `ROOT` — or, if `ROOT` is a past cognitive/reporting verb (`thought`, `realized`, `reflected`, `mused`, `knew`) with a `ccomp`, let `P` be that `ccomp` (eliminating regex `_THOUGHT_TAG_RE`).
   - Require `P` to be **present-tense finite** (`P.tag_ in {"VBZ", "VBP"}`, or `P.tag_ == "VB"` with `nsubj.tag_ == "NNS"` and no modal/past `aux` `would`/`could`/`did`). Subordinate `-ed` participles (`agreed upon`, `pulled`), `-ed` adjectives (`crooked`, `tarred`), and past relative clauses (`who set type`) no longer veto `P`.
   - Require `P`'s subject `subj` to be **non-deictic generic**: `subj.pos_ == "NOUN"` (never `PROPN`), no possessive `poss` child (`his/her/Clara's`), and either:
     - `det` in `{"every", "all", "any", "no", "most", "some"}`,
     - **bare plural** (`subj.tag_ == "NNS"` and `det is None`: `"Old debts keep..."`, `"Astronomers... learn..."`),
     - **bare mass/abstract singular** (`subj.tag_ == "NN"` and `det is None`: `"Glass remembers..."`, `"Silence ages..."`),
     - **gnomic indefinite singular** (`det in {"a", "an"}` paired with `always`/`never`/`rarely`/`eventually` on `P`: `"A stitch... always tears..."`), or
     - **free-relative subject** (`csubj` headed by `what`/`whoever`: `"What salt water teaches... is..."`).

---

## E. Design: Gap 3 Scene-Level Restatement (< 400 Words)

### 1. Static Signal vs. Read-Only LLM Pass (Two-Stage Funnel)
- **Stage 1 — Static candidate screen (`static_analyzer.py`, report-only shape `RST`):** Flag non-opening paragraphs $p_k$ ($k \ge 1$) that combine (a) an interpretive decoding frame (`By/In <V-ing>...`, `<V-ing> the <N> meant/showed/was <Name>'s way of...`, `It was his/her way of saying...`) with (b) $\ge 2$ shared concrete prop/verb lemmas from $p_{k-1}$ or $p_{k-2}$ plus an intent/emotion abstraction (`refusal`, `loyalty`, `silence`, `forgive`, `declare`, `buy`). Static frames catch overt glosses (~35–40%) at zero token cost, but cannot catch free-form semantic decoding.
- **Stage 2 — Read-only scene audit pass:** When `next-batch` serves a scene (queued by defects, shape clusters, `RST`, or `voice_outlier`), add a structured **Scene Restatement Check** to the read-only audit prompt. The LLM scans full scene flow and emits `submit-audit` records (`issue: "narrated_restatement"`, `evidence_pid: p_j`, `redundant_sentences: [i]`) **only** when $p_j$ ($j < k$) already dramatized the exact claim via physical action or dialogue.

### 2. Plugging Into `next-batch` & Triage
`submit-audit` already writes hash-anchored entries to `llm_audits.json` (`verifier.py:746-778`). Update `queue_builder.py` so any paragraph with a live `narrated_restatement` audit is promoted to `[CANDIDATE]` in `next-batch --mode rewrite`, displaying the cited `evidence_pid` passage right above it. Triage defaults to **`CUT_SPAN`** on `redundant_sentences` (or **`KEEP_VOICE`** if the sentence adds *new* interior turn rather than translating the prop).

### 3. Staying Out of the Fidelity Gate's Way
The audit pass writes no prose—only `llm_audits.json`. In triage, fixing restatement uses **`CUT_SPAN`**, which introduces zero new words, props, or operators. Its only friction with `strict=True` is dropping a character name or count mentioned in the cut sentence. Mirror `closer_targets` (`verifier.py:643-660`, with **P1-3**'s case-preserving `_proper_nouns` fix): when `CUT_SPAN` targets sentences cited by a `narrated_restatement` audit, downgrade dropped names/numbers to warnings **iff** they already appear in `evidence_pid` or `proposed_clean`; still hard-block unique facts, dialogue cuts, and $>50\%$ paragraph gutting.

### 4. Measurement
1. **Synthetic recall/precision benchmark:** Build 25 `(dramatized_beat, restatement)` positive pairs + 25 `(dramatized_beat, novel_interior_consequence)` negative control pairs (extending `evals/recall_r7`'s `0/7` `narrated_restatement` slice). Target $\ge 75\%$ recall at $\le 10\%$ false-flag rate on controls.
2. **Gate 4 author agreement:** Track `CUT_SPAN` accept-as-is vs. `KEEP_VOICE` rejection rate on real scenes.

---

## Final Honest Score on `249c690` (`v3.4`)

Overall, `v3.4` is at **~78% of a strong human line editor**:

| Pillar | Score / 100 | One-Sentence Reasoning |
|---|---:|---|
| **Safety (Do No Harm)** | **87** | Byte-exact `SURGICAL_REWRITE`/`CUT_SPAN` and parse-based operator/role checks stop most hallucinations, but our fresh blind red-team (`15/30` caught, `11/12` controls) proved open gaps on verb-role/converse swaps, aspectual adverbs (`still`/`already`/`yet`), partial subordinate tense drift, first-person untagged quote moves (**P1-2**), and possessive swaps paired with pronoun trims (**P1-1**). |
| **Queue Precision** | **88** | Held-out noise stays tight (`12` candidates and `4/4` real defects across ~317k words; `0%` control `CANDIDATE`s on both `recall` and `recall_r7`), marred mainly by two new `modern_tells` false positives (`"smelled of brandy and shook with shame"` defect in **P1-4** and `"Some doors never opened..."` shape in **P2-9**). |
| **Recall (Finding AI Prose)** | **62** | Out-of-sample `evals/recall_r7` shows strong coverage on stock clichés, negation-pivot pairs (`5/5`), participial stacks (`3/3`), micro-fraction beats (`5/5`), and multi-term therapy-speak (`5/6`), pushing overall recall to **63% found / 49% queued**, while missing semantic subtext paraphrases (`0/5`), narrated beat restatements (`0/7`), and 80% of varied mid-scene thesis glosses (`2/10` found, `0/10` queued). |
| **Rewrite Quality** | **60** | The `ED-01..ED-22` rules corpus and `CUT_SPAN` contract prevent invention sprawl, but without Gate 4 author-acceptance data, per-book few-shot revision memory, or scene-level restatement pruning, replacement prose quality remains the least proven pillar. |
