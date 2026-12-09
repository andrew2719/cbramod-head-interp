# Held-out test run of the final experimental suite (protocol)

The complete validation suite of the final study, repeated on the held-out **test split** for CBraMod and LaBraM-Base: zero ablation,
mean ablation, causal tracing (α 3 and 5), activation patching (main, residual position / electrode / time, selected heads with
pattern / value variants, matched controls) and the LaBraM-Base head-group A / B supplement. Written and committed **before** any
test intervention was run. Results, coverage and verification are documented in [`results_test/README.md`](../../results_test/README.md).

## Fixed before the test run (nothing is chosen on test data)

| item | value (all taken from the completed validation study) |
|---|---|
| checkpoints | CBraMod `epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth`, LaBraM-Base `epoch49_val_acc_0.59347_kappa_0.45792_f1_0.59458.pth` (SHA-256 checked) |
| code | the validation engines, helpers and notebooks, byte-identical to branch `main` (checked and recorded in every run) |
| targets | CBraMod 161, LaBraM-Base 159 (`targets.csv`), supplement 26; identical IDs, order and membership |
| mean ablation | the training means (6300 training trials), recomputed and required to equal the validation study's |
| causal tracing | σ from the training embeddings (same value), α = 3 and 5 (never retuned), 3 noise draws, the same seeded noise generator |
| activation patching | the pair rules of `activation_patching_plan.md`: same subject, same run (primary) or matched run (exploratory), both trials correct in both models, gap ≥ 1 logit in both models, cap 30 per subject and direction with nested 5 / 10 subsets, seed 7150, one same-class control donor per pair |
| selected heads | the validation-selected heads: CBraMod L01-T-H03, L04-T-H04, L10-T-H03; LaBraM-Base L05-H10, L05-H03, L06-H06 (read from the validation `selected_heads/ranking.csv`; a test ranking is saved for information only) |
| statistics | the same estimators, subject bootstrap (10,000; seeds 3407 / 7150), exact sign-flip tests and BH families |
| stop rules | every integrity check of the validation notebooks (data, code, hooks, determinism) stops a run. The tracing pause rule (BA drop ≥ 5 pp, corrupted BA > 0.30, mean TE ≥ 0.1 logit) is evaluated and reported, not enforced (amendment below); α is never retuned. |

Test split: 1803 trials of the 20 held-out subjects S090–S109 (LMDB `keys['test']`, official order; every subject has all four
classes). Only the clean test baseline has an external reference: the CBraMod fine-tuning run's own test evaluation (train.log: BA
0.63069, F1 0.63085, κ 0.50751 and its confusion matrix), which the recomputed clean test logits must reproduce. LaBraM-Base was
never evaluated on test before this run.

## Amendment (2026-12-06, before any causal-tracing test run)

Decided by the user after the zero-ablation runs and before any tracing test run: the test run goes through every experiment and
reports the numbers it gets; results-dependent stop rules do not stop it. The only such rule is the tracing pause rule. On the test
run it is evaluated per α and written to `tracing/noise/pause_rule.json` (and reported in `results_test/README.md`) instead of
stopping the notebook. Integrity checks (data, code, hooks, determinism, coverage) still stop a run, and nothing is retuned.
Recorded as edits of the tracing notebooks in `derivation.json`.

## What differs from the validation notebooks

Only what is tied to the split, all recorded:

- `derive_test_notebooks.py` writes each test notebook from its validation notebook: an inserted first cell (opt-in, working
  directory = the validation notebook's folder), the adapters loaded after the engine, and exact text edits listed with their reason in
  `derivation.json` (split labels, README texts, the steps below). `--check` verifies every test notebook against the derivation.
- The adapters (`cbramod_engine_test.py`, `labram_engine_test.py`, `patching_test.py`, `head_groups_test.py`) point every input and
  output at `.../seed_3407/test` and replace the validation-only steps, mostly as exact source edits of the engine's own functions
  (`retarget` in `test_split.py`). Intervention, metric and statistics functions are protected and never edited; each run's
  `test_adaptations.json` lists every adaptation and the SHA-256 of the reused code.
- Validation-only steps not repeated on test: the comparisons with the archived notebooks 04–07 (validation runs), the corruption
  calibration audit (α was frozen on validation; recalibrating on test is not allowed) and the fine-tuning run's validation-logit
  check (LaBraM-Base). The test ranking of heads is not used for selection.
- The independent verifiers (`verify_results.py`, `verify_patching.py`, `verify_head_groups.py`) take the split from the run
  configuration or `--split test`; their validation behaviour is unchanged.

## Predeclared reproduction criteria

Each major finding of the validation study is re-evaluated on test with the same statistic. Verdicts:
**reproduces** = the validation statement holds on test, including its interval criterion where it has one;
**direction only** = same direction (point estimates) but the interval criterion fails;
**differs** = the direction or the stated comparison does not hold on test.

| # | finding (validation) | statistic and criterion on test |
|---|---|---|
| F1 | Both models lose more balanced accuracy when all FFNs are removed than when all attention heads are removed (zero and mean ablation). | predefined paired contrast ALL-FFN − ALL-HEADS (BA loss, subject mean): > 0 with the 95% CI above 0, each model and method |
| F2 | LaBraM-Base depends more on attention than CBraMod. | zero ablation ALL-HEADS BA loss LaBraM > CBraMod, and activation patching ALL-HEADS normalized transfer LaBraM − CBraMod with the paired subject-bootstrap CI above 0 |
| F3 | CBraMod's block-1 FFN carries more than LaBraM-Base's. | patching L01-FFN normalized transfer LaBraM − CBraMod with CI below 0, and tracing L01-FFN recovery CBraMod > LaBraM at α 3 and 5 |
| F4 | LaBraM-Base's heads act collectively. | all heads minus the sum of groups A + B (`head_group_collective.csv`, network-wide): CI above 0 for zero ablation and patching, below 0 for tracing |
| F5 | The class difference is carried by the first second of the trial. | residual patching of the first one-second position (all electrodes): normalized transfer > 0.5 at all 13 depths, both models |
| F6 | No single head matters much. | strongest single-head patching transfer < 10% of the gap in both models |
| F7 | The selected heads pass on what they read, not where they look. | all six validation-selected heads: \|pattern-only transfer\| < 1 point and \|value-only − whole-head transfer\| < 1 point (percent of the gap) |
| F8 | Restoring all FFNs recovers more than restoring all heads. | tracing paired contrast ALL-FFN − ALL-HEADS (fixed-margin IE, subject mean): CI above 0, each model and α |

Every condition is also compared one by one (validation and test estimates, intervals, q values) with descriptive agreement
statistics per method and family: correlation across conditions, sign agreement and significance agreement among the conditions
significant on validation, and the share of test estimates inside the validation 95% CI. These are descriptive, not tests.

## Run

```bash
python notebooks/test_split/derive_test_notebooks.py --check                       # test notebooks = derivation
python notebooks/test_split/replay_validation.py                                    # environment reproduces validation bit for bit
STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py                  # all test notebooks, major findings first
python notebooks/final_reproduction/verify_patching.py --split test                # independent check of the patching results
python results_test/export_test_results.py                                          # tables, validation-vs-test comparison, checks
```

Run record: executed on 2026-12-06/07 in the order below. Two problems were found during the run and fixed without changing any computed value (a variable lost with a replaced validation-only cell; a verifier label check that expected the validation wording); both are described in [`results_test/README.md`](../../results_test/README.md#verification).

Order: zero ablation (both models; writes each test baseline), activation patching (both; LaBraM's notebook builds the cross-model
tables), mean ablation, causal tracing (consolidates the three methods), the head-group supplement. Local outputs (not in Git):
`CBraMod-MI/results/{final_three_methods,activation_patching}/seed_3407/test/` and
`LaBraM-MI/results/{final_three_methods,activation_patching,head_group_supplement}/seed_3407/test/`. Conda env `ml`, RTX 5060 (the
validation run's GPU and software versions).
