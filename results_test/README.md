# Held-out test run of the final experimental suite

The complete final validation suite of CBraMod and LaBraM-Base, repeated on the held-out **test split** (1803 trials of the 20 subjects S090–S109): zero ablation, mean ablation, causal tracing (α 3 and 5), activation patching (main, residual position / electrode / time, the selected heads with pattern / value variants, matched controls) and the LaBraM-Base head-group A / B supplement. Same checkpoints, code, targets, training means, noise scale, pair rules, selected heads and statistics as the validation study; nothing was chosen or recalibrated on test data. Protocol and the predeclared reproduction criteria: [`notebooks/test_split/README.md`](../notebooks/test_split/README.md) (committed before the test run). Validation results: [`results/`](../results/README.md).

## Summary

- **Predeclared findings F1–F8** (reproduces: 8): 27 of 27 parts meet their criterion on test, interval criteria included ([table](#major-findings-do-they-reproduce)).
- **Condition by condition** the test estimates track the validation estimates: Pearson r 0.97–0.999 per model and method of the main study. Of the 5,651 target conditions significant on validation (q < 0.05), 82% are significant on test in the same direction; 132 are significant on both splits with opposite signs, all activation-patching target-direction rows with effects of at most 0.016 of the clean gap.
- **What differs** ([details](#what-differs)): 879 conditions are significant on validation only and 1309 on test only (`validation_vs_test/significance_changes.csv`). In zero and mean ablation these are 17 single blocks, head groups or branches with BA losses of at most 5.0 pp on either split; 15 of the 15 zero / mean conditions with a larger validation loss are significant on both. Both models score higher on the test subjects (pooled BA +4.8 pp CBraMod, +2.9 pp LaBraM-Base) and the same corruption removes more on test.
- **Verification**: every test study is complete; all 409 notebook checks passed and every study was recomputed independently in a fresh process ([details](#verification)).

## Status and coverage

| model | study | target conditions | status | notebook checks | independent recomputation | GPU min, test (validation) |
|---|---|---:|---|---:|---|---:|
| CBraMod | zero, mean ablation and causal tracing | 670 | complete | 108 (all passed) | verify_results.py: passed | 64.6 (30.1) |
| CBraMod | activation patching | 6,384 | complete | 48 (all passed) | verify_patching.py --split test: passed (32 checks) | 38.0 (35.0) |
| LaBraM-Base | zero, mean ablation and causal tracing | 662 | complete | 111 (all passed) | verify_results.py: passed | 63.8 (61.3) |
| LaBraM-Base | activation patching | 6,360 | complete | 52 (all passed) | verify_patching.py --split test: passed (33 checks) | 112.1 (71.6) |
| LaBraM-Base | head-group supplement (A / B) | 416 | complete | 90 (all passed) | verify_head_groups.py --split test: passed (47 checks) | 22.6 (21.3) |

14,440 target conditions plus 78 tracing control restorations: CBraMod 7,054 and LaBraM-Base 7,022 (each including 26 control restorations), supplement 416; identical IDs and settings in both splits (`validation_vs_test/conditions.csv.gz`). Each test run records the same intervention-code hash as its validation run (`validation_vs_test/run_identity.csv`). Notebook checks are the complete `checks.json` records. The test notebooks ran two at a time on one GPU, so their GPU minutes exceed the validation run's.

## Clean performance

| model | split | trials | BA pooled | BA subject mean | weighted F1 | κ |
|---|---|---:|---:|---:|---:|---:|
| CBraMod | validation | 1734 | 0.5825 | 0.5855 | 0.5817 | 0.4433 |
| LaBraM-Base | validation | 1734 | 0.5935 | 0.5971 | 0.5946 | 0.4579 |
| CBraMod | test | 1803 | 0.6307 | 0.6303 | 0.6309 | 0.5075 |
| LaBraM-Base | test | 1803 | 0.6223 | 0.6224 | 0.6243 | 0.4964 |

CBraMod's clean test logits reproduce its fine-tuning run's own test evaluation exactly (train.log: BA 0.63069, F1 0.63085, κ 0.50751, same confusion matrix). LaBraM-Base had never been evaluated on the test split before.

**Causal-tracing corruption** (α in units of each model's own training σ; the same σ and α on both splits). The pause rule (BA drop ≥ 5 pp, corrupted BA > 0.30, mean TE ≥ 0.1 logit) is reported, not enforced, on the test run (protocol amendment of 2026-12-06, made before any tracing test run).

| model | α | split | corrupted BA (pooled) | BA drop, pooled (pp) | TE, subject mean (logit) | pause rule |
|---|---:|---|---:|---:|---:|---|
| CBraMod | 3 | validation | 0.4971 | 8.54 | 0.109 | within |
| CBraMod | 3 | test | 0.5300 | 10.07 | 0.184 | within |
| CBraMod | 5 | validation | 0.4386 | 14.38 | 0.256 | within |
| CBraMod | 5 | test | 0.4530 | 17.77 | 0.400 | within |
| LaBraM-Base | 3 | validation | 0.3921 | 20.14 | 0.433 | within |
| LaBraM-Base | 3 | test | 0.4072 | 21.51 | 0.662 | within |
| LaBraM-Base | 5 | validation | 0.3186 | 27.49 | 0.599 | within |
| LaBraM-Base | 5 | test | 0.3229 | 29.94 | 0.881 | within |

## Major findings: do they reproduce?

Each finding is evaluated with the statistic and criterion fixed before the test run, by the same code on both splits (`validation_vs_test/findings.csv`). **reproduces**: the validation statement holds on test, including its interval criterion; **direction only**: same direction, interval criterion not met; **differs**: the direction or comparison does not hold.

| | finding | test verdict |
|---|---|---|
| F1 | Both models lose more balanced accuracy without all FFNs than without all attention heads (zero and mean ablation). | **reproduces** |
| F2 | LaBraM-Base depends more on attention than CBraMod. | **reproduces** |
| F3 | CBraMod's block-1 FFN carries more than LaBraM-Base's (patching and tracing). | **reproduces** |
| F4 | LaBraM-Base's heads act collectively (all heads vs the sum of groups A + B). | **reproduces** |
| F5 | The class difference is carried by the first second of the trial (residual patching, every depth). | **reproduces** |
| F6 | No single head matters much (strongest single head < 10% of the gap). | **reproduces** |
| F7 | The selected heads pass on what they read, not where they look. | **reproduces** |
| F8 | Restoring all FFNs recovers more than restoring all heads (causal tracing). | **reproduces** |

| | part | validation | test | verdict |
|---|---|---:|---:|---|
| F1 | CBraMod, zero ablation: ALL-FFN - ALL-HEADS (pp BA loss) | 21.78 [17.02, 26.47] | 26.62 [21.55, 31.56] | reproduces |
| F1 | LaBraM-Base, zero ablation: ALL-FFN - ALL-HEADS (pp BA loss) | 21.73 [17.03, 26.57] | 24.62 [20.18, 29.05] | reproduces |
| F1 | CBraMod, mean ablation: ALL-FFN - ALL-HEADS (pp BA loss) | 28.07 [22.13, 33.79] | 33.41 [28.23, 38.68] | reproduces |
| F1 | LaBraM-Base, mean ablation: ALL-FFN - ALL-HEADS (pp BA loss) | 3.03 [0.30, 5.84] | 4.67 [2.18, 7.09] | reproduces |
| F2 | zero ablation ALL-HEADS: LaBraM - CBraMod (pp BA loss) | 9.04 | 10.62 | reproduces |
| F2 | patching ALL-HEADS: LaBraM - CBraMod (normalized transfer) | 0.479 [0.421, 0.541] | 0.515 [0.476, 0.556] | reproduces |
| F3 | patching L01-FFN: LaBraM - CBraMod (normalized transfer) | -0.900 [-0.914, -0.885] | -0.910 [-0.922, -0.895] | reproduces |
| F3 | tracing L01-FFN, alpha 3: CBraMod - LaBraM (recovery, % of TE) | 84.53 | 85.96 | reproduces |
| F3 | tracing L01-FFN, alpha 5: CBraMod - LaBraM (recovery, % of TE) | 87.69 | 83.38 | reproduces |
| F4 | LaBraM all heads - (A + B), zero (expected > 0) | 3.740 [0.710, 6.777] | 7.395 [3.893, 10.678] | reproduces |
| F4 | LaBraM all heads - (A + B), activation_patching (expected > 0) | 0.220 [0.179, 0.264] | 0.221 [0.177, 0.271] | reproduces |
| F4 | LaBraM all heads - (A + B), tracing, alpha 3 (expected < 0) | -0.102 [-0.175, -0.030] | -0.149 [-0.224, -0.077] | reproduces |
| F4 | LaBraM all heads - (A + B), tracing, alpha 5 (expected < 0) | -0.146 [-0.213, -0.078] | -0.233 [-0.315, -0.152] | reproduces |
| F5 | CBraMod: first one-second position, minimum over the 13 depths (normalized transfer) | 0.850 | 0.837 | reproduces |
| F6 | CBraMod: strongest single head (normalized transfer) | 0.020 | 0.016 | reproduces |
| F7 | CBraMod L01-T-H03: \|pattern\| and \|value - whole head\| (points of the gap) | 0.00 | 0.03 | reproduces |
| F7 | CBraMod L04-T-H04: \|pattern\| and \|value - whole head\| (points of the gap) | 0.12 | 0.11 | reproduces |
| F7 | CBraMod L10-T-H03: \|pattern\| and \|value - whole head\| (points of the gap) | 0.01 | 0.02 | reproduces |
| F5 | LaBraM-Base: first one-second position, minimum over the 13 depths (normalized transfer) | 0.883 | 0.881 | reproduces |
| F6 | LaBraM-Base: strongest single head (normalized transfer) | 0.086 | 0.078 | reproduces |
| F7 | LaBraM-Base L05-H10: \|pattern\| and \|value - whole head\| (points of the gap) | 0.02 | 0.43 | reproduces |
| F7 | LaBraM-Base L05-H03: \|pattern\| and \|value - whole head\| (points of the gap) | 0.25 | 0.65 | reproduces |
| F7 | LaBraM-Base L06-H06: \|pattern\| and \|value - whole head\| (points of the gap) | 0.21 | 0.24 | reproduces |
| F8 | CBraMod, tracing alpha 3: ALL-FFN - ALL-HEADS (fixed-margin IE, logit) | 0.403 [0.151, 0.656] | 0.640 [0.432, 0.856] | reproduces |
| F8 | LaBraM-Base, tracing alpha 3: ALL-FFN - ALL-HEADS (fixed-margin IE, logit) | 0.280 [0.097, 0.461] | 0.362 [0.231, 0.481] | reproduces |
| F8 | CBraMod, tracing alpha 5: ALL-FFN - ALL-HEADS (fixed-margin IE, logit) | 0.553 [0.248, 0.861] | 0.826 [0.562, 1.098] | reproduces |
| F8 | LaBraM-Base, tracing alpha 5: ALL-FFN - ALL-HEADS (fixed-margin IE, logit) | 0.400 [0.170, 0.625] | 0.521 [0.337, 0.696] | reproduces |

F5–F7 details (lowest depth, strongest head, whole / pattern / value per selected head) are in the `detail_*` columns of `findings.csv`. Values: F1, F2 (ablation), F3 (tracing) in percentage points or percent of the total effect; F7 in points of the gap; patching in fractions of the clean gap; tracing contrasts in logits; [95% subject-bootstrap CI].

## What differs

- **Clean performance**: both models classify the test subjects better than the validation subjects (pooled BA +4.8 pp CBraMod, +2.9 pp LaBraM-Base; [clean performance](#clean-performance)).
- **Corruption**: with the same σ and α, the corruption removes more balanced accuracy and gives a larger total effect (TE) on test for both models; the pause rule holds on both splits (corruption table above). Tracing IEs are correspondingly larger on test.
- **F7** still holds, but LaBraM-Base's value-only and whole-head transfers are further apart on test: LaBraM-Base L05-H03 0.65 points of the gap (validation 0.25; criterion < 1).
- **Significance of single conditions** (q < 0.05 within each split's own test family): 879 conditions are significant on validation only, 1309 on test only and 132 on both with opposite signs (`validation_vs_test/significance_changes.csv`; per method in the agreement table). Zero and mean ablation, every change:

| model | study | method | target | validation (pp BA loss) | q | test (pp BA loss) | q | change |
|---|---|---|---|---:|---:|---:|---:|---|
| CBraMod | original | zero | ALL-S-HEADS | 2.26 [0.67, 3.97] | 0.018 | 1.80 [0.18, 3.57] | 0.068 | significant on validation only |
| CBraMod | original | zero | L03-ST-ALL+FFN | 0.27 [-0.62, 1.27] | 0.690 | 1.48 [0.64, 2.37] | 0.016 | significant on test only |
| CBraMod | original | zero | L08-FFN | 0.59 [-0.49, 1.69] | 0.542 | 1.41 [0.69, 2.19] | 0.014 | significant on test only |
| CBraMod | original | zero | L12-FFN | 0.75 [-0.52, 2.16] | 0.542 | 2.01 [0.64, 3.36] | 0.046 | significant on test only |
| CBraMod | original | zero | L12-ST-ALL+FFN | 0.75 [-0.42, 2.09] | 0.384 | 2.52 [1.07, 3.99] | 0.018 | significant on test only |
| CBraMod | original | mean | ALL-S-HEADS | 2.33 [0.72, 3.99] | 0.016 | 1.74 [-0.08, 3.58] | 0.109 | significant on validation only |
| CBraMod | original | mean | L03-FFN | 0.23 [-0.87, 1.42] | 0.918 | 1.44 [0.58, 2.46] | 0.019 | significant on test only |
| CBraMod | original | mean | L08-FFN | 0.06 [-0.95, 1.10] | 0.918 | 1.72 [0.92, 2.62] | 0.002 | significant on test only |
| CBraMod | original | mean | L08-ST-ALL+FFN | 0.45 [-0.71, 1.68] | 0.575 | 1.34 [0.55, 2.08] | 0.017 | significant on test only |
| CBraMod | original | mean | L12-ST-ALL+FFN | 1.67 [0.23, 3.25] | 0.203 | 2.24 [1.07, 3.49] | 0.009 | significant on test only |
| LaBraM-Base | original | zero | L03-HEADS | 1.80 [0.89, 2.78] | 0.015 | 0.11 [-0.86, 1.01] | 0.951 | significant on validation only |
| LaBraM-Base | original | zero | L04-FFN | 1.13 [0.46, 1.82] | 0.049 | 0.41 [-0.56, 1.53] | 0.837 | significant on validation only |
| LaBraM-Base | original | zero | L04-HEADS+FFN | 1.78 [0.69, 2.87] | 0.038 | 1.61 [0.31, 3.02] | 0.362 | significant on validation only |
| LaBraM-Base | original | zero | L10-HEADS+FFN | 1.11 [0.45, 1.79] | 0.038 | -0.60 [-1.27, 0.05] | 0.586 | significant on validation only |
| LaBraM-Base | original | zero | L12-HEADS | 0.48 [0.13, 0.81] | 0.047 | -0.05 [-0.82, 0.67] | 0.951 | significant on validation only |
| LaBraM-Base | head-group supplement | zero | ALL-HEADS-A | 5.02 [2.82, 7.41] | 0.006 | 3.70 [1.41, 6.29] | 0.075 | significant on validation only |
| LaBraM-Base | head-group supplement | mean | ALL-HEADS-A | 4.37 [2.84, 5.90] | 0.003 | 3.07 [1.20, 5.12] | 0.077 | significant on validation only |

In causal tracing and activation patching the changes are likewise small effects: median |validation estimate| of the changed conditions 0.003 logit (tracing) and 0.004 of the gap (patching), against 0.022 and 0.013 for the conditions significant on both splits. The 132 conditions significant on both splits with opposite signs are all activation-patching target-direction rows, with |estimate| ≤ 0.016 of the clean gap on either split (median 0.0012).

## Agreement over every condition (descriptive)

Per method: correlation of the validation and test estimates across conditions, share of test estimates inside the validation 95% CI, and the conditions significant (q < 0.05) on validation, on test, and on both in the same direction. Per family: `validation_vs_test/agreement.csv`. Pearson r is dominated by the large effects; Spearman ρ is low for zero and mean ablation because most of their conditions are single heads with effects near 0, whose order is noise. With equal precision on both splits about 83% of test estimates would fall inside the validation 95% CI (Cumming & Maillardet, 2006); systematic shifts such as the larger tracing effects on test lower that share.

| model | study | method | conditions | Pearson r | Spearman ρ | test inside validation CI | significant on validation | on test | on both, same sign |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CBraMod | original | zero | 161 | 0.993 | 0.449 | 87% | 6 | 9 | 5 |
| CBraMod | original | mean | 161 | 0.996 | 0.375 | 86% | 6 | 9 | 5 |
| CBraMod | original | tracing, α 3 | 161 | 0.990 | 0.962 | 70% | 80 | 115 | 72 |
| CBraMod | original | tracing, α 5 | 161 | 0.995 | 0.985 | 82% | 119 | 120 | 108 |
| LaBraM-Base | original | zero | 159 | 0.990 | 0.008 | 58% | 8 | 3 | 3 |
| LaBraM-Base | original | mean | 159 | 0.985 | -0.098 | 53% | 3 | 3 | 3 |
| LaBraM-Base | original | tracing, α 3 | 159 | 0.994 | 0.981 | 81% | 110 | 124 | 102 |
| LaBraM-Base | original | tracing, α 5 | 159 | 0.995 | 0.950 | 77% | 89 | 105 | 82 |
| CBraMod | original | patching/main_primary | 644 | 0.999 | 0.940 | 69% | 533 | 518 | 469 |
| CBraMod | original | patching/residual | 3,588 | 0.998 | 0.830 | 84% | 1,200 | 1,187 | 918 |
| CBraMod | original | patching/selected_heads | 864 | 0.967 | 0.666 | 77% | 175 | 147 | 111 |
| CBraMod | original | patching/main_exploratory | 1,288 | 0.999 | 0.896 | 81% | 940 | 986 | 780 |
| LaBraM-Base | original | patching/main_primary | 636 | 0.998 | 0.904 | 78% | 367 | 385 | 312 |
| LaBraM-Base | original | patching/residual | 3,588 | 0.998 | 0.763 | 83% | 853 | 1,146 | 713 |
| LaBraM-Base | original | patching/selected_heads | 864 | 0.966 | 0.679 | 80% | 204 | 238 | 151 |
| LaBraM-Base | original | patching/main_exploratory | 1,272 | 0.997 | 0.878 | 83% | 674 | 687 | 559 |
| LaBraM-Base | head-group supplement | zero | 26 | 0.912 | 0.471 | 42% | 1 | 0 | 0 |
| LaBraM-Base | head-group supplement | mean | 26 | 0.875 | 0.096 | 35% | 2 | 1 | 1 |
| LaBraM-Base | head-group supplement | tracing, α 3 | 26 | 0.997 | 0.995 | 77% | 21 | 24 | 21 |
| LaBraM-Base | head-group supplement | tracing, α 5 | 26 | 0.992 | 0.975 | 85% | 19 | 21 | 18 |
| LaBraM-Base | head-group supplement | patching/main_primary | 104 | 0.987 | 0.944 | 77% | 80 | 85 | 76 |
| LaBraM-Base | head-group supplement | patching/main_exploratory | 208 | 0.981 | 0.938 | 84% | 161 | 168 | 131 |

## Verification

- Every notebook check of the validation study ran again on test, except the checks of validation-only steps (below); intervention, metric and statistics code is byte-identical to the validation run's (protected from edits; `run_identity.csv`).
- Independent recomputation in fresh processes: `verify_results.py` (both models, run by the tracing notebooks), `verify_patching.py --split test`, `verify_head_groups.py --split test` (run by the supplement notebook).
- Before the run, this machine reproduced the validation study bit for bit (`notebooks/test_split/replay_validation.json`).
- Export: `export_verification.txt` (results/export_results.py checks on the test folders) and `checks.txt` (28 checks of this script, incl. the F1–F8 code giving "reproduces" for every part on the validation tables).

Notebook checks per run (`validation_vs_test/check_coverage.csv`; each file holds every check of its notebook run, so the counts overlap):

| model | study | checks file | validation | test | test: all passed |
|---|---|---|---:|---:|---|
| CBraMod | final_three_methods | `zero/checks.json` | 30 | 28 | yes |
| CBraMod | final_three_methods | `mean/checks.json` | 35 | 34 | yes |
| CBraMod | final_three_methods | `tracing/checks.json` | 52 | 46 | yes |
| LaBraM-Base | final_three_methods | `zero/checks.json` | 29 | 29 | yes |
| LaBraM-Base | final_three_methods | `mean/checks.json` | 34 | 35 | yes |
| LaBraM-Base | final_three_methods | `tracing/checks.json` | 49 | 47 | yes |
| CBraMod | activation_patching | `checks.json` | 47 | 48 | yes |
| LaBraM-Base | activation_patching | `checks.json` | 51 | 52 | yes |
| LaBraM-Base | head_group_supplement | `zero/checks.json` | 37 | 37 | yes |
| LaBraM-Base | head_group_supplement | `mean/checks.json` | 55 | 55 | yes |
| LaBraM-Base | head_group_supplement | `tracing/checks.json` | 68 | 68 | yes |
| LaBraM-Base | head_group_supplement | `activation_patching/checks.json` | 84 | 85 | yes |
| LaBraM-Base | head_group_supplement | `checks.json` | 89 | 90 | yes |

Checks on one split only (names in `check_coverage.csv`): on validation, the comparisons with the archived notebooks 04–07, the corruption calibration audit, the fine-tuning run's validation-logit check, the ranking that selected the heads and the enforced pause rule; on test, the checks that replace them: clean test logits reproduce the fine-tuning run's test evaluation (CBraMod), the reused code is byte-identical to `main`, the training means are bit-identical to the validation study's, α and σ are the validation values, and the selected heads are the validation selection.

**Problems found during the run** (neither changed a computed value):

- CBraMod causal tracing stopped in its figure cell after the restoration sweep had been computed and saved: the replaced validation-only cell (comparison with the archived notebook 06) had also defined `row_of`, which the figures use. The derivation now keeps that line (`notebooks/test_split/derivation.json`); the notebook was re-run and resumed from its saved chunks (same run fingerprint). A static check of every test notebook found no other name lost with a replaced cell.
- `verify_head_groups.py --split test` failed two label checks that expected the validation p-note wording ("exploratory …") in the test tables, which carry the test wording like every other test table. The check now expects the split's own wording (validation behaviour unchanged); all 203 recomputed quantities agreed in both runs (worst deviation 1.1e-14). The supplement notebook was re-run to record the verification (resumed from its chunks).

## Files

| path | contents |
|---|---|
| `cbramod/`, `labram/` | the test studies, same layout and columns as `results/` (zero_ablation, mean_ablation, causal_tracing, activation_patching, labram/head_group_supplement) |
| `comparison/` | CBraMod vs LaBraM-Base on test: the tables of `results/comparison/` (built by the same code) |
| `validation_vs_test/` | `findings.csv` (F1–F8), `conditions.csv.gz` (every condition, both splits), `agreement.csv`, `baseline.csv`, `paired_contrasts.csv`, `head_group_collective.csv`, `condition_counts.csv`, `tracing_corruption.csv` (both splits), `run_identity.csv`, `status.csv`, `check_coverage.csv`, `significance_changes.csv` |
| `manifest.csv`, `export_verification.txt`, `checks.txt` | exported files with SHA-256; export checks; checks of this script |
| `export_test_results.py` | this export (runs `results/export_results.py` on the test folders, then the comparisons) |

Notebooks: `notebooks/test_split/` (derived from the validation notebooks, every edit in `derivation.json`). Raw logits, arrays and chunks stay local (`*-MI/results/*/seed_3407/test/`).

## Notes

- One fine-tuned checkpoint per model; the test subjects were used for no choice (heads, α, pairs rules, targets). LaBraM-Base was pretrained on data including the whole EEG Motor Movement/Imagery Dataset (all 109 subjects), so its test subjects are held out from fine-tuning and every analysis choice, not from its pretraining.
- Activation-patching pairs are rebuilt on the test trials with the unchanged rules, so the test pairs are different trials and their number differs from validation.
- q values are computed within each split's own test families, exactly as on validation; the per-condition significance agreement is descriptive. The predeclared findings F1–F8 are the comparisons this test run was set up for.
