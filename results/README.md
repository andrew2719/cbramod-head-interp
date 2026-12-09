# Results index

Completed causal-intervention results (zero ablation, mean ablation, causal tracing, activation patching) of the fine-tuned CBraMod
and LaBraM-Base PhysioNet-MI classifiers, seed 3407, **validation split only** (1734 trials, 19 subjects S071–S089); the test split was not used.
Every file in `cbramod/` and `labram/` is a byte-identical copy of the local study folder, listed with its source and SHA-256 in
[`manifest.csv`](manifest.csv). [`export_results.py`](export_results.py) re-exports and checks everything
([`export_verification.txt`](export_verification.txt)); no experiment is rerun.

| | CBraMod | LaBraM-Base |
|---|---|---|
| completed conditions | 670 = 161 zero + 161 mean + 2 × 174 tracing | 662 = 159 zero + 159 mean + 2 × 172 tracing |
| activation patching (target-direction rows, each + matched control) | 6384 = 644 main primary + 1288 main exploratory + 3588 residual + 864 selected heads | 6360 = 636 + 1272 + 3588 + 864 |
| targets (condition definitions) | [targets.csv](cbramod/targets.csv) | [targets.csv](labram/targets.csv) |
| coverage | [coverage.csv](cbramod/coverage.csv) | [coverage.csv](labram/coverage.csv) |
| all conditions, main metrics | [all_conditions.csv](cbramod/all_conditions.csv) | [all_conditions.csv](labram/all_conditions.csv) |
| clean baseline | [baseline/](cbramod/baseline/) | [baseline/](labram/baseline/) |
| zero ablation | [zero_ablation/](cbramod/zero_ablation/) | [zero_ablation/](labram/zero_ablation/) |
| mean ablation | [mean_ablation/](cbramod/mean_ablation/) | [mean_ablation/](labram/mean_ablation/) |
| causal tracing | [causal_tracing/](cbramod/causal_tracing/) | [causal_tracing/](labram/causal_tracing/) |
| activation patching | [activation_patching/](cbramod/activation_patching/README.md) | [activation_patching/](labram/activation_patching/README.md) |
| head groups A / B (supplement, 416 target conditions = 26 zero + 26 mean + 52 tracing + 312 patching rows) | — | [head_group_supplement/](labram/head_group_supplement/README.md) |
| configuration and hashes | [run_config.json](cbramod/run_config.json) | [run_config.json](labram/run_config.json) |
| verification report | [verification.txt](cbramod/verification.txt) | [verification.txt](labram/verification.txt) |
| numerical summary, study index | [RESULTS.md](cbramod/RESULTS.md), [START_HERE.md](cbramod/START_HERE.md) | [RESULTS.md](labram/RESULTS.md), [START_HERE.md](labram/START_HERE.md) |
| workbook (same tables) | [results_master.xlsx](cbramod/results_master.xlsx) | [results_master.xlsx](labram/results_master.xlsx) |
| notebooks | [01 zero](../notebooks/final_reproduction/01_zero_ablation.ipynb), [02 mean](../notebooks/final_reproduction/02_mean_ablation.ipynb), [03 tracing](../notebooks/final_reproduction/03_causal_tracing.ipynb), [04 patching](../notebooks/final_reproduction/04_activation_patching.ipynb) | [02 zero](../notebooks/labram/02_zero_ablation.ipynb), [03 mean](../notebooks/labram/03_mean_ablation.ipynb), [04 tracing](../notebooks/labram/04_causal_tracing.ipynb), [05 patching](../notebooks/labram/05_activation_patching.ipynb), [06 head groups](../notebooks/labram/06_head_group_supplement.ipynb) |

Side-by-side tables of both models: [`comparison/`](comparison/README.md); activation patching on identical pairs, with paired
differences and shared figure scales: [`comparison/activation_patching/`](comparison/activation_patching/).

**Method folders.** Each holds `README.md` (definitions), `conditions.csv` (condition manifest), `summary.csv` (one row per
condition: balanced accuracy, Cohen's kappa, weighted F1, class recalls, logit margins, CIs, p, q), `subject_effects.csv`,
`confusion_matrices.csv`, `paired_contrasts.csv`, `pilot.csv`, `checks.json` and `figures/`. Ablation folders add `nonadditivity.csv`;
`mean_ablation/` adds `zero_vs_mean.csv`, `equal_size_attention_vs_ffn.csv` and `means_provenance.json`; `causal_tracing/` adds
`class_recovery.csv`, `sensitivity_correct_only.csv`, `controls.csv`, `corruption_baseline.csv`, `site_magnitudes.csv`,
`noise_manifest.csv` and `noise/` (σ, calibration audit, noise configuration). CBraMod folders also hold `archived_comparison.csv`
(agreement with the earlier notebooks 04–07).

**Metric names.** `_pooled_`: all trials pooled. `_subject_mean_`: per subject, then averaged over the 19 subjects. `_ci_low/high_`:
95% paired subject bootstrap. Units: `_frac` (0–1), `_pp` (percentage points), `_logit` (logit units). Ablation loss = clean − ablated.
Tracing: TE = clean − corrupted margin, IE = restored − corrupted margin.

**Causal-tracing noise.** Both models use the same multipliers, α = 3 and 5 times each model's own patch-embedding SD, but the
resulting corruption differs: pooled validation BA drops by 8.5 / 14.4 pp for CBraMod and 20.1 / 27.5 pp for LaBraM-Base
([comparison/tracing_corruption.csv](comparison/tracing_corruption.csv)).

**Activation patching.** `activation_patching/` holds `coverage.csv`, `conditions.csv`, `pairs/` (shared pair manifest, strata,
selection bias), `targets/`, one folder per family (`main_primary/`, `main_exploratory/`, `residual/`, `selected_heads/`) with
`summary.csv` (direction × target), `aggregate_primary.csv` (equal-weight mean of the 4 primary directions), `subject_effects.csv`,
plus `pilot/`, `figures/`, `checks.json`, `run_config.json`, `verification.txt` and `README.md` (definitions, limitations).
Normalized transfer = Σ transfer / Σ clean gap (`_pooled`) or the ratio of equally weighted subject means (`_subject_balanced`);
`_adjusted` = minus the matched same-class control.

**Head-group supplement (LaBraM-Base).** `labram/head_group_supplement/`: fixed, arbitrary head groups A (heads 1–5) and B
(heads 6–10) of every block and of all blocks at once, run with all four methods on the completed studies' data, means, noise and
pairs. Each method folder has the columns of its counterpart above; plus `targets.csv`, `coverage.csv`, `all_conditions.csv`,
`run_config.json`, `checks.json` and `verification.txt`. The 26 targets form a separate test family (`test_family =
supplement_head_groups`); the original q values are unchanged.

**Earlier CBraMod input diagnostics.** `cbramod/input_diagnostics/` holds byte-identical copies of the aggregate tables of notebook 07
(`notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb`), with the same epoch-32 checkpoint and validation trials. Its experiment B replaced
fixed [electrode, second] positions of the raw model input or of the patch-embedding output by their training means: seconds 0–1 … 3–4
of all electrodes, frontal F7/FT7/F8/FT8, central C3/CP3/C4/CP4 and 8 random 4-electrode sets, giving 28 conditions in
`cue_ablation_summary.csv`. Experiment A is superseded by the final studies. These tables were exported by
[`export_diagnostics.py`](export_diagnostics.py), which writes its own `export_manifest.csv` and `export_verification.txt` and changes no
other file. They are validation only and not part of the test run.

**Folder names.** The study folders' `zero/`, `mean/` and `tracing/` are exported as `zero_ablation/`, `mean_ablation/` and
`causal_tracing/`; `means/means_provenance.json` is in `mean_ablation/`. The copied `README.md`, `RESULTS.md` and `START_HERE.md`
keep the original names.

**Local only, not in Git:** raw logits (`*logits.npz`, activation patching `logits/*.npz` with all 4-class logits), training-mean
arrays (`*_means.npz`), resume chunks, checkpoints and the EEG data, in `CBraMod-MI/` and `LaBraM-MI/`.
