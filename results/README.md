# Results index

Completed causal-intervention results (zero ablation, mean ablation, causal tracing) of the fine-tuned CBraMod and LaBraM-Base
PhysioNet-MI classifiers, seed 3407, **validation split only** (1734 trials, 19 subjects S071–S089); the test split was not used.
Every file in `cbramod/` and `labram/` is a byte-identical copy of the local study folder, listed with its source and SHA-256 in
[`manifest.csv`](manifest.csv). [`export_results.py`](export_results.py) re-exports and checks everything
([`export_verification.txt`](export_verification.txt)); no experiment is rerun.

| | CBraMod | LaBraM-Base |
|---|---|---|
| completed conditions | 670 = 161 zero + 161 mean + 2 × 174 tracing | 662 = 159 zero + 159 mean + 2 × 172 tracing |
| targets (condition definitions) | [targets.csv](cbramod/targets.csv) | [targets.csv](labram/targets.csv) |
| coverage | [coverage.csv](cbramod/coverage.csv) | [coverage.csv](labram/coverage.csv) |
| all conditions, main metrics | [all_conditions.csv](cbramod/all_conditions.csv) | [all_conditions.csv](labram/all_conditions.csv) |
| clean baseline | [baseline/](cbramod/baseline/) | [baseline/](labram/baseline/) |
| zero ablation | [zero_ablation/](cbramod/zero_ablation/) | [zero_ablation/](labram/zero_ablation/) |
| mean ablation | [mean_ablation/](cbramod/mean_ablation/) | [mean_ablation/](labram/mean_ablation/) |
| causal tracing | [causal_tracing/](cbramod/causal_tracing/) | [causal_tracing/](labram/causal_tracing/) |
| configuration and hashes | [run_config.json](cbramod/run_config.json) | [run_config.json](labram/run_config.json) |
| verification report | [verification.txt](cbramod/verification.txt) | [verification.txt](labram/verification.txt) |
| numerical summary, study index | [RESULTS.md](cbramod/RESULTS.md), [START_HERE.md](cbramod/START_HERE.md) | [RESULTS.md](labram/RESULTS.md), [START_HERE.md](labram/START_HERE.md) |
| workbook (same tables) | [results_master.xlsx](cbramod/results_master.xlsx) | [results_master.xlsx](labram/results_master.xlsx) |
| notebooks | [01 zero](../notebooks/final_reproduction/01_zero_ablation.ipynb), [02 mean](../notebooks/final_reproduction/02_mean_ablation.ipynb), [03 tracing](../notebooks/final_reproduction/03_causal_tracing.ipynb) | [02 zero](../notebooks/labram/02_zero_ablation.ipynb), [03 mean](../notebooks/labram/03_mean_ablation.ipynb), [04 tracing](../notebooks/labram/04_causal_tracing.ipynb) |

Side-by-side tables of both models: [`comparison/`](comparison/README.md).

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

**Folder names.** The study folders' `zero/`, `mean/` and `tracing/` are exported as `zero_ablation/`, `mean_ablation/` and
`causal_tracing/`; `means/means_provenance.json` is in `mean_ablation/`. The copied `README.md`, `RESULTS.md` and `START_HERE.md`
keep the original names.

**Local only, not in Git:** raw logits (`*logits.npz`), training-mean arrays (`*_means.npz`), resume chunks, checkpoints and the EEG
data, in `CBraMod-MI/` and `LaBraM-MI/`.
