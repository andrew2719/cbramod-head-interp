# Final three-method reproduction — start here

CBraMod PhysioNet-MI, seed 3407, epoch-32 checkpoint (`epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth`); validation split only (1734 trials, 19 subjects); the test split was never read. Status: **complete** (`run_config.json` → `final`).

**Run order** (conda env `ml`, from the repository root; each notebook resumes from matching chunks only):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_reproduction/01_zero_ablation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_reproduction/02_mean_ablation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_reproduction/03_causal_tracing.ipynb
```

Shared code: `notebooks/final_reproduction/final_engine.py` (functions reused verbatim from notebooks 04-07, checked by syntax tree). Independent check: `python verify_results.py <this folder> [CBraMod-MI/results]` (fresh process; writes nothing).

| path | contents |
|---|---|
| `RESULTS.md` | short numerical summary |
| `targets.csv` | the 161 targets: IDs, order, exact heads / FFN layers, test family, values replaced per trial |
| `coverage.csv` | expected / completed / failed / missing by method, α and family |
| `all_conditions.csv` | 670 rows (161 zero, 161 mean, 174 tracing α3, 174 α5), unique `key`, main metrics, logits file and row |
| `results_master.xlsx` | tabs Zero, Mean, Tracing 3, Tracing 5, Coverage (the full summary tables) |
| `run_config.json` | shared configuration and hashes; one section per notebook; final status |
| `verification.txt` | fresh-process recomputation of every summary from the saved logits; archived-overlap check |
| `baseline/` | clean logits [N, 4], trial manifest, clean metrics |
| `means/` | training means of the 96 heads and 12 FFNs (6300 training trials) + provenance |
| `zero/`, `mean/`, `tracing/` | per method: `README.md`, `conditions.csv`, `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits NPZ, `figures/`, `checks.json`, `archived_comparison.csv`, `paired_contrasts.csv`, `pilot.csv` |

**Deviations from the plan (documented):**
- `results_master.xlsx` is written with a small standard-library writer: no spreadsheet package is installed in `ml` and installing one was not permitted. It is read back and checked.
- Added files beyond the plan's layout: `targets.csv` (the shared manifest) and, per method, `checks.json`, `pilot.csv`, `archived_comparison.csv`, `paired_contrasts.csv`, `nonadditivity.csv` (ablation), `zero_vs_mean.csv` and `equal_size_attention_vs_ffn.csv` (in `mean/`), `noise/`, `corruption_baseline.csv`, `site_magnitudes.csv`, `class_recovery.csv`, `sensitivity_correct_only.csv`, `controls.csv` (tracing).
- Inference families (predeclared here): single_heads (96), layer_head_groups (36), layer_ffn (12), layer_heads_and_ffn (12), network (5); separately for zero, mean, and each α. Notebooks 04/05/06 used the same families for heads and groups; notebook 07 tested its 16 FFN/network conditions as one family, and notebook 06 tested 11 intermediate layer states (all 12 states are untested controls here).
- α = 3 and 5 are notebook 06's frozen secondary/primary strengths (grid extended on 2026-12-01 before any restoration); both now cover all 174 restorations. The calibration was recomputed for audit only.
- Batch size 32 everywhere (notebooks 06/07); notebooks 04/05 used 64, so their overlapping logits agree within FP32 tolerance rather than bit for bit (`*/archived_comparison.csv`).
- The pandas `.head` metadata bug of notebook 06 (a column named `head` read as the method) is avoided by explicit column indexing; `verify_results.py` checks the column.
