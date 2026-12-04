# Results — final three-method reproduction (CBraMod PhysioNet-MI, seed 3407, epoch 32)

Validation only: 1734 trials, 19 subjects; test split never read. Status: **complete** — zero 161/161, mean 161/161, tracing α3 174/174, α5 174/174; independent recomputation: passed (`verification.txt`). Exploratory validation results.

Clean: pooled BA 58.25%, subject-mean BA 58.55%, weighted F1 0.5817, kappa 0.4433 (`baseline/baseline_metrics.csv`).

## Ablation, network-wide (BA loss = clean − ablated; subject mean [95% CI], pp)

| target | zero: ablated BA | zero: loss | zero q | mean: ablated BA | mean: loss | mean q |
|---|---:|---:|---:|---:|---:|---:|
| ALL-S-HEADS | 56.05% | 2.26 [0.67, 3.97] | 0.0178 | 55.99% | 2.33 [0.72, 3.99] | 0.0164 |
| ALL-T-HEADS | 57.09% | 1.23 [-0.06, 2.51] | 0.0864 | 57.21% | 1.12 [-0.15, 2.39] | 0.1102 |
| ALL-HEADS | 54.03% | 4.34 [2.46, 6.20] | 0.0008 | 54.38% | 3.99 [1.90, 6.03] | 0.0039 |
| ALL-FFN | 32.23% | 26.12 [21.49, 30.60] | 0.0000 | 26.55% | 32.06 [26.09, 37.75] | 0.0000 |
| ALL-HEADS+ALL-FFN | 33.30% | 25.19 [21.06, 29.01] | 0.0000 | 32.51% | 25.94 [21.87, 29.63] | 0.0000 |

## Ablation, largest subject-mean BA loss per family (pp)

| family | zero | mean |
|---|---|---|
| single_spatial_head | L05-S-H03: 0.52 [-0.12, 1.19] (q 1) | L05-S-H03: 0.32 [-0.29, 0.94] (q 1) |
| single_temporal_head | L07-T-H04: 0.42 [0.12, 0.77] (q 1) | L07-T-H04: 0.35 [0.06, 0.77] (q 1) |
| layer_spatial_heads | L10-S-ALL: 0.53 [-0.40, 1.50] (q 0.979) | L10-S-ALL: 0.35 [-0.54, 1.34] (q 0.999) |
| layer_temporal_heads | L01-T-ALL: 0.65 [-0.39, 1.76] (q 0.979) | L01-T-ALL: 0.53 [-0.67, 1.76] (q 0.999) |
| layer_all_heads | L05-ST-ALL: 0.62 [-0.20, 1.52] (q 0.979) | L05-ST-ALL: 0.69 [-0.21, 1.64] (q 0.999) |
| layer_ffn | L01-FFN: 8.90 [6.20, 11.48] (q 0.000366) | L01-FFN: 16.20 [12.69, 19.62] (q 9.16e-05) |
| layer_heads_and_ffn | L01-ST-ALL+FFN: 9.45 [6.35, 12.53] (q 0.000504) | L01-ST-ALL+FFN: 16.96 [13.31, 20.57] (q 4.58e-05) |
| network_spatial_heads | ALL-S-HEADS: 2.26 [0.67, 3.97] (q 0.0178) | ALL-S-HEADS: 2.33 [0.72, 3.99] (q 0.0164) |
| network_temporal_heads | ALL-T-HEADS: 1.23 [-0.06, 2.51] (q 0.0864) | ALL-T-HEADS: 1.12 [-0.15, 2.39] (q 0.11) |
| network_all_heads | ALL-HEADS: 4.34 [2.46, 6.20] (q 0.00075) | ALL-HEADS: 3.99 [1.90, 6.03] (q 0.00393) |
| network_ffn | ALL-FFN: 26.12 [21.49, 30.60] (q 9.54e-06) | ALL-FFN: 32.06 [26.09, 37.75] (q 9.54e-06) |
| network_heads_and_ffn | ALL-HEADS+ALL-FFN: 25.19 [21.06, 29.01] (q 9.54e-06) | ALL-HEADS+ALL-FFN: 25.94 [21.87, 29.63] (q 9.54e-06) |

## Predefined paired contrasts (left − right, subject mean [95% CI]; exact sign-flip p, BH over the two)

| contrast | zero: BA loss (pp) | mean: BA loss (pp) | tracing α3: IE (logits) | tracing α5: IE (logits) |
|---|---|---|---|---|
| ALL-FFN − ALL-HEADS | 21.78 [17.02, 26.47], p 0.0000, q 0.0000 | 28.07 [22.13, 33.79], p 0.0000, q 0.0000 | 0.403 [0.151, 0.656], p 0.0075, q 0.0150 | 0.553 [0.248, 0.861], p 0.0031, q 0.0063 |
| L01-FFN − L01-ST-ALL | 8.42 [5.84, 10.92], p 0.0000, q 0.0000 | 16.03 [12.42, 19.49], p 0.0000, q 0.0000 | 0.099 [0.006, 0.191], p 0.0558, q 0.0558 | 0.236 [0.090, 0.375], p 0.0068, q 0.0068 |

## Causal tracing (IE = restored − corrupted fixed margin, logits; subject mean [95% CI])

- α = 3 (noise std 0.0834): corrupted pooled BA 49.71% (loss 8.54 pp); TE 0.109 [-0.009, 0.227] logits; dynamic TE 0.445.
- α = 5 (noise std 0.1390): corrupted pooled BA 43.86% (loss 14.38 pp); TE 0.256 [0.071, 0.434] logits; dynamic TE 0.727.

| target | α3 IE | α3 recovery % | α3 BA recovery (pp) | α5 IE | α5 recovery % | α5 BA recovery (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL-S-HEADS | -0.368 [-0.568, -0.176] | -336.4 | -17.06 | -0.362 [-0.558, -0.176] | -141.3 | -20.41 |
| ALL-T-HEADS | 0.031 [-0.004, 0.066] | 28.1 | 1.17 | 0.044 [0.005, 0.084] | 17.0 | 1.89 |
| ALL-HEADS | -0.290 [-0.488, -0.108] | -265.4 | -13.99 | -0.291 [-0.477, -0.124] | -113.4 | -16.62 |
| ALL-FFN | 0.113 [-0.001, 0.226] | 102.9 | 8.34 | 0.262 [0.088, 0.431] | 102.4 | 13.86 |
| ALL-HEADS+ALL-FFN | 0.111 [-0.007, 0.227] | 101.0 | 8.50 | 0.258 [0.076, 0.431] | 100.5 | 14.10 |
| L01-FFN | 0.109 [0.010, 0.206] | 100.0 | 7.76 | 0.241 [0.093, 0.381] | 94.1 | 13.22 |
| L01-ST-ALL | 0.011 [0.001, 0.021] | 9.7 | 0.12 | 0.005 [-0.001, 0.012] | 2.1 | 0.27 |
| L01-ST-ALL+FFN | 0.110 [0.010, 0.207] | 100.6 | 7.83 | 0.242 [0.093, 0.381] | 94.3 | 13.10 |

α = 3, five largest single-head IE: L04-T-H04 0.0101 (q 0.0487); L02-T-H04 0.0080 (q 0.0236); L01-T-H03 0.0066 (q 0.119); L03-T-H03 0.0066 (q 0.03); L09-T-H03 0.0055 (q 0.0241)

α = 5, five largest single-head IE: L04-T-H04 0.0167 (q 0.0139); L06-S-H04 0.0104 (q 0.00806); L09-T-H03 0.0104 (q 0.00806); L06-T-H02 0.0102 (q 0.0217); L02-T-H04 0.0097 (q 0.0096)

Controls (clean E and the 12 layer outputs, both α): IE = TE; max |restored − clean logit| 0.0e+00 (`tracing/controls.csv`). Archived overlap: notebook 06 restorations reproduced bit for bit (197/197).

## Files

- `START_HERE.md` (index), `coverage.csv`, `all_conditions.csv` (670 rows), `results_master.xlsx`, `verification.txt`, `targets.csv`
- `zero/`, `mean/`, `tracing/`: `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits, `figures/`, `README.md`
