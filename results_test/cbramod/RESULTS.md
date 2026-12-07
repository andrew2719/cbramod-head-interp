# Results — final three-method reproduction (CBraMod PhysioNet-MI, seed 3407, epoch 32)

Held-out test: 1803 trials, 20 subjects (the validation study repeated; nothing chosen on test data). Status: **complete** — zero 161/161, mean 161/161, tracing α3 174/174, α5 174/174; independent recomputation: passed (`verification.txt`). Held-out test run.

Clean: pooled BA 63.07%, subject-mean BA 63.03%, weighted F1 0.6309, kappa 0.5075 (`baseline/baseline_metrics.csv`).

## Ablation, network-wide (BA loss = clean − ablated; subject mean [95% CI], pp)

| target | zero: ablated BA | zero: loss | zero q | mean: ablated BA | mean: loss | mean q |
|---|---:|---:|---:|---:|---:|---:|
| ALL-S-HEADS | 61.24% | 1.80 [0.18, 3.57] | 0.0684 | 61.29% | 1.74 [-0.08, 3.58] | 0.1092 |
| ALL-T-HEADS | 62.12% | 0.96 [-0.36, 2.35] | 0.1867 | 62.78% | 0.26 [-0.98, 1.51] | 0.6948 |
| ALL-HEADS | 59.73% | 3.30 [1.44, 5.21] | 0.0029 | 60.07% | 3.00 [0.91, 5.18] | 0.0185 |
| ALL-FFN | 33.12% | 29.93 [24.89, 34.93] | 0.0000 | 26.61% | 36.41 [31.07, 41.94] | 0.0000 |
| ALL-HEADS+ALL-FFN | 34.74% | 28.30 [23.82, 32.78] | 0.0000 | 34.30% | 28.76 [24.15, 33.42] | 0.0000 |

## Ablation, largest subject-mean BA loss per family (pp)

| family | zero | mean |
|---|---|---|
| single_spatial_head | L04-S-H03: 0.35 [-0.10, 0.79] (q 0.98) | L03-S-H01: 0.34 [0.11, 0.62] (q 1) |
| single_temporal_head | L01-T-H03: 0.76 [0.12, 1.40] (q 0.98) | L01-T-H03: 0.69 [-0.09, 1.45] (q 1) |
| layer_spatial_heads | L05-S-ALL: 0.41 [-0.32, 1.19] (q 0.964) | L10-S-ALL: 0.38 [-0.53, 1.41] (q 1) |
| layer_temporal_heads | L02-T-ALL: 0.26 [-0.37, 0.88] (q 0.964) | L02-T-ALL: 0.36 [-0.25, 0.99] (q 1) |
| layer_all_heads | L02-ST-ALL: 0.62 [-0.01, 1.26] (q 0.964) | L02-ST-ALL: 0.80 [0.22, 1.35] (q 0.5) |
| layer_ffn | L01-FFN: 9.22 [7.29, 11.32] (q 2.29e-05) | L01-FFN: 19.33 [15.08, 24.08] (q 2.29e-05) |
| layer_heads_and_ffn | L01-ST-ALL+FFN: 9.11 [7.14, 11.08] (q 2.29e-05) | L01-ST-ALL+FFN: 19.74 [15.65, 24.30] (q 2.29e-05) |
| network_spatial_heads | ALL-S-HEADS: 1.80 [0.18, 3.57] (q 0.0684) | ALL-S-HEADS: 1.74 [-0.08, 3.58] (q 0.109) |
| network_temporal_heads | ALL-T-HEADS: 0.96 [-0.36, 2.35] (q 0.187) | ALL-T-HEADS: 0.26 [-0.98, 1.51] (q 0.695) |
| network_all_heads | ALL-HEADS: 3.30 [1.44, 5.21] (q 0.00292) | ALL-HEADS: 3.00 [0.91, 5.18] (q 0.0185) |
| network_ffn | ALL-FFN: 29.93 [24.89, 34.93] (q 4.77e-06) | ALL-FFN: 36.41 [31.07, 41.94] (q 4.77e-06) |
| network_heads_and_ffn | ALL-HEADS+ALL-FFN: 28.30 [23.82, 32.78] (q 4.77e-06) | ALL-HEADS+ALL-FFN: 28.76 [24.15, 33.42] (q 4.77e-06) |

## Predefined paired contrasts (left − right, subject mean [95% CI]; exact sign-flip p, BH over the two)

| contrast | zero: BA loss (pp) | mean: BA loss (pp) | tracing α3: IE (logits) | tracing α5: IE (logits) |
|---|---|---|---|---|
| ALL-FFN − ALL-HEADS | 26.62 [21.55, 31.56], p 0.0000, q 0.0000 | 33.41 [28.23, 38.68], p 0.0000, q 0.0000 | 0.640 [0.432, 0.856], p 0.0000, q 0.0000 | 0.826 [0.562, 1.098], p 0.0000, q 0.0000 |
| L01-FFN − L01-ST-ALL | 8.78 [6.57, 11.22], p 0.0000, q 0.0000 | 19.30 [15.03, 24.08], p 0.0000, q 0.0000 | 0.176 [0.080, 0.286], p 0.0012, q 0.0012 | 0.360 [0.239, 0.490], p 0.0000, q 0.0000 |

## Causal tracing (IE = restored − corrupted fixed margin, logits; subject mean [95% CI])

- α = 3 (noise std 0.0834): corrupted pooled BA 53.00% (loss 10.07 pp); TE 0.184 [0.071, 0.310] logits; dynamic TE 0.535.
- α = 5 (noise std 0.1390): corrupted pooled BA 45.30% (loss 17.77 pp); TE 0.400 [0.250, 0.563] logits; dynamic TE 0.882.

| target | α3 IE | α3 recovery % | α3 BA recovery (pp) | α5 IE | α5 recovery % | α5 BA recovery (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL-S-HEADS | -0.485 [-0.660, -0.315] | -264.3 | -18.23 | -0.456 [-0.655, -0.274] | -114.2 | -21.26 |
| ALL-T-HEADS | 0.011 [-0.015, 0.039] | 6.2 | 2.06 | 0.016 [-0.015, 0.047] | 3.9 | 2.11 |
| ALL-HEADS | -0.450 [-0.622, -0.286] | -245.4 | -15.85 | -0.416 [-0.599, -0.246] | -104.1 | -18.22 |
| ALL-FFN | 0.189 [0.080, 0.312] | 103.1 | 10.03 | 0.410 [0.265, 0.567] | 102.5 | 17.55 |
| ALL-HEADS+ALL-FFN | 0.183 [0.071, 0.309] | 99.8 | 9.76 | 0.398 [0.250, 0.559] | 99.6 | 17.22 |
| L01-FFN | 0.176 [0.080, 0.284] | 95.8 | 9.33 | 0.359 [0.237, 0.486] | 89.7 | 16.05 |
| L01-ST-ALL | -0.000 [-0.009, 0.008] | -0.2 | 0.54 | -0.002 [-0.007, 0.003] | -0.5 | 0.57 |
| L01-ST-ALL+FFN | 0.176 [0.080, 0.284] | 95.7 | 9.30 | 0.358 [0.237, 0.486] | 89.6 | 15.89 |

α = 3, five largest single-head IE: L04-T-H04 0.0139 (q 0.00466); L06-T-H02 0.0108 (q 0.00466); L09-T-H03 0.0091 (q 0.000183); L03-T-H03 0.0061 (q 0.0369); L05-T-H04 0.0059 (q 0.000133)

α = 5, five largest single-head IE: L04-T-H04 0.0202 (q 0.000771); L09-T-H03 0.0135 (q 0.000157); L06-T-H02 0.0128 (q 0.00352); L06-S-H04 0.0111 (q 4.58e-05); L10-T-H03 0.0102 (q 0.00151)

Controls (clean E and the 12 layer outputs, both α): IE = TE; max |restored − clean logit| 0.0e+00 (`tracing/controls.csv`).

## Files

- `START_HERE.md` (index), `coverage.csv`, `all_conditions.csv` (670 rows), `results_master.xlsx`, `verification.txt`, `targets.csv`
- `zero/`, `mean/`, `tracing/`: `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits, `figures/`, `README.md`
