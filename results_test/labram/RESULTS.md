# Results — three-method study, LaBraM-Base (PhysioNet-MI, seed 3407, epoch 49)

Held-out test: 1803 trials, 20 subjects (the validation study repeated; nothing chosen on test data). Status: **complete** — zero 159/159, mean 159/159, tracing α3 172/172, α5 172/172; independent recomputation: passed (`verification.txt`). Held-out test run.

Clean: pooled BA 62.23%, subject-mean BA 62.24%, weighted F1 0.6243, kappa 0.4964 (`baseline/baseline_metrics.csv`).

## Ablation, network-wide (BA loss = clean − ablated; subject mean [95% CI], pp)

| target | zero: ablated BA | zero: loss | zero q | mean: ablated BA | mean: loss | mean q |
|---|---:|---:|---:|---:|---:|---:|
| ALL-HEADS | 48.25% | 13.92 [10.24, 17.76] | 0.0000 | 44.81% | 17.33 [13.39, 21.72] | 0.0000 |
| ALL-FFN | 23.72% | 38.54 [33.05, 43.80] | 0.0000 | 40.19% | 22.00 [17.64, 26.64] | 0.0000 |
| ALL-HEADS+ALL-FFN | 24.86% | 37.34 [31.42, 43.37] | 0.0000 | 25.28% | 36.99 [32.01, 42.07] | 0.0000 |

## Ablation, largest subject-mean BA loss per family (pp)

| family | zero | mean |
|---|---|---|
| single_head | L01-H07: 0.48 [0.07, 0.94] (q 1) | L03-H01: 0.39 [-0.13, 0.95] (q 1) |
| layer_all_heads | L11-HEADS: 0.27 [-0.29, 0.83] (q 0.951) | L03-HEADS: 0.24 [-1.22, 1.52] (q 0.757) |
| layer_ffn | L04-FFN: 0.41 [-0.56, 1.53] (q 0.837) | L08-FFN: 0.72 [-0.21, 1.60] (q 0.578) |
| layer_heads_and_ffn | L04-HEADS+FFN: 1.61 [0.31, 3.02] (q 0.362) | L05-HEADS+FFN: 1.72 [0.06, 3.38] (q 0.628) |
| network_all_heads | ALL-HEADS: 13.92 [10.24, 17.76] (q 5.72e-06) | ALL-HEADS: 17.33 [13.39, 21.72] (q 1.91e-06) |
| network_ffn | ALL-FFN: 38.54 [33.05, 43.80] (q 2.86e-06) | ALL-FFN: 22.00 [17.64, 26.64] (q 1.91e-06) |
| network_heads_and_ffn | ALL-HEADS+ALL-FFN: 37.34 [31.42, 43.37] (q 2.86e-06) | ALL-HEADS+ALL-FFN: 36.99 [32.01, 42.07] (q 1.91e-06) |

## Predefined paired contrasts (left − right, subject mean [95% CI]; exact sign-flip p, BH over the two)

| contrast | zero: BA loss (pp) | mean: BA loss (pp) | tracing α3: IE (logits) | tracing α5: IE (logits) |
|---|---|---|---|---|
| ALL-FFN − ALL-HEADS | 24.62 [20.18, 29.05], p 0.0000, q 0.0000 | 4.67 [2.18, 7.09], p 0.0023, q 0.0045 | 0.362 [0.231, 0.481], p 0.0001, q 0.0002 | 0.521 [0.337, 0.696], p 0.0001, q 0.0001 |
| L01-FFN − L01-HEADS | -0.01 [-1.21, 1.13], p 0.9821, q 0.9821 | -0.76 [-1.87, 0.41], p 0.2232, q 0.2232 | 0.069 [0.037, 0.094], p 0.0006, q 0.0006 | 0.061 [0.038, 0.086], p 0.0001, q 0.0001 |

## Causal tracing (IE = restored − corrupted fixed margin, logits; subject mean [95% CI])

- α = 3 (noise std 0.2902): corrupted pooled BA 40.72% (loss 21.51 pp); TE 0.662 [0.436, 0.881] logits; dynamic TE 1.320.
- α = 5 (noise std 0.4837): corrupted pooled BA 32.29% (loss 29.94 pp); TE 0.881 [0.602, 1.151] logits; dynamic TE 1.747.

| target | α3 IE | α3 recovery % | α3 BA recovery (pp) | α5 IE | α5 recovery % | α5 BA recovery (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL-HEADS | 0.248 [0.165, 0.335] | 37.4 | 10.28 | 0.199 [0.135, 0.264] | 22.6 | 8.26 |
| ALL-FFN | 0.610 [0.426, 0.784] | 92.1 | 20.10 | 0.720 [0.515, 0.914] | 81.7 | 25.96 |
| ALL-HEADS+ALL-FFN | 0.634 [0.424, 0.835] | 95.6 | 20.94 | 0.792 [0.558, 1.017] | 89.9 | 27.20 |
| L01-FFN | 0.065 [0.033, 0.090] | 9.8 | 2.48 | 0.056 [0.032, 0.078] | 6.4 | 1.42 |
| L01-HEADS | -0.003 [-0.010, 0.003] | -0.5 | -0.47 | -0.005 [-0.014, 0.003] | -0.6 | 0.01 |
| L01-HEADS+FFN | 0.064 [0.031, 0.092] | 9.7 | 2.67 | 0.054 [0.027, 0.079] | 6.1 | 1.53 |

α = 3, five largest single-head IE: L06-H06 0.2059 (q 1.76e-05); L05-H03 0.1436 (q 1.76e-05); L07-H03 0.1283 (q 1.76e-05); L11-H04 0.1059 (q 1.76e-05); L08-H04 0.1008 (q 2.69e-05)

α = 5, five largest single-head IE: L06-H06 0.1520 (q 3.81e-05); L05-H03 0.1503 (q 2.54e-05); L11-H04 0.0997 (q 2.54e-05); L07-H03 0.0931 (q 4.58e-05); L05-H10 0.0831 (q 0.00318)

Controls (clean E and the 12 block outputs, both α): IE = TE; max |restored − clean logit| 0.0e+00 (`tracing/controls.csv`).

## Files

- `START_HERE.md` (index), `coverage.csv`, `all_conditions.csv` (662 rows), `results_master.xlsx`, `verification.txt`, `targets.csv`
- `zero/`, `mean/`, `tracing/`: `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits, `figures/`, `README.md`
