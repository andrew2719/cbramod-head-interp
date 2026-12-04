# Results — three-method study, LaBraM-Base (PhysioNet-MI, seed 3407, epoch 49)

Validation only: 1734 trials, 19 subjects; test split never read. Status: **complete** — zero 159/159, mean 159/159, tracing α3 172/172, α5 172/172; independent recomputation: passed (`verification.txt`). Exploratory validation results.

Clean: pooled BA 59.35%, subject-mean BA 59.71%, weighted F1 0.5946, kappa 0.4579 (`baseline/baseline_metrics.csv`).

## Ablation, network-wide (BA loss = clean − ablated; subject mean [95% CI], pp)

| target | zero: ablated BA | zero: loss | zero q | mean: ablated BA | mean: loss | mean q |
|---|---:|---:|---:|---:|---:|---:|
| ALL-HEADS | 46.07% | 13.38 [9.74, 17.14] | 0.0000 | 42.50% | 16.96 [12.98, 21.01] | 0.0000 |
| ALL-FFN | 24.49% | 35.10 [28.25, 41.62] | 0.0000 | 39.61% | 19.99 [15.66, 24.17] | 0.0000 |
| ALL-HEADS+ALL-FFN | 25.90% | 33.73 [27.06, 40.13] | 0.0000 | 25.54% | 34.07 [27.33, 40.20] | 0.0000 |

## Ablation, largest subject-mean BA loss per family (pp)

| family | zero | mean |
|---|---|---|
| single_head | L05-H04: 1.62 [0.69, 2.52] (q 0.14) | L05-H10: 1.16 [-0.34, 2.69] (q 0.439) |
| layer_all_heads | L03-HEADS: 1.80 [0.89, 2.78] (q 0.0146) | L06-HEADS: 1.70 [0.07, 3.36] (q 0.153) |
| layer_ffn | L01-FFN: 2.29 [0.46, 4.14] (q 0.079) | L01-FFN: 1.80 [0.02, 3.73] (q 0.2) |
| layer_heads_and_ffn | L01-HEADS+FFN: 2.66 [0.62, 4.81] (q 0.0596) | L01-HEADS+FFN: 2.65 [0.70, 4.68] (q 0.0815) |
| network_all_heads | ALL-HEADS: 13.38 [9.74, 17.14] (q 3.81e-06) | ALL-HEADS: 16.96 [12.98, 21.01] (q 3.81e-06) |
| network_ffn | ALL-FFN: 35.10 [28.25, 41.62] (q 3.81e-06) | ALL-FFN: 19.99 [15.66, 24.17] (q 3.81e-06) |
| network_heads_and_ffn | ALL-HEADS+ALL-FFN: 33.73 [27.06, 40.13] (q 3.81e-06) | ALL-HEADS+ALL-FFN: 34.07 [27.33, 40.20] (q 3.81e-06) |

## Predefined paired contrasts (left − right, subject mean [95% CI]; exact sign-flip p, BH over the two)

| contrast | zero: BA loss (pp) | mean: BA loss (pp) | tracing α3: IE (logits) | tracing α5: IE (logits) |
|---|---|---|---|---|
| ALL-FFN − ALL-HEADS | 21.73 [17.03, 26.57], p 0.0000, q 0.0000 | 3.03 [0.30, 5.84], p 0.0501, q 0.1002 | 0.280 [0.097, 0.461], p 0.0101, q 0.0101 | 0.400 [0.170, 0.625], p 0.0045, q 0.0045 |
| L01-FFN − L01-HEADS | 0.60 [-1.05, 2.21], p 0.4732, q 0.4732 | 1.29 [-0.20, 2.88], p 0.1225, q 0.1225 | 0.066 [0.038, 0.092], p 0.0004, q 0.0008 | 0.042 [0.019, 0.063], p 0.0033, q 0.0045 |

## Causal tracing (IE = restored − corrupted fixed margin, logits; subject mean [95% CI])

- α = 3 (noise std 0.2902): corrupted pooled BA 39.21% (loss 20.14 pp); TE 0.433 [0.151, 0.701] logits; dynamic TE 1.115.
- α = 5 (noise std 0.4837): corrupted pooled BA 31.86% (loss 27.49 pp); TE 0.599 [0.241, 0.935] logits; dynamic TE 1.487.

| target | α3 IE | α3 recovery % | α3 BA recovery (pp) | α5 IE | α5 recovery % | α5 BA recovery (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL-HEADS | 0.136 [0.041, 0.235] | 31.3 | 7.54 | 0.105 [0.036, 0.174] | 17.4 | 6.34 |
| ALL-FFN | 0.415 [0.205, 0.617] | 95.8 | 18.68 | 0.504 [0.258, 0.738] | 84.2 | 22.75 |
| ALL-HEADS+ALL-FFN | 0.424 [0.180, 0.654] | 97.8 | 18.94 | 0.554 [0.275, 0.814] | 92.5 | 24.20 |
| L01-FFN | 0.067 [0.045, 0.088] | 15.5 | 2.78 | 0.038 [0.020, 0.056] | 6.4 | 1.10 |
| L01-HEADS | 0.001 [-0.010, 0.013] | 0.3 | 0.12 | -0.004 [-0.014, 0.007] | -0.6 | -0.15 |
| L01-HEADS+FFN | 0.062 [0.038, 0.087] | 14.4 | 2.55 | 0.040 [0.020, 0.062] | 6.6 | 1.04 |

α = 3, five largest single-head IE: L06-H06 0.1281 (q 0.00357); L07-H03 0.0855 (q 0.00222); L05-H03 0.0832 (q 0.0149); L11-H04 0.0747 (q 0.00219); L08-H03 0.0666 (q 0.00219)

α = 5, five largest single-head IE: L06-H06 0.0984 (q 0.00453); L05-H03 0.0880 (q 0.0135); L11-H04 0.0734 (q 0.00453); L07-H03 0.0723 (q 0.00453); L08-H04 0.0531 (q 0.00389)

Controls (clean E and the 12 block outputs, both α): IE = TE; max |restored − clean logit| 0.0e+00 (`tracing/controls.csv`).

## Files

- `START_HERE.md` (index), `coverage.csv`, `all_conditions.csv` (662 rows), `results_master.xlsx`, `verification.txt`, `targets.csv`
- `zero/`, `mean/`, `tracing/`: `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits, `figures/`, `README.md`
