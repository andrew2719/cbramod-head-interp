# Mean ablation (LaBraM-Base PhysioNet-MI, seed 3407, held-out test: 1803 trials, 20 subjects)

Targets: the 159 of `../targets.csv`, each run alone on the intact model (selected head outputs and FFN outputs replaced by each component's own position-specific training mean; means in `../means/`; also `zero_vs_mean.csv` and `equal_size_attention_vs_ffn.csv`). Heads: `Z_h` at the input of `attn.proj` (before the output projection; proj bias kept), every token including the class token. FFN: the `mlp` output, fc2 bias included, before the layer scale `gamma_2` and the residual addition. Joint targets replace all selected contributions in one pass; residual paths and later blocks run normally.

| family | targets |
|---|---:|
| single_head | 120 |
| layer_all_heads | 12 |
| layer_ffn | 12 |
| layer_heads_and_ffn | 12 |
| network_all_heads | 1 |
| network_ffn | 1 |
| network_heads_and_ffn | 1 |
| **total** | **159** |

**Files.** `conditions.csv` (definitions, logits row), `summary.csv` (one row per target), `subject_effects.csv`, `confusion_matrices.csv`, `logits.npz` (`clean` [N, 4], `logits` [159, N, 4]), `nonadditivity.csv`, `paired_contrasts.csv`, `pilot.csv`, `checks.json`, `figures/`.

**Metrics.** loss = clean minus ablated. `*_pooled_*`: all trials; `*_subject_mean_*`: per subject, then the mean over subjects; `*_ci_low/high_*`: 95% paired subject bootstrap (10,000, seed 3407); units `_frac` (0-1), `_pp` (percentage points), `_logit`. `margin` = z[y] - max other logit. `p_sign_flip`: exact two-sided sign-flip over subjects on the subject BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Held-out test run of the validation study (same targets, settings and tests; validation results in the validation folder).
