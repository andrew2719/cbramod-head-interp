# Mean ablation (CBraMod PhysioNet-MI, seed 3407, held-out test: 1803 trials, 20 subjects)

Targets: the 161 of `../targets.csv`, each run alone on the intact model (selected head outputs and FFN contributions replaced by each component's own position-specific training mean; means in `../means/`; also `zero_vs_mean.csv` and `equal_size_attention_vs_ffn.csv`). Heads: `Z_h` before concatenation and out_proj (out_proj bias kept). FFN: the `linear2` output, bias included, before the residual addition. Joint targets replace all selected contributions in one pass; residual paths and later layers run normally.

| family | targets |
|---|---:|
| single_spatial_head | 48 |
| single_temporal_head | 48 |
| layer_spatial_heads | 12 |
| layer_temporal_heads | 12 |
| layer_all_heads | 12 |
| layer_ffn | 12 |
| layer_heads_and_ffn | 12 |
| network_spatial_heads | 1 |
| network_temporal_heads | 1 |
| network_all_heads | 1 |
| network_ffn | 1 |
| network_heads_and_ffn | 1 |
| **total** | **161** |

**Files.** `conditions.csv` (definitions, logits row), `summary.csv` (one row per target), `subject_effects.csv`, `confusion_matrices.csv`, `logits.npz` (`clean` [N, 4], `logits` [161, N, 4]), `nonadditivity.csv`, `paired_contrasts.csv`, `pilot.csv`, `checks.json`, `figures/`.

**Metrics.** loss = clean minus ablated. `*_pooled_*`: all trials; `*_subject_mean_*`: per subject, then the mean over subjects; `*_ci_low/high_*`: 95% paired subject bootstrap (10,000, seed 3407); units `_frac` (0-1), `_pp` (percentage points), `_logit`. `margin` = z[y] - max other logit. `p_sign_flip`: exact two-sided sign-flip over subjects on the subject BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Held-out test run of the validation study (same targets, settings and tests; validation results in the validation folder).
