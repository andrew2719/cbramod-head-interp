# Causal tracing (CBraMod PhysioNet-MI, seed 3407, validation: 1734 trials, 19 subjects)

Corruption: `E + α·σ·ε` at the output of `model.backbone.patch_embedding`, σ = 0.027808 (clean training embeddings), α = 3 and 5, 3 noise draws per trial (the same ε for every target and both α). Restoration: the same trial's clean `Z_h` for heads (before out_proj; the corrupted run's other heads and the out_proj bias kept) and/or the clean `linear2` output for FFNs (`y = h_corrupted + F_clean`); attention, residuals and later layers otherwise recompute. Controls: clean E and each whole layer output.

| family | per α |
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
| control_embedding | 1 |
| control_layer_state | 12 |
| **total** | **174** (× 2 α = 348) |

**Files.** `conditions.csv` (348 rows; `restored_row` = row of `restored_logits.npz`), `summary.csv`, `subject_effects.csv`, `class_recovery.csv`, `sensitivity_correct_only.csv`, `controls.csv`, `confusion_matrices.csv` (corrupted and restored counts summed over the 3 draws), `restored_logits.npz` [348, 3, N, 4], `corrupted_logits.npz` [2, 3, N, 4] (+ the fixed competitor), clean logits in `../baseline/`, `noise_manifest.csv`, `noise/` (σ, calibration audit, noise configuration), `corruption_baseline.csv`, `site_magnitudes.csv`, `paired_contrasts.csv`, `archived_comparison.csv` (notebook 06), `pilot.csv`, `checks.json`, `figures/`.

**Metrics.** `fixed` margin: z[y] − z[k], k = strongest incorrect class of the clean run; `dynamic`: z[y] − max other of each run. TE = clean − corrupted margin; IE = restored − corrupted margin (draws → trials → subjects). `recovery_*_pct` = 100·mean(IE)/mean(TE), blank and flagged if mean TE < 0.1 logits; never clipped. BA columns are means of per-draw metrics; recovery = restored − corrupted. CIs: 95% paired subject bootstrap (10,000, seed 3407). `p_sign_flip`/`q_bh`: exact sign-flip on the subject IE, BH within `test_family` and α; controls not tested. Clean FFN outputs can carry clean attention information: restoration does not show attention is unnecessary.
