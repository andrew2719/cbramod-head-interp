# Final-report assets: figures and consolidated tables

Result figures (PNG, 300 dpi, NeurIPS text width 5.5 in) and consolidated CSV tables for the final CS7150 report on CBraMod,
LaBraM-Base and GPT-2 small. Everything is read from the exported result files; no model is run and nothing is retrained:

- `results/`: validation split (PhysioNet-MI, 19 subjects, 1734 trials), both EEG models, including the LaBraM-Base head-group
  supplement (`results/labram/head_group_supplement/`) and the GPT-2 IOI reference (`results/gpt2/`).
- `results_test/`: held-out test split (20 subjects, 1803 trials), the same studies, plus `validation_vs_test/`.

The three methodology block diagrams are unchanged and stay separate in `paper/methodology_figures/`. This folder contains no
results text or conclusions.

```bash
# environment: conda env ml (pandas, matplotlib, PIL); run from the repository root; outputs are deterministic
python final_report_assets/scripts/build_tables.py    # tables/*.csv
python final_report_assets/scripts/build_figures.py   # figures/*.png and figures/source_data/*.csv
python final_report_assets/scripts/validate.py        # VALIDATION.md; exit code 1 on any mismatch
```

| folder | contents |
|---|---|
| `figures/` | `figure_A` … `figure_E` (combined, with panel letters) and every panel as its own PNG (`figure_X_<letter>_<name>.png`) |
| `figures/source_data/` | every plotted value of each figure: value, CI, q (or the GPT-2 BH decision), the source file, row key and column, and the plotting scale |
| `tables/` | `table_01` … `table_13` (below) |
| `scripts/` | `common.py` (paths, loaders, style), `build_tables.py`, `build_figures.py`, `validate.py` |
| `VALIDATION.md` | result of the independent validation (counts, mismatches, warnings, notes) |

## Conventions

- **Colours.** CBraMod in slate `#5B7E9A`, LaBraM-Base in sage `#6D8C62` (as in the draft figures) and GPT-2 small in charcoal
  `#4A4A4A`.
- **Splits.** In Figures A–C, open markers and dashed lines are validation; filled markers and solid lines are the held-out test
  split. Figure E has no test values: all markers are open and GPT-2 is a diamond.
- **Diverging maps.** Diverging colour maps (RdBu_r) are centred at 0 with symmetric limits. The validation and test single-head
  maps share one scale.
- **Signed effects.** Signed effects are never clipped: negative values and values above 100% are shown as recorded.
- **Text values.** Tables copy every source cell verbatim, as text. The number of digits therefore varies between source files;
  the aggregate files keep 10 significant digits. Derived columns are computed in full double precision.
- **Units.** Units follow the exports: `_frac` (0–1), `_pp` (percentage points), `_logit`, `_pct`. Normalized transfer is a
  fraction of the clean logit gap (×100 in figures).
- **Identifiers.**
  - EEG layer and head IDs are 1-indexed (`L01-T-H03`: layer 1, temporal head 3; `L05-H10`).
  - The `position` columns of tables 07 and 08 are 0-indexed, as in the target files.
  - GPT-2 layers and heads are 0-indexed (`L5H5`). GPT-2 residual depth 0 is the embeddings and depth d is the output of
    0-indexed layer d − 1.
- **Provenance.**
  - Tables 01–12 have a `sources` column, `{part: {file, key}}`, naming each source file and row key.
  - Table 13 has a free-text `source` column.
  - Every figure value is in `figures/source_data/`.
- **Exports' notes.** `p_note` (tables 02, 04; per part in 03) and `test_note` (table 06) are copied. They mark validation tests
  as exploratory and test-split tests as held-out.

## Metric definitions (from the exported READMEs)

| method | metric | definition |
|---|---|---|
| zero / mean ablation | BA loss | clean − ablated balanced accuracy. `pooled`: over all trials; `subject_mean`: per subject, then the mean over subjects (pp) |
| zero / mean ablation | intervention | zero: the component's output set to 0; mean: replaced by its position-wise mean over the 6300 training trials |
| causal tracing | corruption | E → E + α·σ·ε at the patch-embedding output (σ: SD of the model's clean training patch embeddings; α = 3 and 5, so noise SD = 3σ and 5σ; 3 draws per trial, the same ε for every target) |
| causal tracing | TE, IE | fixed margin m = z[true] − z[k], k = the strongest incorrect class of the clean run. TE = clean − corrupted margin; IE = restored − corrupted margin; draws → trials → subjects |
| causal tracing | normalized recovery | `recovery_fixed_pct` = 100 · mean(IE) / mean(TE), subject means; not clipped; blanked and flagged only if mean TE < 0.1 logit (no flag is set) |
| causal tracing | BA recovery | restored − corrupted balanced accuracy (pp), pooled over trials × draws, or subject mean |
| activation patching | margin | m(z) = z[source class] − z[base class]; gap = m(clean source) − m(clean base) |
| activation patching | transfer | m(patched base) − m(clean base), the component's output copied from the source trial into the base trial (same subject) |
| activation patching | control | the same copy from a same-class donor (matched pairs only); adjusted transfer = transfer − control |
| activation patching | normalized transfer | `normalized_*_pooled` = Σ over pairs / Σ of gaps; `*_subject_balanced` = ratio of equally weighted subject means |
| activation patching | pair sets per column | all pairs: `normalized_transfer_pooled`, `normalized_transfer_subject_balanced`, `transfer_mean_logit`, `transfer_subject_mean_logit`, `gap_sum_logit`. Matched pairs only: `normalized_transfer_matched_*`, `normalized_control_matched_*`, `normalized_adjusted_*`, `control_*`, `adjusted_subject_mean_logit`, `gap_sum_matched_logit`. Hence in table 06, `transfer_subject_mean_logit − control_subject_mean_logit` ≠ `adjusted_subject_mean_logit`. Tables 07 and 08 give all-pair raw and matched-pair adjusted transfer |
| activation patching | source-class flip rate | share of pairs whose base trial is classified as the source class after the copy (pooled; `control_source_flip_rate` for the donor copy) |
| activation patching | mechanism variants | full: head output with A and V from the source; pattern: `A_source @ V_base`; value: `A_base @ V_source`; pattern+value (`reconstructed`): `A_source @ V_source` recomputed, which equals the full head output by construction (a consistency check) |
| GPT-2 (IOI) | normalized transfer | Σ ΔLD / Σ clean gap over 120 prompt pairs (LD: logit difference between the two names); no same-class control |
| GPT-2 (IOI) | accuracy | mean of the base-prompt and source-prompt accuracies (120 prompts each); chance 0.5 |

Normalized transfer is the share of the clean logit gap that moves. It is not a share of the class information.

## Aggregation and statistics

- **Activation patching aggregates.** Pooled statistics sum over the pairs of a direction; subject-balanced statistics are ratios
  of subject means. Tables 05, 07 and 08 and Figures C and E then take the equal-weight mean of the 4 primary directions: left fist
  ← right fist, right fist ← left fist, both fists ← both feet, both feet ← both fists. Table 06 gives the four directions
  separately. The 8 exploratory directions, which pair different recording runs, are not included.
- **Pair sets.**
  - Main sweep: at most 30 pairs per subject and direction (1866 validation / 2064 test pairs; 1810 / 1974 matched).
  - Nested residual subset: at most 5 (360 / 398 pairs).
  - Nested selected-head subset: at most 10 (694 / 768 pairs).
  - The same pairs are used for both models.
- **Confidence intervals.**
  - EEG: 95% paired subject bootstrap, 10,000 resamples (seed 3407 for ablation and tracing, 7150 for patching).
  - GPT-2: 95% bootstrap over prompt pairs, 1,000 resamples (seed 0).
- **p- and q-values, only where the metric was tested:**

  | table | columns | test |
  |---|---|---|
  | 02 | `p_sign_flip_ba_loss_subject_mean`, `q_bh_ba_loss_subject_mean` | exact two-sided sign-flip test over subjects on the subject-mean BA loss; Benjamini–Hochberg within `test_family` |
  | 04 | `p_sign_flip_ie`, `q_bh_ie` | exact sign-flip test on the subject IE; BH within `test_family` and α. TE, recovery and BA columns are not tested |
  | 06 | `p_sign_flip_adjusted_subject_mean`, `q_bh_adjusted_subject_mean` | exact sign-flip test on the unnormalized donor-adjusted margin transfer (subject mean, logit), within each direction; BH per direction × test family |
  | 03 | `*_p_sign_flip`, `*_q_bh` | each separate or joint ablation and tracing target's own test, as above. LaBraM-Base groups A / B are in their own exploratory family `supplement_head_groups` |
  | 10, 11 | `p_bootstrap`, `bh_significant_q05` | GPT-2: two-sided bootstrap sign test, with p floored at 1/1000. Only the BH-FDR decision at q = 0.05 is exported. BH is applied within each sweep: the 144 heads or the 24 blocks (table 10 `bh_family`), the 9 top-3 variants (table 11) |
- **Untested by design (no p or q):**
  - four-direction aggregates (tables 05, 07, 08; Figures C, E);
  - full-state residual rows (positive controls, transfer = 1 by construction);
  - joint − sum of separate and the sum of separate (table 03; Figure A(c));
  - electrode summaries;
  - the cross-model paired contrasts (bootstrap CI only).

  The exports' per-direction tests of the selected heads are not included. They are exploratory on validation, where the heads
  were chosen on the same data, and held-out on test, where the heads were chosen on validation before the test run.
- **Selected heads.** The selected heads are the top 3 single heads on validation, ranked by
  `normalized_transfer_matched_subject_balanced` (unadjusted, matched-pair subset, mean of the 4 primary directions; ties by
  target order). They are reused unchanged on test.
- **Strongest single head.** The "strongest positive single head" of table 05 and Figure E(a) is the largest pooled raw transfer
  over all main pairs on validation. It is the same head on test.
- **Head groups.** CBraMod's halves are its spatial and temporal branches. LaBraM-Base's halves are fixed, arbitrary groups
  (A = heads 1–5, B = heads 6–10) of the same size as CBraMod's branches (100 features per token), not functional counterparts.

## Figures

| figure | panels | sources |
|---|---|---|
| A: ablation | (a) single-head BA loss maps, zero and mean, both EEG models, validation (test: `figure_A_ablation_a_head_heatmaps_test.png`, same colour scale); (b) one FFN per layer, zero and mean, both splits; (c) network-wide head groups: separate, joint, sum of separate, joint − sum | `{model}/{zero,mean}_ablation/summary.csv`, `labram/head_group_supplement/{zero,mean}_ablation/summary.csv`, `comparison/head_group_collective.csv` |
| B: causal tracing | (a) clean, corrupted and restored BA, α = 3 and 5; (b) TE and IE with CIs; (c) normalized recovery, shaded below 0 and above 100% | `{model}/causal_tracing/summary.csv` |
| C: EEG activation patching | (a) all heads, first FFN, all FFNs: raw (all pairs), raw (matched pairs) and control-adjusted (matched pairs); (b) raw transfer of one second of the residual stream at each of 13 depths; (c) selected heads, raw transfer of the full head output, pattern only and value only | `{model}/activation_patching/{main_primary,residual,selected_heads}/aggregate_primary.csv`, `selected_heads/ranking.csv` |
| D: GPT-2 IOI reference | (a) signed 12 × 12 head map (dots: BH-FDR q = 0.05); (b) residual stream, 13 depths × 14 token positions; (c) attention and MLP blocks per layer; (d) top-3 heads, full, pattern and value | `results/gpt2/{heads,resid_pos,blocks,deep}.csv`; token labels from `notebooks/gpt2/01_gpt2_ioi_comparison.ipynb` (`POS_LABELS`) |
| E: cross-model summary | (a) strongest positive single head; (b) first FFN / MLP; (c) selected heads, full, pattern and value. EEG validation and GPT-2 IOI are separated by a dashed line, labelled, and in (c) on separate x-scales | as C and D |

Figure E is a descriptive reference comparison, not a controlled comparison across modalities: different data, task, model and
pair construction, and GPT-2 has no same-class control.

## Tables

| table | rows | content and sources |
|---|---:|---|
| `table_01_baseline.csv` | 4 | both EEG models × validation and test: subjects, trials, pooled BA, subject-mean BA, weighted F1 (pooled), Cohen's kappa (pooled), checkpoint file name. Source: `{split}/comparison/baseline.csv` |
| `table_02_ablation.csv` | 32 | 2 models × 2 splits × zero and mean × first FFN, all FFNs, all heads, all heads + all FFNs. Clean and ablated BA (pooled and subject mean), BA loss (pp) with the subject-mean CI and p / q. Source: `{split}/{model}/{zero,mean}_ablation/summary.csv` |
| `table_03_attention_groups.csv` | 260 | 2 models × 2 splits × (zero, mean, tracing α = 3, tracing α = 5, patching) × (network + 12 layers). Separate halves and joint target, each with its value, CI, p, q and note from its own study file, then the sum of separate, joint − sum and its CI. Measures: subject-mean BA loss (ablation), IE (tracing), raw normalized transfer (patching). Sources: the method files and `{split}/comparison/head_group_collective.csv` |
| `table_04_causal_tracing.csv` | 32 | 2 models × 2 splits × α 3 and 5 × the four principal targets. Clean, corrupted and restored BA (pooled and subject mean), BA recovery, TE and IE with CIs, normalized recovery and flag, p / q of the IE. Source: `{split}/{model}/causal_tracing/summary.csv` |
| `table_05_activation_patching.csv` | 28 | 2 models × 2 splits × the four principal targets and the strongest positive single head. Raw all-pair, matched raw, control, adjusted and subject-balanced transfer with CIs, flip rates, pair counts. Plus 8 rows of paired cross-model contrasts (LaBraM-Base minus CBraMod, same pairs) with bootstrap CIs. In the contrast rows `n_pairs` is all pairs, while the adjusted differences use the matched pairs (`n_matched` of the model rows). Sources: `{model}/activation_patching/main_primary/aggregate_primary.csv`, `{split}/comparison/activation_patching/main_primary.csv` |
| `table_06_patching_directions.csv` | 64 | 2 models × 2 splits × 4 primary directions × the four principal targets. Per-direction counts, gap and transfer means, normalized raw, matched, control and adjusted transfer with CIs, subject-mean margin effects (logit), the tested adjusted transfer with p / q, flip and retention rates, `test_note`. Source: `{model}/activation_patching/main_primary/summary.csv` |
| `table_07_residual_patching.csv` | 312 | 2 models × 2 splits × 13 depths × (full state, 4 seconds, electrode summary). Transfer and adjusted transfer with CIs. The electrode summary gives mean, median, minimum and sum of the 64 single-electrode transfers, the number with CI above 0, and the top 3; its value columns are the strongest positive electrode. Depth 0 is the input of layer 1; for LaBraM-Base that is after the class token and position embeddings are added, a later site than the tracing corruption. Sources: `{model}/activation_patching/residual/aggregate_primary.csv`, `targets/residual_targets.csv` |
| `table_08_selected_heads.csv` | 108 | 3 validation-selected heads per model × 2 splits × (full, pattern, value, reconstructed; 4 output seconds; electrode summary of 64 output positions). Rank and ranking statistic on validation. Sources: `{model}/activation_patching/selected_heads/aggregate_primary.csv`, `ranking.csv`, `targets/selected_head_targets.csv` |
| `table_09_gpt2_ablation.csv` | 5 | GPT-2 zero ablation: none (clean), all 144 heads, layer-0 MLP, all 12 MLPs, all heads + all MLPs. IOI accuracy, accuracy loss (pp, derived), mean logit gap and its change (derived). Source: `results/gpt2/subsystems.csv` |
| `table_10_gpt2_patching.csv` | 168 | 144 heads, 12 attention blocks and 12 MLP blocks. Normalized transfer, CI, bootstrap p, BH decision and family, flip rate, ranks. `principal` marks the 5 strongest positive and 3 strongest negative heads and every block. Sources: `results/gpt2/heads.csv`, `blocks.csv` |
| `table_11_gpt2_selected_heads.csv` | 9 | top-3 GPT-2 heads × full, pattern, value with CI, bootstrap p, BH decision, flip rate. Source: `results/gpt2/deep.csv` |
| `table_12_replication.csv` | 27 | the 27 predeclared criteria of findings F1–F8: validation and test value, CI and verdict, and pass flags (`verdict == reproduces`). The `statement` column is the protocol's predeclared text, copied verbatim. Source: `results_test/validation_vs_test/findings.csv` |
| `table_13_experimental_settings.csv` | 105 | splits, class counts, architectures (recorded checks), fine-tuning recipe, checkpoint selection and file names, intervention target and condition counts, patching pairs and caps, tracing noise, statistical settings, GPT-2 settings, each with its source |

## Unavailable statistics and caveats

- **Causal tracing.** Normalized recovery is a ratio of subject means, and its CI is not exported. CBraMod's TE at α = 3 is 0.109
  logit on validation, with a CI that includes 0 (−0.009 to 0.227). On test it is 0.184 (0.071 to 0.310).
- **Activation patching.**
  - The 4-direction aggregates have no p or q.
  - Flip rates have no CIs, except in the cross-model contrasts.
  - There are no cross-model contrasts for single heads, which differ by architecture, or for the matched-raw and control
    statistics.
- **GPT-2.**
  - The zero ablations (table 09) have no CI, bootstrap or test.
  - Patching exports only the BH decision at q = 0.05, not q-values.
  - p-values have a resolution of 0.001 (1,000 resamples).
  - No reconstructed (pattern+value) variant was run.
- **Checkpoint file names.** These are names, not table values. CBraMod's (`epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth`)
  carries its fine-tuning run's test-split metrics at the selected epoch, as written by the upstream trainer. LaBraM-Base's carries
  validation metrics. Both checkpoints were selected by validation kappa.
- **Not in this repository.** In table 13, CBraMod's FFN hidden size (800) comes from the pinned upstream code (CBraMod
  `models/cbramod.py`, commit `b9e9610`), cited as such. LaBraM-Base's 800 is a recorded check.

## Validation

`scripts/validate.py` is written independently of the builders and uses the csv module only. It re-reads every value from the
file and row named in `sources`. Current result, from `VALIDATION.md`: **PASS**, with 0 mismatches and 0 warnings.

| checks | count | what is checked |
|---|---:|---|
| copied values | 20,883 | each copied cell equals its source cell exactly |
| derived values | 959 | electrode summaries, GPT-2 accuracy loss, ranks and BH families, pass flags, the strongest head, and the table 13 settings |
| cross-file consistency | 1,724 | the same quantity in the per-model files, `comparison/`, `validation_vs_test/` and `head_group_collective.csv` |
| arithmetic | 696 | pooled BA loss, BA recovery, recovery = IE / TE, adjusted = matched − control, sums of halves |
| findings | 54 | all 27 findings values on both splits, recomputed from the component tables (F7: max(\|pattern\|, \|value − full\|) × 100) |
| CI triples | 3,081 | every estimate lies inside its CI and no CI is extremely asymmetric |
| figure data | 6,456 | every plotted value, CI, q and BH decision against its source |

Cross-file checks allow the rounding of the less precise written value, or a relative difference of 1e-8 (the same quantity
recomputed elsewhere by a different summation order). No inconsistencies were found.
