# Final report result figures, v2

These are the redesigned result figures for the paper. They are built from:
- the consolidated tables in `final_report_assets/tables/`, which v1 validated against the result exports;
- the exports themselves, for the two plots those tables don't hold (the single-head ablation maps and the GPT-2 residual map).

What was not changed:
- No experiment was rerun and no estimator was changed.
- Signed values are drawn as recorded. Negative values and values above 100% are not clipped.
- The three methodology diagrams are not in this folder and were not touched.

To build and check, run from the repository root in the `ml` environment:

```
python final_report_assets_v2/scripts/make_figures.py       # deterministic
python final_report_assets_v2/scripts/validate_figures.py   # independent check; writes VALIDATION.md
```

`scripts/paper_panels.py` writes shorter copies of four panels (same code and data) into `paper_latex/result_figures/` for the
8-page paper; the figures and panels here are not changed by it.

| path | contents |
|---|---|
| `figures/fig1_ablation` … `fig5_cross_model` (`.png`, `.pdf`) | the five figures, 5.5 in wide |
| `figures/panels/` | every panel as its own PNG and PDF, plus the test-split versions of Figures 1(b) and 3(d) |
| `figures/source_data/fig1.csv` … `fig5.csv` | every plotted number (estimate and CI bounds), with its source file, row key and column |
| `scripts/style.py`, `scripts/make_figures.py` | the style, data access with provenance, and the figure code |
| `scripts/validate_figures.py`, `VALIDATION.md` | the independent validation (result: PASS) |

**Sources used**
- Tables 02, 03, 04, 05, 07, 08, 09, 10 and 11 of `final_report_assets/tables/`.
- `results{,_test}/{model}/{zero,mean}_ablation/summary.csv` and `results/gpt2/resid_pos.csv`.
- The token labels in `notebooks/gpt2/01_gpt2_ioi_comparison.ipynb`, read only.

Tables 01, 06, 12 and 13 are not plotted.

## Figures

These conventions hold in every figure:
- **Splits.** Validation is drawn with light-tinted markers and bars (in the model colour) or dashed lines. Test is drawn with
  solid markers and bars or solid lines.
- **Confidence intervals.** Whiskers and bands are the exported 95% CIs:
  - EEG: paired subject bootstrap, 10,000 resamples.
  - GPT-2: bootstrap over the 120 prompt pairs, 1,000 resamples.
- **No CI exported.** Normalized recovery, the flip rate and GPT-2 ablation accuracy are drawn without one.
- **No significance marks.** No p-values, q-values or significance marks are drawn.

### Figure 1: ablation (`fig1_ablation`)

- **(a) Component ablation.** Subject-mean BA loss (pp) after ablating all heads, the first FFN, all FFNs, and heads plus FFNs
  together. Zero and mean ablation, both models, both splits. Source: `table_02_ablation.csv`.
- **(b) Single-head maps.** Single-head BA loss (subject mean, pp) on validation, for zero and mean ablation.
  - The grid is 12 layers × 8 heads for CBraMod (S = spatial branch, T = temporal branch) and 12 layers × 10 heads for LaBraM-Base.
  - One symmetric colour scale (±2 pp) is shared with the test maps in `panels/fig1b_single_heads_test`.
  - Source: `results{,_test}/{model}/{zero,mean}_ablation/summary.csv`. The consolidated tables don't hold single heads.
- **(c) Head groups.** Network-wide head groups under zero ablation.
  - Each half is ablated separately, then both together (joint).
  - The sum of the two separate effects is drawn as a light bar behind the joint estimate.
  - Right-hand plot: joint − sum of separate (the subject mean of within-subject contrasts), for zero and mean ablation.
  - CBraMod's halves are its spatial and temporal branches. LaBraM-Base's halves are the fixed groups A (heads 1–5) and B
    (heads 6–10), which are not functional counterparts.
  - Source: `table_03_attention_groups.csv`, scope `network`.

### Figure 2: causal tracing (`fig2_causal_tracing`)

- **(a) Corruption.** Clean and corrupted pooled BA (%) for input noise of 3σ and 5σ; chance is 25%.
  - Source: `table_04_causal_tracing.csv`, columns `clean_ba_pooled_frac` and `corrupted_ba_pooled_frac`. Both are identical for
    every target of a run.
- **(b) TE and IE.** TE (the shaded column) and the IE of all heads, the first FFN and all FFNs. Fixed logit margin, subject
  means. Columns: `te_fixed_*`, `ie_fixed_*`.
- **(c) Normalized recovery.** 100 · mean IE / mean TE (`recovery_fixed_pct`), not clipped.
  - Values below 0 or above 100% are labelled.
  - CBraMod's all-head recovery is negative: validation / test −265 / −245% at 3σ and −113 / −104% at 5σ.
  - Its all-FFN recovery is 102–103%.
  - The CBraMod validation TE at 3σ has a CI that includes 0 (panel b), so that ratio has an unstable denominator.

### Figure 3: EEG activation patching (`fig3_activation_patching`)

- **(a) Transfer.** Normalized transfer (%) of all heads, the first FFN and all FFNs, on two separate axes:
  - raw transfer over all pairs (circles);
  - same-class-control adjusted transfer over matched pairs, that is transfer minus the copy from a same-class donor (diamonds).

  Source: `table_05_activation_patching.csv`, columns `normalized_transfer_pooled` and `normalized_adjusted_pooled`.
- **(b) Flips.** Source-class flip rate (%), from `source_flip_rate`.
- **(c) Residual stream.** One second of the residual stream (all 64 electrodes) is patched at each of 13 depths.
  - Depth 0 is the input of block 1; depth d is the state after d blocks.
  - The first second (0–1 s) is drawn in the model colour with its CI band; the other three seconds are lighter tints of it.
  - Uses the nested residual pair subset (360 validation / 398 test pairs).
  - Source: `table_07_residual_patching.csv`, rows `D{dd}-T{s}`.
- **(d) Selected heads.** The three selected heads per model, on validation.
  - Selected as the top 3 on validation by `normalized_transfer_matched_subject_balanced`.
  - Three variants: the full head output, pattern only (A from the source) and value only (V from the source).
  - Test version: `panels/fig3d_selected_heads_test`.
  - Uses the nested selected-head pair subset (694 / 768 pairs).
  - Source: `table_08_selected_heads.csv`.

All patching panels show the equal-weight mean of the four primary directions. These aggregates are not tested.

### Figure 4: GPT-2 small on IOI, a reference (`fig4_gpt2_reference`)

- **(a) Zero ablation.** IOI accuracy (%) for: clean, all 144 heads ablated, the first MLP (layer 0) ablated, and all 12 MLPs
  ablated. Chance is 50%. Source: `table_09_gpt2_ablation.csv`.
- **(b) Blocks.** Normalized transfer of each attention block (orange) and each MLP block (purple), patched one layer at a time.
  Layers are 0-indexed. Source: `table_10_gpt2_patching.csv`, block rows.
- **(c) Top-3 heads.** L5H5, L8H10 and L8H6: full output, pattern only and value only. Source:
  `table_11_gpt2_selected_heads.csv`.
- **(d) Residual map.** The residual stream patched at one token position (14 positions) after d blocks (13 depths). Colour is
  normalized transfer (%). The colour scale runs to the largest cell (100.3%), so no cell saturates.
  - Source: `results/gpt2/resid_pos.csv`.
  - Token labels: the notebook's `POS_LABELS`.

### Figure 5: cross-model summary (`fig5_cross_model`)

- **(a)–(d) Transfer.** Normalized transfer (%) on one 0–100% scale. The four panels are:
  - (a) the strongest single head (CBraMod L01-T-H03, LaBraM-Base L05-H10; GPT-2 L5H5);
  - (b) the first FFN / first MLP;
  - (c) all heads;
  - (d) all FFNs.

  Notes:
  - **Strongest head.** For the EEG models this is the head with the largest pooled raw transfer on validation in the main sweep.
    For GPT-2 it is the head with the largest transfer.
  - **EEG values.** Validation only. The tick label "LaBraM" is LaBraM-Base.
  - **GPT-2.** In orange, behind a dashed divider, and labelled as the IOI reference.
  - **Not measured.** GPT-2 has no all-heads or all-MLPs patching run, so (c) and (d) mark it "not measured".
  - **Sources.** `table_05`, `table_10`.
- **(e) Pattern share.** |pattern| / (|pattern| + |value|) for the selected heads (EEG validation, `table_08`) and the GPT-2 top 3
  (`table_11`).
  - A component with negative transfer is drawn as a dashed outline; its magnitude enters the share.
  - This applies to GPT-2 L8H10, whose pattern-only transfer is −3.5% (CI −4.1 to −2.9%).
  - It also applies to three EEG pattern-only values, each within ±0.03% with a CI that includes 0.
  - The signed values are in Figures 3(d) and 4(c).
- **Different pair sets.** Panel (a) uses the main sweep (1,866 validation pairs), while 3(d) and 5(e) use the nested selected-head
  subset (694 pairs). The same head therefore has slightly different full-head transfer in the two places: CBraMod L01-T-H03 is
  2.05% vs 1.96%, and LaBraM-Base L05-H10 is 8.62% vs 8.81%.

Figure 5 is a descriptive reference comparison, not a controlled one:
- The data, task, model, pair construction and normalization all differ.
- GPT-2 has no same-class control.

Normalized transfer is the share of the clean logit gap that moves when a component is copied from the source run. It does not
measure how much class information a component stores.

## Design choices

- **Size and type.** 5.5 in wide, which is the single-column text width. Times-like serif type (Nimbus Roman, STIX for maths) at
  7–8 pt, with bold panel letters. PNG at 600 dpi, and vector PDF with embedded fonts and no Type 3 fonts.
- **Model colours.** One colour per model in every figure: CBraMod blue `#2166AC`, LaBraM-Base green `#1B9E77`, GPT-2 orange
  `#D95F02`.
  - The palette passes a chroma check (no colour reads as grey) and colour-blind separation checks (protan, deutan, tritan).
  - Secondary series are lighter tints of the model colour: validation, the later seconds in Figure 3(c), the pattern and value
    variants, the sum of separate effects in Figure 1(c). The one extra hue is the GPT-2 MLP line in Figure 4(b), purple
    `#7570B3`.
  - Signed maps use a diverging RdBu colour map centred at 0, with symmetric limits that cover every value (no cell saturates).
- **Reference lines.** Every signed axis has a solid zero line. Dashed lines mark 100% (full transfer or full recovery) and chance.
- **Raw and adjusted transfer.** The donor-adjusted transfer has its own axis and marker shape (diamonds), separate from raw
  transfer.
- **Value labels.** They appear only where the bar value carries the message (Figures 4a and 5) or lies outside [0, 100]
  (Figure 2c).
- **Shared axes.** Panels that show the same measure share an axis. For example, Figure 5(a)–(d) uses one 0–100% scale, so single
  heads and FFNs compare directly.

## Simplified for the main paper

- **Test split.** The test-split single-head maps (1b) and selected heads (3d) are only in `panels/`. Figure 5 shows EEG
  validation only.
- **Left to the tables** (`final_report_assets/tables/`) and the v1 figures:
  - per-layer FFN ablation, and per-layer head groups;
  - restored BA and BA recovery;
  - matched raw and control transfer (matched raw is within 0.4 pp of the all-pair raw transfer for the three principal targets);
  - subject-balanced estimates;
  - the four primary directions shown separately;
  - electrode-level residual and selected-head results, and output-second breakdowns;
  - the GPT-2 12 × 12 head map.
- **Figure 1(c).** The separate and joint group effects are shown for zero ablation only. The joint − sum contrast is shown for
  both methods.
