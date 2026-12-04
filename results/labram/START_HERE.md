# Three-method study, LaBraM-Base — start here

LaBraM-Base fine-tuned on PhysioNet-MI (notebook 01, seed 3407, epoch-49 checkpoint `epoch49_val_acc_0.59347_kappa_0.45792_f1_0.59458.pth`); validation split only (1734 trials, 19 subjects); the test split was never read. Status: **complete** (`run_config.json` → `final`). The CBraMod study (`CBraMod-MI/results/final_three_methods/seed_3407/validation`) run the same way: same data, trial order, metrics, statistics, noise and output layout.

**Run order** (conda env `ml`, from the repository root; each notebook resumes from matching chunks only):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/02_zero_ablation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/03_mean_ablation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/04_causal_tracing.ipynb
```

Shared code: `notebooks/labram/labram_engine.py` (functions reused verbatim from the CBraMod study, checked by syntax tree; the rest adapted to LaBraM). Independent check: `python verify_results.py <this folder> [LaBraM-MI/results/physionet_mi_4class/seed_3407]` (fresh process; writes nothing).

| path | contents |
|---|---|
| `RESULTS.md` | short numerical summary |
| `targets.csv` | the 159 targets: IDs, order, exact heads / FFN layers, test family, values replaced per trial |
| `coverage.csv` | expected / completed / failed / missing by method, α and family |
| `all_conditions.csv` | 662 rows (159 zero, 159 mean, 172 tracing α3, 172 α5), unique `key`, main metrics, logits file and row |
| `results_master.xlsx` | tabs Zero, Mean, Tracing 3, Tracing 5, Coverage (the full summary tables) |
| `run_config.json` | shared configuration and hashes; one section per notebook; final status |
| `verification.txt` | fresh-process recomputation of every summary from the saved logits; clean logits vs notebook 01 |
| `baseline/` | clean logits [N, 4], trial manifest (identical to the CBraMod study's), clean metrics |
| `means/` | training means of the 120 heads and 12 FFNs (6300 training trials) + provenance |
| `zero/`, `mean/`, `tracing/` | per method: `README.md`, `conditions.csv`, `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, logits NPZ, `figures/`, `checks.json`, `paired_contrasts.csv`, `pilot.csv` |

**Adaptations to LaBraM and deviations (documented):**
- Targets: LaBraM-Base has one 10-head attention per block (no spatial / temporal branches), so the 161 CBraMod targets become 159: 120 single heads, 12 block head groups, 12 FFNs, 12 block heads + FFN, 3 network-wide (all heads, all FFNs, both). Tracing: 159 + 13 controls = 172 per α; 662 conditions.
- Heads: `Z_h` is replaced at the input of `attn.proj` (the concatenated heads, before the output projection; proj bias kept), at every token including the class token. FFN: the `mlp` output (fc2 bias included) before the layer scale `gamma_2` and the residual addition; LaBraM blocks are `h = x + γ1·attn(norm1(x)); y = h + γ2·mlp(norm2(h))`. Means: [257, 20] per head (5,140 values), [257, 200] per FFN (51,400).
- Noise site: the output of `patch_embed` (256 patch tokens × 200), before the class token and the electrode / time embeddings are added; σ from LaBraM's own clean training embeddings. α = 3 and 5 kept from the CBraMod study (fixed in advance, not tuned on LaBraM); the CBraMod calibration was recomputed for LaBraM as an audit only (`tracing/noise/calibration.csv`). ε is identical to the CBraMod study's for every trial and draw.
- Inference families: single_heads (120), layer_head_groups (12), layer_ffn (12), layer_heads_and_ffn (12), network (3); separately for zero, mean and each α.
- No archived LaBraM runs exist, so the archived comparisons of the CBraMod study are replaced by independent re-implementations: heads recomputed from each block's input, block head groups vs replacing the whole attention output (ablation and tracing), training means recomputed, and the clean logits vs notebook 01 (Explorer V100; agreement within FP32 tolerance, same predictions and metrics).
- `results_master.xlsx` is written with the CBraMod study's standard-library writer (no spreadsheet package in `ml`).
