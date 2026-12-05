# GPT-2 small on IOI (language-model reference)

Notebook: [`notebooks/gpt2/01_gpt2_ioi_comparison.ipynb`](../../notebooks/gpt2/01_gpt2_ioi_comparison.ipynb). Model `openai-community/gpt2`
at revision `607a30d`, 120 IOI pairs (`ABBA` base vs `BABA` source, differing only at token 9), CPU, about 3 min.

`effect` = Σ ΔLD / Σ gap over pairs (fraction of the clean logit gap moved by the patch; no same-class control); `lo`/`hi` = 95%
bootstrap over pairs (1000, seed 0); `p` = two-sided bootstrap sign test; `real` = BH-FDR q = 0.05; `flip` = share of pairs whose
prediction flips to the source answer. GPT-2 heads are 0-indexed (`L5H5`).

| file | contents |
|---|---|
| `heads.csv` | Exp 1: 144 single heads (`z`) |
| `blocks.csv` | Exp 2A: 12 attention + 12 MLP blocks |
| `subsystems.csv` | Exp 2B: zero ablation (all head outputs, all MLPs, layer-0 MLP, both); IOI accuracy (chance 50%) and mean gap |
| `resid_pos.csv` | Exp 3: residual stream, 13 depths × 14 token positions |
| `deep.csv` | Exp 4: top-3 heads, `full` / `pattern` / `value` |
| `comparison_three_way.csv` | CBraMod vs LaBraM-Base vs GPT-2 (EEG columns read from `../comparison/` and `../{cbramod,labram}/activation_patching/`) |
| `figures/` | one figure per experiment |
