# Activation patching: LaBraM-Base (held-out test, seed 3407)

Notebook: `notebooks/test_split/labram/05_activation_patching_test.ipynb`;
plan: `activation_patching_plan.md`. Pairs are identical for both models (`pairs/pair_manifest.csv`, seed 7150).

| family | directions | targets | target-direction rows | pairs (matched controls) |
|---|---:|---:|---:|---:|
| main_primary | 4 | 159 | 636 complete of 636 planned | 2064 (1974) |
| residual | 4 | 897 | 3588 complete of 3588 planned | 398 (368) |
| selected_heads | 4 | 216 | 864 complete of 864 planned | 768 (720) |
| main_exploratory | 8 | 159 | 1272 complete of 1272 planned | 4062 (3862) |

Files: `run_config.json` (hashes, versions, fingerprints, runtime), `checks.json`, `coverage.csv`, `conditions.csv`, `pairs/`
(manifest, strata with empty / undersized flags, selection bias, joint correctness), `targets/`, `<family>/summary.csv` (one row per
direction x target), `<family>/aggregate_primary.csv` (equal-weight mean of the 4 primary directions), `<family>/subject_effects.csv`
(per-subject sums of transfer and control per target; pair counts and gap sums in `subject_pairs.csv`), `selected_heads/ranking.csv`, `pilot/`, `figures/`, `verification.txt`. Local only: `logits/*.npz` (all
4-class logits), `chunks/`, `pilot/pilot_logits.npz`.

Definitions: m(z) = z[source class] - z[base class]; gap = m(clean source) - m(clean base); transfer = m(patched base) - m(clean base);
control = the same with a same-class donor (matched pairs only); adjusted = transfer - control. `normalized_*_pooled` = sum over pairs
/ sum of gaps; `*_subject_balanced` = ratio of equally weighted subject means; CIs: 10,000-sample subject bootstrap (seed 7150); p:
exact sign-flip test of the subject-mean adjusted transfer; q: BH per direction x test family. Full-state residual rows are positive
controls (not tested); the selected heads were chosen on validation (`selected_heads/ranking.csv`: `selected` = the heads used,
`test_top3` = the top 3 of the test ranking, information only).

Limitations:
- Pairs are restricted to trials both models classify correctly with a margin gap >= 1 logit in both models (joint selection; see pairs/selection_bias.csv): effects describe confidently classified trials, not the whole test set.
- Exploratory directions pair different recording runs (left/right-fist runs vs both-fists/feet runs), so run is confounded with class.
- LaBraM-Base was pretrained on data that include the EEG Motor Movement/Imagery Dataset (all 109 subjects).
- Patched runs are hybrid states that may lie off the clean-activation distribution; the matched same-class controls estimate this.
- The architectures differ (CBraMod: 4 spatial + 4 temporal heads per layer over 256 patches; LaBraM-Base: 10 heads per block over 257 tokens incl. a class token), so only layer, network and residual targets are compared directly.
- Held-out test run of the validation study: same pair rules, targets and statistics; the selected heads were chosen on validation. Each subject contributes to one split only; the test subjects were never used for any choice.
