# Validation of the final-report tables and figure data

Written by `python final_report_assets/scripts/validate.py`, an implementation separate from the builders: it reads every source
file with the csv module, re-derives each value from the row named in the `sources` column, and checks consistency across the
exported files. Nothing in `results/` or `results_test/` is modified; inconsistencies are reported here, not resolved.
Copied values must equal their source cell exactly. Cross-file checks allow the rounding of the less precise of the two written
values or a relative difference of 1e-08 (one quantity recomputed elsewhere by a different summation order).

**Result: PASS** (0 mismatches, 0 warnings).

| check | count |
|---|---:|
| copied | 20883 |
| derived | 959 |
| consistency | 1724 |
| arithmetic | 696 |
| findings | 54 |
| ci_triples | 3081 |
| figure | 6456 |

| table | rows |
|---|---:|
| table_01_baseline.csv | 4 |
| table_02_ablation.csv | 32 |
| table_03_attention_groups.csv | 260 |
| table_04_causal_tracing.csv | 32 |
| table_05_activation_patching.csv | 28 |
| table_06_patching_directions.csv | 64 |
| table_07_residual_patching.csv | 312 |
| table_08_selected_heads.csv | 108 |
| table_09_gpt2_ablation.csv | 5 |
| table_10_gpt2_patching.csv | 168 |
| table_11_gpt2_selected_heads.csv | 9 |
| table_12_replication.csv | 27 |
| table_13_experimental_settings.csv | 105 |
| figure source data rows | 1768 |

## Mismatches

None.

## Warnings (values as exported; reported, not changed)

None.

## Notes

- table_13: 'training split: subjects' (both EEG models) is descriptive text cited from notebooks/labram/01_LaBraM_MI_finetune.ipynb (EXPECTED_DATA, the recorded LMDB); not re-derived
- table_13: 'dataset' (both EEG models) is descriptive text cited from notebooks/03_CBraMod_MI_explorer_simple_seeds.ipynb; not re-derived
- table_13: 'classes (label 0-3)' (both EEG models) is descriptive text cited from notebooks/final_reproduction/final_engine.py (CLASS_NAMES); not re-derived
- table_13: 'chance balanced accuracy' (both EEG models) is descriptive text cited from 4 classes; not re-derived
- table_13: 'attention' (CBraMod) is descriptive text cited from results/cbramod/targets.csv; results/cbramod/activation_patching/README.md; not re-derived
- table_13: 'attention' (LaBraM-Base) is descriptive text cited from results/labram/activation_patching/README.md; not re-derived
- table_13: 'ffn_hidden' (CBraMod) = 800 is cited from upstream code that is not in this repository: upstream CBraMod models/cbramod.py default dim_feedforward=800 at commit b9e961003214326972c567eff390e75b0287e32a (not in this repository)
- table_13: 'LaBraM-Base encoder arguments' (LaBraM-Base) is descriptive text cited from notebooks/labram/labram_model.py (BACKBONE_KWARGS); not re-derived
- table_13: 'classifier' (both EEG models) is descriptive text cited from notebooks/labram/01_LaBraM_MI_finetune.ipynb (CONFIG.model.classifier); not re-derived
- table_13: 'optimizer / schedule / loss' (both EEG models) is descriptive text cited from notebooks/labram/01_LaBraM_MI_finetune.ipynb (training cell); not re-derived
- table_13: 'LaBraM-Base encoder regularization' (LaBraM-Base) is descriptive text cited from notebooks/labram/labram_model.py; not re-derived
- table_13: 'checkpoint selection' (both EEG models) = epoch with the highest validation kappa is cited from upstream code that is not in this repository: notebooks/labram/01_LaBraM_MI_finetune.ipynb; upstream CBraMod finetune_trainer.py
- table_13: 'checkpoint file names' (both EEG models) = CBraMod's name carries its fine-tuning run's test-split metrics at the selected epoch (upstream trainer); LaBraM-Base's carries validation metrics; both were selected by validation kappa is cited from upstream code that is not in this repository: results_test/README.md; upstream CBraMod finetune_trainer.py
- table_13: 'targets by family' (CBraMod) is descriptive text cited from results/cbramod/targets.csv; not re-derived
- table_13: 'targets by family' (LaBraM-Base) is descriptive text cited from results/labram/targets.csv; not re-derived
- table_13: 'pair rules' (both EEG models) is descriptive text cited from results/cbramod/activation_patching/pairs/selection_bias.csv (stages); activation_patching_plan.md; not re-derived
- table_13: 'pair seed' (both EEG models) is descriptive text cited from results/cbramod/activation_patching/pairs/pair_manifest.csv (seed); not re-derived
- table_13: 'ablation: test' (both EEG models) is descriptive text cited from results/cbramod/zero_ablation/README.md; not re-derived
- table_13: 'causal tracing: test' (both EEG models) is descriptive text cited from results/cbramod/causal_tracing/README.md; not re-derived
- table_13: 'activation patching: test' (both EEG models) is descriptive text cited from results/cbramod/activation_patching/README.md; results_test/cbramod/activation_patching/README.md; not re-derived
- table_13: 'test split' (both EEG models) is descriptive text cited from notebooks/test_split/README.md; results_test/validation_vs_test/findings.csv; not re-derived
- table_13: 'model and task' (GPT-2 small) is descriptive text cited from results/gpt2/README.md; not re-derived
- table_13: 'prompt pairs' (GPT-2 small) is descriptive text cited from results/gpt2/README.md; not re-derived
- table_13: 'confidence intervals' (GPT-2 small) is descriptive text cited from results/gpt2/README.md; not re-derived
- table_13: 'test' (GPT-2 small) is descriptive text cited from results/gpt2/README.md; notebooks/gpt2/01_gpt2_ioi_comparison.ipynb (sweep_ioi); not re-derived
