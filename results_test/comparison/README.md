# Comparison tables: CBraMod vs LaBraM-Base (held-out test, seed 3407)

Side-by-side values taken from the exported per-model tables (`../cbramod/`, `../labram/`); built by `results/export_results.py` (run on the test folders by `../export_test_results.py`). Completed conditions: CBraMod 670, LaBraM-Base 662.

**Aggregation.** `*_pooled_*` = computed over all 1803 test trials pooled. `*_subject_mean_*` = computed per subject, then averaged over the 20 subjects (each subject weighs the same). `*_trial_mean_*` = mean over trials (pooled). Weighted F1, Cohen's kappa and class recalls are pooled. CIs: 95% paired subject bootstrap (10,000 resamples). `p_sign_flip`: exact two-sided sign-flip test over subjects; `q_bh`: Benjamini-Hochberg within each model's own test family (`test_family_size` differs between models), so q values are not directly comparable across models. Held-out test run of the validation study.

| file | contents |
|---|---|
| `baseline.csv` | clean test metrics of each model |
| `condition_counts.csv` | expected / completed / failed / missing conditions per method and α |
| `ablation_components.csv` | zero and mean ablation of comparable components: every layer's attention heads, FFN, heads + FFN, and the network-wide targets |
| `single_heads.csv` | summary over each model's single heads (CBraMod 96, LaBraM 120) per method and α |
| `tracing_corruption.csv` | causal-tracing noise and the corruption it causes, per model and α |
| `tracing_components.csv` | causal-tracing restoration of the same components, plus the 13 positive controls |
| `paired_contrasts.csv` | the two predefined contrasts (all FFNs − all heads; L01 FFN − L01 heads) per method and α |
| `head_groups.csv` | size-matched head groups, every method: CBraMod's spatial / temporal branches and LaBraM-Base's arbitrary groups A (heads 1-5) / B (heads 6-10) of the head-group supplement, per layer and network-wide, beside each model's all-heads target (values, CIs, p, q and test family as recorded) |
| `head_group_collective.csv` | all heads minus the sum of the two halves (S + T; A + B), per layer and network-wide, every method: the original nonadditivity definition, subject-paired bootstrap CIs, descriptive (no test) |
| `activation_patching/` | activation patching: `cohort.csv` (identical pairs in both models), `main_primary.csv`, `main_exploratory.csv`, `residual_primary_mean.csv` (common targets: each model, LaBraM − CBraMod difference, paired subject-bootstrap CI), `selected_heads.csv`, `figures/` (both models on shared scales); copied from the LaBraM notebook's output |

**Components.** CBraMod attention per layer = 4 spatial + 4 temporal heads (`Lxx-ST-ALL`); LaBraM-Base attention per block = 10 heads (`Lxx-HEADS`). In each model, a layer's heads replace as many values per trial as that layer's FFN (CBraMod 51,200; LaBraM-Base 51,400). CBraMod's spatial-only and temporal-only targets have no LaBraM counterpart; they are in `../cbramod/`.

**Causal-tracing noise.** Both models use the same noise multipliers, α = 3 and 5, applied to each model's own patch-embedding standard deviation σ (CBraMod σ = 0.0278, LaBraM-Base σ = 0.0967). The same multipliers produce different corruption-induced performance degradation (test, pooled balanced accuracy):

| model | α | noise std | clean BA (pooled) | corrupted BA (pooled) | BA drop, pooled (pp) | BA drop, subject mean (pp) | TE, subject mean (logits) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CBraMod | 3 | 0.0834 | 0.6307 | 0.5300 | 10.07 | 10.07 | 0.184 |
| CBraMod | 5 | 0.1390 | 0.6307 | 0.4530 | 17.77 | 17.71 | 0.400 |
| LaBraM-Base | 3 | 0.2902 | 0.6223 | 0.4072 | 21.51 | 21.50 | 0.662 |
| LaBraM-Base | 5 | 0.4837 | 0.6223 | 0.3229 | 29.94 | 29.93 | 0.881 |

Recovery percentages (`recovery_fixed_pct`) are relative to each model's own total effect (TE) at that α.

**Head groups (supplement).** LaBraM-Base's groups A / B are fixed, arbitrary halves of each block's 10 heads, chosen before any result; they match the size of CBraMod's spatial / temporal branches (100 features per token) but are not spatial, temporal or otherwise functional counterparts. Their p / q values come from the supplement's own exploratory test family (`supplement_head_groups`, 26 targets), separate from every original family; no family is pooled with another. `head_group_collective.csv` is descriptive.
