# LaBraM-Base head groups A / B: supplement to the four intervention methods (held-out test, seed 3407)

Notebook `notebooks/test_split/labram/06_head_group_supplement_test.ipynb` (code: `head_groups.py` + `test_split/head_groups_test.py`; independent check: `verify_head_groups.py`). A separate supplement to the completed LaBraM-Base studies (`final_three_methods/`, `activation_patching/`), whose files and q values are unchanged (SHA-256 of every file checked before and after).

**Groups.** Fixed, arbitrary partitions of each block's 10 attention heads: group A = heads 1-5, group B = heads 6-10. They are not spatial or temporal heads and not functional counterparts of CBraMod's spatial and temporal head groups; they only match their size, 100 attention features per token (LaBraM 5 heads × 20 dimensions, CBraMod 4 × 25). In the input of `attn.proj` (the concatenated head outputs Z_h) group A is features 0-99 and group B features 100-199. As in the completed studies, every intervention covers all 257 tokens, the class token included. All heads of a group are intervened on together in one forward pass; no group effect is a sum of single-head effects.

| targets | heads | values per trial |
|---|---:|---:|
| `L01-HEADS-A` … `L12-HEADS-A`, `L01-HEADS-B` … `L12-HEADS-B` | 5 of one block | 25,700 |
| `ALL-HEADS-A`, `ALL-HEADS-B` | 60: the group in all 12 blocks at once | 308,400 |

| method | folder | target conditions | completed |
|---|---|---:|---:|
| zero ablation | `zero/` | 26 | 26 |
| mean ablation (the completed study's training means) | `mean/` | 26 | 26 |
| causal tracing, α = 3 and 5 (the completed run's σ and noise draws) | `tracing/` | 52 + 26 control restorations | 52 + 26 |
| activation patching, 12 directed class contrasts (the completed study's pairs and matched controls) | `activation_patching/` | 312 target-direction rows | 312 |
| **total** | | **416** | **416** |

**Statistics.** The completed studies' metrics, subject bootstrap (10,000 resamples), exact sign-flip test and Benjamini-Hochberg procedure, unchanged. The 26 targets form one separate exploratory test family (`test_family = supplement_head_groups`): q values are computed within it, per method, per α (tracing) and per direction (patching). The completed studies' q values were not recomputed and are not adjusted for these additional tests. Held-out test run of the validation supplement (same groups, targets and settings).

**Files.** `targets.csv`, `coverage.csv`, `all_conditions.csv` (zero, mean and tracing conditions, with the completed study's columns), `run_config.json` (definitions, reused files and code with SHA-256, fingerprints, runtime), `checks.json`, `verification.txt`, and one folder per method with the completed study's tables and columns (see each folder's README). Local only, not in Git: raw logits (`*.npz`, `activation_patching/logits/`) and `chunks/`.
