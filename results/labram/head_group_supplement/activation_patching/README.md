# Activation patching: LaBraM-Base head groups A / B (validation, seed 3407)

the group's Z_h of a clean source trial (another class, same subject) written into the base trial, and from the pair's matched same-class control donor (the completed study's pair manifest and donors, seed 7150); the 4 primary and 8 exploratory directed class contrasts. Targets: `../targets.csv` (26). Columns and definitions are those of the completed study's `activation_patching/README.md` (exported: `results/labram/activation_patching/`). `p_sign_flip` / `q_bh`: exact sign-flip test, BH within the 26 supplement targets (`test_family = supplement_head_groups`) and direction; the completed study's q values are unchanged. Exploratory validation results.

Files: `main_primary/` (4 directions: `summary.csv`, `aggregate_primary.csv`, `subject_effects.csv`, `subject_pairs.csv`), `main_exploratory/` (8 directions), `conditions.csv`, `pilot.csv`, `run_config.json`, `checks.json`; local only: `logits/`, `chunks/`.
