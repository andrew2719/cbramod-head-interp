# Zero ablation: LaBraM-Base head groups A / B (held-out test, seed 3407)

the group's head outputs Z_h (input of `attn.proj`, all 257 tokens) set to 0, the proj bias kept; one forward pass per target. Targets: `../targets.csv` (26). Columns and definitions are those of the completed study's `zero_ablation/README.md` (exported: `results/labram/zero_ablation/`). `p_sign_flip` / `q_bh`: exact sign-flip test, BH within the 26 supplement targets (`test_family = supplement_head_groups`); the completed study's q values are unchanged. Held-out test run of the validation supplement.

Files: `conditions.csv`, `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, `pilot.csv`, `checks.json`; local only: `logits.npz` [26, N, 4], `chunks/`.
