# Activation patching — CBraMod and LaBraM

## 1. Scope and execution

Implement and execute the fourth intervention method, natural cross-trial activation patching, for both already fine-tuned EEG models. Do not retrain, access the test split, rerun the three completed methods, add another model, or change previous results. This is a validation-only exploratory mechanistic comparison for CS7150. Keep code simple, explanations brief, and prioritize complete numerical results and verified coverage.

Work locally in `~/coding/cbramod-head-interp`, Conda `ml`, RTX 5060 Laptop GPU (8 GB VRAM). Reuse existing loaders, intervention helpers and statistical conventions. Inspect the current local main branch and `results/export_results.py` first. Preserve the current directory structure. The GitHub main branch could not be independently retrieved when this plan was prepared; the local layout supplied by the user is authoritative.

Create exactly two new notebooks:
- `notebooks/final_reproduction/04_activation_patching.ipynb`
- `notebooks/labram/05_activation_patching.ipynb`

Small shared helpers are acceptable; keep all four intervention methods independently runnable. Read the teammate's `teo/activation_patching` branch or archived `notebooks/04_activation_patching.ipynb` for reference, without merging its old settings/results. Its code uses same-subject/run pairs, a minimum logit gap of 1, caps 30/5/10 pairs per subject, and a selected-head pattern/value analysis. Its baseline code accesses test data even in validation mode: do not reuse that behavior. Its original control pairs were not base-matched; fix this as specified below.

## 2. Fixed models and inputs

| Setting | CBraMod | LaBraM |
|---|---|---|
| Seed | 3407 | 3407 |
| Checkpoint | epoch 32 | epoch 49 |
| Checkpoint SHA256 | `83303323896217ad2725d90698394ae743e9687fac41dbdf751dc845bc9ef317` | `f876507ff8ef2e9e8a6d9ad0b3d0e15a6da203d737170102d13e9e821585f5cf` |
| Official source | CBraMod `b9e961003214326972c567eff390e75b0287e32a` | LaBraM `c431221e6cfd23dbfa9950e0180682fb322b0548` |
| Baseline pooled BA (rounded) | 0.5825 | 0.5935 |
| Baseline kappa (rounded) | 0.4433 | 0.4579 |
| Baseline weighted F1 (rounded) | 0.5817 | 0.5946 |
| Heads | 96 (12 × 4 spatial + 4 temporal) | 120 (12 × 10 full-attention) |
| FFNs | 12 | 12 |

Checkpoints:
- `CBraMod-MI/results/physionet_mi_4class/seed_3407/epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth`
- `LaBraM-MI/results/physionet_mi_4class/seed_3407/epoch49_val_acc_0.59347_kappa_0.45792_f1_0.59458.pth`

Use official pinned sources already present locally and the existing LaBraM model wrapper/classifier. Reuse the 1,734 validation trials from 19 subjects (S071–S089). Existing LMDB is `CBraMod-MI/data/physionet_mi/processed_average`. Inputs are `[B,64,4,200]`, existing preprocessing and amplitude scaling (µV/100); class IDs 0 left fist, 1 right fist, 2 both fists, 3 both feet. No extra preprocessing. Never instantiate/read the test dataset. No training data are required for patching. The prior run configs report validation trial ID SHA256 `95a56a968557f11549075a43e2dba16124881b866755c13c7be4d285c2414f59` and validation data SHA256 `3b958f75fd795c943b88950a5a18052d2755276a9844a69fdda760138318`; use the existing hash implementation and verify both models. Align by trial ID, not array index alone.

FP32, eval(), inference_mode(), TF32 off, existing deterministic settings. Start with batch size 32, lower if needed. Keep weights unchanged. Reproduce clean logits and predicted labels from both completed studies within the existing numerical tolerances before any sweep. Record versions, source/config/manifest hashes, GPU, peak RAM/VRAM and elapsed time.

## 3. Pair selection (shared across models)

Generate one deterministic pair manifest before interventions using clean validation predictions of both models. Use seed 7150 (stable sorted candidates and seeded sampling, no Python process-dependent hash). A base is the trial whose forward pass is modified; a source supplies clean activations. Label directions explicitly as `base_class`, `source_class`, and `base<-source`, not ambiguous arrows.

Primary four directed contrasts:
- left fist <- right fist and right fist <- left fist (runs 04/08/12).
- both fists <- both feet and both feet <- both fists (runs 06/10/14).

Both trials must be correctly predicted by **both** models, belong to the same subject and exact recording run, and have different labels. Enumerate unique ordered base/source pairs. Retain the teammate's minimum gap 1.0: for each model, with `m(z)=z[source_class]-z[base_class]`, require `m(source)-m(base)>=1.0`. This is a proposed joint eligibility restriction, not a model-independent property; report exclusion counts and resulting selection bias. Do not relax thresholds after viewing patch effects. Repeated trials across different pairs are allowed, but report unique base/source counts and do not treat pairs as independent subjects. Cap at 30 pairs per subject per directed contrast, without replacement; use nested deterministic subsets of up to 5 for residual sweeps and 10 for selected-head sweeps. No oversampling to reach a cap.

For each selected pair, select a distinct same-class control donor correctly predicted by both models, with the same class, subject and run as the base. It must not be the base itself. Use the identical base and the same control donor in both models and all sweeps. Control evaluation uses the original cross-class margin (not donor class minus base class, which would be zero). Keep unmatched real pairs for unadjusted reporting, restrict paired/control-adjusted inference to matched pairs, and report their counts. No substitution across subjects or runs. Empty or undersized strata must be explicitly flagged; no invented data or silent omissions.

Exploratory remaining eight directed contrasts: all ordered pairs between {left fist,right fist} and {both fists,both feet}. Same subject, necessarily different recording runs; match ordinal imagery run within its family (04↔06, 08↔10, 12↔14), same joint correctness and gap rule, same cap and matched same-class controls within base run. Run main component sweep only. Keep these results separate because the recording task/run family is confounded with class. Do not pool them with primary contrasts.

Save full local manifests (trial IDs, label, subject/run, base/source/control IDs, both clean margins and gaps, eligibility counts, nested subset flags, seed, exclusions) and SHA256. Use exactly the same pair order across models. Export lightweight anonymized pair summaries and manifests with study-local subject IDs only; no EEG or raw activations in Git.

## 4. Intervention definitions and complete coverage

Every condition starts from an independent clean base run. Cache clean source activations separately, then replace only the requested tensor/slice with its clean source counterpart. Let all unpatched computations run normally on the resulting hybrid state. Never use a previously patched run as the source. No Gaussian noise or mean replacements in this notebook.

### A. Main component sweep (all 12 directed contrasts)

Load the exact existing `targets.csv` from each model's `results/final_three_methods/seed_3407/validation/` directory. Preserve IDs, order and layer numbering; do not recreate a different target family. Verify these counts:

| Target | CBraMod | LaBraM |
|---|---:|---:|
| Individual heads | 96 | 120 |
| Spatial groups per layer | 12 | 0 |
| Temporal groups per layer | 12 | 0 |
| All heads per layer | 12 | 12 |
| Individual FFNs | 12 | 12 |
| All heads + FFN per layer | 12 | 12 |
| Network all spatial / all temporal | 2 | 0 |
| Network all heads / all FFNs / both | 3 | 3 |
| Total | 161 | 159 |

Patch head AV outputs before concatenation/output projection, with original output-projection weights and bias retained. Patch FFN final output before residual addition (and before LaBraM learned layer scale). All members of a group receive their independently cached clean source outputs in one forward pass. For combined attention+FFN, replace both outputs, not the entire layer residual; base residual remains. Use no artificial spatial/temporal groups for LaBraM. Do not substitute full post-projection branch outputs for a group of heads: match the previous methods exactly.

### B. Residual-stream sweep (four primary contrasts)

Use all 13 depths: actual input to Transformer block 1 (after model positional encoding, before any block) and complete output of each of 12 blocks. Use existing state conventions. For each depth:
- Full state: 1 condition (13 total). Reproduces source logits in a sequential encoder; positive control, not evidence of localized importance.
- Electrode: each of 64 electrodes, copying all 4 patch positions and features (832 total).
- Time: each of 4 one-second positions, copying all 64 electrodes and features (52 total).

Total 897 targets per primary direction. Preserve all unselected token positions; for LaBraM include CLS in full-state replacement, preserve base CLS for electrode/time-only replacements. Verify electrode labels, channel order, token flattening, and time indexing using explicit position tests. State patches are not raw-signal patches. Do not infer physiological sources from electrode effects alone.

### C. Selected-head analysis (four primary contrasts)

After completing main sweep, rank individual heads per model by signed subject-balanced mean normalized transfer across the four primary directions (equal weight per direction, use common matched-control subset with positive denominator; use unadjusted transfer for ranking, report control-adjusted effects separately). Break ties by original target order. Select top 3 per model, fixed across directions. Save full ranking and selected IDs. If a primary direction is empty, disclose and use available directions, with identical direction set for both models. This is exploratory selection on validation, not independent confirmation.

For each selected head, use the same 10-pair-cap subset for all four mechanistic variants:
1. Full AV output copied from source.
2. Pattern-only: `A_source @ V_base`.
3. Value-only: `A_base @ V_source`.
4. Combined pattern and value: `A_source @ V_source`.

Here A is the actual normalized attention pattern used by the model (including official Q/K normalization, scaling and positional biases as applicable); V is the projected value tensor. Respect spatial/temporal axis layouts in CBraMod and full sequence/CLS in LaBraM. Verify combined A/V equals full source AV. Preserve other heads and output projection. For each selected head also patch AV at each of 64 individual electrodes (all 4 times) and each of 4 time positions (all electrodes). These are output/query positions, not key/value input locations. Preserve base CLS in partial LaBraM AV patches. Total 72 targets per head, 216 per primary direction. Do not expand to every head or all channel-time combinations.

### Coverage accounting

| Family | Directions | CBraMod target-direction rows | LaBraM target-direction rows |
|---|---:|---:|---:|
| Main primary | 4 | 644 | 636 |
| Main exploratory | 8 | 1288 | 1272 |
| Residual primary | 4 | 3588 | 3588 |
| Selected-head primary | 4 | 864 | 864 |
| Total real-patch rows | | 6384 | 6360 |

Matched same-class controls add up to the same number of rows (one control condition per real target/direction, where matched pairs exist). Total up to 25,488 real/control rows across both models, excluding identity controls, pilots and aggregate summary rows. These are target-direction conditions, NOT numbers of forward passes or unique target tensors. Record actual pair counts per row and explicit statuses for empty strata. Do not report empty strata as completed inference. No additional sweeps beyond these.

## 5. Metrics and statistics

For base label b, intended source label s (b != s), define `m(z)=z_s-z_b`. For each pair and target:
- `gap = m(clean_source)-m(clean_base)`.
- `transfer = m(patched_base)-m(clean_base)` (positive toward source, negative away).
- `normalized_transfer = sum(transfer)/sum(gap)` across eligible pairs; also report subject-balanced ratio using equally weighted subject means of transfer and gap. Report denominators and pair/subject counts. Do not average unstable per-pair ratios or clip to [0,1].
- `control_transfer = m(control_patched_base)-m(clean_base)` using the same margin; for the matched subset calculate `transfer-control_transfer` and normalize by the same real-pair gap aggregate. Report both raw and adjusted values.
- Source-class flip rate: fraction of patched predictions equal to intended source label. Also base-label retention, other-class flip rate, control source-class flip rate and prediction transition counts. A positive margin need not imply a source-class argmax among four classes.

Save full four-class base/source/real-patched/control-patched logits locally, with labels and pair/condition identifiers. Save class-pair margins, absolute and normalized transfer, and flip metrics. BA, Cohen's kappa and weighted F1 remain the standard model evaluation metrics; if reported for patching, calculate only on the pooled four-primary-direction cohort with explicit base-label reference and separate source-label reference, with baseline metrics on exactly that cohort. Mark these as pair-weighted descriptive metrics, not original 1,734-trial validation performance. Do not compute misleading four-class BA or kappa for a one-base-class direction. No claims about accuracy improvement from a deliberate class transfer.

Subject is the statistical unit. Report pair-pooled and equal-subject summaries separately. Use subject bootstrap (10,000 resamples, seed 7150) with real/control pairs resampled together by subject. Compute paired subject-level control-adjusted raw transfer and two-sided sign-flip tests (exact if practical, otherwise fixed seeded Monte Carlo with finite-sample correction); BH FDR by prespecified model × direction × family, report p and q. For residual electrode/time families use separate correction families; selected-head p/q exploratory because of selection. Full-state positive controls are not hypotheses. For primary aggregate summaries equal-weight directions, report coverage and denominator; for direct cross-model comparisons use common subjects/pairs and paired subject bootstrap of differences. Do not compare raw logits alone across differently calibrated models; normalized transfer and flip rates are complementary. Do not claim significance merely because one model is significant and the other is not. Record limitations of jointly correct pair selection, run confounding, LaBraM pretraining overlap, hybrid-state distribution shift, and unequal model architectures.

## 6. Pilot, runtime and verification

Run small deterministic pilot batches in both models before full execution. Validate model hashes, exact data identity, clean baselines, hook reconstruction/no-op equivalence, unchanged weights, clean cache isolation, base-to-base identity, unchanged unselected slices, hook cleanup, independent conditions, exact target coverage, index mapping and all 13 full-state source-logit recovery checks. Check combined pattern/value against full AV, and verify control donor is distinct and matched. Use existing tolerance conventions; report maximum numerical errors. If structural checks fail, stop and fix before full runs.

Measure GPU/RAM and time per family in pilot, estimate full runtime from actual pairs and targets. Run main primary sweeps for both models first, then residual/selected-head primary, then exploratory main. Stream minibatches and cache only needed activations; never cache all full attention matrices for all trials on GPU. Prefix/suffix reuse allowed only after equivalence to full hooked inference is verified. Persist results by condition/batch with deterministic resume fingerprint (model, data, pairs, target list, settings, code). If a run cannot finish, retain completed results and report exact incomplete rows; do not silently shrink scope or mark planned rows complete. Keep pilot separate. Execute both notebooks and independently recompute summaries, controls, uncertainty and coverage from saved logits.

## 7. Results and Git

Full raw results, including pair manifests/logits, local only:
- `CBraMod-MI/results/activation_patching/seed_3407/validation/`
- `LaBraM-MI/results/activation_patching/seed_3407/validation/`

Each contains config, checks, condition manifest, coverage, pair manifests, raw logits, primary/exploratory summary CSVs, subject effects, selected-head ranking, verification and figures. Include per-direction tables and aggregate primary summaries. Keep outputs separated by family and split; preserve existing three-method results.

Export lightweight numerical CSVs, configuration, checks, coverage, figures and verification using the existing `results/export_results.py` workflow (extend narrowly, do not replace prior exports). Destinations:
- `results/cbramod/activation_patching/`
- `results/labram/activation_patching/`
- `results/comparison/` (activation-patching comparison tables and figures, with matching cohort and common target categories).

Figures: signed head heatmaps, layer/group/FFN transfer plots, network-wide comparison, electrode×depth and time×depth heatmaps, selected-head pattern/value comparison, control-adjusted effects. Use shared scales for comparable plots, distinguish primary/exploratory. No extensive narrative required.

Update existing root README's Causal Intervention Results section, `results/README.md`, `results/manifest.csv` and `results/export_verification.txt` using the established exporter conventions. Preserve existing results entries and verify all previous CSV hashes unchanged. Record actual new coverage counts and link both notebooks. Export verification must prove exported numerical values match local originals (document any privacy redactions separately).

Keep `.gitignore` protections for both `*-MI/` directories, review archives, checkpoints, EEG/LMDB, raw logits/activation arrays, caches, credentials and environments. Do not ignore root `results/`. Never stage raw EEG, weights, per-pair logits arrays or large caches; inspect staged files and sizes. Keep executed notebooks readable with small outputs only. Commit plan, notebooks, small helpers, exports and README updates; push/merge into main with no destructive operations or force pushes. Do not modify unrelated work. Report final commit, completed/failed/empty coverage, runtime, checks and local output paths.

Stop after this study. No more experiment expansion, test evaluation or training.
