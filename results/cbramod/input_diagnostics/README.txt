CBraMod PhysioNet-MI - FFN / network-wide ablation and cue-position diagnostics - seed 3407, epoch 32
Mode: validation
Split: validation only, 1734 trials, 19 subjects; exploratory. Status: complete. Fingerprint 0b69902c3b4d5955.
Produced by notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb; finished 2026-12-03T07:16:00+00:00 on NVIDIA GeForce RTX 5060 Laptop GPU (batch size 32).
Checkpoint epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth (sha256 83303323896217ad...), official CBraMod commit b9e961003214. The teammate's patching used
the epoch-36 checkpoint of the same seed; his numbers are context only and are never mixed with these.

Design
  A (32): zero / clean-training-mean replacement of each layer's FFN contribution (linear2 output incl. bias), of all 48 spatial,
     all 48 temporal or all 96 attention heads (Z_h before out_proj; out_proj bias kept), or of all 12 FFN contributions.
  B (28): training-mean replacement of 14 masks [channel, patch, all features] at the patch embedding E and at the scaled input x:
     patch 0-3 (all 64 electrodes), F7/FT7/F8/FT8, C3/CP3/C4/CP4, 8 random 4-electrode sets (seed 7150).
  Each condition alone on the intact model; drop = intact - intervened (positive = the removal hurts).
  Channels verified by name in all 534 train/val EDF headers and against raw data (69 trials); timing: patch p = seconds p to p+1 after the T1/T2 annotation onset (the target / cue onset in PhysioNet); the annotation-to-screen latency is not measurable from these files.

Intact (1734 trials, 19 subjects): four-class BA 58.25%, left/right restricted BA 81.66%, fists/feet restricted BA 74.28% (pooled).

A. four-class BA drop, subject mean [95% CI] (pooled BA after removal):
  A-zero-L01-FFN       +8.90 [+6.20, +11.48] pp  (pooled 49.41%)  left/right restricted +5.38 [+2.84, +8.11] pp  margin +0.386 [+0.200, +0.565] logits  p 0.0000 q 0.0002
  A-zero-L02-FFN       +0.48 [-0.50, +1.51] pp  (pooled 57.73%)  left/right restricted +0.91 [-0.04, +2.08] pp  margin +0.048 [+0.024, +0.074] logits  p 0.4065 q 0.5003
  A-zero-L03-FFN       +0.53 [-0.57, +1.71] pp  (pooled 57.67%)  left/right restricted -0.05 [-0.61, +0.50] pp  margin +0.041 [+0.020, +0.061] logits  p 0.3888 q 0.5003
  A-zero-L04-FFN       +0.57 [-0.17, +1.31] pp  (pooled 57.67%)  left/right restricted +1.06 [+0.46, +1.76] pp  margin +0.006 [-0.015, +0.023] logits  p 0.1607 q 0.3215
  A-zero-L05-FFN       +0.29 [-0.47, +1.06] pp  (pooled 57.96%)  left/right restricted +0.31 [-0.32, +1.02] pp  margin +0.016 [+0.005, +0.026] logits  p 0.5305 q 0.6063
  A-zero-L06-FFN       +1.10 [+0.07, +2.22] pp  (pooled 57.15%)  left/right restricted +1.04 [+0.33, +1.79] pp  margin +0.047 [+0.027, +0.066] logits  p 0.0720 q 0.2148
  A-zero-L07-FFN       +0.39 [-0.27, +1.09] pp  (pooled 57.84%)  left/right restricted +0.21 [-0.37, +0.77] pp  margin +0.017 [+0.006, +0.029] logits  p 0.3357 q 0.4883
  A-zero-L08-FFN       +0.59 [-0.49, +1.69] pp  (pooled 57.67%)  left/right restricted +0.67 [-0.03, +1.40] pp  margin +0.047 [+0.027, +0.065] logits  p 0.3242 q 0.4883
  A-zero-L09-FFN       +0.58 [-0.03, +1.18] pp  (pooled 57.67%)  left/right restricted +0.43 [-0.25, +1.15] pp  margin +0.020 [+0.010, +0.029] logits  p 0.0940 q 0.2148
  A-zero-L10-FFN       +0.10 [-0.60, +0.82] pp  (pooled 58.13%)  left/right restricted -0.22 [-0.70, +0.26] pp  margin +0.019 [+0.010, +0.026] logits  p 0.8677 q 0.8677
  A-zero-L11-FFN       -0.19 [-1.15, +0.81] pp  (pooled 58.48%)  left/right restricted +0.38 [-0.47, +1.32] pp  margin +0.002 [-0.008, +0.013] logits  p 0.7271 q 0.7756
  A-zero-L12-FFN       +0.75 [-0.52, +2.16] pp  (pooled 57.49%)  left/right restricted -0.20 [-1.04, +0.62] pp  margin +0.089 [+0.044, +0.134] logits  p 0.3050 q 0.4883
  A-zero-ALL-S-HEADS   +2.26 [+0.67, +3.97] pp  (pooled 56.05%)  left/right restricted +1.94 [-0.18, +4.35] pp  margin +0.129 [+0.048, +0.218] logits  p 0.0143 q 0.0571
  A-zero-ALL-T-HEADS   +1.23 [-0.06, +2.51] pp  (pooled 57.09%)  left/right restricted +1.56 [+0.38, +2.74] pp  margin +0.075 [+0.031, +0.118] logits  p 0.0864 q 0.2148
  A-zero-ALL-HEADS     +4.34 [+2.46, +6.20] pp  (pooled 54.03%)  left/right restricted +4.06 [+2.11, +6.12] pp  margin +0.202 [+0.106, +0.298] logits  p 0.0005 q 0.0024
  A-zero-ALL-FFN       +26.12 [+21.49, +30.60] pp  (pooled 32.23%)  left/right restricted +20.47 [+17.02, +24.01] pp  margin +0.653 [+0.342, +0.955] logits  p 0.0000 q 0.0001
  A-mean-L01-FFN       +16.20 [+12.69, +19.62] pp  (pooled 42.21%)  left/right restricted +6.02 [+2.93, +9.12] pp  margin +0.950 [+0.810, +1.097] logits  p 0.0000 q 0.0001
  A-mean-L02-FFN       +1.01 [-0.03, +2.13] pp  (pooled 57.27%)  left/right restricted +0.59 [-0.37, +1.63] pp  margin +0.033 [+0.017, +0.051] logits  p 0.0853 q 0.2276
  A-mean-L03-FFN       +0.23 [-0.87, +1.42] pp  (pooled 58.02%)  left/right restricted +0.55 [-0.15, +1.26] pp  margin +0.028 [+0.013, +0.044] logits  p 0.7250 q 0.9178
  A-mean-L04-FFN       -0.16 [-1.14, +0.81] pp  (pooled 58.42%)  left/right restricted +0.38 [-0.34, +1.11] pp  margin -0.005 [-0.030, +0.015] logits  p 0.7761 q 0.9178
  A-mean-L05-FFN       +0.40 [-0.20, +0.99] pp  (pooled 57.84%)  left/right restricted +0.55 [-0.05, +1.22] pp  margin +0.012 [+0.004, +0.020] logits  p 0.2621 q 0.4659
  A-mean-L06-FFN       +0.93 [-0.29, +2.29] pp  (pooled 57.32%)  left/right restricted +0.69 [-0.26, +1.75] pp  margin +0.040 [+0.024, +0.056] logits  p 0.2102 q 0.4204
  A-mean-L07-FFN       +0.05 [-0.61, +0.74] pp  (pooled 58.19%)  left/right restricted +0.68 [-0.01, +1.43] pp  margin +0.014 [+0.004, +0.024] logits  p 0.8986 q 0.9178
  A-mean-L08-FFN       +0.06 [-0.95, +1.10] pp  (pooled 58.19%)  left/right restricted +0.59 [-0.23, +1.51] pp  margin +0.041 [+0.023, +0.056] logits  p 0.9178 q 0.9178
  A-mean-L09-FFN       +0.12 [-0.56, +0.83] pp  (pooled 58.13%)  left/right restricted +0.56 [-0.14, +1.28] pp  margin +0.015 [+0.006, +0.023] logits  p 0.7607 q 0.9178
  A-mean-L10-FFN       -0.05 [-0.80, +0.76] pp  (pooled 58.30%)  left/right restricted +0.01 [-0.37, +0.38] pp  margin +0.015 [+0.007, +0.022] logits  p 0.9035 q 0.9178
  A-mean-L11-FFN       -0.09 [-1.02, +0.86] pp  (pooled 58.36%)  left/right restricted +0.14 [-0.60, +0.97] pp  margin -0.006 [-0.018, +0.004] logits  p 0.8852 q 0.9178
  A-mean-L12-FFN       +1.57 [+0.22, +3.03] pp  (pooled 56.69%)  left/right restricted -0.32 [-1.26, +0.54] pp  margin +0.102 [+0.046, +0.155] logits  p 0.0412 q 0.1318
  A-mean-ALL-S-HEADS   +2.33 [+0.72, +3.99] pp  (pooled 55.99%)  left/right restricted +1.83 [-0.43, +4.38] pp  margin +0.125 [+0.042, +0.216] logits  p 0.0131 q 0.0526
  A-mean-ALL-T-HEADS   +1.12 [-0.15, +2.39] pp  (pooled 57.21%)  left/right restricted +2.82 [+1.57, +4.21] pp  margin +0.069 [+0.029, +0.107] logits  p 0.1102 q 0.2520
  A-mean-ALL-HEADS     +3.99 [+1.90, +6.03] pp  (pooled 54.38%)  left/right restricted +4.82 [+2.39, +7.29] pp  margin +0.197 [+0.095, +0.299] logits  p 0.0024 q 0.0126
  A-mean-ALL-FFN       +32.06 [+26.09, +37.75] pp  (pooled 26.55%)  left/right restricted +12.19 [+8.73, +15.81] pp  margin +0.631 [+0.315, +0.939] logits  p 0.0000 q 0.0001

B. restricted BA drop, subject mean [95% CI]:
  B-emb-patch0       left/right +22.34 [+17.74, +27.10] pp   fists/feet +21.23 [+16.48, +25.69] pp   four-class +31.60 [+25.27, +37.63] pp
  B-emb-patch1       left/right +0.61 [-0.92, +2.03] pp   fists/feet +0.76 [-2.49, +4.46] pp   four-class -0.33 [-2.51, +1.88] pp
  B-emb-patch2       left/right +1.76 [+0.27, +3.28] pp   fists/feet +0.21 [-1.86, +2.37] pp   four-class +0.35 [-1.21, +1.95] pp
  B-emb-patch3       left/right +3.70 [+2.10, +5.27] pp   fists/feet -1.06 [-2.56, +0.36] pp   four-class +0.48 [-1.50, +2.48] pp
  B-emb-frontal      left/right +3.83 [+1.69, +5.95] pp   fists/feet -1.13 [-2.77, +0.34] pp   four-class +6.71 [+4.39, +9.17] pp
  B-emb-central      left/right +0.35 [-0.49, +1.20] pp   fists/feet +2.37 [+0.55, +4.40] pp   four-class +0.82 [-0.75, +2.50] pp
  B-emb-random1      left/right +0.38 [-0.59, +1.47] pp   fists/feet +0.90 [-1.20, +3.16] pp   four-class +1.00 [-0.04, +1.89] pp
  B-emb-random2      left/right -0.00 [-1.26, +1.19] pp   fists/feet +0.30 [-0.80, +1.38] pp   four-class +1.06 [+0.10, +1.98] pp
  B-emb-random3      left/right +0.76 [-0.04, +1.56] pp   fists/feet +0.98 [-0.15, +2.15] pp   four-class +1.09 [-0.03, +2.19] pp
  B-emb-random4      left/right +1.20 [+0.31, +2.19] pp   fists/feet -0.07 [-1.76, +1.67] pp   four-class +0.76 [-0.15, +1.79] pp
  B-emb-random5      left/right +0.96 [-0.04, +2.10] pp   fists/feet -0.23 [-1.24, +0.86] pp   four-class +1.00 [-0.25, +2.49] pp
  B-emb-random6      left/right +0.23 [-0.61, +1.25] pp   fists/feet +1.04 [-0.93, +3.13] pp   four-class +1.07 [-0.15, +2.29] pp
  B-emb-random7      left/right +1.09 [+0.02, +2.28] pp   fists/feet +0.06 [-1.42, +1.34] pp   four-class -0.21 [-1.07, +0.65] pp
  B-emb-random8      left/right +0.25 [-0.86, +1.36] pp   fists/feet +0.58 [-0.58, +1.73] pp   four-class +1.13 [+0.01, +2.21] pp
  B-input-patch0     left/right +23.01 [+17.22, +28.78] pp   fists/feet +21.67 [+15.92, +26.79] pp   four-class +31.40 [+25.32, +37.38] pp
  B-input-patch1     left/right +2.94 [+0.82, +4.96] pp   fists/feet +2.03 [-1.46, +5.66] pp   four-class +2.25 [+0.04, +4.47] pp
  B-input-patch2     left/right +2.17 [+0.34, +4.13] pp   fists/feet +1.10 [-0.86, +2.96] pp   four-class +1.98 [+0.76, +3.25] pp
  B-input-patch3     left/right +4.59 [+2.34, +6.82] pp   fists/feet +1.42 [-1.04, +4.04] pp   four-class +2.68 [+0.96, +4.44] pp
  B-input-frontal    left/right +2.17 [-0.25, +4.51] pp   fists/feet +0.05 [-1.76, +1.88] pp   four-class +5.12 [+2.84, +7.32] pp
  B-input-central    left/right +1.32 [+0.50, +2.21] pp   fists/feet +4.00 [+0.47, +7.78] pp   four-class +2.40 [+0.71, +4.11] pp
  B-input-random1    left/right +0.24 [-0.83, +1.41] pp   fists/feet +0.46 [-1.39, +2.63] pp   four-class +1.40 [+0.07, +2.81] pp
  B-input-random2    left/right +0.58 [-0.52, +1.76] pp   fists/feet +0.12 [-1.07, +1.29] pp   four-class +1.23 [+0.08, +2.42] pp
  B-input-random3    left/right +1.87 [+0.82, +2.89] pp   fists/feet +0.56 [-0.66, +1.79] pp   four-class +0.63 [-0.53, +1.82] pp
  B-input-random4    left/right +1.11 [-0.35, +2.51] pp   fists/feet +0.32 [-1.35, +1.97] pp   four-class +0.76 [-0.59, +2.07] pp
  B-input-random5    left/right +1.47 [+0.84, +2.16] pp   fists/feet +0.60 [-1.52, +2.74] pp   four-class +2.04 [+0.83, +3.34] pp
  B-input-random6    left/right +0.49 [-0.32, +1.43] pp   fists/feet +1.40 [-0.64, +3.59] pp   four-class +2.30 [+0.69, +3.95] pp
  B-input-random7    left/right +0.83 [-0.11, +1.88] pp   fists/feet +0.30 [-1.25, +1.95] pp   four-class +0.42 [-0.52, +1.29] pp
  B-input-random8    left/right +0.95 [+0.21, +1.78] pp   fists/feet +1.73 [+0.65, +2.79] pp   four-class +1.09 [-0.16, +2.42] pp

Paired comparisons (subject mean of per-subject differences [95% CI]):
  A-zero-ALL-FFN-minus-ALL-HEADS-ba            +21.78 [+17.02, +26.47] pp
  A-zero-ALL-FFN-minus-ALL-HEADS-margin        +0.45 [+0.18, +0.72] logit
  A-mean-ALL-FFN-minus-ALL-HEADS-ba            +28.07 [+22.13, +33.79] pp
  A-mean-ALL-FFN-minus-ALL-HEADS-margin        +0.43 [+0.17, +0.70] logit
  B-emb-patch0-minus-later-LR_ba               +20.32 [+15.39, +25.57] pp, p = 0.0000, q = 0.0000
  B-emb-frontal-minus-central-LR_ba            +3.47 [+1.37, +5.47] pp, p = 0.0062, q = 0.0082
  B-input-patch0-minus-later-LR_ba             +19.78 [+13.60, +25.99] pp, p = 0.0000, q = 0.0000
  B-input-frontal-minus-central-LR_ba          +0.86 [-1.54, +3.10] pp, p = 0.5089, q = 0.5089
  B-emb-frontal-minus-random-LR_ba             +3.22 [+1.24, +5.30] pp
  B-input-frontal-minus-random-LR_ba           +1.23 [-0.95, +3.31] pp

Post hoc, descriptive: % of left/right-fist trials predicted as a fists/feet class (pooled; subject-mean increase [95% CI])
  intact 27.8%
  A-zero-L01-FFN      42.0%  +14.0 [+9.9, +17.8] pp
  A-zero-ALL-HEADS    36.2%  +8.5 [+5.4, +11.7] pp
  A-zero-ALL-FFN      21.2%  -6.5 [-16.5, +2.3] pp
  A-mean-L01-FFN      72.7%  +44.7 [+38.6, +50.8] pp
  A-mean-ALL-HEADS    35.9%  +8.1 [+5.2, +11.2] pp
  A-mean-ALL-FFN      95.6%  +67.9 [+60.1, +74.5] pp
  B-emb-patch0        99.4%  +71.7 [+63.4, +78.8] pp
  B-emb-frontal       62.3%  +34.6 [+30.3, +38.7] pp
  B-emb-central       33.2%  +5.4 [+3.5, +7.2] pp
  B-input-patch0      94.9%  +67.2 [+58.6, +74.7] pp
  B-input-frontal     52.7%  +24.9 [+21.5, +28.3] pp
  B-input-central     28.0%  +0.2 [-1.9, +2.3] pp
  B-emb-random (mean of 8)  28.6%
  B-input-random (mean of 8)  29.1%

Context only (different checkpoint): teammate epoch 36, zero ablation, pooled four-class BA (intact 58.02%) vs ours epoch 32 (intact 58.25%):
  ALL-S-HEADS  his 55.19%   ours 56.05%
  ALL-T-HEADS  his 55.94%   ours 57.09%
  ALL-HEADS    his 53.40%   ours 54.03%
  ALL-FFN      his 33.85%   ours 32.23%

Interpretation
  ### Interpretation (validation, exploratory; written after this run. All numbers are in the factual summary and the tables)
  - **The FFNs are needed for clean classification far more than attention is.** Removing all 12 FFN contributions drops four-class BA by 26.1 pp [21.5, 30.6] when zeroed, leaving a pooled BA of 32.2%. Replacing them with their training means drops it by 32.1 pp [26.1, 37.8], to 26.6%, close to the 25% chance level. Removing all 96 heads costs 4.3 pp [2.5, 6.2] (zero) or 4.0 pp [1.9, 6.0] (mean). Paired within subjects, all FFNs minus all heads is +21.8 pp [17.0, 26.5] (zero) and +28.1 pp [22.1, 33.8] (mean), and the margin drops agree (+0.45 and +0.43 logits). The teammate's zero ablations on the epoch-36 checkpoint are close to ours: all heads 53.4% (ours 54.0%), all FFNs 33.9% (ours 32.2%). His numbers are context only.
  - **Among the FFNs, only layer 1 matters on its own.** Removing L01-FFN costs 8.9 pp [6.2, 11.5] (zero) and 16.2 pp [12.7, 19.6] (mean). That is 8.4 and 16.0 pp more than removing all 8 heads of layer 1 (notebook 05). No other single FFN costs more than 1.1 pp (zero) or 1.6 pp (mean), and none passes BH. This fits notebook 06, where restoring L01-FFN recovered 94% of the corrupted margin. It also fits the clean activation sizes: the layer-1 FFN writes an RMS of 0.110 into the residual stream, layer-1 attention 0.006. All spatial heads together cost 2.3 pp [0.7, 4.0] and all temporal heads 1.2 pp [-0.1, 2.5] (zero).
  - **The replacement baseline matters.** For L01-FFN and for all FFNs together, mean replacement hurts more than zeroing, by 7.3 pp [5.0, 9.3] and 5.9 pp [3.0, 9.1]; for the heads the two agree. A zeroed attention branch keeps its out_proj bias, while a zeroed FFN loses its bias, and the joint removals create states the model never saw. These numbers therefore measure how much the trained network depends on each component under these interventions. They do not measure how much motor-imagery information a component holds, and they do not show that attention is unnecessary: all heads together still cost about 4 pp.
  - **The first second: a strong dependence, the same at both sites.** Replacing the first second (0-1 s after the T1/T2 annotation onset) with its training mean cuts left/right restricted BA by 22.3 pp [17.7, 27.1] at the embedding and by 23.0 pp [17.2, 28.8] at the input. Replacing any later second costs 0.6-4.6 pp. Both predeclared contrasts confirm this: patch 0 minus the later patches is +20.3 pp [15.4, 25.6] at the embedding and +19.8 pp [13.6, 26.0] at the input (both p < 0.0001, BH q < 0.0001). The dependence is not specific to left/right. Fists/feet restricted BA falls by 21.2-21.7 pp too, and four-class BA falls to 27% because nearly every trial is then called both feet (85% of predictions at the embedding).
  - **Frontal electrodes: a modest effect on left vs right, a large one on telling the two task families apart.** Replacing F7/FT7/F8/FT8 lowers left/right restricted BA by 3.8 pp [1.7, 6.0] at the embedding and 2.2 pp [-0.3, 4.5] at the input.
    - *Predeclared contrast, frontal minus central:* +3.5 pp [1.4, 5.5] at the embedding (p = 0.006, q = 0.008), but only +0.9 pp [-1.5, 3.1] at the input (p = 0.51).
    - *Secondary, frontal minus the mean of the 8 random sets:* +3.2 pp [1.2, 5.3] at the embedding and +1.2 pp [-0.9, 3.3] at the input.

    So the frontal effect on left vs right is supported at one site only. The null result at the input is not evidence that there is no effect. A post hoc, descriptive look at the confusion matrices shows where most of the frontal effect goes. With these four electrodes replaced, 62% (embedding) and 53% (input) of left/right trials are predicted as a fists/feet class. That compares with 28% intact, 29% for the random sets and 28-33% for the central set. The two families come from separate runs: the left/right targets appear on the left or right of the screen, the fists/feet targets at the top or bottom. The central electrodes C3/CP3/C4/CP4 matter more for fists vs feet (2.4 pp [0.6, 4.4] and 4.0 pp [0.5, 7.8]) than for left vs right.
  - **What this says about the cue, and what it does not.** At both sites the model depends heavily on the first second. The lateral frontal electrodes mainly carry what separates the two cue families; that last point is a post hoc finding. A cue-associated signal would produce this pattern: horizontal eye movements toward a left or right target, for example, show up at F7/F8. But it fits equally well with visual evoked responses, other run-level differences between the families, or genuine early movement-related activity. Neither site removes an electrode's signal completely: the preprocessing's average reference spreads frontal potentials into every channel, and the embedding mixes neighbouring positions. So no EOG claim is made; direct ocular recordings or a cue-decoupled dataset would be needed. The teammate's patching (epoch 36) put 79% of the left/right transfer in the first second. Removal agrees on the first second. For the frontal electrodes, transfer and necessity come out at different sizes, because they answer different questions.
  - **Status.** One checkpoint, validation only, exploratory. No held-out test intervention has been run. A confirmation should follow a protocol that both teammates freeze before the test split is used.

Caveats
  - Exploratory validation analysis of one checkpoint; p/q values are not confirmatory and non-significance is not equivalence.
  - Zero and mean replacement are both off-distribution interventions, and joint (network-wide) removals more so. Zeroed attention
    branches keep their out_proj bias, while zeroed FFNs lose theirs. Neither is a complete block bypass.
  - Embedding-site masks cannot remove information completely: GroupNorm and the 19 x 7 positional convolution have already mixed
    neighbouring positions into E. Input-site masks are recomputed by the embedding, and the preprocessing (average reference,
    filtering) has already mixed channels, so neither isolates eye activity or a brain region.
  - A first-second or frontal effect would fit a cue-associated signal, but it would not distinguish visual-evoked, ocular, other
    correlated or genuine movement-related activity. Removal (necessity) and patching transfer answer different questions.

Runtime and memory
  compute 80 s summed over 60 conditions; peak GPU allocated 677 MiB
  (reserved 822 MiB); peak RAM (RSS) 3157 MiB; training means 7 s
  (cached); EDF verification 3 s. This session: notebook 25 s, 0 conditions run, 60 resumed.

Reproduce (repository root, conda env `ml`)
  conda activate ml
  This run's settings: DIAG_MODE=validation
  Pilot      : DIAG_MODE=pilot jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb --output-dir CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/pilot --output 07_executed_pilot.ipynb
  Validation : DIAG_MODE=validation jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb
  Options    : DIAG_BATCH_SIZE (default 32), DIAG_DEVICE, DIAG_CONDITIONS=all|pilot|ID,ID,...
  Re-running resumes from chunks/; a different checkpoint, data, means, channel map, condition definitions or code stops the notebook.
  Review ZIP : zip -r final_diagnostics_review.zip notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/validation \
                 CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/means/train_means.json -x '*/chunks/*'

Files
  ffn_network_ablation_summary.csv   one row per A condition (32): replaced sites, sizes, pooled and subject-mean BA drop (+CI, p, q),
                                     restricted pair BA, margins, recalls, F1, kappa, prediction changes, runtime
  cue_ablation_summary.csv           one row per B condition (28): mask channels / patches / site, the same metrics (no p-values)
  paired_contrasts.csv               all-FFN vs all-heads, per-layer FFN vs ST-ALL (notebook 05), zero vs mean; B primary (p, BH q)
                                     and secondary contrasts
  subject_effects.csv, class_effects.csv, confusion_matrices.csv, baseline_metrics.csv
  cross_family_errors.csv            post hoc, descriptive: % of each task family's trials predicted in the other family
  logits.npz                         intact [trial, class] and logits [condition, trial, class]; IDs, labels, subjects, order inside
  manifest.csv, condition_manifest.csv, channel_map.csv, random_control_sets.csv, edf_alignment_check.csv, run_config.json,
  validation_checks.json, figures/*.png, chunks/ (resumable per-condition logits; not needed once logits.npz exists)
  ../means/train_means.npz (+ .json)   clean training means of x, E and the 12 FFN contributions (float64)

Not done (by design): held-out test interventions (wait for a frozen confirmation protocol agreed by both teammates),
cross-class patching (teammate), retraining, re-running earlier sweeps, EOG/ICA, frequency-band sweeps, further masks.
