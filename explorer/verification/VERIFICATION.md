# Explorer verification

Written by `python explorer/verify_explorer.py --pages` (what GitHub Pages serves: the tracked files, copied to a temporary
folder), `python explorer/verify_explorer.py` (local presentation build) and `--share` (offline bundle). Each version is served
with `python -m http.server` on 127.0.0.1 and `index.html` is opened in headless Firefox (WebDriver BiDi). Data-integrity checks
run in Python against `results/`, the saved logits and the EEG LMDB; the in-browser checks (`EX.verify.run()`) resolve every
registered condition, selector and rendered number on the page itself.

## GitHub Pages version (the files Git tracks; tables read from `results/`): all checks passed

Run 2026-12-06T23:55:31+00:00 to 2026-12-06T23:57:12+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (6 of 6 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS GitHub Pages: .nojekyll at the root (files served as they are) and no generated copies or trial-level data published (core.js only)
- PASS every results/ file is in the study index with its SHA-256 and published under results/ (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,855 = registry total (EEG 14,492 + GPT-2 363) (14492 + 363)
- PASS GPT-2 prompts in the study index match the notebook (120 pairs; first pair = its printed example; calibration as printed) (first pair: Emma / Luke, store / drink)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (20 of 20 passed, 0.6 s)

- PASS registry: 14,855 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416 + GPT-2 363), recounted from the sets (14855 / 7054 / 7022 / 416 / 363)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (14 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14855 of 14855)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%; zero/ALL-HEADS: −50.0; zero/ffn0: −84.2; patching/L5H5: 33.4%; patching/ffn0: 92.1%; patching/r8.pos13: 40.0%; patching/L8H10|pattern: −3.5%; patching/L10H7: −43.0%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)
- PASS Findings 1: both EEG models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings 2: attention dependence rises CBraMod < LaBraM < GPT-2 (share of above-chance accuracy lost); LaBraM > CBraMod in patching too (12.7%, 38.6%, 100.0%)
- PASS Findings 3: strongest single head CBraMod < LaBraM < GPT-2; GPT-2 has ≥ 10 heads above 5%, the EEG models ≤ 2 (L01-T-H03 2.0%, L05-H10 8.6%, L5H5 33.4%)
- PASS Findings 4: the first FFN moves > 90% in CBraMod and GPT-2, < 10% in LaBraM; CBraMod’s also restores more than LaBraM’s (96.7%, 92.1%, 6.7%)
- PASS Findings 5: LaBraM together − sum intervals exclude 0 (zero, patching above; tracing below); within each layer heads add up (|sum − together| < 5 points, 36 layers); LaBraM network-wide together ≫ summed (zero [0.71, 6.78]; max layer |sum − together| 3.89 points; LaBraM 60% vs 23%)
- PASS Findings 6: EEG first second > 50% at every depth; GPT-2 changed name ≈ 100% at the embedding, last token ≈ 100% after the last layer, all other tokens ≈ 0 (EEG min 0.850; GPT-2 other tokens max 0.057)
- PASS Findings 7: EEG heads value-driven (|pattern| < 1% of the gap, value ≈ whole head); GPT-2 L5H5 pattern-driven, L8H10 and L8H6 value-driven (EEG max |pattern| 0.21%; L5H5 pattern 33.4% value 0.0%; L8H10 pattern −3.5% value 31.0%; L8H6 pattern 0.8% value 28.9%)
- PASS GPT-2 prompts: 120 distinct pairs regenerated as in the notebook (first: Emma / Luke, store / drink); base and source differ only at token 9 (120 pairs)
- PASS GPT-2 zero ablation: all heads → exactly 50% and a zero logit gap (the two prompts become identical at the last token) (accuracy 0.500000, gap 0.000000)
- PASS GPT-2 residual positions 0–8 (before the changed name) move exactly 0 at every depth, as causal attention requires (117 conditions, max |effect| 0)
- PASS Findings numbers agree with results/gpt2/comparison_three_way.csv (above-chance shares lost, strongest single head per model) (shares 13% / 39% / 100%)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 8 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together. / GPT-2 (language reference): without its heads it is exactly at chance, 50%. / GPT-2: only its first FFN. Accuracy falls below chance.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 9 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too. / GPT-2: one head (L5H5) alone moves a third of the gap. / GPT-2 L5H5: copying only where it looks reproduces all of it. / GPT-2: the difference sits on the changed name in early layers… / …and later on the last token, the only place it can answer from.
- PASS findings: 9 steps · Two EEG models and a language-model reference: 14,855 measured conditions / Both EEG models rely most on their feed-forward networks / Dependence on attention rises from CBraMod to LaBraM-Base to GPT-2 / No single EEG head matters much; GPT-2 has a sparse circuit of strong heads / Layer by layer: CBraMod and GPT-2 lean on their first FFN, LaBraM spreads the work / Within a layer heads add up; across the network LaBraM’s heads work as a whole / EEG models keep the difference where it entered; GPT-2 moves it to the last token / EEG heads pass on what they read; GPT-2 has heads of both kinds / What this means

**Opened from disk (file://)**: PASS a plain clone opened from disk explains how to open it (python -m http.server or GitHub Pages) (Open this page through a web server. A page opened from disk cannot read the result tables)

**Screenshots** (tracked in Git): laptop 1440 x 900 and projector 1920 x 1080

- 01_zero (laptop): `#/zero?model=labram&target=ALL-HEADS-A` → [01_zero_laptop.jpg](screenshots/pages/01_zero_laptop.jpg)
- 02_mean (laptop): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_laptop.jpg](screenshots/pages/02_mean_laptop.jpg)
- 03_tracing (laptop): `#/tracing?model=labram&target=L01-FFN&alpha=3` → [03_tracing_laptop.jpg](screenshots/pages/03_tracing_laptop.jpg)
- 04_patching (laptop): `#/patching?model=labram&target=ALL-HEADS&direction=left_fist<-right_fist` → [04_patching_laptop.jpg](screenshots/pages/04_patching_laptop.jpg)
- 05_findings (laptop): `#/findings` → [05_findings_laptop.jpg](screenshots/pages/05_findings_laptop.jpg)
- 06_gpt2_zero (laptop): `#/zero?model=gpt2&target=ALL-HEADS` → [06_gpt2_zero_laptop.jpg](screenshots/pages/06_gpt2_zero_laptop.jpg)
- 07_gpt2_residual (laptop): `#/patching?model=gpt2&target=r8.pos13` → [07_gpt2_residual_laptop.jpg](screenshots/pages/07_gpt2_residual_laptop.jpg)
- 01_zero (projector): `#/zero?model=labram&target=ALL-HEADS-A` → [01_zero_projector.jpg](screenshots/pages/01_zero_projector.jpg)
- 02_mean (projector): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_projector.jpg](screenshots/pages/02_mean_projector.jpg)
- 03_tracing (projector): `#/tracing?model=labram&target=L01-FFN&alpha=3` → [03_tracing_projector.jpg](screenshots/pages/03_tracing_projector.jpg)
- 04_patching (projector): `#/patching?model=labram&target=ALL-HEADS&direction=left_fist<-right_fist` → [04_patching_projector.jpg](screenshots/pages/04_patching_projector.jpg)
- 05_findings (projector): `#/findings` → [05_findings_projector.jpg](screenshots/pages/05_findings_projector.jpg)
- 06_gpt2_zero (projector): `#/zero?model=gpt2&target=ALL-HEADS` → [06_gpt2_zero_projector.jpg](screenshots/pages/06_gpt2_zero_projector.jpg)
- 07_gpt2_residual (projector): `#/patching?model=gpt2&target=r8.pos13` → [07_gpt2_residual_projector.jpg](screenshots/pages/07_gpt2_residual_projector.jpg)

## Local presentation build (repository folder, with trial-level examples): all checks passed

Run 2026-12-06T23:57:21+00:00 to 2026-12-06T23:59:03+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (6 of 6 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS every results/ file is in the study index with its SHA-256 and script / raw copies identical (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,855 = registry total (EEG 14,492 + GPT-2 363) (14492 + 363)
- PASS GPT-2 prompts in the study index match the notebook (120 pairs; first pair = its printed example; calibration as printed) (first pair: Emma / Luke, store / drink)
- PASS sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement) (103 arrays, 0 differ)
- PASS sampled EEG payloads bit-identical to the LMDB validation trials through the loader transform (sample / 100, float32) (5 of 5)

**In the browser** (23 of 23 passed, 1.0 s)

- PASS registry: 14,855 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416 + GPT-2 363), recounted from the sets (14855 / 7054 / 7022 / 416 / 363)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (14 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14855 of 14855)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%; zero/ALL-HEADS: −50.0; zero/ffn0: −84.2; patching/L5H5: 33.4%; patching/ffn0: 92.1%; patching/r8.pos13: 40.0%; patching/L8H10|pattern: −3.5%; patching/L10H7: −43.0%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level logits exist, have the recorded shape and are finite (3 targets of every condition set) (66 of 66)
- PASS control logits are NaN exactly for the unmatched pairs (main primary, LaBraM, all heads) (56 unmatched)
- PASS EEG of a preset trial: 64 x 4 x 200 float32 model input
- PASS preset trials: one correct and one incorrect in both models, as their selection rules state (S071R04-1, S071R04-15)
- PASS Findings 1: both EEG models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings 2: attention dependence rises CBraMod < LaBraM < GPT-2 (share of above-chance accuracy lost); LaBraM > CBraMod in patching too (12.7%, 38.6%, 100.0%)
- PASS Findings 3: strongest single head CBraMod < LaBraM < GPT-2; GPT-2 has ≥ 10 heads above 5%, the EEG models ≤ 2 (L01-T-H03 2.0%, L05-H10 8.6%, L5H5 33.4%)
- PASS Findings 4: the first FFN moves > 90% in CBraMod and GPT-2, < 10% in LaBraM; CBraMod’s also restores more than LaBraM’s (96.7%, 92.1%, 6.7%)
- PASS Findings 5: LaBraM together − sum intervals exclude 0 (zero, patching above; tracing below); within each layer heads add up (|sum − together| < 5 points, 36 layers); LaBraM network-wide together ≫ summed (zero [0.71, 6.78]; max layer |sum − together| 3.89 points; LaBraM 60% vs 23%)
- PASS Findings 6: EEG first second > 50% at every depth; GPT-2 changed name ≈ 100% at the embedding, last token ≈ 100% after the last layer, all other tokens ≈ 0 (EEG min 0.850; GPT-2 other tokens max 0.057)
- PASS Findings 7: EEG heads value-driven (|pattern| < 1% of the gap, value ≈ whole head); GPT-2 L5H5 pattern-driven, L8H10 and L8H6 value-driven (EEG max |pattern| 0.21%; L5H5 pattern 33.4% value 0.0%; L8H10 pattern −3.5% value 31.0%; L8H6 pattern 0.8% value 28.9%)
- PASS GPT-2 prompts: 120 distinct pairs regenerated as in the notebook (first: Emma / Luke, store / drink); base and source differ only at token 9 (120 pairs)
- PASS GPT-2 zero ablation: all heads → exactly 50% and a zero logit gap (the two prompts become identical at the last token) (accuracy 0.500000, gap 0.000000)
- PASS GPT-2 residual positions 0–8 (before the changed name) move exactly 0 at every depth, as causal attention requires (117 conditions, max |effect| 0)
- PASS Findings numbers agree with results/gpt2/comparison_three_way.csv (above-chance shares lost, strongest single head per model) (shares 13% / 39% / 100%)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 8 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together. / GPT-2 (language reference): without its heads it is exactly at chance, 50%. / GPT-2: only its first FFN. Accuracy falls below chance.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 9 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too. / GPT-2: one head (L5H5) alone moves a third of the gap. / GPT-2 L5H5: copying only where it looks reproduces all of it. / GPT-2: the difference sits on the changed name in early layers… / …and later on the last token, the only place it can answer from.
- PASS findings: 9 steps · Two EEG models and a language-model reference: 14,855 measured conditions / Both EEG models rely most on their feed-forward networks / Dependence on attention rises from CBraMod to LaBraM-Base to GPT-2 / No single EEG head matters much; GPT-2 has a sparse circuit of strong heads / Layer by layer: CBraMod and GPT-2 lean on their first FFN, LaBraM spreads the work / Within a layer heads add up; across the network LaBraM’s heads work as a whole / EEG models keep the difference where it entered; GPT-2 moves it to the last token / EEG heads pass on what they read; GPT-2 has heads of both kinds / What this means

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 15 charts)

**Screenshots**: 14 views and 5 presenter pages in `verification/screenshots/local/` (not tracked in Git: they show trial-level EEG and outputs).

## Offline bundle (`explorer/dist/cbramod-labram-explorer/`): all checks passed

Run 2026-12-06T23:59:11+00:00 to 2026-12-07T00:00:51+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (5 of 5 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS every results/ file is in the study index with its SHA-256 and script / raw copies identical (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,855 = registry total (EEG 14,492 + GPT-2 363) (14492 + 363)
- PASS GPT-2 prompts in the study index match the notebook (120 pairs; first pair = its printed example; calibration as printed) (first pair: Emma / Luke, store / drink)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (20 of 20 passed, 0.5 s)

- PASS registry: 14,855 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416 + GPT-2 363), recounted from the sets (14855 / 7054 / 7022 / 416 / 363)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (14 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14855 of 14855)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%; zero/ALL-HEADS: −50.0; zero/ffn0: −84.2; patching/L5H5: 33.4%; patching/ffn0: 92.1%; patching/r8.pos13: 40.0%; patching/L8H10|pattern: −3.5%; patching/L10H7: −43.0%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)
- PASS Findings 1: both EEG models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings 2: attention dependence rises CBraMod < LaBraM < GPT-2 (share of above-chance accuracy lost); LaBraM > CBraMod in patching too (12.7%, 38.6%, 100.0%)
- PASS Findings 3: strongest single head CBraMod < LaBraM < GPT-2; GPT-2 has ≥ 10 heads above 5%, the EEG models ≤ 2 (L01-T-H03 2.0%, L05-H10 8.6%, L5H5 33.4%)
- PASS Findings 4: the first FFN moves > 90% in CBraMod and GPT-2, < 10% in LaBraM; CBraMod’s also restores more than LaBraM’s (96.7%, 92.1%, 6.7%)
- PASS Findings 5: LaBraM together − sum intervals exclude 0 (zero, patching above; tracing below); within each layer heads add up (|sum − together| < 5 points, 36 layers); LaBraM network-wide together ≫ summed (zero [0.71, 6.78]; max layer |sum − together| 3.89 points; LaBraM 60% vs 23%)
- PASS Findings 6: EEG first second > 50% at every depth; GPT-2 changed name ≈ 100% at the embedding, last token ≈ 100% after the last layer, all other tokens ≈ 0 (EEG min 0.850; GPT-2 other tokens max 0.057)
- PASS Findings 7: EEG heads value-driven (|pattern| < 1% of the gap, value ≈ whole head); GPT-2 L5H5 pattern-driven, L8H10 and L8H6 value-driven (EEG max |pattern| 0.21%; L5H5 pattern 33.4% value 0.0%; L8H10 pattern −3.5% value 31.0%; L8H6 pattern 0.8% value 28.9%)
- PASS GPT-2 prompts: 120 distinct pairs regenerated as in the notebook (first: Emma / Luke, store / drink); base and source differ only at token 9 (120 pairs)
- PASS GPT-2 zero ablation: all heads → exactly 50% and a zero logit gap (the two prompts become identical at the last token) (accuracy 0.500000, gap 0.000000)
- PASS GPT-2 residual positions 0–8 (before the changed name) move exactly 0 at every depth, as causal attention requires (117 conditions, max |effect| 0)
- PASS Findings numbers agree with results/gpt2/comparison_three_way.csv (above-chance shares lost, strongest single head per model) (shares 13% / 39% / 100%)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 8 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together. / GPT-2 (language reference): without its heads it is exactly at chance, 50%. / GPT-2: only its first FFN. Accuracy falls below chance.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 9 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too. / GPT-2: one head (L5H5) alone moves a third of the gap. / GPT-2 L5H5: copying only where it looks reproduces all of it. / GPT-2: the difference sits on the changed name in early layers… / …and later on the last token, the only place it can answer from.
- PASS findings: 9 steps · Two EEG models and a language-model reference: 14,855 measured conditions / Both EEG models rely most on their feed-forward networks / Dependence on attention rises from CBraMod to LaBraM-Base to GPT-2 / No single EEG head matters much; GPT-2 has a sparse circuit of strong heads / Layer by layer: CBraMod and GPT-2 lean on their first FFN, LaBraM spreads the work / Within a layer heads add up; across the network LaBraM’s heads work as a whole / EEG models keep the difference where it entered; GPT-2 moves it to the last token / EEG heads pass on what they read; GPT-2 has heads of both kinds / What this means

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 15 charts)

**Screenshots**: 14 views and 5 presenter pages in `verification/screenshots/share/` (not tracked in Git: same pages as the GitHub Pages version).
