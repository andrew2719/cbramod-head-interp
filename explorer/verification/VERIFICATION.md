# Explorer verification

Written by `python explorer/verify_explorer.py --pages` (what GitHub Pages serves: the tracked files, copied to a temporary
folder), `python explorer/verify_explorer.py` (local presentation build) and `--share` (offline bundle). Each version is served
with `python -m http.server` on 127.0.0.1 and `index.html` is opened in headless Firefox (WebDriver BiDi). Data-integrity checks
run in Python against `results/`, the saved logits and the EEG LMDB; the in-browser checks (`EX.verify.run()`) resolve every
registered condition, selector and rendered number on the page itself.

## GitHub Pages version (the files Git tracks; tables read from `results/`): all checks passed

Run 2026-12-06T22:16:56+00:00 to 2026-12-06T22:18:14+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (5 of 5 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS GitHub Pages: .nojekyll at the root (files served as they are) and no generated copies or trial-level data published (core.js only)
- PASS every results/ file is in the study index with its SHA-256 and published under results/ (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (14 of 14 passed, 0.4 s)

- PASS registry: 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14492 of 14492)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)
- PASS Findings claim 1: both models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings claim 2: LaBraM depends more on attention (ablation larger; paired patching difference CI above 0)
- PASS Findings claim 3: CBraMod’s block-1 FFN transfers and restores more than LaBraM’s
- PASS Findings claim 4: LaBraM together − sum intervals exclude 0 (zero ablation, patching above; tracing below) (zero [0.71, 6.78], patching [0.179, 0.264])
- PASS Findings claim 5: first-second patches transfer most of the gap at every depth in both models (min 0.850)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 6 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 5 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too.
- PASS findings: 7 steps · Two models, four interventions, 14,492 measurements / Both models rely most on their feed-forward networks / But LaBraM-Base relies far more on attention / CBraMod funnels the class information through its first FFN / LaBraM’s attention works as a whole, not as two halves / In both models, the first second of the trial carries the difference / What this means

**Opened from disk (file://)**: PASS a plain clone opened from disk explains how to open it (python -m http.server or GitHub Pages) (Open this page through a web server. A page opened from disk cannot read the result tables)

**Screenshots** (tracked in Git): laptop 1440 x 900 and projector 1920 x 1080

- 01_zero (laptop): `#/zero?model=labram&target=ALL-HEADS-A` → [01_zero_laptop.jpg](screenshots/pages/01_zero_laptop.jpg)
- 02_mean (laptop): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_laptop.jpg](screenshots/pages/02_mean_laptop.jpg)
- 03_tracing (laptop): `#/tracing?model=labram&target=L01-FFN&alpha=3` → [03_tracing_laptop.jpg](screenshots/pages/03_tracing_laptop.jpg)
- 04_patching (laptop): `#/patching?model=labram&target=ALL-HEADS&direction=left_fist<-right_fist` → [04_patching_laptop.jpg](screenshots/pages/04_patching_laptop.jpg)
- 05_findings (laptop): `#/findings` → [05_findings_laptop.jpg](screenshots/pages/05_findings_laptop.jpg)
- 01_zero (projector): `#/zero?model=labram&target=ALL-HEADS-A` → [01_zero_projector.jpg](screenshots/pages/01_zero_projector.jpg)
- 02_mean (projector): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_projector.jpg](screenshots/pages/02_mean_projector.jpg)
- 03_tracing (projector): `#/tracing?model=labram&target=L01-FFN&alpha=3` → [03_tracing_projector.jpg](screenshots/pages/03_tracing_projector.jpg)
- 04_patching (projector): `#/patching?model=labram&target=ALL-HEADS&direction=left_fist<-right_fist` → [04_patching_projector.jpg](screenshots/pages/04_patching_projector.jpg)
- 05_findings (projector): `#/findings` → [05_findings_projector.jpg](screenshots/pages/05_findings_projector.jpg)

## Local presentation build (repository folder, with trial-level examples): all checks passed

Run 2026-12-06T22:14:02+00:00 to 2026-12-06T22:15:21+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (5 of 5 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS every results/ file is in the study index with its SHA-256 and script / raw copies identical (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement) (103 arrays, 0 differ)
- PASS sampled EEG payloads bit-identical to the LMDB validation trials through the loader transform (sample / 100, float32) (5 of 5)

**In the browser** (17 of 17 passed, 0.6 s)

- PASS registry: 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14492 of 14492)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level logits exist, have the recorded shape and are finite (3 targets of every condition set) (66 of 66)
- PASS control logits are NaN exactly for the unmatched pairs (main primary, LaBraM, all heads) (56 unmatched)
- PASS EEG of a preset trial: 64 x 4 x 200 float32 model input
- PASS preset trials: one correct and one incorrect in both models, as their selection rules state (S071R04-1, S071R04-15)
- PASS Findings claim 1: both models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings claim 2: LaBraM depends more on attention (ablation larger; paired patching difference CI above 0)
- PASS Findings claim 3: CBraMod’s block-1 FFN transfers and restores more than LaBraM’s
- PASS Findings claim 4: LaBraM together − sum intervals exclude 0 (zero ablation, patching above; tracing below) (zero [0.71, 6.78], patching [0.179, 0.264])
- PASS Findings claim 5: first-second patches transfer most of the gap at every depth in both models (min 0.850)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 6 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 5 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too.
- PASS findings: 7 steps · Two models, four interventions, 14,492 measurements / Both models rely most on their feed-forward networks / But LaBraM-Base relies far more on attention / CBraMod funnels the class information through its first FFN / LaBraM’s attention works as a whole, not as two halves / In both models, the first second of the trial carries the difference / What this means

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 7 charts)

**Screenshots**: 10 views and 5 presenter pages in `verification/screenshots/local/` (not tracked in Git: they show trial-level EEG and outputs).

## Offline bundle (`explorer/dist/cbramod-labram-explorer/`): all checks passed

Run 2026-12-06T22:15:28+00:00 to 2026-12-06T22:16:46+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (4 of 4 passed)

- PASS every file referenced by index.html exists at its relative path (stylesheet + scripts) (11 references)
- PASS every results/ file is in the study index with its SHA-256 and script / raw copies identical (301 files)
- PASS target conditions recounted from the CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (14 of 14 passed, 0.4 s)

- PASS registry: 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS registry: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status) (14492 of 14492)
- PASS every measured target has an architectural element, a network chip or a slice / variant control (all reachable)
- PASS headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement) (zero/ALL-HEADS-A: −5.0; zero/L05-S-H03: −0.5; mean/L12-HEADS-B: 0.0; mean/ALL-FFN: −32.1; tracing/ALL-HEADS: −265%; tracing/L02-FFN: 101%; tracing/L05-HEADS-B: 12%; tracing/L07-STATE: 100%; patching/ALL-HEADS-B: 14%; patching/D00-T1: 87%; patching/L05-H10/value: 10%)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS pairs without a matched control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)
- PASS Findings claim 1: both models lose more BA without FFNs than without heads (zero ablation)
- PASS Findings claim 2: LaBraM depends more on attention (ablation larger; paired patching difference CI above 0)
- PASS Findings claim 3: CBraMod’s block-1 FFN transfers and restores more than LaBraM’s
- PASS Findings claim 4: LaBraM together − sum intervals exclude 0 (zero ablation, patching above; tracing below) (zero [0.71, 6.78], patching [0.179, 0.264])
- PASS Findings claim 5: first-second patches transfer most of the gap at every depth in both models (min 0.850)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 6 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of block 1. / LaBraM-Base: only half of the heads (group A). Far less than all of them together.
- PASS mean: 3 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of block 1 by its average.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of block 1. / LaBraM-Base: the same part brings back little. / LaBraM-Base: restoring all heads brings back about a third. / CBraMod: restoring all heads alone makes it worse. / Restoring all FFNs brings back nearly everything.
- PASS patching: 5 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of block 1 moves almost everything. / Copy only the first second of the signal after block 6. / CBraMod: the first second carries the difference here too.
- PASS findings: 7 steps · Two models, four interventions, 14,492 measurements / Both models rely most on their feed-forward networks / But LaBraM-Base relies far more on attention / CBraMod funnels the class information through its first FFN / LaBraM’s attention works as a whole, not as two halves / In both models, the first second of the trial carries the difference / What this means

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 7 charts)

**Screenshots**: 10 views and 5 presenter pages in `verification/screenshots/share/` (not tracked in Git: same pages as the GitHub Pages version).
