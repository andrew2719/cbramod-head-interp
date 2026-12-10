# Explorer verification

Written by `python explorer/verify_explorer.py --pages` (what GitHub Pages serves: the tracked files, copied to a temporary
folder), `python explorer/verify_explorer.py` (local presentation build) and `--share` (offline bundle). Each version is served
with `python -m http.server` on 127.0.0.1 and the explorer (`explorer/index.html`) is opened in headless Firefox (WebDriver BiDi),
together with the front page at the root (the animated summary poster), the project page (`project/index.html`) and the old
addresses that redirect. Data-integrity checks
run in Python against `results/`, the saved logits and the EEG LMDB; the in-browser checks (`EX.verify.run()`) resolve every
registered condition, selector and rendered number on the page itself.

## GitHub Pages version (the files Git tracks; tables read from `results/`): all checks passed

Run 2026-12-10T18:24:10+00:00 to 2026-12-10T18:25:35+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (10 of 10 passed)

- PASS every file the explorer page (explorer/index.html) references exists at its relative path (stylesheets, scripts, the project website) (16 references)
- PASS every file the front page (index.html at the root, the animated summary poster) references exists (its numbers, fonts, the explorer, the project page) (6 references)
- PASS every file the project page (project/index.html) references exists (its figures in project/images/, the explorer, the front page) (7 references)
- PASS the front page's numbers (poster/data.js) are what poster/build_data.py gives from the result files (poster/data.js)
- PASS GitHub Pages: .nojekyll at the root (files served as they are) and no generated copies or trial-level data published (core.js only)
- PASS every file of results/ and results_test/ is in the study index with its SHA-256 and published at its path (629 files (313 validation, 293 test, 12 comparison, 11 GPT-2 reference))
- PASS GPT-2 reference: every file of results/gpt2/ is indexed as split "reference" (and nothing else is), with the prompt pairs checked by the builder (11 files)
- PASS validation: target conditions recounted from the results/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS test: target conditions recounted from the results_test/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (25 of 25 passed, 1.3 s)

- PASS validation: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS validation: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS test: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS test: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS both splits share one design: identical targets, selected heads, residual targets and condition sets (builder) (8 checks)
- PASS validation: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS test: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS every patching target of the primary families has its 4-direction aggregate row on both splits (5144 of 5144)
- PASS every measured target is reachable (component selector, depth slider, residual or selected-head controls) and the selector round-trips (161 + 185 selector settings)
- PASS every selector setting (9 component kinds × layers × heads / groups) is measured by all four methods (none unmeasured)
- PASS headline numbers rendered for a stratified sample equal the recorded values (both splits, comparison, negative and >100% recovery, supplement, exploratory direction, same-class control, residual, selected-head, position, depth and diagnostics sections) (zero/validation/ALL-HEADS-A; zero/test/L05-S-H03; zero/comparison/ALL-FFN; mean/validation/L12-HEADS-B; mean/test/ALL-FFN; mean/comparison/L01-FFN; tracing/validation/ALL-HEADS; tracing/validation/L02-FFN; tracing/test/L05-HEADS-B; tracing/comparison/ALL-FFN; patching/validation/ALL-HEADS-B; patching/test/L01-FFN; patching/test/L07-H02; patching/comparison/ALL-HEADS; patching/validation/D00-T1 L05-H03/value L05-H10/E09; patching/test/D12-E36 L04-T-H04/pattern L10-T-H03/T2; tracing/test/5 7; mean/validation/input central)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS comparison rows (validation_vs_test/conditions.csv.gz) equal both splits’ summary tables (relative 1e-6; sample over every method and family) (9 of 9; 14,518 comparison rows)
- PASS findings F1-F8: 27 parts, every part meets its criterion on validation and reproduces on test (findings.csv) (27 parts, 8 findings)
- PASS input diagnostics: 28 conditions (14 position sets × raw input / embedding), each defined, channel order = the electrode order of the study (28 rows; 64 channels)
- PASS GPT-2 reference: the tables its page reads are indexed with their SHA-256 (split “reference” = results/gpt2/) (11 files)
- PASS GPT-2: 144 single heads, 24 blocks, 13 × 14 residual positions and 3 × 3 pattern / value rows, each once with a value; 5 zero-ablation rows; 10 summary rows (heads 144, blocks 24, resid 182, deep 9)
- PASS GPT-2 recorded values behave as they must: clean accuracy 100%; all heads zeroed = chance with a zero gap; tokens before the changed name move exactly 0 at every depth; the whole gap sits at the changed name at the embedding and at the last token after the last layer (all heads: 0.5000000149011612 / gap 0.0)
- PASS GPT-2 tables agree: the pattern / value heads are the three strongest single heads, with the same whole-head effect; the three-way table quotes the strongest head and the zero-ablation loss (L5H5, L8H10, L8H6; L5H5 0.334 (of 144))
- PASS GPT-2 prompt pairs: 120 distinct pairs regenerated with the notebook generator, first pair = the notebook’s printed example (builder) (When Emma and Luke went to the store, Emma gave a drink to)
- PASS GPT-2 page: every number in its text is the recorded value of its file, row and column, as formatted (93 numbers)
- PASS 12 directed class contrasts (4 primary, 8 exploratory), none with base = source
- PASS validation: pairs without a matched same-class control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS test: pairs without a matched same-class control are flagged (control measures use matched pairs only) (290 of 6126 pairs unmatched)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 7 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of layer 1. / LaBraM-Base: only head group A, in every layer. Far less than all heads together. / The held-out test split, run once with the same settings: the same picture.
- PASS mean: 4 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of layer 1 by its average. / Earlier diagnostic: averaging only the first second of the raw input.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of layer 1. / LaBraM-Base: the same component brings back little. / LaBraM-Base: restoring all heads brings back part of the damage. / Restoring all FFNs brings back more than all heads. / Check: restoring the whole residual stream at any depth brings everything back.
- PASS patching: 6 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of layer 1 moves almost everything. / Control: copy from a trial of the base’s own class instead. Almost nothing moves. / Copy only the first second of the residual stream, after layer 6. / A selected head: what it reads carries the difference, not where it looks.
- PASS findings: 10 steps · Eight predeclared findings, checked on validation and once on the held-out test split / Both models rely most on their feed-forward networks / LaBraM-Base depends more on attention than CBraMod / CBraMod funnels the class difference through its first FFN / LaBraM-Base’s heads act collectively / The first second of the trial carries the class difference / No single head matters much / Selected heads pass on what they read, not where they look / Restoring all FFNs recovers more than restoring all heads / What differs between the splits
- PASS gpt2: 7 steps · GPT-2 small on a language task: the same tools on a model with a known attention circuit / Without its attention heads, GPT-2 is at chance / The first MLP and the middle attention layers carry the difference / A few heads carry a large share each / The changed name moves to the last token / Where a head looks versus what it passes on / GPT-2 next to the two EEG models

**Website and old addresses** (10 of 10 passed)

- PASS the front page (the animated summary poster) opens at the root (no redirect), loads its numbers and draws all 7 panels, animated (Do EEG Transformers Have Circuits?; 7 panels, 1101 marks)
- PASS its "Interactive explorer" link opens the explorer (explorer/index.html), which draws its first page (/explorer/index.html#/zero?model=labram&target=ALL-HEADS · Zero ablation)
- PASS the explorer links back to the front page (/index.html)
- PASS its "Project page" link opens the project page (project/index.html) and every figure on it loads (/project/index.html · Do EEG Transformers Have Circuits?; 5 figures)
- PASS the project page's "Interactive explorer" link opens the explorer (→ /explorer/index.html#/zero?model=labram&target=ALL-HEADS)
- PASS an old explorer address at the root (/#/patching?model=cbramod&target=L01-FFN) redirects to the same route of the explorer (→ /explorer/index.html#/patching?model=cbramod&target=L01-FFN)
- PASS an old explorer address at the root (/index.html#/gpt2) redirects to the same route of the explorer (→ /explorer/index.html#/gpt2)
- PASS an old section link of the project page at the root (/#findings) redirects to the project page, keeping its anchor (→ /project/index.html#findings)
- PASS the project page's address (/project/#gpt2) opens it at its GPT-2 section, with every figure (/project/#gpt2)
- PASS the project page's "Summary poster" button leads back to the front page (→ /index.html)

**Opened from disk (file://)**: PASS a plain clone opened from disk explains how to open it (python -m http.server or GitHub Pages) (Open this page through a web server. A page opened from disk cannot read the result tables)

**Screenshots** (tracked in Git): laptop 1440 x 900 and projector 1920 x 1080

- 01_zero (laptop): `#/zero?model=labram&target=ALL-HEADS` → [01_zero_laptop.jpg](screenshots/pages/01_zero_laptop.jpg)
- 02_mean (laptop): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_laptop.jpg](screenshots/pages/02_mean_laptop.jpg)
- 03_tracing (laptop): `#/tracing?model=cbramod&target=L01-FFN&alpha=3` → [03_tracing_laptop.jpg](screenshots/pages/03_tracing_laptop.jpg)
- 04_patching (laptop): `#/patching?model=labram&target=ALL-HEADS` → [04_patching_laptop.jpg](screenshots/pages/04_patching_laptop.jpg)
- 05_findings (laptop): `#/findings?split=comparison` → [05_findings_laptop.jpg](screenshots/pages/05_findings_laptop.jpg)
- 06_zero_test (laptop): `#/zero?model=cbramod&target=L01-FFN&split=test` → [06_zero_test_laptop.jpg](screenshots/pages/06_zero_test_laptop.jpg)
- 07_patching_compare (laptop): `#/patching?model=cbramod&target=L01-FFN&split=comparison&direction=left_fist<-right_fist` → [07_patching_compare_laptop.jpg](screenshots/pages/07_patching_compare_laptop.jpg)
- 08_tracing_compare (laptop): `#/tracing?model=labram&target=ALL-HEADS&alpha=5&split=comparison` → [08_tracing_compare_laptop.jpg](screenshots/pages/08_tracing_compare_laptop.jpg)
- 09_gpt2 (laptop): `#/gpt2` → [09_gpt2_laptop.jpg](screenshots/pages/09_gpt2_laptop.jpg)
- 10_gpt2_heads (laptop): `#/gpt2?sec=heads` → [10_gpt2_heads_laptop.jpg](screenshots/pages/10_gpt2_heads_laptop.jpg)
- 01_zero (projector): `#/zero?model=labram&target=ALL-HEADS` → [01_zero_projector.jpg](screenshots/pages/01_zero_projector.jpg)
- 02_mean (projector): `#/mean?model=cbramod&target=L01-FFN` → [02_mean_projector.jpg](screenshots/pages/02_mean_projector.jpg)
- 03_tracing (projector): `#/tracing?model=cbramod&target=L01-FFN&alpha=3` → [03_tracing_projector.jpg](screenshots/pages/03_tracing_projector.jpg)
- 04_patching (projector): `#/patching?model=labram&target=ALL-HEADS` → [04_patching_projector.jpg](screenshots/pages/04_patching_projector.jpg)
- 05_findings (projector): `#/findings?split=comparison` → [05_findings_projector.jpg](screenshots/pages/05_findings_projector.jpg)
- 06_zero_test (projector): `#/zero?model=cbramod&target=L01-FFN&split=test` → [06_zero_test_projector.jpg](screenshots/pages/06_zero_test_projector.jpg)
- 07_patching_compare (projector): `#/patching?model=cbramod&target=L01-FFN&split=comparison&direction=left_fist<-right_fist` → [07_patching_compare_projector.jpg](screenshots/pages/07_patching_compare_projector.jpg)
- 08_tracing_compare (projector): `#/tracing?model=labram&target=ALL-HEADS&alpha=5&split=comparison` → [08_tracing_compare_projector.jpg](screenshots/pages/08_tracing_compare_projector.jpg)
- 09_gpt2 (projector): `#/gpt2` → [09_gpt2_projector.jpg](screenshots/pages/09_gpt2_projector.jpg)
- 10_gpt2_heads (projector): `#/gpt2?sec=heads` → [10_gpt2_heads_projector.jpg](screenshots/pages/10_gpt2_heads_projector.jpg)

## Local presentation build (repository folder, with trial-level examples): all checks passed

Run 2026-12-10T18:25:45+00:00 to 2026-12-10T18:27:11+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (11 of 11 passed)

- PASS every file the explorer page (explorer/index.html) references exists at its relative path (stylesheets, scripts, the project website) (16 references)
- PASS every file the front page (index.html at the root, the animated summary poster) references exists (its numbers, fonts, the explorer, the project page) (6 references)
- PASS every file the project page (project/index.html) references exists (its figures in project/images/, the explorer, the front page) (7 references)
- PASS the front page's numbers (poster/data.js) are what poster/build_data.py gives from the result files (poster/data.js)
- PASS every file of results/ and results_test/ is in the study index with its SHA-256 and script / raw copies identical (629 files (313 validation, 293 test, 12 comparison, 11 GPT-2 reference))
- PASS GPT-2 reference: every file of results/gpt2/ is indexed as split "reference" (and nothing else is), with the prompt pairs checked by the builder (11 files)
- PASS validation: target conditions recounted from the results/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS test: target conditions recounted from the results_test/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS validation: sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement) (75 arrays, 0 differ)
- PASS test: sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement) (75 arrays, 0 differ)
- PASS sampled EEG payloads (both splits) bit-identical to the LMDB trials through the loader transform (sample / 100, float32) (8 of 8)

**In the browser** (30 of 30 passed, 1.4 s)

- PASS validation: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS validation: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS test: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS test: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS both splits share one design: identical targets, selected heads, residual targets and condition sets (builder) (8 checks)
- PASS validation: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS test: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS every patching target of the primary families has its 4-direction aggregate row on both splits (5144 of 5144)
- PASS every measured target is reachable (component selector, depth slider, residual or selected-head controls) and the selector round-trips (161 + 185 selector settings)
- PASS every selector setting (9 component kinds × layers × heads / groups) is measured by all four methods (none unmeasured)
- PASS headline numbers rendered for a stratified sample equal the recorded values (both splits, comparison, negative and >100% recovery, supplement, exploratory direction, same-class control, residual, selected-head, position, depth and diagnostics sections) (zero/validation/ALL-HEADS-A; zero/test/L05-S-H03; zero/comparison/ALL-FFN; mean/validation/L12-HEADS-B; mean/test/ALL-FFN; mean/comparison/L01-FFN; tracing/validation/ALL-HEADS; tracing/validation/L02-FFN; tracing/test/L05-HEADS-B; tracing/comparison/ALL-FFN; patching/validation/ALL-HEADS-B; patching/test/L01-FFN; patching/test/L07-H02; patching/comparison/ALL-HEADS; patching/validation/D00-T1 L05-H03/value L05-H10/E09; patching/test/D12-E36 L04-T-H04/pattern L10-T-H03/T2; tracing/test/5 7; mean/validation/input central)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS comparison rows (validation_vs_test/conditions.csv.gz) equal both splits’ summary tables (relative 1e-6; sample over every method and family) (9 of 9; 14,518 comparison rows)
- PASS findings F1-F8: 27 parts, every part meets its criterion on validation and reproduces on test (findings.csv) (27 parts, 8 findings)
- PASS input diagnostics: 28 conditions (14 position sets × raw input / embedding), each defined, channel order = the electrode order of the study (28 rows; 64 channels)
- PASS GPT-2 reference: the tables its page reads are indexed with their SHA-256 (split “reference” = results/gpt2/) (11 files)
- PASS GPT-2: 144 single heads, 24 blocks, 13 × 14 residual positions and 3 × 3 pattern / value rows, each once with a value; 5 zero-ablation rows; 10 summary rows (heads 144, blocks 24, resid 182, deep 9)
- PASS GPT-2 recorded values behave as they must: clean accuracy 100%; all heads zeroed = chance with a zero gap; tokens before the changed name move exactly 0 at every depth; the whole gap sits at the changed name at the embedding and at the last token after the last layer (all heads: 0.5000000149011612 / gap 0.0)
- PASS GPT-2 tables agree: the pattern / value heads are the three strongest single heads, with the same whole-head effect; the three-way table quotes the strongest head and the zero-ablation loss (L5H5, L8H10, L8H6; L5H5 0.334 (of 144))
- PASS GPT-2 prompt pairs: 120 distinct pairs regenerated with the notebook generator, first pair = the notebook’s printed example (builder) (When Emma and Luke went to the store, Emma gave a drink to)
- PASS GPT-2 page: every number in its text is the recorded value of its file, row and column, as formatted (93 numbers)
- PASS 12 directed class contrasts (4 primary, 8 exploratory), none with base = source
- PASS validation: pairs without a matched same-class control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS test: pairs without a matched same-class control are flagged (control measures use matched pairs only) (290 of 6126 pairs unmatched)
- PASS test: trial-level logits exist, have the recorded shape and are finite (2 targets of every condition set) (44 of 44)
- PASS test: preset example trials are correct / incorrect in both models, as their selection rules state (S090R04-3, S090R04-21)
- PASS test: EEG of a preset trial is the 64 × 4 × 200 float32 model input
- PASS validation: trial-level logits exist, have the recorded shape and are finite (2 targets of every condition set) (44 of 44)
- PASS validation: preset example trials are correct / incorrect in both models, as their selection rules state (S071R04-1, S071R04-15)
- PASS validation: EEG of a preset trial is the 64 × 4 × 200 float32 model input

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 7 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of layer 1. / LaBraM-Base: only head group A, in every layer. Far less than all heads together. / The held-out test split, run once with the same settings: the same picture.
- PASS mean: 4 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of layer 1 by its average. / Earlier diagnostic: averaging only the first second of the raw input.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of layer 1. / LaBraM-Base: the same component brings back little. / LaBraM-Base: restoring all heads brings back part of the damage. / Restoring all FFNs brings back more than all heads. / Check: restoring the whole residual stream at any depth brings everything back.
- PASS patching: 6 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of layer 1 moves almost everything. / Control: copy from a trial of the base’s own class instead. Almost nothing moves. / Copy only the first second of the residual stream, after layer 6. / A selected head: what it reads carries the difference, not where it looks.
- PASS findings: 10 steps · Eight predeclared findings, checked on validation and once on the held-out test split / Both models rely most on their feed-forward networks / LaBraM-Base depends more on attention than CBraMod / CBraMod funnels the class difference through its first FFN / LaBraM-Base’s heads act collectively / The first second of the trial carries the class difference / No single head matters much / Selected heads pass on what they read, not where they look / Restoring all FFNs recovers more than restoring all heads / What differs between the splits
- PASS gpt2: 7 steps · GPT-2 small on a language task: the same tools on a model with a known attention circuit / Without its attention heads, GPT-2 is at chance / The first MLP and the middle attention layers carry the difference / A few heads carry a large share each / The changed name moves to the last token / Where a head looks versus what it passes on / GPT-2 next to the two EEG models

**Website and old addresses** (10 of 10 passed)

- PASS the front page (the animated summary poster) opens at the root (no redirect), loads its numbers and draws all 7 panels, animated (Do EEG Transformers Have Circuits?; 7 panels, 1101 marks)
- PASS its "Interactive explorer" link opens the explorer (explorer/index.html), which draws its first page (/explorer/index.html#/zero?model=labram&target=ALL-HEADS · Zero ablation)
- PASS the explorer links back to the front page (/index.html)
- PASS its "Project page" link opens the project page (project/index.html) and every figure on it loads (/project/index.html · Do EEG Transformers Have Circuits?; 5 figures)
- PASS the project page's "Interactive explorer" link opens the explorer (→ /explorer/index.html#/zero?model=labram&target=ALL-HEADS)
- PASS an old explorer address at the root (/#/patching?model=cbramod&target=L01-FFN) redirects to the same route of the explorer (→ /explorer/index.html#/patching?model=cbramod&target=L01-FFN)
- PASS an old explorer address at the root (/index.html#/gpt2) redirects to the same route of the explorer (→ /explorer/index.html#/gpt2)
- PASS an old section link of the project page at the root (/#findings) redirects to the project page, keeping its anchor (→ /project/index.html#findings)
- PASS the project page's address (/project/#gpt2) opens it at its GPT-2 section, with every figure (/project/#gpt2)
- PASS the project page's "Summary poster" button leads back to the front page (→ /index.html)

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 10 charts)

**Screenshots**: 20 views and 6 presenter pages in `verification/screenshots/local/` (not tracked in Git: they show trial-level EEG and outputs).

## Offline bundle (`explorer/dist/cbramod-labram-explorer/`): all checks passed

Run 2026-12-10T18:27:19+00:00 to 2026-12-10T18:28:45+00:00 (UTC). Console errors: 0; warnings: 0.

**Data integrity** (9 of 9 passed)

- PASS every file the explorer page (explorer/index.html) references exists at its relative path (stylesheets, scripts, the project website) (16 references)
- PASS every file the front page (index.html at the root, the animated summary poster) references exists (its numbers, fonts, the explorer, the project page) (6 references)
- PASS every file the project page (project/index.html) references exists (its figures in project/images/, the explorer, the front page) (7 references)
- PASS the front page's numbers (poster/data.js) are what poster/build_data.py gives from the result files (poster/data.js)
- PASS every file of results/ and results_test/ is in the study index with its SHA-256 and script / raw copies identical (629 files (313 validation, 293 test, 12 comparison, 11 GPT-2 reference))
- PASS GPT-2 reference: every file of results/gpt2/ is indexed as split "reference" (and nothing else is), with the prompt pairs checked by the builder (11 files)
- PASS validation: target conditions recounted from the results/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS test: target conditions recounted from the results_test/ CSVs (independent of the builder) = 14,492 = registry total (14492)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle) (aggregate only)

**In the browser** (25 of 25 passed, 1.4 s)

- PASS validation: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS validation: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS test: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets (14492 / 7054 / 7022 / 416)
- PASS test: builder reconciliation with condition_counts.csv and every coverage table (11 checks)
- PASS both splits share one design: identical targets, selected heads, residual targets and condition sets (builder) (8 checks)
- PASS validation: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS test: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status) (14492 of 14492)
- PASS every patching target of the primary families has its 4-direction aggregate row on both splits (5144 of 5144)
- PASS every measured target is reachable (component selector, depth slider, residual or selected-head controls) and the selector round-trips (161 + 185 selector settings)
- PASS every selector setting (9 component kinds × layers × heads / groups) is measured by all four methods (none unmeasured)
- PASS headline numbers rendered for a stratified sample equal the recorded values (both splits, comparison, negative and >100% recovery, supplement, exploratory direction, same-class control, residual, selected-head, position, depth and diagnostics sections) (zero/validation/ALL-HEADS-A; zero/test/L05-S-H03; zero/comparison/ALL-FFN; mean/validation/L12-HEADS-B; mean/test/ALL-FFN; mean/comparison/L01-FFN; tracing/validation/ALL-HEADS; tracing/validation/L02-FFN; tracing/test/L05-HEADS-B; tracing/comparison/ALL-FFN; patching/validation/ALL-HEADS-B; patching/test/L01-FFN; patching/test/L07-H02; patching/comparison/ALL-HEADS; patching/validation/D00-T1 L05-H03/value L05-H10/E09; patching/test/D12-E36 L04-T-H04/pattern L10-T-H03/T2; tracing/test/5 7; mean/validation/input central)
- PASS negative and >100% tracing recoveries are kept as recorded (never clipped) (CBraMod ALL-HEADS α 3: −265.4%; L02-FFN: 100.81%)
- PASS comparison rows (validation_vs_test/conditions.csv.gz) equal both splits’ summary tables (relative 1e-6; sample over every method and family) (9 of 9; 14,518 comparison rows)
- PASS findings F1-F8: 27 parts, every part meets its criterion on validation and reproduces on test (findings.csv) (27 parts, 8 findings)
- PASS input diagnostics: 28 conditions (14 position sets × raw input / embedding), each defined, channel order = the electrode order of the study (28 rows; 64 channels)
- PASS GPT-2 reference: the tables its page reads are indexed with their SHA-256 (split “reference” = results/gpt2/) (11 files)
- PASS GPT-2: 144 single heads, 24 blocks, 13 × 14 residual positions and 3 × 3 pattern / value rows, each once with a value; 5 zero-ablation rows; 10 summary rows (heads 144, blocks 24, resid 182, deep 9)
- PASS GPT-2 recorded values behave as they must: clean accuracy 100%; all heads zeroed = chance with a zero gap; tokens before the changed name move exactly 0 at every depth; the whole gap sits at the changed name at the embedding and at the last token after the last layer (all heads: 0.5000000149011612 / gap 0.0)
- PASS GPT-2 tables agree: the pattern / value heads are the three strongest single heads, with the same whole-head effect; the three-way table quotes the strongest head and the zero-ablation loss (L5H5, L8H10, L8H6; L5H5 0.334 (of 144))
- PASS GPT-2 prompt pairs: 120 distinct pairs regenerated with the notebook generator, first pair = the notebook’s printed example (builder) (When Emma and Luke went to the store, Emma gave a drink to)
- PASS GPT-2 page: every number in its text is the recorded value of its file, row and column, as formatted (93 numbers)
- PASS 12 directed class contrasts (4 primary, 8 exploratory), none with base = source
- PASS validation: pairs without a matched same-class control are flagged (control measures use matched pairs only) (207 of 5564 pairs unmatched)
- PASS test: pairs without a matched same-class control are flagged (control measures use matched pairs only) (290 of 6126 pairs unmatched)
- PASS trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out (aggregate only)

**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)

- PASS zero: 7 steps · LaBraM-Base: switch off all 120 attention heads at once. / CBraMod: the same for its 96 heads. Much less is lost. / CBraMod: switch off the 12 FFNs instead. / LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs. / CBraMod: only the FFN of layer 1. / LaBraM-Base: only head group A, in every layer. Far less than all heads together. / The held-out test split, run once with the same settings: the same picture.
- PASS mean: 4 steps · LaBraM-Base: replace all heads by their training average. / LaBraM-Base: all FFNs by their average. / CBraMod: the FFN of layer 1 by its average. / Earlier diagnostic: averaging only the first second of the raw input.
- PASS tracing: 5 steps · CBraMod with noise: restore only the FFN of layer 1. / LaBraM-Base: the same component brings back little. / LaBraM-Base: restoring all heads brings back part of the damage. / Restoring all FFNs brings back more than all heads. / Check: restoring the whole residual stream at any depth brings everything back.
- PASS patching: 6 steps · LaBraM-Base: copy all attention heads from a trial of another movement. / CBraMod: the same copy moves very little. / CBraMod: copying only the FFN of layer 1 moves almost everything. / Control: copy from a trial of the base’s own class instead. Almost nothing moves. / Copy only the first second of the residual stream, after layer 6. / A selected head: what it reads carries the difference, not where it looks.
- PASS findings: 10 steps · Eight predeclared findings, checked on validation and once on the held-out test split / Both models rely most on their feed-forward networks / LaBraM-Base depends more on attention than CBraMod / CBraMod funnels the class difference through its first FFN / LaBraM-Base’s heads act collectively / The first second of the trial carries the class difference / No single head matters much / Selected heads pass on what they read, not where they look / Restoring all FFNs recovers more than restoring all heads / What differs between the splits
- PASS gpt2: 7 steps · GPT-2 small on a language task: the same tools on a model with a known attention circuit / Without its attention heads, GPT-2 is at chance / The first MLP and the middle attention layers carry the difference / A few heads carry a large share each / The changed name moves to the last token / Where a head looks versus what it passes on / GPT-2 next to the two EEG models

**Website and old addresses** (10 of 10 passed)

- PASS the front page (the animated summary poster) opens at the root (no redirect), loads its numbers and draws all 7 panels, animated (Do EEG Transformers Have Circuits?; 7 panels, 1101 marks)
- PASS its "Interactive explorer" link opens the explorer (explorer/index.html), which draws its first page (/explorer/index.html#/zero?model=labram&target=ALL-HEADS · Zero ablation)
- PASS the explorer links back to the front page (/index.html)
- PASS its "Project page" link opens the project page (project/index.html) and every figure on it loads (/project/index.html · Do EEG Transformers Have Circuits?; 5 figures)
- PASS the project page's "Interactive explorer" link opens the explorer (→ /explorer/index.html#/zero?model=labram&target=ALL-HEADS)
- PASS an old explorer address at the root (/#/patching?model=cbramod&target=L01-FFN) redirects to the same route of the explorer (→ /explorer/index.html#/patching?model=cbramod&target=L01-FFN)
- PASS an old explorer address at the root (/index.html#/gpt2) redirects to the same route of the explorer (→ /explorer/index.html#/gpt2)
- PASS an old section link of the project page at the root (/#findings) redirects to the project page, keeping its anchor (→ /project/index.html#findings)
- PASS the project page's address (/project/#gpt2) opens it at its GPT-2 section, with every figure (/project/#gpt2)
- PASS the project page's "Summary poster" button leads back to the front page (→ /index.html)

**Opened from disk (file://)**: PASS the page opened from disk renders from the script copies (Findings, 10 charts)

**Screenshots**: 20 views and 6 presenter pages in `verification/screenshots/share/` (not tracked in Git: same pages as the GitHub Pages version).
