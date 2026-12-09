# CBraMod × LaBraM research explorer

An interactive, illustrated website of the completed experiments on the fine-tuned CBraMod and LaBraM-Base PhysioNet-MI
classifiers: zero ablation, mean ablation, causal tracing and activation patching (with the LaBraM head-group A / B experiments inside
each method), followed by the predeclared findings. It shows the **validation** split, the **held-out test** split and their
**comparison**. Every number is a recorded result of the completed experiments; nothing is recomputed or inferred live.
The GPT-2 language-model reference is not part of this website; its files stay in `results/gpt2/` and its website version on the
branch `gpt2-website`.

## Layout

```text
index.html                    the website (repository root, so GitHub Pages can serve the main branch directly)
.nojekyll                     tells GitHub Pages to serve the files unchanged
results/                      recorded result tables, validation split (incl. cbramod/input_diagnostics/, exported by results/export_diagnostics.py)
results_test/                 recorded result tables, held-out test split, and validation_vs_test/
explorer/
  assets/css/explorer.css     styles (palette: off-white, charcoal, slate blue and sage heads, sand FFNs, terracotta interventions)
  assets/css/fonts.css        type: Source Serif 4 (headings, prose, headline numbers), Source Sans 3 (interface, labels, charts),
                              Source Code Pro; woff2 files in assets/fonts/ (SIL OFL 1.1, licenses alongside), no internet needed
  assets/js/                  core (data access for both splits, routing), charts, page_common (controls), arch (architecture diagrams,
                              encoders, component selector), store (recorded rows of every condition), pages (pages 01-04 and their
                              result panels), sections (method-specific sections), findings (05), drawers (footer views),
                              present (presentation mode), verify (in-browser checks), app
  data/core.js                study index of both splits: registries, trials, baselines, noise, configurations, list of result files
                              (built from results/ and results_test/, tracked)
  build.py                    builds data/core.js and the local-only extras below
  verify_explorer.py          browser verification; report in verification/VERIFICATION.md
  data/files/, data/raw/      script copies of results/ and results_test/ for pages opened from disk (generated, not in Git)
  local/                      trial-level example data of both splits for the local presentation build (generated, not in Git)
  dist/                       offline bundle and zip (generated, not in Git)
```

Over HTTP (GitHub Pages or `python -m http.server`) the pages read the tables straight from `results/` and `results_test/`
(`validation_vs_test/conditions.csv.gz` is decompressed in the browser). Opened from disk (file://), browsers do not allow that, so the
pages use the script copies in `explorer/data/files/` (built by `build.py`, also inside the zip).

## Run on this computer

```bash
python -m http.server 8000 --bind 127.0.0.1          # in the repository folder; open http://127.0.0.1:8000/
python explorer/build.py                             # optional (env ml): adds the example trials of both splits (from CBraMod-MI/, LaBraM-MI/)
```

After `results/` or `results_test/` changes, run `python explorer/build.py` and commit the updated `explorer/data/core.js`.

## Publish on GitHub Pages

Settings → Pages → Build and deployment → Source "Deploy from a branch" → branch `main`, folder `/ (root)`. The site then serves
`index.html` from the repository root. It needs only tracked files; trial-level data are never published.

## Offline bundle (another computer, no web server)

```bash
python explorer/build.py --share       # explorer/dist/cbramod-labram-explorer/ and explorer/dist/cbramod-labram-explorer.zip
```

Unzip anywhere and double-click `index.html`. No EEG data, model weights, Python or GPU needed. It contains the complete results of
both splits; only the example-trial panels, which need single-trial EEG and outputs, are left out.

## Using it

- **Results: Validation · Test · Compare** (top right) switches every page between the validation split, the held-out test split and
  both side by side (with replication: same sign, test inside the validation interval, significance on each split).
- **01–04, one page per method.** Model toggle (CBraMod / LaBraM-Base) and a component selector with nine settings: single head,
  layer-wise spatial / temporal (CBraMod) or group A / B (LaBraM) heads, layer-wise all heads, FFN, heads + FFN, and the same
  network-wide; layer and head pickers appear when needed. The diagram shows all 12 layers, heads and FFN side by side; the selected
  components are terracotta and the rest is muted. Clicking a head or FFN selects it.
  - Zero and mean ablation: one run; the original activation and its replacement are illustrated (illustrative values).
  - Causal tracing: clean, corrupted and restored runs, aligned, with the model-specific corruption site and a 3σ / 5σ switch.
  - Activation patching: source and base runs with the copy arrow, all twelve class directions (or the average of the four primary
    ones), and a different-class / same-class-donor control switch.
  - Under the diagram: what the intervention changes, then the recorded result (headline number with its interval, all metrics,
    per-movement recall, per-person effects, the same component across layers / heads / network-wide targets, halves versus all
    heads together, the 4 × 4 direction matrix, every recorded column, and in the local build one example trial).
  - Sections: mean ablation → the earlier CBraMod raw-input and patch-embedding diagnostics (validation only); causal tracing →
    corruption strength and the full residual restoration at each depth (positive controls, depth slider); activation patching →
    shared pair selection and nested evaluation subsets, residual-position patching (64 electrodes × 4 seconds, depth slider,
    electrode rows and second columns), selected-head full / pattern / value / reconstructed patching (A × V), and selected-head
    output-position patching.
- **05 Findings.** The eight predeclared findings with their validation and test verdicts, one chart each, and what differs between
  the splits.
- **Present** (top right): fullscreen, step by step through the current page. Keys: → / Space next, ← back, R restart, F fullscreen,
  Esc exit.
- **Footer:** the two models and their encoders, all result files of both splits (searchable, downloadable), verification and
  metric definitions.

## Verification

```bash
python explorer/verify_explorer.py --pages    # what GitHub Pages serves (the tracked files, in a temporary folder)
python explorer/verify_explorer.py            # local presentation build
python explorer/verify_explorer.py --share    # the offline bundle
```

Every file `index.html` references exists; every file of `results/` and `results_test/` (except `results/gpt2/`) is in the study
index with its SHA-256 and is identical where the site reads it; 14,492 target conditions per split are recounted from the CSVs;
sampled trial-level outputs of both splits are bit-identical to the saved arrays and EEG to the LMDB. In the browser: every registered
condition of both splits resolves to exactly its recorded row; every measured target is reachable through the selector or a section
control and every selector setting is measured; rendered headline numbers equal the recorded values on validation, test and in the
comparison; comparison rows equal both splits' tables; the findings, diagnostics and trial-level files are consistent; every
presenter step renders; the page opened from disk either works (script copies present) or says how to open it. Report:
[`verification/VERIFICATION.md`](verification/VERIFICATION.md); screenshots of the GitHub Pages version in `verification/screenshots/pages/`.

## Scope

A replay of recorded results, not live inference. The diagrams are schematic; counts, groups, intervention sites, corruption sites and
the order of operations are the real ones. Activation matrices marked "illustrative" show the operation with made-up values. LaBraM
groups A / B are arbitrary halves of the heads, not spatial or temporal heads.
