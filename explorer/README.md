# CBraMod × LaBraM research explorer

A website that shows, interactively, what happens inside the fine-tuned CBraMod and LaBraM-Base PhysioNet-MI classifiers when a
part is switched off (zero ablation), replaced by its average (mean ablation), restored under noise (causal tracing) or copied from
another trial (activation patching), followed by the final findings. It includes the LaBraM head-group A / B supplement.
Validation split only. Every number is a recorded result of the completed experiments; nothing is recomputed or inferred live.

GPT-2 small on indirect-object identification (IOI, `notebooks/gpt2/`) is a third, selectable model on the two pages where it was
measured: zero ablation and activation patching. It is a language-model reference, not a controlled comparison: model, task, data and
training all differ from the EEG pair. Mean ablation and causal tracing were not run on GPT-2 and stay EEG-only.

## Layout

```text
index.html                    the website (repository root, so GitHub Pages can serve the main branch directly)
.nojekyll                     tells GitHub Pages to serve the files unchanged
results/                      the recorded result tables the pages read
explorer/
  assets/css/explorer.css     styles
  assets/js/                  website code: core (data access, routing), arch (model diagrams), demo (chapters 01-04),
                              findings (05), drawers (footer views), present (presentation mode), verify (in-browser checks), app
  data/core.js                study index: conditions, targets, trials, GPT-2 prompts and settings, list of result files
                              (built from results/ and the GPT-2 notebook's printed output, tracked)
  build.py                    builds data/core.js and the local-only extras below
  verify_explorer.py          browser verification; report in verification/VERIFICATION.md
  data/files/, data/raw/      script copies of results/ for pages opened from disk (generated, not in Git)
  local/                      trial-level example data for the local presentation build (generated, not in Git)
  dist/                       offline bundle and zip (generated, not in Git)
```

Over HTTP (GitHub Pages or `python -m http.server`) the pages read the tables straight from `results/`. Opened from disk (file://),
browsers do not allow that, so the pages use the script copies in `explorer/data/files/` (built by `build.py`, also inside the zip).

## Publish on GitHub Pages

Settings → Pages → Build and deployment → Source "Deploy from a branch" → branch `main`, folder `/ (root)`. The site then serves
`index.html` from the repository root. It needs only tracked files; trial-level data are never published.

## Run on this computer

```bash
python -m http.server 8000 --bind 127.0.0.1          # in the repository folder; open http://127.0.0.1:8000/
python explorer/build.py                             # optional (env ml): adds the single-trial examples (from CBraMod-MI/, LaBraM-MI/)
```

After `results/` changes, run `python explorer/build.py` and commit the updated `explorer/data/core.js`.

## Offline bundle (another computer, no web server)

```bash
python explorer/build.py --share       # explorer/dist/cbramod-labram-explorer/ and explorer/dist/cbramod-labram-explorer.zip
```

Unzip anywhere and double-click `index.html`. No EEG data, model weights, Python or GPU needed. It contains the complete results for
all trials; only the "one example trial" panels, which need single-trial EEG and outputs, are left out.

## Using it

- **01–04, one page per intervention.** Pick a model, then click any part of the diagram (a head, a group of heads, an FFN, a whole
  block, or a whole-network shortcut). The intervention plays on the diagram and the output beside it changes: the share of trials
  classified correctly for each movement (all 1,734 trials). Below, one example trial (local build) and the result for all trials.
  Causal tracing shows three runs (clean, noisy, noisy with one part restored), with a noise-level switch. Activation patching shows the
  source and base trials; "the signal between blocks" copies the residual stream instead (all of it, one second or one electrode), and
  the three heads studied in detail offer "only where it looks" / "only what it reads". "Color every part by its effect" turns the
  diagram into a map of the recorded effect of every head and FFN.
- **GPT-2 (zero ablation and activation patching).** The diagram is GPT-2 small as the notebook runs it: token + position embeddings,
  12 pre-LayerNorm blocks with 12 causal heads and an MLP each, the residual stream between blocks, the final LayerNorm and the tied LM
  head. The input is a real IOI prompt (one of the 120 pairs, regenerated with the notebook's generator and seed); the changed name
  (token 9) and the two candidate answers are marked. Zero ablation offers exactly the four measured conditions (all heads, all FFNs,
  the first FFN, both) and shows accuracy against the 50% two-name chance level and the mean logit gap. Activation patching offers
  every measured condition: 144 heads, 12 attention blocks, 12 MLPs, the residual stream at 13 depths × 14 token positions (a grid
  with a layer-by-layer player) and the pattern / value split for L5H5, L8H10 and L8H6, each with its bootstrap interval, sign-test
  p-value, BH-FDR decision and flip rate. Per-prompt outputs were not saved, so GPT-2 shows aggregate results only.
- **05 Findings.** Seven findings across the three models, computed from the result tables when the page loads; each links to the
  demos that show it.
- **Present** (top right): fullscreen, step by step through the current page. Keys: → / Space next, ← back, R restart, F fullscreen, Esc exit.
- **Footer:** how the three models are built, all result files (searchable, downloadable; includes the GPT-2 reference tables),
  verification and metric definitions.

## Presentation rehearsal (about 3 minutes)

1. 01 Zero ablation → Present: all heads off in LaBraM-Base, then in CBraMod; all FFNs in each; CBraMod's block-1 FFN; LaBraM's group A
   alone; then GPT-2 without its heads (exactly 50%) and without its first FFN (below chance).
2. 03 Causal tracing → Present: restore CBraMod's block-1 FFN, then LaBraM's; all heads in LaBraM, then in CBraMod (it gets worse); all FFNs.
3. 04 Activation patching → Present: copy all heads (LaBraM, then CBraMod), CBraMod's block-1 FFN, then only the first second of the
   signal; then GPT-2's L5H5, its attention pattern alone, and the residual stream on the changed name (early) and the last token (late).
4. 05 Findings → Present: the seven findings and what they mean.

Example trials and pairs are chosen by fixed rules (shown under Verification) and are illustrative; the numbers for all trials are the evidence.

## Verification

```bash
python explorer/verify_explorer.py --pages    # what GitHub Pages serves (the tracked files, in a temporary folder)
python explorer/verify_explorer.py            # local presentation build
python explorer/verify_explorer.py --share    # the offline bundle
```

Every file `index.html` references exists; every `results/` file is in the study index with its SHA-256 and is identical where the
site reads it; the 14,855 target conditions (14,492 EEG + 363 GPT-2) are recounted from the CSVs; the GPT-2 prompts and calibration
match the notebook's printed output; sampled trial-level outputs are bit-identical to the saved arrays and EEG to the LMDB. In the
browser: every registered condition resolves to exactly its recorded row, every measured target is selectable (every GPT-2 head,
block, residual depth × position and head variant), rendered headline numbers equal the recorded values (including negative and >100%
recovery, supplement and GPT-2 targets), unmatched controls are flagged, the Findings claims hold and agree with
`results/gpt2/comparison_three_way.csv`, every presenter step renders, and the page opened from disk either works (script copies
present) or says how to open it. Report: [`verification/VERIFICATION.md`](verification/VERIFICATION.md);
screenshots of the GitHub Pages version in `verification/screenshots/pages/`.

## Scope

A replay of recorded results, not live inference. The diagram is schematic; counts, sites and the order of operations are the real
ones. LaBraM groups A / B are arbitrary halves of the heads, not spatial or temporal heads. GPT-2 heads are numbered from 0 as in the
notebook (L5H5); the EEG models from 1. GPT-2 has no same-name control run; its residual calibration (copy nothing 0, copy everything
at the embedding or after the last layer 1) was printed by the notebook and is shown as such.
