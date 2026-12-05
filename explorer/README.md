# CBraMod × LaBraM research explorer

An offline website that shows, interactively, what happens inside the fine-tuned CBraMod and LaBraM-Base PhysioNet-MI classifiers
when a part is switched off (zero ablation), replaced by its average (mean ablation), restored under noise (causal tracing) or copied
from another trial (activation patching), followed by the final findings. It includes the LaBraM head-group A / B supplement.
Validation split only. Every number is a recorded result of the completed experiments; nothing is recomputed or inferred live.

## Launch

Local presentation build (with example trials), from the repository root in the `ml` environment:

```bash
python explorer/build.py                                               # ~30 s; writes explorer/data/ and explorer/local/ (not in Git)
python -m http.server 8000 --bind 127.0.0.1 --directory explorer       # then open http://127.0.0.1:8000/
```

Opening `explorer/index.html` directly (file://) also works: the data are loaded as script files, so no server, network, GPU or model is needed.

Shareable bundle (for another computer: no weights, GPU, EEG data or Python needed):

```bash
python explorer/build.py --share       # explorer/dist/cbramod-labram-explorer/ and explorer/dist/cbramod-labram-explorer.zip
```

Unzip anywhere and open `index.html`. It contains the complete results for all trials; only the "one example trial" panels, which need
single-trial EEG and outputs, are left out.

## Using it

- **01–04, one page per intervention.** Pick a model, then click any part of the diagram (a head, a group of heads, an FFN, a whole
  block, or a whole-network shortcut). The intervention plays on the diagram and the output beside it changes: the share of trials
  classified correctly for each movement (all 1,734 trials). Below, one example trial (local build) and the result for all trials.
  Causal tracing shows three runs (clean, noisy, noisy with one part restored), with a noise-level switch. Activation patching shows the
  source and base trials; "the signal between blocks" copies the residual stream instead (all of it, one second or one electrode), and
  the three heads studied in detail offer "only where it looks" / "only what it reads". "Color every part by its effect" turns the
  diagram into a map of the recorded effect of every head and FFN.
- **05 Findings.** Five findings with one chart each, computed from the result tables when the page loads; each links to the demo.
- **Present** (top right): fullscreen, step by step through the current page. Keys: → / Space next, ← back, R restart, F fullscreen, Esc exit.
- **Footer:** how the two models are built, all 290 result files (searchable, downloadable), verification and metric definitions.

## Presentation rehearsal (about 3 minutes)

1. 01 Zero ablation → Present: all heads off in LaBraM-Base, then in CBraMod; all FFNs in each; CBraMod's block-1 FFN; LaBraM's group A alone.
2. 03 Causal tracing → Present: restore CBraMod's block-1 FFN, then LaBraM's; all heads in LaBraM, then in CBraMod (it gets worse); all FFNs.
3. 04 Activation patching → Present: copy all heads (LaBraM, then CBraMod), CBraMod's block-1 FFN, then only the first second of the signal.
4. 05 Findings → Present: the five findings and what they mean.

Example trials and pairs are chosen by fixed rules (shown under Verification) and are illustrative; the numbers for all trials are the evidence.

## Verification

```bash
python explorer/verify_explorer.py            # local build: data integrity, in-browser checks, presentation mode, screenshots
python explorer/verify_explorer.py --share    # the shareable bundle
```

Data integrity: every mirrored file's SHA-256 and text against `results/`; the 14,492 target conditions recounted from the CSVs;
sampled trial-level outputs bit-identical to the saved arrays and EEG to the LMDB. In the browser: every registered condition resolves to
exactly its recorded row, every measured target is selectable, rendered headline numbers equal the recorded values (including negative
and >100% recovery and supplement targets), unmatched controls are flagged, the Findings claims hold, and every presenter step renders.
Report: [`verification/VERIFICATION.md`](verification/VERIFICATION.md); screenshots of the shareable build in `verification/screenshots/share/`.

## Scope

A replay of recorded results, not live inference. The diagram is schematic; counts, sites and the order of operations are the real
ones. LaBraM groups A / B are arbitrary halves of the heads, not spatial or temporal heads.
