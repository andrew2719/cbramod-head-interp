# cbramod-head-interp

## Causal Intervention Results

Zero ablation, mean ablation, causal tracing and activation patching of the fine-tuned CBraMod and LaBraM-Base classifiers
(PhysioNet-MI, seed 3407) on the validation split (1734 trials, 19 subjects). Tables, figures, configurations and verification
reports are in [`results/`](results/README.md); side-by-side tables of both models are in [`results/comparison/`](results/comparison/README.md).
The complete suite was then repeated once, unchanged, on the held-out test split: [Held-out test run](#held-out-test-run).

**Paper:** the write-up of the study (NeurIPS format) is [`paper_latex/main.pdf`](paper_latex/main.pdf); its LaTeX source,
bibliography and figures are in [`paper_latex/`](paper_latex/) (rebuild with `latexmk -pdf main.tex` there). The result figures
are drawn by the scripts in [`final_report_assets_v2/`](final_report_assets_v2/README.md), from the consolidated tables in
[`final_report_assets/`](final_report_assets/README.md) and the result exports.

**Website** (GitHub Pages, from the repository root): the front page is an **animated one-page summary poster**
([`index.html`](index.html); its numbers are `poster/data.js`, generated from `results/` and `results_test/` by
[`poster/build_data.py`](poster/build_data.py)). It links to the **project page** ([`project/index.html`](project/index.html), a web
poster with figures in `project/images/`), to the **paper** (the PDF above, on GitHub) and to the **interactive research explorer**
([`explorer/index.html`](explorer/index.html),
code in [`explorer/`](explorer/README.md)). Old addresses keep working: explorer routes at the root (`#/zero`, ...) are forwarded to
`explorer/index.html`, and the project page's section links from when it was the front page (`#findings`, ...) to
`project/index.html`. The explorer is a five-page illustrated website, plus a GPT-2
reference page. Pages 01–04 cover the four methods: pick a model and a component (single head, group, all heads, FFN or heads + FFN, per
layer or network-wide). The diagram then shows the aligned runs with the intervened components in terracotta, followed by the
recorded results, plots and every statistic. The method-specific sections cover the CBraMod input diagnostics, depth-wise residual
restoration, pair selection, residual-position, selected-head and output-position patching. Page 05 gives the predeclared findings
F1–F8. A **Validation / Test / Compare** switch shows the validation split, the held-out test split or both. All 14,492 target
conditions of each split are reachable, and a fullscreen presenter steps through each page. It replays recorded results from
`results/` and `results_test/`; nothing is recomputed. A last, quieter page shows the GPT-2 reference below: its IOI setting and every
experiment it went through, next to the two EEG models.

- **GitHub Pages:** the site is the repository root, so Settings → Pages → "Deploy from a branch" → `main`, folder `/ (root)` publishes
  it as is (`.nojekyll` makes Pages serve the files unchanged): the front page at `<site>/`, the project page at `<site>/project/`,
  the explorer at `<site>/explorer/`.
- **On this computer:** `python -m http.server 8000 --bind 127.0.0.1` in the repository folder, then open http://127.0.0.1:8000/
  (front page), http://127.0.0.1:8000/project/ (project page) or http://127.0.0.1:8000/explorer/ (explorer).

```bash
python explorer/build.py                  # after results/ or results_test/ changes: rebuilds explorer/data/core.js (tracked) + local-only extras
python poster/build_data.py               # ... and the front page's numbers, poster/data.js (tracked; --check: up to date?)
python explorer/build.py --share          # offline bundle for any computer: explorer/dist/cbramod-labram-explorer.zip
python explorer/verify_explorer.py --pages   # checks what GitHub Pages serves (also: no flag = local build, --share = bundle)
```

The offline zip opens on any computer (double-click `index.html` for the front page, `project/index.html` for the project page,
`explorer/index.html` for the explorer) without the EEG data, model weights, Python or a GPU.

**Baseline: clean validation performance** ([baseline.csv](results/comparison/baseline.csv))

| model | checkpoint | BA, pooled | BA, subject mean | weighted F1, pooled | Cohen's kappa, pooled |
|---|---|---:|---:|---:|---:|
| CBraMod | epoch 32 | 0.5825 | 0.5855 | 0.5817 | 0.4433 |
| LaBraM-Base | epoch 49 | 0.5935 | 0.5971 | 0.5946 | 0.4579 |

**Completed conditions:** CBraMod 670 (161 zero, 161 mean, 174 + 174 tracing); LaBraM-Base 662 (159 zero, 159 mean, 172 + 172
tracing); none failed or missing ([condition_counts.csv](results/comparison/condition_counts.csv)). Activation patching: CBraMod 6384
and LaBraM-Base 6360 target-direction rows (main sweep 4 primary + 8 exploratory directions, residual stream and 3 selected heads
in the 4 primary directions), each with a control row from matched same-class donors (5357 of 5564 pairs matched); none
failed, no direction empty
([coverage.csv](results/cbramod/activation_patching/coverage.csv), [coverage.csv](results/labram/activation_patching/coverage.csv));
2 of 228 subject strata are empty and 88 are below the cap of 30 pairs ([strata.csv](results/cbramod/activation_patching/pairs/strata.csv)).
LaBraM-Base head-group supplement: 416 further target conditions (26 zero, 26 mean, 52 tracing, 312 patching rows) for fixed head
groups A (heads 1–5) and B (heads 6–10) of every block and of all blocks at once, a separate exploratory test family; the groups
match the size of CBraMod's spatial and temporal head groups, not their function ([results](results/labram/head_group_supplement/README.md)).
Size-matched head groups of both models side by side (CBraMod's spatial / temporal branches, LaBraM-Base's A / B), with all heads minus
the sum of the two halves per layer and network-wide: [head_groups.csv](results/comparison/head_groups.csv),
[head_group_collective.csv](results/comparison/head_group_collective.csv).

| | CBraMod | LaBraM-Base |
|---|---|---|
| Zero ablation | [results](results/cbramod/zero_ablation/) · [summary.csv](results/cbramod/zero_ablation/summary.csv) · [figures](results/cbramod/zero_ablation/figures/) · [notebook](notebooks/final_reproduction/01_zero_ablation.ipynb) | [results](results/labram/zero_ablation/) · [summary.csv](results/labram/zero_ablation/summary.csv) · [figures](results/labram/zero_ablation/figures/) · [notebook](notebooks/labram/02_zero_ablation.ipynb) |
| Mean ablation | [results](results/cbramod/mean_ablation/) · [summary.csv](results/cbramod/mean_ablation/summary.csv) · [figures](results/cbramod/mean_ablation/figures/) · [notebook](notebooks/final_reproduction/02_mean_ablation.ipynb) | [results](results/labram/mean_ablation/) · [summary.csv](results/labram/mean_ablation/summary.csv) · [figures](results/labram/mean_ablation/figures/) · [notebook](notebooks/labram/03_mean_ablation.ipynb) |
| Causal tracing | [results](results/cbramod/causal_tracing/) · [summary.csv](results/cbramod/causal_tracing/summary.csv) · [figures](results/cbramod/causal_tracing/figures/) · [notebook](notebooks/final_reproduction/03_causal_tracing.ipynb) | [results](results/labram/causal_tracing/) · [summary.csv](results/labram/causal_tracing/summary.csv) · [figures](results/labram/causal_tracing/figures/) · [notebook](notebooks/labram/04_causal_tracing.ipynb) |
| Activation patching | [results](results/cbramod/activation_patching/) · [aggregate_primary.csv](results/cbramod/activation_patching/main_primary/aggregate_primary.csv) · [figures](results/cbramod/activation_patching/figures/) · [notebook](notebooks/final_reproduction/04_activation_patching.ipynb) | [results](results/labram/activation_patching/) · [aggregate_primary.csv](results/labram/activation_patching/main_primary/aggregate_primary.csv) · [figures](results/labram/activation_patching/figures/) · [notebook](notebooks/labram/05_activation_patching.ipynb) |
| Head groups A / B (supplement) | — | [results](results/labram/head_group_supplement/) · [all_conditions.csv](results/labram/head_group_supplement/all_conditions.csv) · [coverage.csv](results/labram/head_group_supplement/coverage.csv) · [notebook](notebooks/labram/06_head_group_supplement.ipynb) |
| All conditions | [all_conditions.csv](results/cbramod/all_conditions.csv) · [coverage.csv](results/cbramod/coverage.csv) · [targets.csv](results/cbramod/targets.csv) | [all_conditions.csv](results/labram/all_conditions.csv) · [coverage.csv](results/labram/coverage.csv) · [targets.csv](results/labram/targets.csv) |
| Verification | [verification.txt](results/cbramod/verification.txt) · [run_config.json](results/cbramod/run_config.json) | [verification.txt](results/labram/verification.txt) · [run_config.json](results/labram/run_config.json) |
| Fine-tuning | [notebook 03](notebooks/03_CBraMod_MI_explorer_simple_seeds.ipynb) | [notebook 01](notebooks/labram/01_LaBraM_MI_finetune.ipynb) |

Causal tracing uses the same noise multipliers for both models (α = 3 and 5 times each model's own patch-embedding SD), but they
cause different corruption-induced degradation: pooled validation balanced accuracy drops by 8.5 and 14.4 pp for CBraMod and by
20.1 and 27.5 pp for LaBraM-Base ([tracing_corruption.csv](results/comparison/tracing_corruption.csv)).

Activation patching uses one pair manifest for both models (same subject, base and source correctly classified by both models,
margin gap ≥ 1 logit in both); transfer is reported as a fraction of each pair's clean gap. Both models side by side, with paired
subject-bootstrap differences and shared figure scales: [`results/comparison/activation_patching/`](results/comparison/activation_patching/).

## Held-out test run

The complete final suite above, repeated once on the held-out test split (1803 trials of the 20 subjects S090–S109) for both models:
zero and mean ablation, causal tracing (α 3 and 5), activation patching (main sweep, residual position / electrode / time, the selected
heads with pattern / value variants, matched controls) and the LaBraM-Base head-group supplement. Same checkpoints, code, training means,
noise scale, pair rules, validation-selected heads and statistics; nothing was chosen or recalibrated on test data. The protocol and
eight predeclared reproduction criteria were committed before the run ([`notebooks/test_split/README.md`](notebooks/test_split/README.md));
results, coverage, verification and the validation-vs-test comparison are in [`results_test/README.md`](results_test/README.md).

All eight predeclared findings reproduce on test (27 of 27 parts, interval criteria included;
[findings.csv](results_test/validation_vs_test/findings.csv)):

| | finding | test |
|---|---|---|
| F1 | Both models lose more balanced accuracy without all FFNs than without all heads (zero and mean ablation) | reproduces |
| F2 | LaBraM-Base depends more on attention than CBraMod | reproduces |
| F3 | CBraMod's block-1 FFN carries more than LaBraM-Base's (patching and tracing) | reproduces |
| F4 | LaBraM-Base's heads act collectively (all heads vs the sum of groups A + B) | reproduces |
| F5 | The class difference is carried by the first second of the trial (residual patching, every depth) | reproduces |
| F6 | No single head matters much (strongest single head < 10% of the gap) | reproduces |
| F7 | The selected heads pass on what they read, not where they look | reproduces |
| F8 | Restoring all FFNs recovers more than restoring all heads (causal tracing) | reproduces |

Clean test performance: CBraMod BA 0.6307 (its fine-tuning run's own test evaluation, reproduced exactly), LaBraM-Base 0.6223; both
higher than on validation. Condition by condition the test estimates track the validation estimates (Pearson r 0.97–0.999 per model and
method of the main study); what differs is small effects near the detection limit, e.g. ablation of single blocks or head groups with
BA losses of at most 5 pp whose significance changes between the splits ([what differs](results_test/README.md#what-differs)). Every
test study passed all its checks and was independently recomputed.

```bash
python notebooks/test_split/derive_test_notebooks.py --check          # test notebooks = their derivation from the validation notebooks
STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py    # all test notebooks (explicit opt-in)
python results_test/export_test_results.py                            # export, validation-vs-test tables and checks
```

## LaBraM-Base comparison model: fine-tuning (notebooks/labram)

`notebooks/labram/01_LaBraM_MI_finetune.ipynb` fully fine-tunes the official LaBraM-Base encoder
([935963004/LaBraM](https://github.com/935963004/LaBraM) at `c431221`, `checkpoints/labram-base.pth`) on PhysioNet-MI with the setup
of our CBraMod run: same LMDB, split, loader and labels; CBraMod's `all_patch_reps` classifier on LaBraM's patch tokens
([CBraMod issue #1](https://github.com/wjq-learning/CBraMod/issues/1)); CBraMod's optimiser, schedule, loss, 50 epochs, seed 3407, FP32
and checkpoint rule (highest validation kappa). Validation only: the test split is never read. `notebooks/labram/labram_model.py`
builds the model and loads the fine-tuned checkpoint (`load_finetuned`). Limitation: LaBraM's pretraining data include the EEG Motor
Movement/Imagery Dataset, the source of PhysioNet-MI (all 109 subjects; LaBraM paper, Appendix D).

```bash
# once, next to CBraMod/ (Explorer: the course folder; local PC: ~/coding/)
git clone https://github.com/935963004/LaBraM.git LaBraM && git -C LaBraM checkout c431221e6cfd23dbfa9950e0180682fb322b0548
# from the repo folder on Explorer: pilot (2 epochs), check it, then the full run
LABRAM_MODE=pilot sbatch hpc/run_notebook.sbatch notebooks/labram/01_LaBraM_MI_finetune.ipynb
sbatch hpc/run_notebook.sbatch notebooks/labram/01_LaBraM_MI_finetune.ipynb
```

## GPT-2 language-model reference (notebooks/gpt2)

`notebooks/gpt2/01_gpt2_ioi_comparison.ipynb` runs single-head patching, block patching with network zero ablation, residual × token
patching and pattern-vs-value patching on pretrained GPT-2 small (IOI task; Wang et al., 2022) and builds a three-way table with the
validation results above: [comparison_three_way.csv](results/gpt2/comparison_three_way.csv), details in
[results/gpt2/](results/gpt2/README.md).

| | CBraMod | LaBraM-Base | GPT-2 small |
|---|---|---|---|
| Zero all heads (share of above-chance accuracy lost) | 13% | 39% | 100% |
| Strongest single head (fraction of clean gap moved) | 0.020 | 0.086 | 0.334 |
| Position map r, first vs last layer | 0.994 | 0.936 | −0.08 |
| Top-3 heads, pattern share | 0–1% | 0–7% | 100%, 10%, 3% |

```bash
pip install transformers==5.26.0   # once; GPT-2 weights download on first run
jupyter nbconvert --to notebook --execute --inplace notebooks/gpt2/01_gpt2_ioi_comparison.ipynb   # CPU, about 3 min
```

## Drive organization

```text
/courses/CS7150.202710/students/pitta.a/cbramod-head-interp/
├── cbramod-head-interp/          # your GitHub repo (git pull / git push here)
│   ├── README.md
│   ├── hpc/                      # setup_env.sh, run_notebook.sbatch
│   └── notebooks/                # this notebook + your other notebooks
├── CBraMod/                      # official authors' code, pinned commit
├── LaBraM/                       # official LaBraM code, pinned commit (c431221)
├── envs/cbramod/                 # conda env (built once)
├── logs/                         # logs of notebook jobs
├── LaBraM-MI/                    # LaBraM weights + results, never in git (data stay in CBraMod-MI)
│   ├── models/pretrained/labram/labram-base.pth
│   └── results/physionet_mi_4class/
│       ├── labram_commit.txt, pilot/seed_3407/
│       └── seed_3407/  (train.log, history.csv, val_logits.csv, val_metrics.json, epoch..._val_acc_..._kappa_..._f1_....pth)
└── CBraMod-MI/                   # data + results, never in git
    ├── eeg-motor-movementimagery-dataset-1.0.0.zip
    ├── data/physionet_mi/
    │   ├── files/S001/S001R04.edf ...
    │   └── processed_average/data.mdb
    ├── models/pretrained/cbramod/pretrained_weights.pth
    └── results/physionet_mi_4class/
        ├── test_scores.csv, authors_commit.txt
        └── seed_3407/  (train.log, gpu.txt, epoch..._acc_..._kappa_..._f1_....pth)
```

## Head ablation on the local PC (notebook 04)

`notebooks/04_CBraMod_MI_head_ablation.ipynb` ablates each of the 96 attention heads of the fine-tuned seed-3407
classifier, one at a time and at inference only (zero ablation and positional mean ablation), after numerically
verifying the intervention. It runs locally and does not use the HPC files.

```text
~/coding/
├── cbramod-head-interp/        # this repo; CBraMod-MI/ (data, weights, results) sits inside it, ignored by git
└── CBraMod/                    # official code: git checkout b9e961003214326972c567eff390e75b0287e32a (unmodified)
```

```bash
conda activate ml               # dependencies: requirements.txt
jupyter lab                     # open notebook 04, kernel "Python (ml)", Run All (default: full validation)

# headless, from the repo root: pilot (3 validation subjects), then the full validation run
ABLATION_MODE=pilot jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    notebooks/04_CBraMod_MI_head_ablation.ipynb \
    --output-dir CBraMod-MI/results/head_ablation/seed_3407/pilot --output 04_executed_pilot.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_CBraMod_MI_head_ablation.ipynb
```

Outputs go to `CBraMod-MI/results/head_ablation/seed_3407/{pilot,validation}/`, each with a `README.txt`. Re-running
resumes finished conditions. The held-out test run is opt-in (`ABLATION_MODE=test ABLATION_CONFIRM_TEST=1`) and should
only be run once the validation analysis is frozen. Paths, device, batch size and condition subsets can be changed with
environment variables (see the notebook's configuration cell).

## Group attention ablation (notebook 05, validation only)

`notebooks/05_CBraMod_MI_group_ablation.ipynb` ablates whole groups of heads within one layer (all 4 spatial, all 4
temporal, or all 8 heads; zero and mean; 72 conditions). It compares each group with the sum of notebook 04's saved
single-head effects. It reuses notebook 04's checkpoint, means, baseline and functions (verified by hash/AST) and needs
notebook 04's validation run to exist. There is no test-split mode.

```bash
conda activate ml
GROUP_MODE=pilot jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    notebooks/05_CBraMod_MI_group_ablation.ipynb \
    --output-dir CBraMod-MI/results/group_ablation/seed_3407/pilot --output 05_executed_pilot.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/05_CBraMod_MI_group_ablation.ipynb
# share for review (no EEG data or checkpoints)
zip -r group_ablation_review.zip notebooks/05_CBraMod_MI_group_ablation.ipynb CBraMod-MI/results/group_ablation/seed_3407/validation/
```

Outputs: `CBraMod-MI/results/group_ablation/seed_3407/{pilot,validation}/` (README.txt in each).
## Causal tracing (notebook 06, validation only)

`notebooks/06_CBraMod_MI_causal_tracing.ipynb` adds Gaussian noise to the patch embedding (`E + α·σ·ε`), then restores one
component at a time from the same trial's clean run (causal tracing, Meng et al. 2022, adapted). The components are 96 heads,
36 branch groups, 12 FFN outputs and 11 layer states, plus controls. σ comes from the training embeddings. α is calibrated on
corruption baselines of three validation subjects and frozen in `calibration/` before any restoration; the α grid was
extended once, by a documented amendment. It needs notebook 04's validation run and notebook 05's run for the same mode. It
has no test-split mode.

```bash
conda activate ml
TRACE_MODE=pilot jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    notebooks/06_CBraMod_MI_causal_tracing.ipynb \
    --output-dir CBraMod-MI/results/causal_tracing/seed_3407/pilot --output 06_executed_pilot.ipynb
TRACE_MODE=validation jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/06_CBraMod_MI_causal_tracing.ipynb
# share for review (no EEG data, checkpoints or temporary chunks)
zip -r causal_tracing_review.zip notebooks/06_CBraMod_MI_causal_tracing.ipynb \
    CBraMod-MI/results/causal_tracing/seed_3407/calibration CBraMod-MI/results/causal_tracing/seed_3407/validation -x '*/chunks/*'
```

Outputs: `CBraMod-MI/results/causal_tracing/seed_3407/{calibration,pilot,validation}/` (README.txt in pilot/ and validation/).
Re-running resumes from `chunks/`.

## FFN / network-wide ablation and cue-position masks (notebook 07, validation only)

`notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb` (seed 3407, epoch-32 checkpoint) runs two exploratory diagnostics.
**A** removes FFN contributions and attention heads from the clean model: each layer's FFN, all 48 spatial, all 48
temporal or all 96 heads, or all 12 FFNs, each zeroed or replaced by its training mean. **B** replaces predefined positions with
their training mean: one-second patches, F7/FT7/F8/FT8, C3/CP3/C4/CP4 and 8 random 4-electrode sets, each applied at the
patch embedding and at the scaled input. The channel order and trial timing are verified against the raw EDF files. It needs
notebook 04's validation run and head means, notebook 05's run for the same mode, and notebook 06's validation run. It has no
test-split mode.

```bash
conda activate ml
DIAG_MODE=pilot jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb \
    --output-dir CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/pilot --output 07_executed_pilot.ipynb
DIAG_MODE=validation jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb
# share for review (no EEG data, checkpoints or temporary chunks)
zip -r final_diagnostics_review.zip notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb \
    CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/validation \
    CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/means/train_means.json -x '*/chunks/*'
```

Outputs: `CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/{means,pilot,validation}/` (README.txt in pilot/ and
validation/). Re-running resumes from `chunks/`.

## Final three-method reproduction (notebooks/final_reproduction, validation only)

Zero ablation, mean ablation and causal tracing (α = 3 and 5) over one fixed list of 161 targets: every single head, every
layer's spatial / temporal / all heads, every FFN, every layer's heads + FFN, and 5 network-wide targets (670 conditions).
Shared code is in `final_engine.py` (functions reused verbatim from notebooks 04-07, checked by syntax tree). Run in order;
each notebook resumes only from chunks with a matching fingerprint. No test-split mode.

```bash
conda activate ml
for nb in 01_zero_ablation 02_mean_ablation 03_causal_tracing; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_reproduction/$nb.ipynb
done
```

Outputs and index: `CBraMod-MI/results/final_three_methods/seed_3407/validation/START_HERE.md`. Independent check (fresh
process): `python notebooks/final_reproduction/verify_results.py CBraMod-MI/results/final_three_methods/seed_3407/validation CBraMod-MI/results`.

## LaBraM-Base three-method study (notebooks/labram 02-04, validation only)

The same zero ablation, mean ablation and causal tracing (α = 3 and 5) on the fine-tuned LaBraM-Base checkpoint of notebook 01, run
on the local PC. LaBraM has one 10-head attention per block, so the target list has 159 entries: 120 single heads, every block's 10
heads, every FFN, every block's heads + FFN, and 3 network-wide targets (662 conditions). Heads are replaced at the input of
`attn.proj`, FFNs at the `mlp` output (before the layer scale), noise is added to the `patch_embed` output; data, trial order, metrics,
statistics, noise draws and output layout are the CBraMod study's. Shared code is in `labram_engine.py` (functions reused verbatim from
`notebooks/final_reproduction`, checked by syntax tree). The checkpoint is copied from Explorer into `LaBraM-MI/` (next to
`CBraMod-MI/`, never in git): `rsync -a explorer:<course folder>/LaBraM-MI/results/physionet_mi_4class/seed_3407 LaBraM-MI/results/physionet_mi_4class/`.

```bash
conda activate ml
for nb in 02_zero_ablation 03_mean_ablation 04_causal_tracing; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/$nb.ipynb
done
```

Outputs and index: `LaBraM-MI/results/final_three_methods/seed_3407/validation/START_HERE.md`. Independent check (fresh process):
`python notebooks/labram/verify_results.py LaBraM-MI/results/final_three_methods/seed_3407/validation LaBraM-MI/results/physionet_mi_4class/seed_3407`.

## Activation patching (notebooks final_reproduction/04 and labram/05, validation only)

Natural cross-trial activation patching ([plan](activation_patching_plan.md)): a clean source trial's activations replace one target
of a base trial of another class (same subject); a same-class donor gives the matched control. Main sweep over each model's
`targets.csv` (4 primary directions, left ↔ right fist and both fists ↔ both feet within a run, and 8 exploratory cross-run
directions), residual stream at 13 depths × (full, 64 electrodes, 4 seconds), and 3 selected heads (pattern / value / position
patches). Shared code: `final_reproduction/patching_common.py`; each notebook resumes from chunks with a matching fingerprint.

```bash
conda activate ml
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_reproduction/04_activation_patching.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/05_activation_patching.ipynb
python notebooks/final_reproduction/verify_patching.py      # independent recomputation from the saved logits
python results/export_results.py                            # export to results/ and verify
```

Outputs (local only): `CBraMod-MI/results/activation_patching/seed_3407/validation/` and `LaBraM-MI/results/activation_patching/seed_3407/validation/`.

## LaBraM-Base head-group supplement (notebooks/labram/06, validation only)

Fixed head groups A (heads 1–5) and B (heads 6–10) of every LaBraM-Base block and of all 12 blocks at once (26 targets), run with the
four completed methods on the completed studies' checkpoint, data, training means, noise draws, pairs and control donors: 416 target
conditions in a separate test family. `head_groups.py` reuses `labram_engine.py`, notebook 04's and 05's cells and `patching_common.py`
unchanged; the notebook resumes from chunks with a matching fingerprint.

```bash
conda activate ml
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/labram/06_head_group_supplement.ipynb
python notebooks/labram/verify_head_groups.py               # independent recomputation (also run by the notebook)
python results/export_results.py                            # export to results/ and verify
```

Outputs (local only): `LaBraM-MI/results/head_group_supplement/seed_3407/validation/`.
