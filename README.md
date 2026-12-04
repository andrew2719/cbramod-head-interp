# cbramod-head-interp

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