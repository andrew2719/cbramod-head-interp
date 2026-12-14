"""Shared paths, loaders, labels and plot style for the final-report assets.

Every number comes from the exported result files: results/ (validation split; GPT-2 reference in results/gpt2/) and
results_test/ (held-out test split, validation_vs_test/). Nothing is recomputed from raw data and no model is run.
Source tables are read as text (`read`), so a copied value is the exact string written in the source file; `num` converts
for computing and plotting.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                  # repository root
ASSETS = ROOT / 'final_report_assets'
TABLES = ASSETS / 'tables'
FIGURES = ASSETS / 'figures'
FIGDATA = FIGURES / 'source_data'
SPLIT_DIR = {'validation': 'results', 'test': 'results_test'}
SPLITS = ('validation', 'test')
MODELS = ('cbramod', 'labram')
NAME = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base', 'gpt2': 'GPT-2 small'}
MEAN4 = 'mean of 4 primary directions (equal weight)'
PRIMARY = ['left_fist<-right_fist', 'right_fist<-left_fist', 'both_fists<-both_feet', 'both_feet<-both_fists']
ALPHAS = (3.0, 5.0)
SUP = 'labram/head_group_supplement'

# principal components: label -> target id (identical ids in both EEG models)
COMPONENTS = [('first FFN (layer 1)', 'L01-FFN'), ('all FFNs', 'ALL-FFN'), ('all heads', 'ALL-HEADS'), ('all heads + all FFNs', 'ALL-HEADS+ALL-FFN')]
COMPONENT_LABEL = {t: lab for lab, t in COMPONENTS}
HEADS = {'cbramod': [f'{b}-H{k:02d}' for b in 'ST' for k in range(1, 5)], 'labram': [f'H{k:02d}' for k in range(1, 11)]}
HEAD_TICKS = {'cbramod': ['S1', 'S2', 'S3', 'S4', 'T1', 'T2', 'T3', 'T4'], 'labram': [str(k) for k in range(1, 11)]}

_cache = {}


def rel(path):
    """Repository-relative POSIX path."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def read(path):
    """A CSV of the repository (repository-relative path) as text: every cell exactly as written ('' when empty)."""
    path = str(path)
    if path not in _cache:
        _cache[path] = pd.read_csv(ROOT / path, dtype=str, keep_default_na=False)
    return _cache[path]


def num(x):
    """Float of a source cell ('' -> nan)."""
    return float(x) if str(x).strip() != '' else np.nan


def split_path(split, sub):
    return f'{SPLIT_DIR[split]}/{sub}'


def one(df, **key):
    """The single row of df whose key columns equal the given strings exactly; raises unless exactly one row matches."""
    m = np.ones(len(df), bool)
    for k, v in key.items():
        m &= (df[k] == str(v)).to_numpy()
    rows = df[m]
    if len(rows) != 1:
        raise KeyError(f'{len(rows)} rows match {key}')
    return rows.iloc[0]


def sources(**parts):
    """Provenance of a table row: {part: {file, key}}; the validator re-reads every part from its file by its key."""
    return json.dumps({p: {'file': f, 'key': k} for p, (f, k) in parts.items()}, sort_keys=True)


def write_table(df, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    df.to_csv(path, index=False)
    return path


def write_figure_data(df, name):
    FIGDATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIGDATA / name, index=False)


# ---- plot style: white background, readable at NeurIPS text width (5.5 in), consistent model colours ---------------------
TEXTWIDTH = 5.5                                             # NeurIPS \textwidth, inches
COL = {'cbramod': '#5B7E9A', 'labram': '#6D8C62', 'gpt2': '#4A4A4A'}    # CBraMod slate, LaBraM-Base sage (as the draft figures), GPT-2 charcoal
REF = '#9A9A9A'
GRID = '#ECECEC'
CMAP = 'RdBu_r'


def style():
    import matplotlib as mpl
    mpl.use('Agg')
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
        'axes.titlesize': 7.5, 'axes.titleweight': 'bold', 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#333333',
        'axes.labelcolor': '#1f1f1f', 'xtick.color': '#333333', 'ytick.color': '#333333', 'legend.frameon': False,
        'lines.linewidth': 1.0, 'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'pdf.fonttype': 42})


def mix(c, t):
    """Blend a hex colour with white (t = 1: the colour, t = 0: white)."""
    import matplotlib.colors as mc
    c = np.array(mc.to_rgb(c))
    return tuple(1 - t * (1 - c))


def nice_max(x):
    x = float(abs(x))
    if not np.isfinite(x) or x == 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if k * e >= x - 1e-12:
            return k * e
    return 10 * e
