"""Paper style, data access and provenance for the v2 result figures.

Numbers come from the validated consolidated tables (final_report_assets/tables/) and, where those tables do not hold them
(single-head ablation maps, GPT-2 residual-position map), from the exported result files (results/, results_test/). Every
plotted number goes through `point()`, which records its file, row key and column in figures/source_data/<figure>.csv for
validate_figures.py.
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402
import pandas as pd                                          # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'final_report_assets_v2' / 'figures'
PANELS = OUT / 'panels'
DATA = OUT / 'source_data'
T = 'final_report_assets/tables'                             # consolidated, validated tables (v1)
SPLITS = ('validation', 'test')
EEG = ('cbramod', 'labram')
NAME = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base', 'gpt2': 'GPT-2 small'}
COL = {'cbramod': '#2166AC', 'labram': '#1B9E77', 'gpt2': '#D95F02'}      # blue, green, orange: chroma >= 0.1, colour-blind safe
MLP = '#7570B3'                                              # GPT-2 MLP blocks (Figure 4b), next to the orange attention line
GREY = '#9A9A9A'
LIGHT = '#E9E9E9'
CMAP = 'RdBu_r'
WIDTH = 5.5                                                  # NeurIPS text width (in)
DPI = 600                                                    # as the methodology diagrams


def apply_style():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Liberation Serif', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.titleweight': 'normal', 'axes.labelsize': 7.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
        'ytick.major.width': 0.6, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#222222', 'axes.labelcolor': '#111111',
        'xtick.color': '#222222', 'ytick.color': '#222222', 'axes.titlepad': 3.5, 'axes.labelpad': 2.5, 'legend.frameon': False,
        'legend.handletextpad': 0.4, 'legend.columnspacing': 1.1, 'legend.borderaxespad': 0.2, 'lines.linewidth': 0.9,
        'figure.dpi': 100, 'savefig.dpi': DPI, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'hatch.linewidth': 0.5})


# ---- data with provenance ------------------------------------------------------------------------------------------
_cache = {}
RECORDS = {}


def read(path):
    if path not in _cache:
        _cache[path] = pd.read_csv(ROOT / path, dtype=str, keep_default_na=False)
    return _cache[path]


def num(x):
    return float(x) if str(x).strip() != '' else np.nan


def row(path, **key):
    d = read(path)
    m = np.ones(len(d), bool)
    for k, v in key.items():
        m &= (d[k] == str(v)).to_numpy()
    r = d[m]
    if len(r) != 1:
        raise KeyError(f'{path}: {len(r)} rows for {key}')
    return r.iloc[0]


def point(fig, panel, item, path, key, col, lo=None, hi=None, scale=1.0):
    """(value, ci_low, ci_high) of one plotted number, recorded with its source."""
    r = row(path, **key)
    v, a, b = scale * num(r[col]), scale * num(r[lo]) if lo else np.nan, scale * num(r[hi]) if hi else np.nan
    RECORDS.setdefault(fig, []).append(dict(figure=fig, panel=panel, item=item, value=repr(v), ci_low=repr(a) if lo else '',
                                            ci_high=repr(b) if hi else '', value_column=col, ci_low_column=lo or '', ci_high_column=hi or '',
                                            scale=repr(float(scale)), derived='', sources=json.dumps({'main': {'file': path, 'key': key}})))
    return v, a, b


def derived(fig, panel, item, value, formula, parts):
    """A plotted number computed from source cells (parts: {name: (file, key, column)}); the validator recomputes it."""
    RECORDS.setdefault(fig, []).append(dict(figure=fig, panel=panel, item=item, value=repr(float(value)), ci_low='', ci_high='',
                                            value_column='', ci_low_column='', ci_high_column='', scale='', derived=formula,
                                            sources=json.dumps({k: {'file': f, 'key': key, 'column': c} for k, (f, key, c) in parts.items()})))
    return value


def write_records():
    DATA.mkdir(parents=True, exist_ok=True)
    for fig, recs in RECORDS.items():
        df = pd.DataFrame(recs).drop_duplicates(subset=['panel', 'item', 'value_column', 'derived', 'sources'])
        df.to_csv(DATA / f'{fig}.csv', index=False)


# ---- drawing helpers -------------------------------------------------------------------------------------------------
SERIES = [(m, sp) for m in EEG for sp in SPLITS]
VAL_TINT = 0.25                                              # validation: a light tint of the colour; test: the full colour


def mix(c, t):
    """Blend a colour with white (t = 1: the colour)."""
    import matplotlib.colors as mc
    c = np.array(mc.to_rgb(c))
    return tuple(1 - t * (1 - c))


def marker(m, sp, mk='o', ms=3.6):
    return dict(marker=mk, ms=ms, mec=COL[m], mfc=mix(COL[m], VAL_TINT) if sp == 'validation' else COL[m], mew=0.85, ls='none', zorder=4)


def vdots(ax, cats, get, series=SERIES, width=0.6, ms=3.6, mk='o'):
    """Vertical estimates with 95% CIs: one group of points per category; get(key, model, split) -> (v, lo, hi)."""
    n = len(series)
    offs = (np.arange(n) - (n - 1) / 2) * (width / max(n - 1, 1))
    vals = []
    for i, (_, key) in enumerate(cats):
        for (m, sp), dx in zip(series, offs):
            v, lo, hi = get(key, m, sp)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([i + dx, i + dx], [lo, hi], color=COL[m], lw=0.8, zorder=3, solid_capstyle='butt')
            ax.plot([i + dx], [v], **marker(m, sp, mk, ms))
            vals += [x for x in (v, lo, hi) if np.isfinite(x)]
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([lab for lab, _ in cats])
    ax.set_xlim(-0.55, len(cats) - 0.45)
    ax.tick_params(axis='x', length=0)
    return vals


def zero_line(ax, y=0, ls='-'):
    ax.axhline(y, color=GREY, lw=0.6, ls=ls, zorder=1)


def fit_y(ax, vals, include=(0,), pad=0.08):
    lo, hi = min(list(vals) + list(include)), max(list(vals) + list(include))
    span = (hi - lo) or 1.0
    ax.set_ylim(lo - pad * span, hi + pad * span)


def model_split_legend(fig, models=EEG, y=1.0, splits=True):
    hs = [Line2D([], [], marker='o', ms=4, color=COL[m], ls='none', label=NAME[m]) for m in models]
    if splits:
        hs += [Line2D([], [], marker='o', ms=4, mec='#555555', mfc=mix('#555555', VAL_TINT), mew=0.85, ls='none', label='validation'),
               Line2D([], [], marker='o', ms=4, color='#555555', ls='none', label='test')]
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, y), ncol=len(hs), frameon=False)


def panel_label(sub, letter, x=0.0, y=1.0):
    sub.text(x, y, f'({letter})', transform=sub.transSubfigure, fontsize=9, fontweight='bold', va='top', ha='left')


def heatmap(ax, M, vmax, xt, yt, fontsize=6.3):
    assert np.nanmax(np.abs(M)) <= vmax, f'colour scale ±{vmax} would clip {np.nanmax(np.abs(M))}'      # never saturate a cell
    im = ax.imshow(M, cmap=CMAP, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(xt, fontsize=fontsize)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(yt, fontsize=fontsize)
    ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.4)
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def colorbar(fig, im, axes, label, shrink=0.9, ticks=None):
    cb = fig.colorbar(im, ax=axes, shrink=shrink, aspect=18, pad=0.02, ticks=ticks)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb


def hidden(fig):
    """Data drawn outside its axes' limits (would be invisible)."""
    bad = []
    for ax in fig.get_axes():
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        for ln in ax.get_lines():
            if ln.get_transform() != ax.transData:
                continue
            xy = np.asarray(ln.get_xydata(), float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            out = (xy[:, 0] < x0 - 1e-9) | (xy[:, 0] > x1 + 1e-9) | (xy[:, 1] < y0 - 1e-9) | (xy[:, 1] > y1 + 1e-9)
            if out.any():
                bad.append((ax.get_title(), xy[out][:2].round(3).tolist()))
        for p in ax.patches:                                 # bars
            bb = p.get_bbox() if hasattr(p, 'get_bbox') else None
            if bb is not None and p.get_transform() == ax.transData and (bb.y0 < y0 - 1e-9 or bb.y1 > y1 + 1e-9):
                bad.append((ax.get_title(), 'bar', round(bb.y0, 3), round(bb.y1, 3)))
    return bad


SAVED = []


def save(fig, name, folder=OUT):
    bad = hidden(fig)
    assert not bad, f'{name}: data outside the axes: {bad[:3]}'
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):                               # no timestamp: rebuilding gives identical files
        fig.savefig(folder / f'{name}.{ext}', facecolor='white', metadata={'CreationDate': None} if ext == 'pdf' else None)
    plt.close(fig)
    SAVED.append(folder / f'{name}.png')
