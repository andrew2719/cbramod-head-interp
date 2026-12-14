"""Build the result figures of the final report (final_report_assets/figures/, PNG at 300 dpi) from the exported result files.

    python final_report_assets/scripts/build_figures.py

Figure A ablation, B causal tracing, C EEG activation patching, D GPT-2 reference (IOI), E cross-model summary; every panel is also
saved on its own. Every plotted number is read from its source file through `point()`, which also writes it (with the source file,
row key and column) to figures/source_data/<figure>.csv; final_report_assets/scripts/validate.py re-checks those files.
The three methodology diagrams (paper/methodology_figures/) are not touched.
"""
import ast
import json
import re

import numpy as np
import pandas as pd

from common import (ALPHAS, COL, CMAP, COMPONENTS, FIGURES, GRID, HEADS, HEAD_TICKS, MEAN4, MODELS, NAME, REF, ROOT, SPLITS, SUP,
                    TEXTWIDTH, mix, nice_max, num, one, read, sources, split_path, style, write_figure_data)

style()
import matplotlib.pyplot as plt                              # noqa: E402  (after the Agg backend is set)
from matplotlib.lines import Line2D                          # noqa: E402

RECORDS = {}
FIG = None                                                   # figure currently being drawn (records go to its data file)


def point(panel, model, split, series, item, file, key, col, lo=None, hi=None, scale=1.0, q=None):
    """(value, ci_low, ci_high, q) of one plotted estimate, read from its source row; recorded for validation."""
    r = one(read(file), **key)
    v = scale * num(r[col])
    a = scale * num(r[lo]) if lo else np.nan
    b = scale * num(r[hi]) if hi else np.nan
    qq = num(r[q]) if q and r[q] not in ('True', 'False') else np.nan       # a BH decision (True / False) is recorded, not plotted as a star
    RECORDS.setdefault(FIG, []).append(dict(
        figure=FIG, panel=panel, model=NAME.get(model, model), split=split, series=series, item=item,
        value=repr(v), ci_low=repr(a) if lo else '', ci_high=repr(b) if hi else '', q=r[q] if q else '',
        value_column=col, ci_low_column=lo or '', ci_high_column=hi or '', q_column=q or '', scale=repr(float(scale)),
        sources=sources(main=(file, key))))
    return v, a, b, qq


# ---- drawing helpers -----------------------------------------------------------------------------------------------
SERIES = [(m, sp) for m in MODELS for sp in SPLITS]


def mstyle(m, sp, marker='o', ms=3.4):
    return dict(marker=marker, ms=ms, mec=COL[m], mfc=COL[m] if sp == 'test' else 'white', mew=0.9, ls='none', zorder=4)


def series_handles(series=SERIES):
    return [Line2D([], [], **mstyle(m, sp), label=f'{NAME[m]}, {sp}') for m, sp in series]


def top_legend(fig, handles, ncol=4, y=1.0):
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, handletextpad=0.3, columnspacing=1.0)


def label_panel(sub, letter, x=0.0):
    sub.text(x, 1.0, f'({letter})', transform=sub.transSubfigure, fontsize=8.5, fontweight='bold', va='top', ha='left')


def note(fig, text, y=-0.005):
    fig.text(0.0, y, text, ha='left', va='top', fontsize=6, color='#555555', wrap=True)


def dotci(ax, items, get, series=SERIES, xlabel='', refs=(0,), stars=True, spread=0.56, ms=3.4, minimum=None):
    """Horizontal estimate + 95% CI per item and series; get(item_key, model, split) -> (v, lo, hi, q).
    Stars: q < 0.05 of the tested metric only (get returns q = nan for metrics that were not tested)."""
    ext = []
    for i, (label, key) in enumerate(items):
        ser = series(key) if callable(series) else series
        k = len(ser)
        offs = (np.arange(k) - (k - 1) / 2) * (spread / max(k - 1, 1)) if k > 1 else np.zeros(1)
        for j, (m, sp) in enumerate(ser):
            v, lo, hi, q = get(key, m, sp)
            y = i + offs[j]
            ext += [x for x in (v, lo, hi) if np.isfinite(x)]
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y, y], color=COL[m], lw=0.9, zorder=3, solid_capstyle='butt')
            if np.isfinite(v):
                ax.plot([v], [y], **mstyle(m, sp, ms=ms))
                if stars and np.isfinite(q) and q < 0.05:
                    ax.annotate('*', (np.nanmax([v, hi]), y), xytext=(2, -1.5), textcoords='offset points', ha='left', va='center', fontsize=7)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for lab, _ in items])
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    for i in range(1, len(items)):
        ax.axhline(i - 0.5, color=GRID, lw=0.5, zorder=0)
    for r in refs:
        ax.axvline(r, color=REF, lw=0.6, zorder=1)
    if ext:
        lo_, hi_ = min(ext + ([minimum[0]] if minimum else [])), max(ext + ([minimum[1]] if minimum else []))
        span = (hi_ - lo_) or 1.0
        ax.set_xlim(lo_ - 0.05 * span, hi_ + 0.08 * span)
    ax.set_xlabel(xlabel)
    return ext


def common_xlim(axs, exts, minimum=None):
    """One x-range for panels that share their x-axis: covers every estimate and CI end of every panel (and the minimum view)."""
    allx = [x for e in exts for x in e] + (list(minimum) if minimum else [])
    lo_, hi_ = min(allx), max(allx)
    span = (hi_ - lo_) or 1.0
    for ax in axs:
        ax.set_xlim(lo_ - 0.05 * span, hi_ + 0.08 * span)


def heatmap(ax, M, vmax, title='', xt=None, yt=None, sig=None, fontsize=6):
    im = ax.imshow(M, cmap=CMAP, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(xt if xt is not None else range(1, M.shape[1] + 1), fontsize=fontsize)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(yt if yt is not None else range(1, M.shape[0] + 1), fontsize=fontsize)
    ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.5)
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if sig is not None:
        ys, xs = np.where(sig)
        ax.plot(xs, ys, 'o', ms=1.3, mfc='black', mec='white', mew=0.25)
    if title:
        ax.set_title(title, fontsize=7)
    return im


def colorbar(fig, im, axes, label, shrink=0.85):
    cb = fig.colorbar(im, ax=axes, shrink=shrink, aspect=22, pad=0.015)
    cb.set_label(label, fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb


def hidden_points(fig):
    """Plotted data (lines and markers in data coordinates) outside their axes' limits."""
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
                bad.append((ax.get_title() or ax.get_xlabel(), xy[out][:3].round(4).tolist()))
    return bad


SAVED = []


def save(fig, name):
    bad = hidden_points(fig)
    assert not bad, f'{name}: values outside the axes would be hidden: {bad[:3]}'
    path = FIGURES / f'{name}.png'
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)
    SAVED.append(path)


def lc(s):
    return s[0].lower() + s[1:]


# ======================================================================================================================
# Figure A: ablation (EEG models)
ABL = {'zero': 'zero_ablation', 'mean': 'mean_ablation'}


def abl_point(panel, meth, sp, m, t, item, base=None):
    f = split_path(sp, f'{base or m}/{ABL[meth]}/summary.csv')
    return point(panel, m, sp, meth, item, f, dict(target_id=t), 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', q='q_bh')


def figA_heads(fig, sp='validation'):
    cols = [(m, meth) for m in MODELS for meth in ('zero', 'mean')]
    mats = {}
    for split in SPLITS:                                     # both splits: one colour scale for the validation and test maps
        for m, meth in cols:
            M = np.full((12, len(HEADS[m])), np.nan)
            Q = np.full_like(M, np.nan)
            for l in range(1, 13):
                for j, hd in enumerate(HEADS[m]):
                    v, lo, hi, q = abl_point('a', meth, split, m, f'L{l:02d}-{hd}', f'L{l:02d}-{hd}')
                    M[l - 1, j], Q[l - 1, j] = v, q
            mats[(split, m, meth)] = (M, Q)
    vmax = nice_max(max(np.nanmax(np.abs(M)) for M, _ in mats.values()))
    mats = {(m, meth): mats[(sp, m, meth)] for m, meth in cols}
    axs = fig.subplots(1, 4, gridspec_kw=dict(width_ratios=[8, 8, 10, 10]))
    for c, (m, meth) in enumerate(cols):
        M, Q = mats[(m, meth)]
        im = heatmap(axs[c], M, vmax, title=f'{NAME[m]}: {meth}', xt=HEAD_TICKS[m], sig=Q < 0.05)
        axs[c].set_xlabel('head')
        if c == 0:
            axs[c].set_ylabel(f'{sp} split\nlayer')
        else:
            axs[c].set_yticklabels([])
    colorbar(fig, im, axs, 'BA loss, subject mean (pp)')
    return vmax


def figA_ffn_layers(fig):
    axs = fig.subplots(1, 2, sharey=True)
    allv = []
    for ax, meth in zip(axs, ('zero', 'mean')):
        layers = np.arange(1, 13)
        for k, (m, sp) in enumerate(SERIES):
            dx = (k - 1.5) * 0.16
            vals = [abl_point('b', meth, sp, m, f'L{l:02d}-FFN', f'L{l:02d}-FFN') for l in layers]
            v, lo, hi = (np.array([x[i] for x in vals]) for i in range(3))
            allv += [v, lo, hi]
            ax.plot(layers + dx, v, color=COL[m], lw=0.7, ls='-' if sp == 'test' else (0, (3, 2)), zorder=2)
            for xi, a, b in zip(layers + dx, lo, hi):
                ax.plot([xi, xi], [a, b], color=COL[m], lw=0.7, zorder=3)
            ax.plot(layers + dx, v, **mstyle(m, sp, ms=2.8))
        ax.axhline(0, color=REF, lw=0.6, zorder=1)
        ax.set_xticks(layers)
        ax.set_xlabel('layer of the ablated FFN')
        ax.set_title(f'{meth.capitalize()} ablation: one FFN')
    flat = np.concatenate(allv)
    lo_, hi_ = np.nanmin(flat), np.nanmax(flat)
    axs[0].set_ylim(min(0, lo_) - 0.05 * (hi_ - lo_), hi_ + 0.06 * (hi_ - lo_))
    axs[0].set_ylabel('BA loss, subject mean (pp)')


GROUP_ITEMS = [('Separate: spatial heads (CBraMod) /\ngroup A, heads 1–5 (LaBraM)', 'separate_1'),
               ('Separate: temporal heads (CBraMod) /\ngroup B, heads 6–10 (LaBraM)', 'separate_2'),
               ('Joint: all heads', 'joint'), ('Sum of the two separate\n(descriptive, no CI)', 'sum'), ('Joint − sum\n(descriptive)', 'diff')]
GROUP_IDS = {'cbramod': ('ALL-HEADS', 'ALL-S-HEADS', 'ALL-T-HEADS'), 'labram': ('ALL-HEADS', 'ALL-HEADS-A', 'ALL-HEADS-B')}


def group_point(panel, meth, sp, m, part):
    j, s1, s2 = GROUP_IDS[m]
    if part in ('joint', 'separate_1', 'separate_2'):
        t = dict(joint=j, separate_1=s1, separate_2=s2)[part]
        base = SUP if (m == 'labram' and t != 'ALL-HEADS') else m
        return abl_point(panel, meth, sp, m, t, part, base=base)
    f = split_path(sp, 'comparison/head_group_collective.csv')
    key = dict(model=NAME[m], scope='network', layer='', method=meth, alpha='')
    if part == 'sum':
        return point(panel, m, sp, meth, part, f, key, 'sum_of_halves')
    return point(panel, m, sp, meth, part, f, key, 'collective_minus_sum', 'ci_low', 'ci_high')


def figA_groups(fig):
    axs = fig.subplots(1, 2, sharey=True, sharex=True)
    exts = []
    for ax, meth in zip(axs, ('zero', 'mean')):
        exts.append(dotci(ax, GROUP_ITEMS, lambda key, m, sp, meth=meth: group_point('c', meth, sp, m, key), xlabel='BA loss, subject mean (pp), 95% CI'))
        ax.set_title(f'{meth.capitalize()} ablation (network-wide)')
    common_xlim(axs, exts)
    axs[1].tick_params(axis='y', labelleft=False)


ABL_NOTE = ('Points: estimate; lines: 95% CI (paired subject bootstrap, 10,000 resamples). * and dots in (a): q < 0.05, exact sign-flip test over subjects '
            'on the subject-mean BA loss, Benjamini–Hochberg within the test family; the sum of the separate groups and joint − sum are descriptive '
            '(not tested). Open markers / dashed: validation; filled / solid: held-out test. (a) validation; shared colour scale.')


def figure_A():
    global FIG
    FIG = 'figure_A_ablation'
    F = plt.figure(figsize=(TEXTWIDTH, 6.5), layout='constrained')
    sf = F.subfigures(3, 1, height_ratios=[2.15, 1.75, 2.35], hspace=0.03)
    vmax = figA_heads(sf[0])
    n_sig = sum(num(one(read(split_path('validation', f'{m}/{ABL[meth]}/summary.csv')), target_id=f'L{l:02d}-{hd}').q_bh) < 0.05
                for m in MODELS for meth in ABL for l in range(1, 13) for hd in HEADS[m])
    figA_ffn_layers(sf[1])
    figA_groups(sf[2])
    for s, l in zip(sf, 'abc'):
        label_panel(s, l)
    top_legend(F, series_handles())
    note(F, ABL_NOTE + f' {n_sig} of {2 * (96 + 120)} single-head conditions in (a) reach q < 0.05 (single-head test family).')
    save(F, FIG)
    for fn, name, size in ((figA_heads, 'a_head_heatmaps', (TEXTWIDTH, 2.2)), (figA_ffn_layers, 'b_ffn_layers', (TEXTWIDTH, 1.8)),
                           (figA_groups, 'c_head_groups', (TEXTWIDTH, 2.3))):
        f = plt.figure(figsize=size, layout='constrained')
        fn(f)
        if name != 'a_head_heatmaps':
            top_legend(f, series_handles())
        save(f, f'{FIG}_{name}')
    f = plt.figure(figsize=(TEXTWIDTH, 2.2), layout='constrained')       # the same heatmaps on the held-out test split
    figA_heads(f, 'test')
    save(f, f'{FIG}_a_head_heatmaps_test')
    return vmax


# ======================================================================================================================
# Figure B: causal tracing
TRC_ITEMS = [('all heads', 'ALL-HEADS'), ('first FFN (layer 1)', 'L01-FFN'), ('all FFNs', 'ALL-FFN')]


def trc_point(panel, sp, m, a, t, col, lo=None, hi=None, q=None, scale=1.0, series=''):
    f = split_path(sp, f'{m}/causal_tracing/summary.csv')
    return point(panel, m, sp, series or f'{a:g} sigma', t, f, dict(alpha=f'{a:.1f}', target_id=t), col, lo, hi, scale=scale, q=q)


def figB_ba(fig):
    axs = fig.subplots(1, 4, sharey=True, sharex=True)
    items = [('clean', ('ALL-HEADS', 'clean_ba_pooled_frac')), ('corrupted', ('ALL-HEADS', 'corrupted_ba_pooled_frac'))] + \
            [(f'restored: {lab}', (t, 'restored_ba_pooled_frac')) for lab, t in TRC_ITEMS]
    exts = []
    for ax, (m, a) in zip(axs, [(m, a) for m in MODELS for a in ALPHAS]):
        exts.append(dotci(ax, items, lambda key, mm, sp, a=a: trc_point('a', sp, mm, a, key[0], key[1], scale=100.0, series=f'{a:g} sigma BA'),
                          series=[(m, sp) for sp in SPLITS], xlabel='BA, pooled (%)', refs=(25,), spread=0.34))
        ax.set_title(f'{NAME[m]}, α = {a:g}', fontsize=7)
    common_xlim(axs, exts, minimum=(20, 65))
    for ax in axs[1:]:
        ax.tick_params(axis='y', labelleft=False)


def figB_ie(fig):
    axs = fig.subplots(1, 2, sharey=True, sharex=True)
    items = [('noise effect TE\n(clean − corrupted)', 'TE')] + [(f'IE: restore {lab}', t) for lab, t in TRC_ITEMS]
    exts = []
    for ax, a in zip(axs, ALPHAS):
        def g(key, m, sp, a=a):
            if key == 'TE':
                v, lo, hi, _ = trc_point('b', sp, m, a, 'ALL-HEADS', 'te_fixed_subject_mean_logit', 'te_fixed_ci_low_logit', 'te_fixed_ci_high_logit', series='TE')
                return v, lo, hi, np.nan                    # TE is not tested
            return trc_point('b', sp, m, a, key, 'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', q='q_bh', series='IE')
        exts.append(dotci(ax, items, g, xlabel='fixed-margin logit, subject mean, 95% CI'))
        ax.set_title(f'α = {a:g} (noise SD = {a:g}σ)')
    common_xlim(axs, exts)
    axs[1].tick_params(axis='y', labelleft=False)


def figB_recovery(fig):
    axs = fig.subplots(1, 2, sharey=True, sharex=True)
    allx = []
    for ax, a in zip(axs, ALPHAS):
        ext = dotci(ax, TRC_ITEMS, lambda key, m, sp, a=a: trc_point('c', sp, m, a, key, 'recovery_fixed_pct', series='recovery'),
                    xlabel='normalized recovery = mean IE / mean TE (%)', refs=(0, 100), stars=False)
        allx += ext
        ax.set_title(f'α = {a:g} (noise SD = {a:g}σ)')
    lo_, hi_ = min(allx + [-10]), max(allx + [110])
    span = hi_ - lo_
    for ax in axs:
        ax.set_xlim(lo_ - 0.06 * span, hi_ + 0.06 * span)
        ax.axvspan(lo_ - 0.06 * span, 0, color='#F5ECEA', zorder=0, lw=0)
        ax.axvspan(100, hi_ + 0.06 * span, color='#EAEFF5', zorder=0, lw=0)
        for ln in list(ax.get_lines()):                     # label every estimate outside 0-100 with its value, right of the marker
            xy = np.asarray(ln.get_xydata(), float)
            if len(xy) == 1 and ln.get_marker() == 'o' and (xy[0, 0] < 0 or xy[0, 0] > 100):
                ax.annotate(f'{xy[0, 0]:.1f}', xy[0], xytext=(4, 0), textcoords='offset points', ha='left', va='center', fontsize=6, color='#333333')
    axs[1].tick_params(axis='y', labelleft=False)


TRC_NOTE = ('Noise α·σ added to the patch embeddings (σ: SD of each model\'s clean training embeddings); 3 noise draws per trial. (a) pooled balanced '
            'accuracy of each run, grey line: chance (25%). (b) TE = clean − corrupted, IE = restored − corrupted, fixed margin z[true] − z[strongest '
            'clean competitor]; lines: 95% CI (paired subject bootstrap); * q < 0.05 (exact sign-flip test on the subject IE, BH within test family and α; '
            'TE not tested). (c) ratio of subject means, no CI exported, never clipped; shaded: below 0 (restoring the component lowers the fixed margin '
            'below its corrupted value) and above 100% (IE exceeds TE); values outside 0–100% are labelled. CBraMod, α = 3, validation: the TE CI '
            'includes 0. Open markers: validation; filled: held-out test.')


def figure_B():
    global FIG
    FIG = 'figure_B_causal_tracing'
    F = plt.figure(figsize=(TEXTWIDTH, 6.3), layout='constrained')
    sf = F.subfigures(3, 1, height_ratios=[1.75, 2.1, 1.9], hspace=0.03)
    figB_ba(sf[0])
    figB_ie(sf[1])
    figB_recovery(sf[2])
    for s, l in zip(sf, 'abc'):
        label_panel(s, l)
    top_legend(F, series_handles())
    note(F, TRC_NOTE)
    save(F, FIG)
    for fn, name, size in ((figB_ba, 'a_balanced_accuracy', (TEXTWIDTH, 1.8)), (figB_ie, 'b_indirect_effect', (TEXTWIDTH, 2.1)),
                           (figB_recovery, 'c_recovery', (TEXTWIDTH, 1.9))):
        f = plt.figure(figsize=size, layout='constrained')
        fn(f)
        top_legend(f, series_handles())
        save(f, f'{FIG}_{name}')


# ======================================================================================================================
# Figure C: EEG activation patching
PAT_ITEMS = [('all heads', 'ALL-HEADS'), ('first FFN (layer 1)', 'L01-FFN'), ('all FFNs', 'ALL-FFN')]


def agg_point(panel, family, sp, m, t, col, series, ci=True, scale=100.0, base=None):
    f = split_path(sp, f'{base or m}/activation_patching/{family}/aggregate_primary.csv')
    return point(panel, m, sp, series, t, f, dict(target_id=t), col, f'{col}_ci_low' if ci else None, f'{col}_ci_high' if ci else None, scale=scale)


def figC_components(fig):
    axs = fig.subplots(1, 3, sharey=True, sharex=True)
    exts = []
    for ax, (col, ttl) in zip(axs, [('normalized_transfer_pooled', 'Raw transfer\n(all pairs)'),
                                    ('normalized_transfer_matched_pooled', 'Raw transfer\n(matched pairs)'),
                                    ('normalized_adjusted_pooled', 'Same-class-control-adjusted\n(matched pairs)')]):
        exts.append(dotci(ax, PAT_ITEMS, lambda key, m, sp, col=col: agg_point('a', 'main_primary', sp, m, key, col, col), xlabel='normalized transfer (%)',
                          stars=False, refs=(0, 100)))
        ax.set_title(ttl)
    common_xlim(axs, exts, minimum=(-12, 102))
    for ax in axs[1:]:
        ax.tick_params(axis='y', labelleft=False)


SECOND_SHADE = {1: 1.0, 2: 0.72, 3: 0.5, 4: 0.32}


def figC_temporal(fig):
    axs = fig.subplots(1, 2, sharey=True)
    depths = np.arange(13)
    allv = []
    for ax, m in zip(axs, MODELS):
        for sp in SPLITS:
            for s in (1, 2, 3, 4):
                vals = [agg_point('b', 'residual', sp, m, f'D{d:02d}-T{s}', 'normalized_transfer_pooled', f'second {s}') for d in depths]
                v, lo, hi = (np.array([x[i] for x in vals]) for i in range(3))
                c = mix(COL[m], SECOND_SHADE[s])
                allv += [v, lo, hi]
                ax.fill_between(depths, lo, hi, color=c, alpha=0.18 if sp == 'test' else 0.10, lw=0)
                ax.plot(depths, v, color=c, lw=1.1 if s == 1 else 0.85, ls='-' if sp == 'test' else (0, (3, 2)), marker='o', ms=2.2,
                        mfc=c if sp == 'test' else 'white', mec=c, mew=0.6)
        ax.axhline(0, color=REF, lw=0.6)
        ax.axhline(100, color=REF, lw=0.6, ls=(0, (1, 2)))
        ax.set_xticks(depths)
        ax.set_xticklabels(['in'] + [str(d) for d in depths[1:]])
        ax.set_xlabel('residual depth (in: input of layer 1; d: output of layer d)')
        ax.set_title(f'{NAME[m]}: copy one second, all 64 electrodes')
        hs = [Line2D([], [], color=mix(COL[m], SECOND_SHADE[s]), lw=1.1, label=f'{s - 1}–{s} s') for s in (1, 2, 3, 4)]
        hs += [Line2D([], [], color='#555555', lw=0.9, ls=(0, (3, 2)), marker='o', ms=2.2, mfc='white', label='validation'),
               Line2D([], [], color='#555555', lw=0.9, ls='-', marker='o', ms=2.2, label='test')]
        ax.legend(handles=hs, ncol=3, fontsize=6, loc='center right', bbox_to_anchor=(1.0, 0.5), handlelength=1.6, columnspacing=0.8)
    flat = np.concatenate(allv)
    axs[0].set_ylim(min(-2, np.nanmin(flat)) - 2, max(102, np.nanmax(flat)) + 2)
    axs[0].set_ylabel('raw normalized transfer (%)')


def sel_heads(m):
    rk = read(split_path('validation', f'{m}/activation_patching/selected_heads/ranking.csv'))
    rk = rk[rk.selected == 'True'].sort_values('rank', key=lambda s: s.astype(int))
    return rk.target_id.tolist()


def figC_selected(fig):
    axs = fig.subplots(1, 3, sharey=True, sharex=True)
    items = [(f'{NAME[m]} {h}', (m, h)) for m in MODELS for h in sel_heads(m)]
    exts = []
    for ax, (v, ttl) in zip(axs, [('full', 'Full head output'), ('pattern', 'Pattern only (A)'), ('value', 'Value only (V)')]):
        exts.append(dotci(ax, items, lambda key, m, sp, v=v: agg_point('c', 'selected_heads', sp, m, f'{key[1]}/{v}', 'normalized_transfer_pooled', v),
                          series=lambda key: [(key[0], sp) for sp in SPLITS], xlabel='raw normalized transfer (%)', stars=False, spread=0.3))
        ax.set_title(ttl)
    common_xlim(axs, exts)
    for ax in axs[1:]:
        ax.tick_params(axis='y', labelleft=False)


PAT_NOTE = ('Normalized transfer = Σ (margin change of the base trial when the component is copied from the source trial) / Σ (clean margin gap), '
            'pooled over pairs per direction, then the equal-weight mean of the 4 primary directions; lines / ribbons: 95% CI (paired subject bootstrap, '
            '10,000 resamples). Matched pairs: pairs with a same-class control donor; adjusted = matched transfer − control transfer. Aggregates are not '
            'tested (sign-flip tests are per direction, on the unnormalized adjusted margin transfer). (b) residual subset; dotted line: full state '
            '(100% by construction). (c) selected-head subset; heads selected on validation, reused on test. Open / dashed: validation; filled / solid: test.')


def figure_C():
    global FIG
    FIG = 'figure_C_activation_patching'
    F = plt.figure(figsize=(TEXTWIDTH, 6.4), layout='constrained')
    sf = F.subfigures(3, 1, height_ratios=[1.75, 2.35, 2.2], hspace=0.03)
    figC_components(sf[0])
    figC_temporal(sf[1])
    figC_selected(sf[2])
    for s, l in zip(sf, 'abc'):
        label_panel(s, l)
    top_legend(F, series_handles())
    note(F, PAT_NOTE)
    save(F, FIG)
    for fn, name, size, leg in ((figC_components, 'a_components', (TEXTWIDTH, 1.8), True), (figC_temporal, 'b_temporal_residual', (TEXTWIDTH, 2.3), False),
                                (figC_selected, 'c_selected_heads', (TEXTWIDTH, 2.2), True)):
        f = plt.figure(figsize=size, layout='constrained')
        fn(f)
        if leg:
            top_legend(f, series_handles())
        save(f, f'{FIG}_{name}')


# ======================================================================================================================
# Figure D: GPT-2 small on IOI (reference)
G = 'results/gpt2'


def gpt2_labels():
    nb = json.loads((ROOT / 'notebooks/gpt2/01_gpt2_ioi_comparison.ipynb').read_text())
    src = next(''.join(c['source']) for c in nb['cells'] if 'POS_LABELS' in ''.join(c['source']))
    return ast.literal_eval(re.search(r'POS_LABELS = (\[.*\])\s*\n', src).group(1))


def gpt2_point(panel, file, name, series, scale=100.0, q=None):
    return point(panel, 'gpt2', 'IOI', series, name, f'{G}/{file}', dict(name=name), 'effect', 'lo', 'hi', scale=scale, q=q)


def figD_heads(fig):
    ax = fig.subplots(1, 1)
    M = np.full((12, 12), np.nan)
    S = np.zeros((12, 12), bool)
    for l in range(12):
        for h in range(12):
            M[l, h] = gpt2_point('a', 'heads.csv', f'L{l}H{h}', 'head', q='real')[0]     # q column: the BH decision (dots)
            S[l, h] = one(read(f'{G}/heads.csv'), name=f'L{l}H{h}').real == 'True'
    vmax = nice_max(np.nanmax(np.abs(M)))
    im = heatmap(ax, M, vmax, title='Single heads (full head output)', xt=[str(h) for h in range(12)], yt=[str(l) for l in range(12)], sig=S)
    ax.set_xlabel('head (0-indexed)')
    ax.set_ylabel('layer (0-indexed)')
    colorbar(fig, im, ax, 'normalized transfer (%)')


def figD_blocks(fig):
    ax = fig.subplots(1, 1)
    x = np.arange(12)
    allv = []
    for kind, lab, mk, c in (('attn', 'attention block', 'o', COL['gpt2']), ('ffn', 'MLP block', 's', '#A0A0A0')):
        vals = [gpt2_point('c', 'blocks.csv', f'{kind}{l}', lab) for l in x]
        v, lo, hi = (np.array([z[i] for z in vals]) for i in range(3))
        allv += [v, lo, hi]
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(x, v, color=c, lw=0.9, marker=mk, ms=2.6, label=lab)
    ax.axhline(0, color=REF, lw=0.6)
    ax.set_xticks(x)
    ax.set_xlabel('layer (0-indexed)')
    ax.set_ylabel('normalized transfer (%)')
    ax.set_title('Whole blocks, one layer at a time')
    ax.legend(fontsize=6, loc='upper right')
    flat = np.concatenate(allv)
    ax.set_ylim(np.nanmin(flat) - 5, np.nanmax(flat) + 5)


def figD_residual(fig):
    ax = fig.subplots(1, 1)
    labels = gpt2_labels()
    M = np.full((13, len(labels)), np.nan)
    for d in range(13):
        for p in range(len(labels)):
            M[d, p] = gpt2_point('b', 'resid_pos.csv', f'r{d}.pos{p}', 'residual position')[0]
    im = heatmap(ax, M, nice_max(np.nanmax(np.abs(M))), title='Residual stream, one token position', xt=labels, yt=[str(d) for d in range(13)], fontsize=6)
    plt.setp(ax.get_xticklabels(), rotation=60, ha='right', rotation_mode='anchor')
    ax.set_ylabel('depth (0: embeddings; d: output of layer d − 1)')
    colorbar(fig, im, ax, 'normalized transfer (%)')


def gpt2_top3():
    h = read(f'{G}/heads.csv').copy()
    return h.assign(e=h.effect.astype(float)).sort_values('e', ascending=False)['name'].head(3).tolist()


def figD_deep(fig):
    ax = fig.subplots(1, 1)
    heads = gpt2_top3()
    variants = [('full', 'full head output', 'o'), ('pattern', 'pattern only (A)', '^'), ('value', 'value only (V)', 's')]
    allx = []
    for i, h in enumerate(heads):
        for j, (v, lab, mk) in enumerate(variants):
            val, lo, hi, _ = gpt2_point('d', 'deep.csv', f'{h}|{v}', v)
            y = i + (j - 1) * 0.24
            allx += [val, lo, hi]
            ax.plot([lo, hi], [y, y], color=COL['gpt2'], lw=0.9)
            ax.plot([val], [y], marker=mk, ms=3.4, color=COL['gpt2'], mfc='white' if v != 'full' else COL['gpt2'], ls='none', label=lab if i == 0 else None)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels(heads)
    ax.set_ylim(len(heads) - 0.5, -0.5)
    ax.axvline(0, color=REF, lw=0.6)
    ax.set_xlim(min(allx) - 3, max(allx) + 3)
    ax.set_xlabel('normalized transfer (%), 95% CI')
    ax.set_title('Top-3 heads: what is copied')
    ax.legend(fontsize=6, loc='center')
    ax.tick_params(axis='y', length=0)


GPT2_NOTE = ('GPT-2 small on indirect object identification (IOI; separate reference experiment, not the EEG task): 120 prompt pairs differing only '
             'in the repeated name. Normalized transfer = Σ ΔLD / Σ clean gap (logit difference between the two names), no same-class control; '
             'CIs: 95% bootstrap over prompt pairs (1,000 resamples); dots in (a): BH-FDR q = 0.05 within the experiment. Layers and heads 0-indexed.')


def figure_D():
    global FIG
    FIG = 'figure_D_gpt2_reference'
    F = plt.figure(figsize=(TEXTWIDTH, 5.0), layout='constrained')
    rows = F.subfigures(2, 1, height_ratios=[2.6, 2.1], hspace=0.03)
    top = rows[0].subfigures(1, 2, width_ratios=[1.0, 1.15], wspace=0.02)
    bot = rows[1].subfigures(1, 2, width_ratios=[1.0, 1.15], wspace=0.02)
    figD_heads(top[0])
    figD_residual(top[1])
    figD_blocks(bot[0])
    figD_deep(bot[1])
    for s, l in zip((top[0], top[1], bot[0], bot[1]), 'abcd'):      # row-first: (a) (b) on top, (c) (d) below
        label_panel(s, l)
    note(F, GPT2_NOTE)
    save(F, FIG)
    for fn, name, size in ((figD_heads, 'a_heads', (2.7, 2.5)), (figD_residual, 'b_residual_positions', (3.0, 2.6)), (figD_blocks, 'c_blocks', (2.7, 2.0)),
                           (figD_deep, 'd_top3_heads', (2.9, 2.0))):
        f = plt.figure(figsize=size, layout='constrained')
        fn(f)
        save(f, f'{FIG}_{name}')


# ======================================================================================================================
# Figure E: cross-model summary (EEG validation vs GPT-2 IOI reference)
def eeg_top_head(m):
    a = read(split_path('validation', f'{m}/activation_patching/main_primary/aggregate_primary.csv'))
    a = a[a.test_family == 'single_heads']
    return a.loc[a.normalized_transfer_pooled.astype(float).idxmax(), 'target_id']


def cross_rows(ax, entries, xlabel, minimum=(0, 100)):
    """entries: (label, model, (v, lo, hi)); EEG rows first, then a divider and the GPT-2 row(s)."""
    allx = []
    for i, (lab, m, (v, lo, hi)) in enumerate(entries):
        ax.plot([lo, hi], [i, i], color=COL[m], lw=1.0)
        ax.plot([v], [i], marker='D' if m == 'gpt2' else 'o', ms=3.4 if m == 'gpt2' else 3.8, mec=COL[m], mfc='white', mew=0.9, ls='none')
        ax.annotate(f'{v:.1f}%', (max(v, hi), i), xytext=(3, 0), textcoords='offset points', va='center', fontsize=6)
        allx += [v, lo, hi]
    n_eeg = sum(m != 'gpt2' for _, m, _ in entries)
    ax.axhline(n_eeg - 0.5, color='#555555', lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([lab for lab, _, _ in entries])
    ax.set_ylim(len(entries) - 0.5, -0.5)
    ax.axvline(0, color=REF, lw=0.6)
    lo_, hi_ = min(allx + [minimum[0]]), max(allx + [minimum[1]])
    ax.set_xlim(lo_ - 0.04 * (hi_ - lo_), hi_ + 0.16 * (hi_ - lo_))
    ax.set_xlabel(xlabel)
    ax.tick_params(axis='y', length=0)


def figE_top_head(fig):
    ax = fig.subplots(1, 1)
    entries = []
    for m in MODELS:
        t = eeg_top_head(m)
        entries.append((f'{NAME[m]} {t}\n(EEG, validation)', m, agg_point('a', 'main_primary', 'validation', m, t, 'normalized_transfer_pooled', 'strongest head')[:3]))
    h = gpt2_top3()[0]
    entries.append((f'GPT-2 small {h}\n(IOI reference)', 'gpt2', gpt2_point('a', 'heads.csv', h, 'strongest head')[:3]))
    cross_rows(ax, entries, 'raw normalized transfer (%)', minimum=(0, 40))
    ax.set_title('Strongest positive single head')


def figE_first_ffn(fig):
    ax = fig.subplots(1, 1)
    entries = [(f'{NAME[m]} layer-1 FFN\n(EEG, validation)', m, agg_point('b', 'main_primary', 'validation', m, 'L01-FFN', 'normalized_transfer_pooled', 'first FFN')[:3])
               for m in MODELS]
    entries.append(('GPT-2 small MLP 0\n(IOI reference)', 'gpt2', gpt2_point('b', 'blocks.csv', 'ffn0', 'first MLP')[:3]))
    cross_rows(ax, entries, 'raw normalized transfer (%)')
    ax.set_title('First FFN / MLP block')


def figE_selected(fig):
    axs = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    variants = [('full', 'full', 'o'), ('pattern', 'pattern only', '^'), ('value', 'value only', 's')]
    groups = [('eeg', [(m, h) for m in MODELS for h in sel_heads(m)]), ('gpt2', [('gpt2', h) for h in gpt2_top3()])]
    for ax, (kind, heads) in zip(axs, groups):
        allx = []
        for i, (m, h) in enumerate(heads):
            for j, (v, lab, mk) in enumerate(variants):
                if m == 'gpt2':
                    val, lo, hi, _ = gpt2_point('c', 'deep.csv', f'{h}|{v}', v)
                else:
                    val, lo, hi, _ = agg_point('c', 'selected_heads', 'validation', m, f'{h}/{v}', 'normalized_transfer_pooled', v)
                y = i + (j - 1) * 0.25
                allx += [val, lo, hi]
                ax.plot([lo, hi], [y, y], color=COL[m], lw=0.8)
                ax.plot([val], [y], marker=mk, ms=3.1, mec=COL[m], mfc='white', mew=0.8, ls='none')
        ax.set_yticks(range(len(heads)))
        ax.set_yticklabels([f'{NAME[m].split()[0]} {h}' for m, h in heads], fontsize=6)
        ax.set_ylim(len(heads) - 0.5, -0.5)
        ax.axvline(0, color=REF, lw=0.6)
        span = max(allx) - min(allx)
        ax.set_xlim(min(allx) - 0.06 * span, max(allx) + 0.06 * span)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('raw normalized transfer (%)')
        ax.set_title('EEG selected heads (validation)' if kind == 'eeg' else 'GPT-2 top-3 heads (IOI reference)')
        if kind == 'eeg':
            ax.axhline(2.5, color='#555555', lw=0.5, ls=(0, (2, 2)))
    hs = [Line2D([], [], marker=mk, ms=3.1, color='#444444', mfc='white', ls='none', label=lab) for v, lab, mk in variants]
    axs[1].legend(handles=hs, fontsize=6, loc='center')


CROSS_NOTE = ('Descriptive reference comparison, not a controlled comparison across modalities: EEG values are validation-split activation patching '
              '(PhysioNet-MI, mean of the 4 primary directions, pooled; (a, b) all main pairs, (c) selected-head subset); GPT-2 values are the separate IOI '
              'experiment (120 prompt pairs, no same-class control). Lines: 95% CIs (EEG: paired subject bootstrap; GPT-2: bootstrap over prompt pairs). '
              'Separate x-scales in (c).')


def figure_E():
    global FIG
    FIG = 'figure_E_cross_model'
    F = plt.figure(figsize=(TEXTWIDTH, 4.3), layout='constrained')
    rows = F.subfigures(2, 1, height_ratios=[1.7, 2.3], hspace=0.04)
    top = rows[0].subfigures(1, 2, wspace=0.03)
    figE_top_head(top[0])
    figE_first_ffn(top[1])
    figE_selected(rows[1])
    for s, l in zip((top[0], top[1], rows[1]), 'abc'):
        label_panel(s, l)
    note(F, CROSS_NOTE)
    save(F, FIG)
    for fn, name, size in ((figE_top_head, 'a_strongest_head', (2.7, 1.7)), (figE_first_ffn, 'b_first_ffn', (2.7, 1.7)), (figE_selected, 'c_selected_heads', (TEXTWIDTH, 2.3))):
        f = plt.figure(figsize=size, layout='constrained')
        fn(f)
        save(f, f'{FIG}_{name}')


if __name__ == '__main__':
    FIGURES.mkdir(parents=True, exist_ok=True)
    for old in FIGURES.glob('figure_*.png'):
        old.unlink()
    figure_A()
    figure_B()
    figure_C()
    figure_D()
    figure_E()
    for fig_name, recs in RECORDS.items():
        df = pd.DataFrame(recs).drop_duplicates(subset=['panel', 'model', 'split', 'series', 'item', 'value_column', 'sources'])
        write_figure_data(df, f'{fig_name}.csv')
        print(f'{fig_name}: {len(df)} plotted values')
    print('\n'.join(p.name for p in SAVED))
