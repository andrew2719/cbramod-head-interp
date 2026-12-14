"""Paper result figures 1-5 (final_report_assets_v2/figures/, PNG 600 dpi + PDF; panels in figures/panels/).

    python final_report_assets_v2/scripts/make_figures.py

Figure 1 ablation, 2 causal tracing, 3 EEG activation patching, 4 GPT-2 IOI reference, 5 cross-model comparison.
Data: the consolidated tables of final_report_assets/tables/ (validated against the result exports) and, for the single-head
maps and the GPT-2 residual map, the exports themselves. No value is recomputed; signed values are shown as recorded.
"""
import numpy as np

import style as S
from style import (COL, EEG, GREY, LIGHT, NAME, SPLITS, T, VAL_TINT, WIDTH, apply_style, colorbar, derived, fit_y, heatmap, marker, mix,
                   model_split_legend, panel_label, point, row, save, vdots, zero_line)

apply_style()
plt = S.plt
from matplotlib.lines import Line2D                          # noqa: E402
from matplotlib.legend_handler import HandlerTuple           # noqa: E402
from matplotlib.patches import Patch                         # noqa: E402
from matplotlib.ticker import MaxNLocator                    # noqa: E402

MINUS = '−'


def fmt(v, d=0):
    """A signed number with a typographic minus."""
    return f'{v:.{d}f}'.replace('-', MINUS)

SPLIT_DIR = {'validation': 'results', 'test': 'results_test'}
COMP4 = [('All\nheads', 'ALL-HEADS'), ('First\nFFN', 'L01-FFN'), ('All\nFFNs', 'ALL-FFN'), ('Heads\n+ FFNs', 'ALL-HEADS+ALL-FFN')]
COMP3 = COMP4[:3]
HEADS = {'cbramod': [f'{b}-H{k:02d}' for b in 'ST' for k in range(1, 5)], 'labram': [f'H{k:02d}' for k in range(1, 11)]}
HEAD_TICKS = {'cbramod': ['S1', 'S2', 'S3', 'S4', 'T1', 'T2', 'T3', 'T4'], 'labram': [str(k) for k in range(1, 11)]}


def nice(x):
    e = 10 ** np.floor(np.log10(abs(x)))
    return next(k * e for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * e >= abs(x) - 1e-12)


# ======================================================================================================================
# Figure 1: ablation
def fig1a(sub):
    axs = sub.subplots(1, 2, sharey=True)
    vals = []
    for ax, meth in zip(axs, ('zero', 'mean')):
        get = lambda key, m, sp, meth=meth: point('fig1', 'a', f'{meth} {m} {sp} {key}', f'{T}/table_02_ablation.csv',
                                                  dict(model=NAME[m], split=sp, method=f'{meth} ablation', target_id=key),
                                                  'ba_loss_subject_mean_pp', 'ba_loss_subject_mean_ci_low_pp', 'ba_loss_subject_mean_ci_high_pp')
        vals += vdots(ax, COMP4, get)
        zero_line(ax)
        ax.set_title(f'{meth.capitalize()} ablation')
    fit_y(axs[0], vals)
    axs[0].set_ylabel('BA loss (pp)')


def head_matrix(fig, panel, m, meth, sp):
    f = f'{SPLIT_DIR[sp]}/{m}/{meth}_ablation/summary.csv'
    return np.array([[point(fig, panel, f'{meth} {m} {sp} L{l:02d}-{h}', f, dict(target_id=f'L{l:02d}-{h}'), 'ba_loss_subject_mean_pp')[0]
                      for h in HEADS[m]] for l in range(1, 13)])


def fig1b(sub, sp='validation'):
    cols = [('cbramod', 'zero'), ('labram', 'zero'), ('cbramod', 'mean'), ('labram', 'mean')]
    mats = {(s, m, meth): head_matrix('fig1', 'b', m, meth, s) for s in SPLITS for m, meth in cols}     # one scale for both splits
    vmax = nice(max(np.nanmax(np.abs(M)) for M in mats.values()))
    axs = sub.subplots(1, 4, gridspec_kw=dict(width_ratios=[8, 10, 8, 10]))
    for i, (ax, (m, meth)) in enumerate(zip(axs, cols)):
        im = heatmap(ax, mats[(sp, m, meth)], vmax, HEAD_TICKS[m], [str(l) for l in range(1, 13)] if i == 0 else [''] * 12)
        ax.set_title(f'{NAME[m]}, {meth}', fontsize=7.5)
        ax.set_xlabel('Head', fontsize=7)
    axs[0].set_ylabel(f'Layer ({sp})')
    colorbar(sub, im, axs, 'BA loss (pp)', ticks=[-vmax, -vmax / 2, 0, vmax / 2, vmax])


GROUPS = {'cbramod': [('Spatial', 'separate_1'), ('Temporal', 'separate_2'), ('Both', 'joint')],
          'labram': [('Group A\n(H1–5)', 'separate_1'), ('Group B\n(H6–10)', 'separate_2'), ('Both', 'joint')]}


def group_row(m, sp, meth):
    return dict(model=NAME[m], split=sp, method=meth, alpha='', scope='network', layer='')


def fig1c(sub):
    axs = sub.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    f = f'{T}/table_03_attention_groups.csv'
    vals = []
    for ax, m in zip(axs[:2], EEG):
        series = [(m, sp) for sp in SPLITS]
        get = lambda part, mm, sp: point('fig1', 'c', f'zero {mm} {sp} {part}', f, group_row(mm, sp, 'zero'), f'{part}_value', f'{part}_ci_low', f'{part}_ci_high')
        vals += vdots(ax, GROUPS[m], get, series=series, width=0.3)
        for (mm, sp), dx in zip(series, (-0.15, 0.15)):       # the sum of the two separate effects: a light bar behind the joint point
            s, _, _ = point('fig1', 'c', f'zero {mm} {sp} sum of separate', f, group_row(mm, sp, 'zero'), 'sum_of_separate')
            ax.bar(2 + dx, s, width=0.2, color=mix(COL[mm], 0.22), lw=0, zorder=1)
            vals.append(s)
        zero_line(ax)
        ax.set_title(f'{NAME[m]} heads, zero ablation')
    lo, hi = min(vals + [0]), max(vals)
    for ax in axs[:2]:
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.08 * (hi - lo))
    axs[1].tick_params(axis='y', labelleft=False)
    axs[0].set_ylabel('BA loss (pp)')
    axs[0].legend([tuple(Patch(facecolor=mix(COL[m], 0.22), lw=0) for m in EEG)], ['sum of separate'], loc='upper left',
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=1.6)
    get = lambda meth, mm, sp: point('fig1', 'c', f'{meth} {mm} {sp} joint - sum', f, group_row(mm, sp, meth), 'joint_minus_sum',
                                     'joint_minus_sum_ci_low', 'joint_minus_sum_ci_high')
    v2 = vdots(axs[2], [('Zero', 'zero'), ('Mean', 'mean')], get)
    zero_line(axs[2])
    fit_y(axs[2], v2)
    axs[2].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axs[2].set_title('Joint − sum of separate')
    axs[2].set_ylabel('Difference (pp)')


def figure1():
    F = plt.figure(figsize=(WIDTH, 5.5), layout='constrained')
    sf = F.subfigures(3, 1, height_ratios=[1.7, 1.55, 1.75], hspace=0.05)
    fig1a(sf[0]); fig1b(sf[1]); fig1c(sf[2])
    for s, l in zip(sf, 'abc'):
        panel_label(s, l)
    model_split_legend(F)
    save(F, 'fig1_ablation')
    for fn, name, h, leg in ((fig1a, 'fig1a_components', 1.85, True), (fig1b, 'fig1b_single_heads_validation', 1.6, False),
                             (fig1c, 'fig1c_head_groups', 1.85, True)):
        f = plt.figure(figsize=(WIDTH, h), layout='constrained'); fn(f)
        if leg:
            model_split_legend(f)
        save(f, name, S.PANELS)
    f = plt.figure(figsize=(WIDTH, 1.6), layout='constrained'); fig1b(f, 'test'); save(f, 'fig1b_single_heads_test', S.PANELS)


# ======================================================================================================================
# Figure 2: causal tracing
TRC = f'{T}/table_04_causal_tracing.csv'


def trc(panel, m, sp, a, t, col, lo=None, hi=None, scale=1.0):
    return point('fig2', panel, f'{m} {sp} {a} {t} {col}', TRC, dict(model=NAME[m], split=sp, alpha=a, target_id=t), col, lo, hi, scale)


def fig2a(sub):
    ax = sub.subplots(1, 1)
    vals = []
    for m in EEG:
        for sp in SPLITS:
            y = [trc('a', m, sp, '3.0', 'ALL-HEADS', 'clean_ba_pooled_frac', scale=100)[0]] + \
                [trc('a', m, sp, a, 'ALL-HEADS', 'corrupted_ba_pooled_frac', scale=100)[0] for a in ('3.0', '5.0')]
            ax.plot(range(3), y, color=COL[m], lw=0.9, ls='-' if sp == 'test' else (0, (3, 1.6)), zorder=3)
            ax.plot(range(3), y, **marker(m, sp))
            vals += y
    ax.axhline(25, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(2.42, 25.8, 'chance', fontsize=6.5, color='#666666', ha='right', va='bottom')
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Clean', r'Noise $3\sigma$', r'Noise $5\sigma$'])
    ax.set_xlim(-0.35, 2.45)
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(20, max(vals) + 4)
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Corruption')


def fig2b(sub):
    axs = sub.subplots(1, 2, sharey=True)
    cats = [('TE', 'TE'), ('All\nheads', 'ALL-HEADS'), ('First\nFFN', 'L01-FFN'), ('All\nFFNs', 'ALL-FFN')]
    vals = []
    for ax, a in zip(axs, ('3.0', '5.0')):
        def get(key, m, sp, a=a):
            if key == 'TE':
                return trc('b', m, sp, a, 'ALL-HEADS', 'te_fixed_subject_mean_logit', 'te_fixed_ci_low_logit', 'te_fixed_ci_high_logit')
            return trc('b', m, sp, a, key, 'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit')
        ax.axvspan(-0.5, 0.5, color='#F2F2F2', lw=0, zorder=0)
        vals += vdots(ax, cats, get)
        zero_line(ax)
        ax.set_title(rf'TE and IE, noise ${a[0]}\sigma$')
    fit_y(axs[0], vals)
    axs[1].tick_params(axis='y', labelleft=False)
    axs[0].set_ylabel('Margin change (logit)')


def fig2c(sub):
    """Bars: validation open (white, coloured edge), test filled. Values outside [0, 100] are labelled."""
    axs = sub.subplots(1, 2, sharey=True)
    vals, pairs = [], []
    w, gap = 0.17, 0.02
    for ax, a in zip(axs, ('3.0', '5.0')):
        for i, (lab, t) in enumerate(COMP3):
            for k, m in enumerate(EEG):
                pair = []
                for j, sp in enumerate(SPLITS):
                    v = trc('c', m, sp, a, t, 'recovery_fixed_pct')[0]
                    x = i + (2 * k + j - 1.5) * (w + gap)
                    ax.bar(x, v, width=w, color=COL[m] if sp == 'test' else mix(COL[m], VAL_TINT), edgecolor=COL[m], lw=0.7, zorder=3)
                    vals.append(v)
                    pair.append((x, v))
                pairs.append((ax, pair))
        ax.set_xticks(range(3))
        ax.set_xticklabels([lab for lab, _ in COMP3])
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.75, 2.55)                             # room on the left for the outer label of the first bar
        ax.axhline(0, color='#555555', lw=0.6, zorder=2)
        ax.axhline(100, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.set_title(rf'Normalized recovery, noise ${a[0]}\sigma$')
    lo, hi = min(vals + [0]), max(vals + [100])
    span = hi - lo
    for ax in axs:
        ax.set_ylim(lo - 0.05 * span, hi + 0.09 * span)
    for ax, pair in pairs:                                   # label the values outside [0, 100]
        for out in ([(x, v) for x, v in pair if v < 0], [(x, v) for x, v in pair if v > 100]):
            if not out:
                continue
            up = out[0][1] > 100
            txt = [fmt(v) for _, v in out]
            if len(out) == 2 and txt[0] == txt[1]:          # both splits round to the same number: one label over the pair
                x = (out[0][0] + out[1][0]) / 2
                y = max(v for _, v in out) if up else min(v for _, v in out)
                ax.text(x, y + (0.015 if up else -0.015) * span, txt[0], ha='center', va='bottom' if up else 'top', fontsize=6.2)
            elif len(out) == 2:                             # different numbers: one on each outer side of the pair
                for (x, v), s, ha in zip(out, (-1, 1), ('right', 'left')):
                    ax.text(x + s * (w / 2 + 0.015), v, fmt(v), ha=ha, va='center', fontsize=6.2)
            else:
                x, v = out[0]
                ax.text(x, v + (0.015 if up else -0.015) * span, fmt(v), ha='center', va='bottom' if up else 'top', fontsize=6.2)
    axs[0].set_ylabel('Recovery (% of TE)')
    axs[1].tick_params(axis='y', labelleft=False)


def split_bar_legend(fig, y=1.0):
    hs = [Patch(facecolor=COL[m], edgecolor=COL[m], label=NAME[m]) for m in EEG]
    hs += [Patch(facecolor=mix('#555555', VAL_TINT), edgecolor='#555555', label='validation'),
           Patch(facecolor='#555555', edgecolor='#555555', label='test')]
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, y), ncol=4, frameon=False, handlelength=1.2)


def figure2():
    F = plt.figure(figsize=(WIDTH, 4.35), layout='constrained')
    rows = F.subfigures(2, 1, height_ratios=[1.75, 1.95], hspace=0.05)
    top = rows[0].subfigures(1, 2, width_ratios=[1.0, 2.05], wspace=0.03)
    fig2a(top[0]); fig2b(top[1]); fig2c(rows[1])
    for s, l in zip((top[0], top[1], rows[1]), 'abc'):
        panel_label(s, l)
    model_split_legend(F)
    save(F, 'fig2_causal_tracing')
    for fn, name, size, leg in ((fig2a, 'fig2a_corruption', (1.9, 1.8), True), (fig2b, 'fig2b_indirect_effect', (3.7, 1.8), True),
                                (fig2c, 'fig2c_recovery', (WIDTH, 2.0), 'bars')):
        f = plt.figure(figsize=size, layout='constrained'); fn(f)
        split_bar_legend(f) if leg == 'bars' else model_split_legend(f)
        save(f, name, S.PANELS)


# ======================================================================================================================
# Figure 3: EEG activation patching
PAT = f'{T}/table_05_activation_patching.csv'


def pat(panel, m, sp, t, col, ci=True):
    return point('fig3', panel, f'{m} {sp} {t} {col}', PAT, dict(row_type='model', model=NAME[m], split=sp, target_id=t), col,
                 f'{col}_ci_low' if ci else None, f'{col}_ci_high' if ci else None, scale=100)


def fig3a(sub):
    axs = sub.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, 1]))
    vals = []
    for ax, col, title, mk in ((axs[0], 'normalized_transfer_pooled', 'Raw transfer', 'o'),
                               (axs[1], 'normalized_adjusted_pooled', 'Same-class adjusted', 'D')):
        vals += vdots(ax, COMP3, lambda key, m, sp, col=col: pat('a', m, sp, key, col), mk=mk, ms=3.6 if mk == 'o' else 3.2)
        zero_line(ax)
        zero_line(ax, 100, ls=(0, (2, 2)))
        ax.set_title(title)
    for ax in axs[:2]:
        fit_y(ax, vals, include=(0, 100))
    axs[1].tick_params(axis='y', labelleft=False)
    axs[1].spines['left'].set_visible(True)
    axs[0].set_ylabel('Transfer (%)')
    fl = vdots(axs[2], COMP3, lambda key, m, sp: pat('b', m, sp, key, 'source_flip_rate', ci=False), mk='s', ms=3.3)
    zero_line(axs[2])
    fit_y(axs[2], fl, include=(0, 100))
    axs[2].set_title('Source-class flips')
    axs[2].set_ylabel('Flip rate (%)')


SECOND = {2: 0.5, 3: 0.36, 4: 0.24}                         # tints of the model colour for 1-2, 2-3, 3-4 s


def fig3c(sub):
    axs = sub.subplots(1, 2, sharey=True)
    f = f'{T}/table_07_residual_patching.csv'
    depths = np.arange(13)
    vals = []
    for ax, m in zip(axs, EEG):
        for s in (4, 3, 2, 1):                              # first second drawn last, on top
            for sp in SPLITS:
                pts = [point('fig3', 'c', f'{m} {sp} D{d:02d}-T{s}', f, dict(model=NAME[m], split=sp, target_id=f'D{d:02d}-T{s}'),
                             'normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', scale=100)
                       for d in depths]
                v, lo, hi = (np.array([p[i] for p in pts]) for i in range(3))
                c = COL[m] if s == 1 else mix(COL[m], SECOND[s])
                if s == 1:
                    ax.fill_between(depths, lo, hi, color=COL[m], alpha=0.16 if sp == 'test' else 0.09, lw=0, zorder=2)
                ax.plot(depths, v, color=c, lw=1.0 if s == 1 else 0.8, ls='-' if sp == 'test' else (0, (3, 1.6)), zorder=3 if s == 1 else 2)
                ax.plot(depths, v, marker='o', ms=2.3, mec=c, mfc=mix(c, VAL_TINT) if sp == 'validation' else c, mew=0.6, ls='none',
                        zorder=4 if s == 1 else 2)
                vals += list(v) + list(lo) + list(hi)
        zero_line(ax)
        ax.set_xticks(depths[::2])
        ax.set_xlim(-0.4, 12.4)
        ax.set_xlabel('Residual depth (blocks applied)')
        ax.set_title(f'{NAME[m]}: one second patched')
        ax.text(12.2, 82 if m == 'cbramod' else 85, '0–1 s', ha='right', va='top', fontsize=6.5, color=COL[m])
        ax.text(12.2, 12, '1–2, 2–3, 3–4 s', ha='right', va='bottom', fontsize=6.5, color=mix(COL[m], 0.6))
    axs[0].set_ylim(min(vals + [0]) - 3, 100)
    axs[0].set_ylabel('Transfer (%)')


VARIANTS = [('full', 'full head', 1.0), ('pattern', 'pattern only', 0.28), ('value', 'value only', 0.6)]


def sel_heads(m):
    d = S.read(f'{T}/table_08_selected_heads.csv')
    d = d[(d.model == NAME[m]) & (d.split == 'validation') & (d.row_type == 'mechanism') & (d.variant == 'full')]
    return d.sort_values('validation_rank', key=lambda s: s.astype(int))['head'].tolist()


def fig3d(sub, sp='validation'):
    axs = sub.subplots(1, 2)
    f = f'{T}/table_08_selected_heads.csv'
    w = 0.24
    for ax, m in zip(axs, EEG):
        heads = sel_heads(m)
        vals = []
        for i, h in enumerate(heads):
            for j, (v, lab, t) in enumerate(VARIANTS):
                val, lo, hi = point('fig3', 'd', f'{m} {sp} {h}/{v}', f, dict(model=NAME[m], split=sp, target_id=f'{h}/{v}'),
                                    'normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', scale=100)
                x = i + (j - 1) * w
                ax.bar(x, val, width=w * 0.92, color=mix(COL[m], t), edgecolor=COL[m], lw=0.5, zorder=3)
                ax.plot([x, x], [lo, hi], color='#333333', lw=0.6, zorder=4)
                vals += [val, lo, hi]
        zero_line(ax)
        ax.set_xticks(range(len(heads)))
        ax.set_xticklabels(heads, fontsize=6.6)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.55, len(heads) - 0.45)
        fit_y(ax, vals)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_title(f'{NAME[m]} selected heads ({sp})')
    axs[0].set_ylabel('Transfer (%)')
    hs = [tuple(Patch(facecolor=mix(COL[m], t), edgecolor=COL[m], lw=0.5) for m in EEG) for _, _, t in VARIANTS]
    axs[1].legend(hs, [lab for _, lab, _ in VARIANTS], loc='upper right', handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
                  handlelength=1.8)


def figure3():
    F = plt.figure(figsize=(WIDTH, 5.2), layout='constrained')
    rows = F.subfigures(3, 1, height_ratios=[1.75, 1.5, 1.55], hspace=0.05)
    fig3a(rows[0]); fig3c(rows[1]); fig3d(rows[2])
    panel_label(rows[0], 'a'); panel_label(rows[0], 'b', x=0.665)
    panel_label(rows[1], 'c'); panel_label(rows[2], 'd')
    model_split_legend(F)
    save(F, 'fig3_activation_patching')
    for fn, name, h, leg in ((fig3a, 'fig3ab_transfer_and_flips', 1.85, True), (fig3c, 'fig3c_temporal_residual', 1.85, True),
                             (fig3d, 'fig3d_selected_heads_validation', 1.65, False)):
        f = plt.figure(figsize=(WIDTH, h), layout='constrained'); fn(f)
        if leg:
            model_split_legend(f)
        save(f, name, S.PANELS)
    f = plt.figure(figsize=(WIDTH, 1.65), layout='constrained'); fig3d(f, 'test'); save(f, 'fig3d_selected_heads_test', S.PANELS)


# ======================================================================================================================
# Figure 4: GPT-2 small on IOI (reference)
G9, G10, G11 = f'{T}/table_09_gpt2_ablation.csv', f'{T}/table_10_gpt2_patching.csv', f'{T}/table_11_gpt2_selected_heads.csv'


def fig4a(sub):
    ax = sub.subplots(1, 1)
    items = [('Clean', 'Baseline (untouched)'), ('No\nheads', 'Zero ALL 144 attention heads'), ('No first\nMLP', 'Zero ffn0 only (Layer 0 MLP)'),
             ('No\nMLPs', 'Zero ALL 12 FFNs')]
    for i, (lab, cond) in enumerate(items):
        v = point('fig4', 'a', cond, G9, dict(condition=cond), 'ioi_accuracy', scale=100)[0]
        ax.bar(i, v, width=0.62, color=COL['gpt2'] if i == 0 else mix(COL['gpt2'], 0.45), zorder=3)
        ax.text(i, v + 1.5, f'{v:.1f}', ha='center', va='bottom', fontsize=6.5)
    ax.axhline(50, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.text(2.5, 51, 'chance', ha='center', va='bottom', fontsize=6.5, color='#666666')
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([lab for lab, _ in items])
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel('IOI accuracy (%)')
    ax.set_title('Zero ablation')


def fig4b(sub):
    ax = sub.subplots(1, 1)
    x = np.arange(12)
    vals = []
    for kind, lab, mk, c in (('attn', 'attention', 'o', COL['gpt2']), ('ffn', 'MLP', 's', S.MLP)):
        pts = [point('fig4', 'b', f'{kind}{l}', G10, dict(name=f'{kind}{l}'), 'normalized_transfer', 'ci_low', 'ci_high', scale=100) for l in x]
        v, lo, hi = (np.array([p[i] for p in pts]) for i in range(3))
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(x, v, color=c, lw=0.9, marker=mk, ms=2.8, label=lab, zorder=3)
        vals += list(lo) + list(hi)
    zero_line(ax)
    ax.set_xticks(x)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Transfer (%)')
    fit_y(ax, vals)
    ax.legend(loc='upper right', handlelength=1.4)
    ax.set_title('Blocks, one layer at a time')


def gpt2_heads():
    d = S.read(G11)
    return list(dict.fromkeys(d['head']))


def fig4c(sub):
    ax = sub.subplots(1, 1)
    w = 0.24
    vals = []
    for i, h in enumerate(gpt2_heads()):
        for j, (v, lab, t) in enumerate(VARIANTS):
            val, lo, hi = point('fig4', 'c', f'{h}|{v}', G11, dict(head=h, variant=v), 'normalized_transfer', 'ci_low', 'ci_high', scale=100)
            x = i + (j - 1) * w
            ax.bar(x, val, width=w * 0.92, color=mix(COL['gpt2'], t), edgecolor=COL['gpt2'], lw=0.5, zorder=3)
            ax.plot([x, x], [lo, hi], color='#222222', lw=0.6, zorder=4)
            vals += [val, lo, hi]
    zero_line(ax)
    ax.set_xticks(range(3))
    ax.set_xticklabels(gpt2_heads())
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.55, 2.55)
    fit_y(ax, vals)
    ax.set_ylim(ax.get_ylim()[0], max(vals) * 1.3)          # headroom for the legend row
    ax.set_ylabel('Transfer (%)')
    ax.set_title('Top-3 heads')
    hs = [Patch(facecolor=mix(COL['gpt2'], t), edgecolor=COL['gpt2'], lw=0.5, label=lab) for _, lab, t in VARIANTS]
    ax.legend(handles=hs, loc='upper center', ncol=3, handlelength=1.1, columnspacing=0.9)


def fig4d(sub):
    import ast
    import json
    import re
    ax = sub.subplots(1, 1)
    nb = json.loads((S.ROOT / 'notebooks/gpt2/01_gpt2_ioi_comparison.ipynb').read_text())
    src = next(''.join(c['source']) for c in nb['cells'] if 'POS_LABELS' in ''.join(c['source']))
    labels = ast.literal_eval(re.search(r'POS_LABELS = (\[.*\])\s*\n', src).group(1))
    M = np.array([[point('fig4', 'd', f'r{d}.pos{p}', 'results/gpt2/resid_pos.csv', dict(name=f'r{d}.pos{p}'), 'effect', scale=100)[0]
                   for p in range(len(labels))] for d in range(13)])
    im = heatmap(ax, M, max(100.0, float(np.abs(M).max())), labels, [str(d) for d in range(13)], fontsize=6.2)     # max is 100.26%
    import matplotlib.pyplot as _p
    _p.setp(ax.get_xticklabels(), rotation=90)
    ax.set_ylabel('Residual depth (blocks applied)')
    ax.set_title('Residual stream, one position')
    colorbar(sub, im, ax, 'Transfer (%)', ticks=[-100, -50, 0, 50, 100])


def figure4():
    F = plt.figure(figsize=(WIDTH, 4.3), layout='constrained')
    rows = F.subfigures(2, 1, height_ratios=[1.0, 1.15], hspace=0.05)
    top = rows[0].subfigures(1, 2, width_ratios=[0.9, 1.1], wspace=0.04)
    bot = rows[1].subfigures(1, 2, width_ratios=[0.9, 1.1], wspace=0.04)
    fig4a(top[0]); fig4b(top[1]); fig4c(bot[0]); fig4d(bot[1])
    for s, l in zip((top[0], top[1], bot[0], bot[1]), 'abcd'):
        panel_label(s, l)
    save(F, 'fig4_gpt2_reference')
    for fn, name, size in ((fig4a, 'fig4a_zero_ablation', (2.5, 1.9)), (fig4b, 'fig4b_blocks', (3.0, 1.9)), (fig4c, 'fig4c_top3_heads', (2.5, 2.1)),
                           (fig4d, 'fig4d_residual_positions', (3.0, 2.3))):
        f = plt.figure(figsize=size, layout='constrained'); fn(f); save(f, name, S.PANELS)


# ======================================================================================================================
# Figure 5: cross-model comparison (EEG validation vs the GPT-2 IOI reference)
def strongest_eeg(m):
    d = S.read(PAT)
    r = d[(d.row_type == 'model') & (d.model == NAME[m]) & (d.split == 'validation') & (d.component == 'strongest single head')]
    return r.target_id.iloc[0]


def axes_label(ax, letter):
    """Panel letter at the top-left corner of one axes, on the title baseline."""
    from matplotlib.transforms import ScaledTranslation
    off = ScaledTranslation(0, plt.rcParams['axes.titlepad'] / 72, ax.get_figure(root=True).dpi_scale_trans)
    ax.text(0, 1, f'({letter})', transform=ax.transAxes + off, fontsize=9, fontweight='bold', ha='left', va='baseline')


def cross_bars(ax, items, title):
    """items: [(model, (v, lo, hi) or None)] in the order CBraMod, LaBraM-Base, GPT-2; GPT-2 (the IOI reference) after a
    dashed divider. One scale (0-105 %) for all four panels."""
    for i, (m, vv) in enumerate(items):
        if vv is None:
            ax.text(i, 3, 'not\nmeasured', ha='center', va='bottom', fontsize=6.2, color='#777777', linespacing=1.0)
            continue
        v, lo, hi = vv
        ax.bar(i, v, width=0.62, lw=0.7, zorder=3, color=COL[m], edgecolor=COL[m])
        ax.plot([i, i], [lo, hi], color='#222222', lw=0.7, zorder=4)
        ax.text(i, max(v, hi) + 2.5, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4)
    ax.axvline(1.5, color='#777777', lw=0.5, ls=(0, (2, 2)))
    ax.set_xticks(range(3))
    ax.set_xticklabels(['CBraMod', 'LaBraM', 'GPT-2\n(IOI ref.)'], fontsize=6.4)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=7.6)


def fig5_scalars(sub):
    axs = sub.subplots(1, 4, sharey=True)
    p = lambda panel, m, t: point('fig5', panel, f'{m} {t}', PAT, dict(row_type='model', model=NAME[m], split='validation', target_id=t),
                                  'normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', scale=100)
    g = lambda panel, name: point('fig5', panel, f'gpt2 {name}', G10, dict(name=name), 'normalized_transfer', 'ci_low', 'ci_high', scale=100)
    top_g = S.read(G10)
    top_g = top_g[top_g.component_type == 'attention head']
    top_g = top_g.loc[top_g.normalized_transfer.astype(float).idxmax(), 'name']
    cross_bars(axs[0], [(m, p('a', m, strongest_eeg(m))) for m in EEG] + [('gpt2', g('a', top_g))], 'Strongest head')
    cross_bars(axs[1], [(m, p('b', m, 'L01-FFN')) for m in EEG] + [('gpt2', g('b', 'ffn0'))], 'First FFN / MLP')
    cross_bars(axs[2], [(m, p('c', m, 'ALL-HEADS')) for m in EEG] + [('gpt2', None)], 'All heads')
    cross_bars(axs[3], [(m, p('d', m, 'ALL-FFN')) for m in EEG] + [('gpt2', None)], 'All FFNs')
    axs[0].set_yticks([0, 25, 50, 75, 100])
    axs[0].set_ylabel('Transfer (%)')
    return axs


def share_label(share):
    return '<1%' if 0 < share < 0.5 else '>99%' if 99.5 <= share < 100 else f'{share:.0f}%'


def fig5_share(sub):
    """Pattern share = |pattern| / (|pattern| + |value|). A negative component is drawn as a dashed outline (its magnitude)."""
    ax = sub.subplots(1, 1)
    rows_, f8 = [], f'{T}/table_08_selected_heads.csv'
    for m in EEG:
        for h in sel_heads(m):
            key = lambda v, h=h, m=m: dict(model=NAME[m], split='validation', target_id=f'{h}/{v}')
            pv = {v: point('fig5', 'e', f'{m} {h}/{v}', f8, key(v), 'normalized_transfer_pooled', scale=100)[0] for v in ('pattern', 'value')}
            rows_.append((m, f'{NAME[m].split("-")[0]} {h}', pv, {v: (f8, key(v), 'normalized_transfer_pooled') for v in pv}))
    for h in gpt2_heads():
        pv = {v: point('fig5', 'e', f'gpt2 {h}|{v}', G11, dict(head=h, variant=v), 'normalized_transfer', scale=100)[0] for v in ('pattern', 'value')}
        rows_.append(('gpt2', f'GPT-2 {h}', pv, {v: (G11, dict(head=h, variant=v), 'normalized_transfer') for v in pv}))
    for i, (m, lab, pv, parts) in enumerate(rows_):
        share = derived('fig5', 'e', f'{lab} pattern share', 100 * abs(pv['pattern']) / (abs(pv['pattern']) + abs(pv['value'])),
                        '100*abs(pattern)/(abs(pattern)+abs(value))', parts)
        c = COL[m]
        for left, width, comp, face in ((0, share, 'pattern', c), (share, 100 - share, 'value', mix(c, 0.22))):
            if pv[comp] < 0:                                   # negative transfer: outline only
                ax.barh(i, width, left=left, height=0.62, color='white', edgecolor=c, lw=0.6, ls=(0, (2, 1.2)), zorder=3)
            else:
                ax.barh(i, width, left=left, height=0.62, color=face, edgecolor=c, lw=0.5, zorder=3)
        ax.text(101.5, i, share_label(share), va='center', fontsize=6.3)
    for y in (2.5, 5.5):
        ax.axhline(y, color='#777777', lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(range(len(rows_)))
    ax.set_yticklabels([lab for _, lab, _, _ in rows_], fontsize=6.6)
    ax.set_ylim(len(rows_) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Pattern share of |pattern| + |value| transfer (%)')
    ax.set_title('Selected heads: pattern vs value', loc='left')
    models = ('cbramod', 'labram', 'gpt2')
    hs = [tuple(Patch(facecolor=COL[m], edgecolor=COL[m], lw=0.5) for m in models),
          tuple(Patch(facecolor=mix(COL[m], 0.22), edgecolor=COL[m], lw=0.5) for m in models),
          Patch(facecolor='white', edgecolor='#555555', lw=0.6, ls=(0, (2, 1.2)))]
    ax.legend(hs, ['pattern', 'value', 'negative'], loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=3, borderaxespad=0.1,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=2.0)


def figure5():
    F = plt.figure(figsize=(WIDTH, 3.75), layout='constrained')
    rows = F.subfigures(2, 1, height_ratios=[1.45, 1.75], hspace=0.06)
    axs = fig5_scalars(rows[0]); fig5_share(rows[1])
    for ax, l in zip(axs, 'abcd'):
        axes_label(ax, l)
    panel_label(rows[1], 'e')
    save(F, 'fig5_cross_model')
    for fn, name, h in ((fig5_scalars, 'fig5ad_transfer', 1.55), (fig5_share, 'fig5e_pattern_value_share', 1.85)):
        f = plt.figure(figsize=(WIDTH, h), layout='constrained'); fn(f); save(f, name, S.PANELS)


if __name__ == '__main__':
    for p in list(S.OUT.glob('fig*.p*')) + list(S.PANELS.glob('fig*.p*')):
        p.unlink()
    figure1(); figure2(); figure3(); figure4(); figure5()
    S.write_records()
    for p in S.SAVED:
        print(p.relative_to(S.ROOT))
