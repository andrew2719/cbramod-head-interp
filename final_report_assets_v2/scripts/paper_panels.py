"""Compact copies of four result panels for the 8-page paper (paper_latex/result_figures/).

    python final_report_assets_v2/scripts/paper_panels.py

Same plotting functions, data and style as make_figures.py; only the figure heights are smaller, which removes empty vertical
space. In the temporal-residual panel the model/split legend sits in the empty band of the left plot instead of above it.
The v2 figures and panels themselves are not changed.
"""
from matplotlib.lines import Line2D

import make_figures as M
import style as S

PAPER = S.ROOT / 'paper_latex' / 'result_figures'

# (file name, drawing function, size in inches, legend inside the first axes)
PANELS = [('fig3c_temporal_residual', M.fig3c, (S.WIDTH, 1.36), True),
          ('fig4b_blocks', M.fig4b, (3.0, 1.48), False),
          ('fig4c_top3_heads', M.fig4c, (2.5, 1.48), False),
          ('fig5ad_transfer', M.fig5_scalars, (S.WIDTH, 1.26), False)]


def inside_legend(ax):
    """The model / split legend of the v2 figures, placed in the empty middle band of one plot."""
    hs = [Line2D([], [], marker='o', ms=4, color=S.COL[m], ls='none', label=S.NAME[m]) for m in S.EEG]
    hs += [Line2D([], [], marker='o', ms=4, mec='#555555', mfc=S.mix('#555555', S.VAL_TINT), mew=0.85, ls='none', label='validation'),
           Line2D([], [], marker='o', ms=4, color='#555555', ls='none', label='test')]
    ax.legend(handles=hs, loc='center', bbox_to_anchor=(0.5, 0.52), ncol=2, frameon=False, columnspacing=1.4)


if __name__ == '__main__':
    for name, fn, size, legend in PANELS:
        f = S.plt.figure(figsize=size, layout='constrained')
        fn(f)
        if legend:
            inside_legend(f.axes[0])
        bad = S.hidden(f)
        assert not bad, f'{name}: data outside the axes: {bad[:3]}'
        f.savefig(PAPER / f'{name}.png', facecolor='white')
        S.plt.close(f)
        print((PAPER / f'{name}.png').relative_to(S.ROOT))
