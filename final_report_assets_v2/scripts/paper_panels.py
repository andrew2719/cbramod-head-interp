"""Compact copies of four result panels for the 8-page paper (paper_latex/result_figures/).

    python final_report_assets_v2/scripts/paper_panels.py

Same plotting functions, data and style as make_figures.py; only the figure heights are smaller, which removes empty vertical
space. The v2 figures and panels themselves are not changed.
"""
import make_figures as M
import style as S

PAPER = S.ROOT / 'paper_latex' / 'result_figures'

# (file name, drawing function, size in inches, add the model/split legend)
PANELS = [('fig3c_temporal_residual', M.fig3c, (S.WIDTH, 1.42), True),
          ('fig4b_blocks', M.fig4b, (3.0, 1.62), False),
          ('fig4c_top3_heads', M.fig4c, (2.5, 1.62), False),
          ('fig5ad_transfer', M.fig5_scalars, (S.WIDTH, 1.34), False)]

if __name__ == '__main__':
    for name, fn, size, legend in PANELS:
        f = S.plt.figure(figsize=size, layout='constrained')
        fn(f)
        if legend:
            S.model_split_legend(f)
        bad = S.hidden(f)
        assert not bad, f'{name}: data outside the axes: {bad[:3]}'
        f.savefig(PAPER / f'{name}.png', facecolor='white')
        S.plt.close(f)
        print((PAPER / f'{name}.png').relative_to(S.ROOT))
