"""Figure 1 of the project page (project/images/patching_network.png): network-wide activation patching, both models.

The figure is results/comparison/activation_patching/figures/network_wide.png redrawn with one-decimal bar labels, so that
values such as 99.9% and 100.2% no longer read as "100". It uses the study's own plotting function, fig_network() in
notebooks/final_reproduction/patching_common.py, with the study's figure style (notebooks/labram/labram_engine.py), taken
from those files unchanged; only the label format changes ('{vi:.0f}' -> '{vi:.1f}'). The data are the exported
results/{cbramod,labram}/activation_patching/main_primary/aggregate_primary.csv.

    python project/make_patching_network.py           # writes project/images/patching_network.png (env ml: matplotlib, pandas)
    python project/make_patching_network.py --check   # redraws with the original whole-number labels and compares the
                                                      # pixels with the study's network_wide.png (must be identical)
"""
import ast
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMMON = ROOT / 'notebooks' / 'final_reproduction' / 'patching_common.py'
ENGINE = ROOT / 'notebooks' / 'labram' / 'labram_engine.py'      # wrote the cross-model comparison figures
ORIGINAL = ROOT / 'results' / 'comparison' / 'activation_patching' / 'figures' / 'network_wide.png'
OUT = HERE / 'images' / 'patching_network.png'
LABEL = "f'{vi:.0f}'"                                            # the bar-label format in fig_network()


def study_code(label):
    """fig_network() and what it needs, from the study files as they are; only the bar-label format is replaced."""
    parts = []
    tree, text = ast.parse(COMMON.read_text()), COMMON.read_text()
    for node in tree.body:
        names = {t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)}
        if names & {'PCT', 'MODEL_NAMES', 'NETWORK_SERIES'} or (isinstance(node, ast.FunctionDef) and node.name in {'values', 'limits', 'save_fig', 'fig_network'}):
            parts.append(ast.get_source_segment(text, node))
    tree, text = ast.parse(ENGINE.read_text()), ENGINE.read_text()
    for node in tree.body:
        src = ast.get_source_segment(text, node) or ''
        if src.startswith('INK, INK_2, HAIRLINE, MUTED =') or src.startswith('plt.rcParams.update('):
            parts.append(src)
    code = '\n\n'.join(parts)
    assert code.count(LABEL) == 1 and 'def fig_network' in code and 'plt.rcParams.update(' in code, 'the study code changed'
    return code.replace(LABEL, label)


def draw(label, path):
    ns = dict(np=np, pd=pd, plt=plt, Path=Path)
    exec(compile(study_code(label), str(COMMON), 'exec'), ns)
    data = {m: pd.read_csv(ROOT / 'results' / m / 'activation_patching' / 'main_primary' / 'aggregate_primary.csv', index_col='target_id')
            for m in ('cbramod', 'labram')}
    ns['fig_network'](data, path)


def main():
    if '--check' in sys.argv:
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            redrawn = Path(tmp) / 'network_wide.png'
            draw(LABEL, redrawn)
            a, b = (np.asarray(Image.open(p).convert('RGBA')) for p in (redrawn, ORIGINAL))
        same = a.shape == b.shape and not np.any(a != b)
        print(f'redrawn with whole-number labels vs {ORIGINAL.relative_to(ROOT)}: ' + ('pixel-identical' if same else f'DIFFERENT ({a.shape} vs {b.shape})'))
        sys.exit(0 if same else 1)
    draw("f'{vi:.1f}'", OUT)
    print(f'wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
