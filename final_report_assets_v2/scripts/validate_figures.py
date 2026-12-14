"""Independent check of every number drawn in the v2 result figures.

    python final_report_assets_v2/scripts/validate_figures.py    # writes final_report_assets_v2/VALIDATION.md; exit 1 on failure

Shares no code with make_figures.py / style.py and reads every file with the csv module. Checks:
  1. records: every row of figures/source_data/fig*.csv (one per plotted number) equals its cited source cell × scale, value and
     CI; derived values (the pattern share of Figure 5e) are recomputed from the cited cells;
  2. trace-through: every value read from a consolidated table (final_report_assets/tables/) is followed through that table row's
     `sources` to the original result export (results/, results_test/) and compared there;
  3. coverage: the number of plotted values per figure panel matches the design (all heads, layers, depths, targets, splits);
  4. selections: the strongest EEG head, the selected heads and their order, the top GPT-2 head and the GPT-2 deep-dive heads are
     re-derived from the exports; the residual-position labels match the exported positions;
  5. files: every figure and panel exists as PNG (600 dpi) and PDF, and the PDFs embed their fonts (no Type 3 fonts).
Nothing is modified except VALIDATION.md.
"""
import ast
import csv
import json
import math
import re
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / 'final_report_assets_v2'
FIG = V2 / 'figures'
TABLES = 'final_report_assets/tables/'
ERRORS, NOTES = [], []
COUNT = Counter()
_files = {}


def rows(path):
    if path not in _files:
        with open(ROOT / path, newline='') as f:
            _files[path] = list(csv.DictReader(f))
    return _files[path]


def find(path, key):
    m = [r for r in rows(path) if all(r.get(k) == str(v) for k, v in key.items())]
    if len(m) != 1:
        raise LookupError(f'{path}: {len(m)} rows for {key}')
    return m[0]


def same(a, b, rel=0.0):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= rel * max(abs(a), abs(b))


def err(msg):
    ERRORS.append(msg)


# ---- 1. records ---------------------------------------------------------------------------------------------------------
def share(p, v):
    return 100 * abs(p) / (abs(p) + abs(v))


FORMULAS = {'100*abs(pattern)/(abs(pattern)+abs(value))': lambda c: share(c['pattern'], c['value'])}


def check_records():
    recs = []
    for f in sorted((FIG / 'source_data').glob('fig*.csv')):
        with open(f, newline='') as fh:
            recs += list(csv.DictReader(fh))
    for r in recs:
        tag = f"{r['figure']}/{r['panel']}/{r['item']}"
        src = json.loads(r['sources'])
        v = float(r['value'])
        if not math.isfinite(v):
            err(f'{tag}: plotted value is not finite ({r["value"]})')
        if r['derived']:
            cells = {name: float(find(p['file'], p['key'])[p['column']]) for name, p in src.items()}
            if r['derived'] not in FORMULAS:
                err(f'{tag}: unknown formula {r["derived"]}')
                continue
            if not same(FORMULAS[r['derived']](cells), v, 1e-12):
                err(f'{tag}: derived {v} != recomputed {FORMULAS[r["derived"]](cells)}')
            COUNT['derived'] += 1
            continue
        main = src['main']
        srow = find(main['file'], main['key'])
        scale = float(r['scale'])
        for col, rec in ((r['value_column'], r['value']), (r['ci_low_column'], r['ci_low']), (r['ci_high_column'], r['ci_high'])):
            if not col:
                continue
            want = scale * float(srow[col])
            if not same(want, float(rec), 1e-12):
                err(f'{tag}: {col} plotted {rec} != source {srow[col]} x {scale}')
            COUNT['values'] += 1
            if main['file'].startswith(TABLES):
                trace(tag, main['file'], srow, col)
    return recs


# ---- 2. trace-through to the result exports -----------------------------------------------------------------------------
GPT2 = {'normalized_transfer': ('main', 'effect'), 'ci_low': ('main', 'lo'), 'ci_high': ('main', 'hi')}
TRACE = {   # table column -> (part of the row's `sources`, column in that export); tables not listed use the same column name
    'table_02_ablation.csv': {'ba_loss_subject_mean_pp': ('main', 'ba_loss_subject_mean_pp'),
                              'ba_loss_subject_mean_ci_low_pp': ('main', 'ba_loss_ci_low_pp'),
                              'ba_loss_subject_mean_ci_high_pp': ('main', 'ba_loss_ci_high_pp')},
    'table_03_attention_groups.csv': {**{f'{p}_value': (p, 'ba_loss_subject_mean_pp') for p in ('joint', 'separate_1', 'separate_2')},
                                      **{f'{p}_ci_low': (p, 'ba_loss_ci_low_pp') for p in ('joint', 'separate_1', 'separate_2')},
                                      **{f'{p}_ci_high': (p, 'ba_loss_ci_high_pp') for p in ('joint', 'separate_1', 'separate_2')},
                                      'sum_of_separate': ('collective', 'sum_of_halves'),
                                      'joint_minus_sum': ('collective', 'collective_minus_sum'),
                                      'joint_minus_sum_ci_low': ('collective', 'ci_low'),
                                      'joint_minus_sum_ci_high': ('collective', 'ci_high')},
    'table_09_gpt2_ablation.csv': {'ioi_accuracy': ('main', 'ioi_acc')},
    'table_10_gpt2_patching.csv': GPT2,
    'table_11_gpt2_selected_heads.csv': GPT2,
}
REL_RECOMPUTED = 1e-8      # head_group_collective.csv recomputes at full precision; the aggregate CSVs keep 10 digits


def trace(tag, table, trow, col):
    name = table.rsplit('/', 1)[1]
    part, ecol = TRACE.get(name, {}).get(col, ('main', col))
    src = json.loads(trow['sources']).get(part)
    if src is None:
        err(f'{tag}: {name} row has no source part {part!r}')
        return
    erow = find(src['file'], src['key'])
    a, b = float(trow[col]), float(erow[ecol])
    rel = REL_RECOMPUTED if part == 'collective' else 0.0
    if not same(a, b, rel):
        err(f'{tag}: {name}.{col} = {trow[col]} but {src["file"]}.{ecol} = {erow[ecol]}')
    COUNT['traced'] += 1
    if name == 'table_03_attention_groups.csv' and col == 'sum_of_separate':        # internal arithmetic of the row
        s = float(trow['separate_1_value']) + float(trow['separate_2_value'])
        if not same(s, a, 1e-12):
            err(f'{tag}: sum_of_separate {a} != separate_1 + separate_2 = {s}')
        d = float(trow['joint_value']) - a
        if not same(d, float(trow['joint_minus_sum']), REL_RECOMPUTED):
            err(f'{tag}: joint_minus_sum {trow["joint_minus_sum"]} != joint - sum = {d}')
        COUNT['arithmetic'] += 2


# ---- 3. coverage ------------------------------------------------------------------------------------------------------------
HEADS = {'cbramod': 12 * 8, 'labram': 12 * 10}
EXPECTED = {
    ('fig1', 'a'): 2 * 4 * 4 * 3,                      # zero/mean x 4 targets x 4 model-splits x (value, low, high)
    ('fig1', 'b'): 2 * 2 * sum(HEADS.values()),        # 2 splits x zero/mean x all heads of both models
    ('fig1', 'c'): 2 * 2 * 3 * 3 + 4 + 2 * 4 * 3,      # groups (value + CI) + sum of separate + joint - sum (value + CI)
    ('fig2', 'a'): 4 * 3,
    ('fig2', 'b'): 2 * 4 * 4 * 3,
    ('fig2', 'c'): 2 * 3 * 4,
    ('fig3', 'a'): 2 * 3 * 4 * 3,
    ('fig3', 'b'): 3 * 4,
    ('fig3', 'c'): 2 * 2 * 4 * 13 * 3,                 # models x splits x seconds x depths x (value, low, high)
    ('fig3', 'd'): 2 * 2 * 3 * 3 * 3,                  # splits x models x heads x variants x (value, low, high)
    ('fig4', 'a'): 4,
    ('fig4', 'b'): 2 * 12 * 3,
    ('fig4', 'c'): 3 * 3 * 3,
    ('fig4', 'd'): 13 * 14,
    ('fig5', 'a'): 3 * 3, ('fig5', 'b'): 3 * 3, ('fig5', 'c'): 2 * 3, ('fig5', 'd'): 2 * 3,
    ('fig5', 'e'): 9 * 2 + 9,                          # pattern and value of 9 heads + 9 derived shares
}


def check_coverage(recs):
    got = Counter()
    for r in recs:
        got[(r['figure'], r['panel'])] += 1 if r['derived'] else sum(1 for c in ('value_column', 'ci_low_column', 'ci_high_column') if r[c])
    for k in sorted(set(got) | set(EXPECTED)):
        if got[k] != EXPECTED.get(k):
            err(f'coverage {k}: {got[k]} plotted values, expected {EXPECTED.get(k)}')
    COUNT['panels'] = len(got)


# ---- 4. selections ----------------------------------------------------------------------------------------------------------
NAME = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
SINGLE = re.compile(r'^L\d{2}-(?:[ST]-)?H\d{2}$')


def items(recs, fig, panel):
    return [r['item'] for r in recs if r['figure'] == fig and r['panel'] == panel]


def check_selections(recs):
    fig5a = items(recs, 'fig5', 'a')
    for m in NAME:
        agg = [r for r in rows(f'results/{m}/activation_patching/main_primary/aggregate_primary.csv') if SINGLE.match(r['target_id'])]
        if len(agg) != HEADS[m]:
            err(f'{m}: {len(agg)} single heads in main_primary, expected {HEADS[m]}')
        best = max(agg, key=lambda r: float(r['normalized_transfer_pooled']))['target_id']
        if f'{m} {best}' not in fig5a:
            err(f'fig5a: strongest {m} head should be {best}')
        rank = sorted(rows(f'results/{m}/activation_patching/selected_heads/ranking.csv'), key=lambda r: int(r['rank']))
        top3 = [r['target_id'] for r in rank[:3]]
        for fig, panel, pref, suf in (('fig3', 'd', f'{m} validation ', '/full'), ('fig5', 'e', f'{m} ', '/pattern')):
            order = [i[len(pref):-len(suf)] for i in items(recs, fig, panel) if i.startswith(pref) and i.endswith(suf)]
            if order != top3:
                err(f'{fig}{panel}: {m} heads {order}, ranking.csv top 3 = {top3}')
        COUNT['selections'] += 3
    heads = rows('results/gpt2/heads.csv')
    if len(heads) != 144:
        err(f'gpt2 heads.csv has {len(heads)} heads')
    order = [r['name'] for r in sorted(heads, key=lambda r: -float(r['effect']))]
    if f'gpt2 {order[0]}' not in fig5a:
        err(f'fig5a: top GPT-2 head should be {order[0]}')
    deep = list(dict.fromkeys(r['name'].split('|')[0] for r in rows('results/gpt2/deep.csv')))
    if deep != order[:3]:
        NOTES.append(f'GPT-2 deep-dive heads {deep} differ from the top 3 of the head scan {order[:3]}')
    shown = [i.split('|')[0] for i in items(recs, 'fig4', 'c') if i.endswith('|full')]
    if shown != deep:
        err(f'fig4c heads {shown} != deep.csv heads {deep}')
    COUNT['selections'] += 3
    # residual positions: the token labels of Figure 4d come from the notebook; their number must match the export
    nb = json.loads((ROOT / 'notebooks/gpt2/01_gpt2_ioi_comparison.ipynb').read_text())
    src = next(''.join(c['source']) for c in nb['cells'] if 'POS_LABELS' in ''.join(c['source']))
    labels = ast.literal_eval(re.search(r'POS_LABELS = (\[.*\])\s*\n', src).group(1))
    pos = {int(r['name'].split('.pos')[1]) for r in rows('results/gpt2/resid_pos.csv')}
    dep = {int(r['name'].split('.')[0][1:]) for r in rows('results/gpt2/resid_pos.csv')}
    if pos != set(range(len(labels))) or dep != set(range(13)):
        err(f'resid_pos.csv: positions {sorted(pos)} / depths {sorted(dep)} vs {len(labels)} labels and 13 depths')
    COUNT['selections'] += 1


# ---- 5. files -----------------------------------------------------------------------------------------------------------------
FIGURES = ['fig1_ablation', 'fig2_causal_tracing', 'fig3_activation_patching', 'fig4_gpt2_reference', 'fig5_cross_model']
PANELS = ['fig1a_components', 'fig1b_single_heads_validation', 'fig1b_single_heads_test', 'fig1c_head_groups', 'fig2a_corruption',
          'fig2b_indirect_effect', 'fig2c_recovery', 'fig3ab_transfer_and_flips', 'fig3c_temporal_residual',
          'fig3d_selected_heads_validation', 'fig3d_selected_heads_test', 'fig4a_zero_ablation', 'fig4b_blocks', 'fig4c_top3_heads',
          'fig4d_residual_positions', 'fig5ad_transfer', 'fig5e_pattern_value_share']


def png_dpi(path):
    data = path.read_bytes()
    i = data.find(b'pHYs')
    if i < 0:
        return None
    x, y, unit = struct.unpack('>IIB', data[i + 4:i + 13])
    return x * 0.0254 if unit == 1 else None


def pdf_fonts(path):
    raw = path.read_bytes()
    text = raw
    for m in re.finditer(rb'stream\r?\n(.*?)\r?\nendstream', raw, re.S):        # include compressed streams
        try:
            text += zlib.decompress(m.group(1))
        except zlib.error:
            pass
    names = set(re.findall(rb'/BaseFont\s*/([A-Za-z0-9+_-]+)', text))
    return {n.decode().split('+')[-1] for n in names}, b'/Type3' in text, b'/FontFile' in text


def check_files():
    found = {p.stem for p in FIG.glob('*.png')} | {p.stem for p in (FIG / 'panels').glob('*.png')}
    for name, folder in [(n, FIG) for n in FIGURES] + [(n, FIG / 'panels') for n in PANELS]:
        for ext in ('png', 'pdf'):
            if not (folder / f'{name}.{ext}').exists():
                err(f'missing {folder.name}/{name}.{ext}')
        png = folder / f'{name}.png'
        if png.exists():
            dpi = png_dpi(png)
            if dpi is None or abs(dpi - 600) > 1:
                err(f'{name}.png: {dpi} dpi, expected 600')
        pdf = folder / f'{name}.pdf'
        if pdf.exists():
            fonts, type3, embedded = pdf_fonts(pdf)
            if type3 or not embedded:
                err(f'{name}.pdf: Type 3 fonts {type3}, embedded font files {embedded}')
            if not any(f.startswith('NimbusRoman') for f in fonts):
                err(f'{name}.pdf: no Times-like text font ({sorted(fonts)})')
            COUNT['fonts:' + ','.join(sorted(fonts))] += 1
        COUNT['files'] += 2
    extra = found - set(FIGURES) - set(PANELS)
    if extra:
        err(f'unexpected figure files: {sorted(extra)}')


# ---- report -------------------------------------------------------------------------------------------------------------------
def main():
    recs = check_records()
    check_coverage(recs)
    check_selections(recs)
    check_files()
    neg = sum(1 for r in recs if float(r['value']) < 0)
    over = sum(1 for r in recs if r['figure'] == 'fig2' and r['panel'] == 'c' and float(r['value']) > 100)
    lines = ['# Validation of the v2 result figures', '',
             f'Result: **{"PASS" if not ERRORS else "FAIL"}** ({len(ERRORS)} errors).', '',
             'Run `python final_report_assets_v2/scripts/validate_figures.py` from the repository root (ml environment). It shares no '
             'code with the figure scripts and only reads files.', '',
             '| check | count |', '|---|---|',
             f'| plotted values (estimates and CI bounds) equal to their source cell × scale | {COUNT["values"]} |',
             f'| derived values recomputed (pattern share, Figure 5e) | {COUNT["derived"]} |',
             f'| table values traced to the original result exports | {COUNT["traced"]} |',
             f'| table-row arithmetic (sum of separate, joint − sum) | {COUNT["arithmetic"]} |',
             f'| panels with the expected number of values | {COUNT["panels"]} |',
             f'| selections re-derived (strongest heads, selected heads and order, GPT-2 heads, residual positions) | {COUNT["selections"]} |',
             f'| figure and panel files present (PNG 600 dpi, PDF with embedded fonts, no Type 3) | {COUNT["files"]} |', '',
             f'Signed values are kept: {neg} plotted values are negative; {over} normalized recoveries in Figure 2c are above 100%. '
             'No value is clipped or rescaled other than the stated ×100 conversions to percent.', '',
             'Fonts embedded in the PDFs: ' + '; '.join(sorted({k[6:] for k in COUNT if k.startswith('fonts:')})) + '.', '']
    if NOTES:
        lines += ['## Notes', ''] + [f'- {n}' for n in NOTES] + ['']
    if ERRORS:
        lines += ['## Errors', ''] + [f'- {e}' for e in ERRORS] + ['']
    (V2 / 'VALIDATION.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    sys.exit(1 if ERRORS else 0)


if __name__ == '__main__':
    main()
