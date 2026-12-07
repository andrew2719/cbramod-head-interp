"""Held-out test run: export, cross-model tables, validation-vs-test comparison and checks.

1. Export: results/export_results.py itself, unchanged, run on the completed TEST studies. Same files, folder mapping and
   cross-model tables (comparison/), and its own export checks (export_verification.txt). Raw logits, arrays and chunks stay
   local.
2. validation_vs_test/:
   - conditions.csv.gz: every target condition of the study (and the control restorations of tracing), validation and test side
     by side with intervals and q values;
   - agreement.csv: descriptive agreement per method and family;
   - findings.csv: the predeclared findings F1-F8 of notebooks/test_split/README.md, evaluated with the same code on both splits;
   - baseline.csv, coverage.csv and contrasts.csv: the clean metrics, the counts per method and the cross-model and paired
     contrasts of both splits.
3. checks.txt: every check of this script (coverage, identical conditions, the same intervention code, the F1-F8 code on
   validation, ...).
Run from the repository root (conda env `ml`):  python results_test/export_test_results.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
VAL, TEST = ROOT / 'results', ROOT / 'results_test'
OUTV = TEST / 'validation_vs_test'
MODELS = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
LOCAL = {'cbramod': ROOT / 'CBraMod-MI' / 'results', 'labram': ROOT / 'LaBraM-MI' / 'results'}
EXPECTED = {'cbramod': dict(three_methods=670, activation_patching=6384), 'labram': dict(three_methods=662, activation_patching=6360),
            'supplement': 416}
CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), detail))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''), flush=True)


# ---- 1. the validation exporter, run on the test folders ------------------------------------------------------------------
README_EDITS = [
    ('(validation, seed 3407)', '(held-out test, seed 3407)'),
    ('built by `../export_results.py`.', 'built by `results/export_results.py` (run on the test folders by `../export_test_results.py`).'),
    ('computed over all 1734 validation trials pooled', 'computed over all 1803 test trials pooled'),
    ('averaged over the 19 subjects', 'averaged over the 20 subjects'),
    ('are not directly comparable across models. Exploratory validation results.', 'are not directly comparable across models. Held-out test run of the validation study.'),
    ('| clean validation metrics of each model |', '| clean test metrics of each model |'),
    ('performance degradation (validation, pooled balanced accuracy)', 'performance degradation (test, pooled balanced accuracy)')]


def exporter():
    spec = importlib.util.spec_from_file_location('export_results', VAL / 'export_results.py')
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.OUT = TEST
    E.STUDIES = {k: v.parent / 'test' for k, v in E.STUDIES.items()}
    E.PATCHING = {k: v.parent / 'test' for k, v in E.PATCHING.items()}
    E.PATCHING_COMPARISON = E.PATCHING['labram'] / 'comparison'
    E.SUPPLEMENT = E.SUPPLEMENT.parent / 'test'
    E.SUP = TEST / 'labram' / 'head_group_supplement'
    assert all(p.name == 'test' for p in [*E.STUDIES.values(), *E.PATCHING.values(), E.SUPPLEMENT])
    original = E.comparison_readme

    def comparison_readme(tables):
        text = original(tables)
        for old, new in README_EDITS:
            assert text.count(old) == 1, f'comparison README: {old!r}'
            text = text.replace(old, new)
        return text
    E.comparison_readme = comparison_readme
    return E


def export():
    TEST.mkdir(exist_ok=True)
    E = exporter()
    before = E.snapshot()
    before_manifest = (TEST / 'manifest.csv').read_text() if (TEST / 'manifest.csv').is_file() else ''
    manifest = E.export()
    tables = E.build_comparison()
    E.verify(manifest, tables, before, before_manifest)            # raises if any export check fails
    lines = (TEST / 'export_verification.txt').read_text().splitlines()
    check('export: results/export_results.py checks on the test folders all pass', all(not l.startswith('FAIL') for l in lines),
          f'{sum(l.startswith("PASS") for l in lines)} checks, {len(manifest)} files')
    return manifest


# ---- 2. every condition, validation beside test ----------------------------------------------------------------------------
ABLATION = dict(estimate='ba_loss_subject_mean_pp', lo='ba_loss_ci_low_pp', hi='ba_loss_ci_high_pp', unit='pp BA loss (subject mean)',
                second='ba_loss_pooled_pp')
TRACING = dict(estimate='ie_fixed_subject_mean_logit', lo='ie_fixed_ci_low_logit', hi='ie_fixed_ci_high_logit', unit='logit, fixed-margin IE (subject mean)',
               second='recovery_fixed_pct')
PATCHING = dict(estimate='normalized_transfer_pooled', lo='normalized_transfer_pooled_ci_low', hi='normalized_transfer_pooled_ci_high',
                unit='fraction of the clean gap moved (pooled)', second='normalized_adjusted_pooled')
SOURCES = ([(k, 'original', m, f'{k}/{d}/summary.csv', s) for k in MODELS
            for m, d, s in (('zero', 'zero_ablation', ABLATION), ('mean', 'mean_ablation', ABLATION), ('tracing', 'causal_tracing', TRACING))]
           + [(k, 'original', f'patching/{f}', f'{k}/activation_patching/{f}/summary.csv', PATCHING) for k in MODELS
              for f in ('main_primary', 'residual', 'selected_heads', 'main_exploratory')]
           + [('labram', 'head-group supplement', m, f'labram/head_group_supplement/{d}/summary.csv', s)
              for m, d, s in (('zero', 'zero_ablation', ABLATION), ('mean', 'mean_ablation', ABLATION), ('tracing', 'causal_tracing', TRACING))]
           + [('labram', 'head-group supplement', f'patching/{f}', f'labram/head_group_supplement/activation_patching/{f}/summary.csv', PATCHING)
              for f in ('main_primary', 'main_exploratory')])


def read_side(root, path, spec):
    t = pd.read_csv(root / path, keep_default_na=False, na_values=[''])
    keys = ['alpha' if 'alpha' in t else None, 'direction' if 'direction' in t else None, 'target_id']
    keys = [k for k in keys if k]
    cols = {spec['estimate']: 'v', spec['lo']: 'lo', spec['hi']: 'hi', 'p_sign_flip': 'p', 'q_bh': 'q', spec['second']: 'second'}
    out = t[keys + ['test_family'] + list(cols)].rename(columns=cols)
    out['is_control'] = t['is_control'].astype(str).eq('True') if 'is_control' in t else False
    return out, keys


def conditions():
    rows = []
    for key, study, method, path, spec in SOURCES:
        v, keys = read_side(VAL, path, spec)
        t, _ = read_side(TEST, path, spec)
        m = v.merge(t, on=keys + ['test_family', 'is_control'], how='outer', suffixes=('_validation', '_test'), indicator=True)
        check(f'conditions: {MODELS[key]} {study} {method}: the same {len(v)} conditions in both splits', len(v) == len(t) == len(m)
              and (m._merge == 'both').all(), f'validation {len(v)}, test {len(t)}')
        m = m.drop(columns='_merge').assign(model=MODELS[key], study=study, method=method, statistic=spec['estimate'], unit=spec['unit'],
                                            second_statistic=spec['second'])
        for k in ('alpha', 'direction'):
            if k not in m:
                m[k] = np.nan if k == 'alpha' else ''
        rows.append(m)
    c = pd.concat(rows, ignore_index=True)
    c['difference'] = c.v_test - c.v_validation
    c['same_sign'] = np.sign(c.v_test) == np.sign(c.v_validation)
    c['test_in_validation_ci'] = (c.v_test >= c.lo_validation) & (c.v_test <= c.hi_validation)
    c['validation_significant'] = c.q_validation < 0.05
    c['test_significant'] = c.q_test < 0.05
    c['replicated'] = c.validation_significant & c.test_significant & c.same_sign
    order = ['model', 'study', 'method', 'test_family', 'alpha', 'direction', 'target_id', 'is_control', 'statistic', 'unit',
             'v_validation', 'lo_validation', 'hi_validation', 'p_validation', 'q_validation', 'v_test', 'lo_test', 'hi_test', 'p_test', 'q_test',
             'difference', 'same_sign', 'test_in_validation_ci', 'validation_significant', 'test_significant', 'replicated',
             'second_statistic', 'second_validation', 'second_test']
    c = c[order].rename(columns={'v_validation': 'validation', 'lo_validation': 'validation_ci_low', 'hi_validation': 'validation_ci_high',
                                 'p_validation': 'validation_p', 'q_validation': 'validation_q', 'v_test': 'test', 'lo_test': 'test_ci_low',
                                 'hi_test': 'test_ci_high', 'p_test': 'test_p', 'q_test': 'test_q'})
    return c


def agreement(c):
    rows = []
    for (model, study, method, family), g in c[~c.is_control].groupby(['model', 'study', 'method', 'test_family'], sort=False):
        for alpha, h in g.groupby(g.alpha.fillna(-1), sort=False):
            ok = h.validation.notna() & h.test.notna()
            hv, ht = h.validation[ok], h.test[ok]
            sig = h[h.validation_significant & ok]
            rows.append(dict(model=model, study=study, method=method, alpha='' if alpha == -1 else alpha, test_family=family, n_conditions=len(h),
                             pearson_r=hv.corr(ht) if ok.sum() > 2 else np.nan,
                             spearman_r=spearmanr(hv, ht).statistic if ok.sum() > 2 else np.nan,
                             median_abs_difference=(ht - hv).abs().median(), validation_mean=hv.mean(), test_mean=ht.mean(),
                             same_sign_share=h.same_sign[ok].mean(), test_in_validation_ci_share=h.test_in_validation_ci[ok].mean(),
                             n_validation_significant=len(sig), n_test_significant=int((h.test_significant & ok).sum()),
                             replicated_share_of_validation_significant=sig.replicated.mean() if len(sig) else np.nan,
                             same_sign_share_of_validation_significant=sig.same_sign.mean() if len(sig) else np.nan,
                             statistic=h.statistic.iloc[0]))
    return pd.DataFrame(rows)


# ---- 3. the predeclared findings F1-F8 (notebooks/test_split/README.md), on either split ----------------------------------
def verdict(direction_ok, interval_ok=None):
    if not direction_ok:
        return 'differs'
    return 'reproduces' if interval_ok in (None, True) else 'direction only'


def findings(root):
    rd = lambda p: pd.read_csv(root / p, keep_default_na=False, na_values=[''])
    rows = []

    def add(f, part, value, lo, hi, v, **extra):
        rows.append(dict(finding=f, part=part, value=value, ci_low=lo, ci_high=hi, verdict=v, **extra))
    pc = rd('comparison/paired_contrasts.csv')
    for method in ('zero', 'mean'):                                         # F1
        for model in MODELS.values():
            r = pc[(pc.model == model) & (pc.method == method) & (pc.contrast_id == 'ALL-FFN - ALL-HEADS')].iloc[0]
            add('F1', f'{model}, {method} ablation: ALL-FFN - ALL-HEADS (pp BA loss)', r.difference_subject_mean, r.ci_low, r.ci_high,
                verdict(r.difference_subject_mean > 0, r.ci_low > 0))
    ab = rd('comparison/ablation_components.csv').set_index(['model', 'method', 'target_id'])     # F2
    d = ab.loc[('LaBraM-Base', 'zero', 'ALL-HEADS'), 'ba_loss_subject_mean_pp'] - ab.loc[('CBraMod', 'zero', 'ALL-HEADS'), 'ba_loss_subject_mean_pp']
    add('F2', 'zero ablation ALL-HEADS: LaBraM - CBraMod (pp BA loss)', d, np.nan, np.nan, verdict(d > 0))
    mp = rd('comparison/activation_patching/main_primary.csv')
    mp = mp[mp.direction.str.startswith('mean') & (mp.statistic == 'normalized_transfer_pooled')].set_index('cbramod_target_id')
    r = mp.loc['ALL-HEADS']
    add('F2', 'patching ALL-HEADS: LaBraM - CBraMod (normalized transfer)', r.difference_labram_minus_cbramod, r.difference_ci_low, r.difference_ci_high,
        verdict(r.difference_labram_minus_cbramod > 0, r.difference_ci_low > 0))
    r = mp.loc['L01-FFN']                                                    # F3
    add('F3', 'patching L01-FFN: LaBraM - CBraMod (normalized transfer)', r.difference_labram_minus_cbramod, r.difference_ci_low, r.difference_ci_high,
        verdict(r.difference_labram_minus_cbramod < 0, r.difference_ci_high < 0))
    tc = rd('comparison/tracing_components.csv').set_index(['model', 'alpha', 'target_id'])
    for alpha in (3.0, 5.0):
        d = tc.loc[('CBraMod', alpha, 'L01-FFN'), 'recovery_fixed_pct'] - tc.loc[('LaBraM-Base', alpha, 'L01-FFN'), 'recovery_fixed_pct']
        add('F3', f'tracing L01-FFN, alpha {alpha:g}: CBraMod - LaBraM (recovery, % of TE)', d, np.nan, np.nan, verdict(d > 0))
    hg = rd('comparison/head_group_collective.csv')                          # F4
    hg = hg[(hg.model == 'LaBraM-Base') & (hg.scope == 'network')]
    for method, alpha, sign in (('zero', None, 1), ('activation_patching', None, 1), ('tracing', 3.0, -1), ('tracing', 5.0, -1)):
        r = hg[(hg.method == method) & ((hg.alpha == alpha) if alpha else hg.alpha.isna())].iloc[0]
        name = f'LaBraM all heads - (A + B), {method}' + (f', alpha {alpha:g}' if alpha else '') + (' (expected > 0)' if sign > 0 else ' (expected < 0)')
        add('F4', name, r.collective_minus_sum, r.ci_low, r.ci_high,
            verdict(sign * r.collective_minus_sum > 0, (r.ci_low > 0) if sign > 0 else (r.ci_high < 0)))
    for key, model in MODELS.items():                                       # F5, F6, F7
        res = rd(f'{key}/activation_patching/residual/aggregate_primary.csv').set_index('target_id')
        t1 = res.loc[[f'D{d:02d}-T1' for d in range(13)], 'normalized_transfer_pooled']
        add('F5', f'{model}: first one-second position, minimum over the 13 depths (normalized transfer)', t1.min(), np.nan, np.nan, verdict(t1.min() > 0.5),
            detail=f'lowest at {t1.idxmin()}; all > 0.5: {bool((t1 > 0.5).all())}')
        mpa = rd(f'{key}/activation_patching/main_primary/aggregate_primary.csv')
        heads = mpa[mpa.test_family == 'single_heads'].set_index('target_id').normalized_transfer_pooled
        add('F6', f'{model}: strongest single head (normalized transfer)', heads.max(), np.nan, np.nan, verdict(heads.max() < 0.10),
            detail=f'{heads.idxmax()}')
        sel = rd(f'{key}/activation_patching/selected_heads/aggregate_primary.csv').set_index('target_id').normalized_transfer_pooled
        for h in sorted({t.split('/')[0] for t in sel.index}, key=lambda h: list(sel.index).index(f'{h}/full')):
            full, pat, val = sel[f'{h}/full'], sel[f'{h}/pattern'], sel[f'{h}/value']
            add('F7', f'{model} {h}: |pattern| and |value - whole head| (points of the gap)', 100 * max(abs(pat), abs(val - full)), np.nan, np.nan,
                verdict(abs(pat) < 0.01 and abs(val - full) < 0.01), detail=f'whole {100 * full:.2f}, pattern {100 * pat:.2f}, value {100 * val:.2f}')
    for alpha in (3.0, 5.0):                                                 # F8
        for model in MODELS.values():
            r = pc[(pc.model == model) & (pc.method == 'tracing') & (pc.alpha == alpha) & (pc.contrast_id == 'ALL-FFN - ALL-HEADS')].iloc[0]
            add('F8', f'{model}, tracing alpha {alpha:g}: ALL-FFN - ALL-HEADS (fixed-margin IE, logit)', r.difference_subject_mean, r.ci_low, r.ci_high,
                verdict(r.difference_subject_mean > 0, r.ci_low > 0))
    return pd.DataFrame(rows)


FINDINGS = {'F1': 'Both models lose more balanced accuracy without all FFNs than without all attention heads (zero and mean ablation).',
            'F2': 'LaBraM-Base depends more on attention than CBraMod.',
            'F3': "CBraMod's block-1 FFN carries more than LaBraM-Base's (patching and tracing).",
            'F4': "LaBraM-Base's heads act collectively (all heads vs the sum of groups A + B).",
            'F5': 'The class difference is carried by the first second of the trial (residual patching, every depth).',
            'F6': 'No single head matters much (strongest single head < 10% of the gap).',
            'F7': 'The selected heads pass on what they read, not where they look.',
            'F8': 'Restoring all FFNs recovers more than restoring all heads (causal tracing).'}
RANK = {'reproduces': 0, 'direction only': 1, 'differs': 2}


def findings_table():
    v, t = findings(VAL), findings(TEST)
    check('findings: the F1-F8 code gives "reproduces" for every part on the validation tables (the criteria are validation findings)',
          (v.verdict == 'reproduces').all(), f'{len(v)} parts')
    m = v.merge(t, on=['finding', 'part'], suffixes=('_validation', '_test'))
    check('findings: the same F1-F8 parts on both splits', len(m) == len(v) == len(t), f'{len(m)} parts')
    overall = m.groupby('finding', sort=False).verdict_test.agg(lambda s: max(s, key=RANK.get)).rename('overall_test_verdict')
    m = m.merge(overall, on='finding').assign(statement=lambda d: d.finding.map(FINDINGS))
    return m[['finding', 'statement', 'part', 'value_validation', 'ci_low_validation', 'ci_high_validation', 'verdict_validation',
              'value_test', 'ci_low_test', 'ci_high_test', 'verdict_test', 'overall_test_verdict', 'detail_validation', 'detail_test']]


# ---- 4. baselines, coverage, contrasts and run identity ----------------------------------------------------------------------
def side_by_side(name, keys):
    v = pd.read_csv(VAL / 'comparison' / name, keep_default_na=False, na_values=[''])
    t = pd.read_csv(TEST / 'comparison' / name, keep_default_na=False, na_values=[''])
    return v.assign(split='validation'), t.assign(split='test'), keys


def run_identity():
    """Each test run's intervention-code hash equals its validation run's; the selected heads are the validation selection."""
    rows = []
    for key in MODELS:
        for study, sections in (('final_three_methods', ('zero', 'mean', 'tracing')), ('activation_patching', ('family_main_primary', 'family_residual',
                                'family_selected_heads', 'family_main_exploratory'))):
            v = json.loads((LOCAL[key] / study / 'seed_3407' / 'validation' / 'run_config.json').read_text())
            t = json.loads((LOCAL[key] / study / 'seed_3407' / 'test' / 'run_config.json').read_text())
            for s in sections:
                field = 'engine_code_sha256' if study == 'final_three_methods' else 'code_sha256'
                rows.append(dict(model=MODELS[key], study=study, section=s, code_field=field, validation=v[s]['run_key'][field], test=t[s]['run_key'][field],
                                 test_split=t[s]['run_key'].get('split', 'test' if 'test_trial_ids_sha256' in t[s]['run_key'] else '?')))
        tf = json.loads((LOCAL[key] / 'activation_patching' / 'seed_3407' / 'test' / 'run_config.json').read_text())['final']
        vf = json.loads((LOCAL[key] / 'activation_patching' / 'seed_3407' / 'validation' / 'run_config.json').read_text())['final']
        check(f'{MODELS[key]}: selected heads of the test run = the validation selection', tf['selected_heads'] == vf['selected_heads'],
              ', '.join(tf['selected_heads']))
    sup_v = json.loads((LOCAL['labram'] / 'head_group_supplement' / 'seed_3407' / 'validation' / 'run_config.json').read_text())
    sup_t = json.loads((LOCAL['labram'] / 'head_group_supplement' / 'seed_3407' / 'test' / 'run_config.json').read_text())
    for s in ('zero', 'mean', 'tracing'):
        field = 'engine_code_sha256'
        rows.append(dict(model='LaBraM-Base', study='head_group_supplement', section=s, code_field=field, validation=sup_v[s]['run_key'][field],
                         test=sup_t[s]['run_key'][field], test_split=sup_t[s]['run_key'].get('split', '?')))
    r = pd.DataFrame(rows)
    check('every test run records the same intervention-code hash as its validation run', (r.validation == r.test).all(),
          f'{len(r)} run sections')
    return r


def run_status():
    """Completion, checks and independent verification of every test study (from the local run records)."""
    rows = []
    for key in MODELS:
        c = json.loads((LOCAL[key] / 'final_three_methods' / 'seed_3407' / 'test' / 'run_config.json').read_text())
        checks = sum(c[m]['n_checks'] for m in ('zero', 'mean', 'tracing'))
        rows.append(dict(model=MODELS[key], study='zero, mean ablation and causal tracing', target_conditions=c['final']['n_conditions'],
                         status=c['final']['status'], checks=checks, all_checks_passed=all(c[m]['all_checks_passed'] for m in ('zero', 'mean', 'tracing')),
                         independent_verification='verify_results.py: ' + ('passed' if c['final']['verification_passed'] else 'FAILED'),
                         gpu_minutes=round(sum(c[m]['runtime_s'] for m in ('zero', 'mean', 'tracing')) / 60, 1)))
        p = json.loads((LOCAL[key] / 'activation_patching' / 'seed_3407' / 'test' / 'run_config.json').read_text())
        rows.append(dict(model=MODELS[key], study='activation patching', target_conditions=int(sum(r['complete'] for r in p['final']['coverage'])),
                         status=p['final']['status'], checks=p['final']['n_checks'], all_checks_passed=p['final']['all_checks_passed'],
                         independent_verification=f"verify_patching.py --split test: {'passed' if p['verification']['passed'] else 'FAILED'} "
                                                  f"({p['verification']['n_checks']} checks)", gpu_minutes=p['final']['gpu_minutes_total']))
    s = json.loads((LOCAL['labram'] / 'head_group_supplement' / 'seed_3407' / 'test' / 'run_config.json').read_text())
    rows.append(dict(model='LaBraM-Base', study='head-group supplement (A / B)', target_conditions=s['final']['n_target_conditions'],
                     status=s['final']['status'], checks=s['final']['n_checks'], all_checks_passed=s['final']['all_checks_passed'],
                     independent_verification=f"verify_head_groups.py --split test: {'passed' if s['verification']['passed'] else 'FAILED'} "
                                              f"({s['verification']['n_checks']} checks)", gpu_minutes=s['final']['gpu_minutes_total']))
    r = pd.DataFrame(rows)
    check('every test study complete, all notebook checks passed, independently verified', (r.status == 'complete').all() and r.all_checks_passed.all()
          and r.independent_verification.str.contains('passed').all(), f'{int(r.checks.sum())} notebook checks')
    return r


def fmt(v, lo=np.nan, hi=np.nan, d=3):
    if not np.isfinite(v):
        return ''
    return f'{v:.{d}f}' + (f' [{lo:.{d}f}, {hi:.{d}f}]' if np.isfinite(lo) and np.isfinite(hi) else '')


def write_readme(status, f, a, c):
    base = pd.read_csv(OUTV / 'baseline.csv')
    L = ['# Held-out test run of the final experimental suite', '',
         'The complete final validation suite of CBraMod and LaBraM-Base, repeated on the held-out **test split** (1803 trials of the 20 '
         'subjects S090–S109): zero ablation, mean ablation, causal tracing (α 3 and 5), activation patching (main, residual position / '
         'electrode / time, the selected heads with pattern / value variants, matched controls) and the LaBraM-Base head-group A / B '
         'supplement. Same checkpoints, code, targets, training means, noise scale, pair rules, selected heads and statistics as the '
         'validation study; nothing was chosen or recalibrated on test data. Protocol and the predeclared reproduction criteria: '
         '[`notebooks/test_split/README.md`](../notebooks/test_split/README.md) (committed before the test run). Validation results: '
         '[`results/`](../results/README.md).', '',
         '## Status and coverage', '',
         '| model | study | target conditions | status | notebook checks | independent recomputation | GPU min |', '|---|---|---:|---|---:|---|---:|']
    for r in status.itertuples():
        L.append(f'| {r.model} | {r.study} | {r.target_conditions:,} | {r.status} | {r.checks} ({"all passed" if r.all_checks_passed else "FAILURES"}) '
                 f'| {r.independent_verification} | {r.gpu_minutes} |')
    n = c[~c.is_control]
    L += ['', f'{len(n):,} target conditions plus {int(c.is_control.sum())} tracing control restorations: CBraMod 7,054 and LaBraM-Base 7,022 '
          '(each including 26 control restorations), supplement 416; identical IDs and settings in both splits '
          '(`validation_vs_test/conditions.csv.gz`). Each test run records the same intervention-code hash as its validation run '
          '(`validation_vs_test/run_identity.csv`).', '',
          '## Clean performance', '', '| model | split | trials | BA pooled | BA subject mean | weighted F1 | κ |', '|---|---|---:|---:|---:|---:|---:|']
    for r in base.itertuples():
        L.append(f'| {r.model} | {r.split} | {r.n_trials} | {r.ba_pooled_frac:.4f} | {r.ba_subject_mean_frac:.4f} | {r.f1_weighted:.4f} | {r.kappa:.4f} |')
    L += ['', "CBraMod's clean test logits reproduce its fine-tuning run's own test evaluation exactly (train.log: BA 0.63069, F1 0.63085, κ 0.50751, "
          'same confusion matrix). LaBraM-Base had never been evaluated on the test split before.', '',
          '**Causal-tracing corruption** (α in units of each model\'s own training σ; the same σ and α on both splits). The pause rule '
          '(BA drop ≥ 5 pp, corrupted BA > 0.30, mean TE ≥ 0.1 logit) is reported, not enforced, on the test run (protocol amendment of '
          '2026-12-06, made before any tracing test run).', '',
          '| model | α | split | corrupted BA (pooled) | BA drop, pooled (pp) | TE, subject mean (logit) | pause rule |', '|---|---:|---|---:|---:|---:|---|']
    tcor = pd.read_csv(OUTV / 'tracing_corruption.csv')
    for key, model in MODELS.items():
        rule = json.loads((LOCAL[key] / 'final_three_methods' / 'seed_3407' / 'test' / 'tracing' / 'noise' / 'pause_rule.json').read_text())['result']
        for alpha in (3.0, 5.0):
            for split in ('validation', 'test'):
                r = tcor[(tcor.model == model) & (tcor.alpha == alpha) & (tcor.split == split)].iloc[0]
                within = (r.ba_drop_pooled_pp >= 5 and r.corrupted_ba_pooled_frac > 0.30 and r.te_fixed_subject_mean_logit >= 0.1) if split == 'validation' \
                    else rule[f'alpha{alpha:g}']['within_rule']
                L.append(f'| {model} | {alpha:g} | {split} | {r.corrupted_ba_pooled_frac:.4f} | {r.ba_drop_pooled_pp:.2f} | {r.te_fixed_subject_mean_logit:.3f} '
                         f'| {"within" if within else "**outside**"} |')
    L += ['',
          '## Major findings: do they reproduce?', '',
          'Each finding is evaluated with the statistic and criterion fixed before the test run, by the same code on both splits '
          '(`validation_vs_test/findings.csv`). **reproduces**: the validation statement holds on test, including its interval criterion; '
          '**direction only**: same direction, interval criterion not met; **differs**: the direction or comparison does not hold.', '',
          '| | finding | test verdict |', '|---|---|---|']
    for k, g in f.groupby('finding', sort=False):
        L.append(f'| {k} | {g.statement.iloc[0]} | **{g.overall_test_verdict.iloc[0]}** |')
    L += ['', '| | part | validation | test | verdict |', '|---|---|---:|---:|---|']
    for r in f.itertuples():
        d = 2 if r.finding in ('F1', 'F2', 'F3', 'F7') and 'normalized' not in r.part else 3
        L.append(f'| {r.finding} | {r.part} | {fmt(r.value_validation, r.ci_low_validation, r.ci_high_validation, d)} '
                 f'| {fmt(r.value_test, r.ci_low_test, r.ci_high_test, d)} | {r.verdict_test} |')
    L += ['', 'F5–F7 details (lowest depth, strongest head, whole / pattern / value per selected head) are in the `detail_*` columns of '
          '`findings.csv`. Values: F1, F2 (ablation), F3 (tracing) in percentage points or percent of the total effect; F7 in points of the gap; '
          'patching in fractions of the clean gap; tracing contrasts in logits; [95% subject-bootstrap CI].', '',
          '## Agreement over every condition (descriptive)', '',
          'Per method: correlation of the validation and test estimates across conditions, share of test estimates inside the validation '
          '95% CI, and how many conditions significant on validation (q < 0.05) are significant on test in the same direction. Per family: '
          '`validation_vs_test/agreement.csv`.', '',
          '| model | study | method | conditions | Pearson r | Spearman ρ | test inside validation CI | significant on validation | of these, significant on test, same sign |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for (model, study, method), g in n.groupby(['model', 'study', 'method'], sort=False):
        for alpha, h in g.groupby(g.alpha.fillna(-1), sort=False):
            ok = h.validation.notna() & h.test.notna()
            sig = h[h.validation_significant & ok]
            name = method + ('' if alpha == -1 else f', α {alpha:g}')
            L.append(f'| {model} | {study} | {name} | {len(h):,} | {h.validation[ok].corr(h.test[ok]):.3f} | {spearmanr(h.validation[ok], h.test[ok]).statistic:.3f} '
                     f'| {100 * h.test_in_validation_ci[ok].mean():.0f}% | {len(sig):,} | {f"{100 * sig.replicated.mean():.0f}%" if len(sig) else ""} |')
    L += ['', '## Verification', '',
          '- Every notebook check of the validation study ran again on test (table above); intervention, metric and statistics code is '
          "byte-identical to the validation run's (protected from edits; `run_identity.csv`).",
          '- Independent recomputation in fresh processes: `verify_results.py` (both models, run by the tracing notebooks), '
          '`verify_patching.py --split test`, `verify_head_groups.py --split test` (run by the supplement notebook).',
          '- Before the run, this machine reproduced the validation study bit for bit (`notebooks/test_split/replay_validation.json`).',
          f'- Export: `export_verification.txt` (results/export_results.py checks on the test folders) and `checks.txt` '
          f'({len(CHECKS)} checks of this script, incl. the F1–F8 code giving "reproduces" for every part on the validation tables).', '',
          '## Files', '',
          '| path | contents |', '|---|---|',
          '| `cbramod/`, `labram/` | the test studies, same layout and columns as `results/` (zero_ablation, mean_ablation, causal_tracing, '
          'activation_patching, labram/head_group_supplement) |',
          '| `comparison/` | CBraMod vs LaBraM-Base on test: the tables of `results/comparison/` (built by the same code) |',
          '| `validation_vs_test/` | `findings.csv` (F1–F8), `conditions.csv.gz` (every condition, both splits), `agreement.csv`, `baseline.csv`, '
          '`paired_contrasts.csv`, `head_group_collective.csv`, `condition_counts.csv`, `tracing_corruption.csv` (both splits), `run_identity.csv`, '
          '`status.csv` |',
          '| `manifest.csv`, `export_verification.txt`, `checks.txt` | exported files with SHA-256; export checks; checks of this script |',
          '| `export_test_results.py` | this export (runs `results/export_results.py` on the test folders, then the comparisons) |', '',
          'Notebooks: `notebooks/test_split/` (derived from the validation notebooks, every edit in `derivation.json`). Raw logits, arrays and '
          'chunks stay local (`*-MI/results/*/seed_3407/test/`).', '',
          '## Notes', '',
          '- One fine-tuned checkpoint per model; the test subjects were used for no choice (heads, α, pairs rules, targets). LaBraM-Base was '
          'pretrained on data including the whole EEG Motor Movement/Imagery Dataset (all 109 subjects), so its test subjects are held out '
          'from fine-tuning and every analysis choice, not from its pretraining.',
          '- Activation-patching pairs are rebuilt on the test trials with the unchanged rules, so the test pairs are different trials and '
          'their number differs from validation.',
          '- q values are computed within each split\'s own test families, exactly as on validation; the per-condition significance '
          'agreement is descriptive. The predeclared findings F1–F8 are the comparisons this test run was set up for.', '']
    (TEST / 'README.md').write_text('\n'.join(L))


def main():
    manifest = export()
    OUTV.mkdir(exist_ok=True)
    c = conditions()
    n = c[~c.is_control].groupby(['model', 'study']).size()
    sup = int(n.get(('LaBraM-Base', 'head-group supplement'), 0))
    original = {k: int(n.get((MODELS[k], 'original'), 0)) for k in MODELS}
    check('coverage: CBraMod 7054, LaBraM-Base 7022 and supplement 416 target conditions in both splits (+ the tracing control restorations)',
          original == {'cbramod': 6384 + 670 - 26, 'labram': 6360 + 662 - 26} and sup == 416 - 0,
          f'{original}, supplement {sup}, controls {int(c.is_control.sum())}')
    c.to_csv(OUTV / 'conditions.csv.gz', index=False, float_format='%.10g', compression='gzip')
    a = agreement(c)
    a.to_csv(OUTV / 'agreement.csv', index=False, float_format='%.6g')
    f = findings_table()
    f.to_csv(OUTV / 'findings.csv', index=False, float_format='%.6g')
    for name, keys in (('baseline.csv', ['model']), ('paired_contrasts.csv', ['model', 'method', 'alpha', 'contrast_id']),
                       ('head_group_collective.csv', ['model', 'scope', 'halves', 'method', 'alpha']), ('condition_counts.csv', ['model', 'method', 'alpha']),
                       ('tracing_corruption.csv', ['model', 'alpha'])):
        v, t, _ = side_by_side(name, keys)
        pd.concat([v, t], ignore_index=True).to_csv(OUTV / name, index=False, float_format='%.10g')
    ids = run_identity()
    ids.to_csv(OUTV / 'run_identity.csv', index=False)
    status = run_status()
    status.to_csv(OUTV / 'status.csv', index=False)
    write_readme(status, f, a, c)
    report ='\n'.join(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else '') for name, ok, detail in CHECKS)
    (TEST / 'checks.txt').write_text(f'results_test/ checks ({len(CHECKS)}; plus export_verification.txt)\n\n{report}\n')
    print(f'\n{sum(ok for _, ok, _ in CHECKS)}/{len(CHECKS)} checks passed; {len(manifest)} files exported; {len(c)} conditions compared')
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == '__main__':
    main()
