"""Build the consolidated CSV tables of the final report (final_report_assets/tables/) from the exported result files.

    python final_report_assets/scripts/build_tables.py

Values are copied verbatim (as text) from the source files; the few derived values (electrode summaries, GPT-2 accuracy
losses, pass/fail flags) are computed here and named as such. Every row records its sources in the `sources` column
({part: {file, key}}), which final_report_assets/scripts/validate.py uses to re-read and check every value.
"""
import ast
import json
import re
import sys

import numpy as np
import pandas as pd

from common import (COMPONENTS, MEAN4, MODELS, NAME, PRIMARY, ROOT, SPLITS, SUP, num, one, read, sources, split_path,
                    write_table)

ABL_DIR = {'zero': 'zero_ablation', 'mean': 'mean_ablation'}


def fmt(x):
    """Text of a derived float (full precision, as Python writes it)."""
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else repr(float(x))


# ==== table 01: clean baseline =========================================================================================
def table_01():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            f = split_path(sp, 'comparison/baseline.csv')
            r = one(read(f), model=NAME[m])
            rows.append(dict(model=NAME[m], split=sp, n_subjects=r.n_subjects, n_trials=r.n_trials, ba_pooled_frac=r.ba_pooled_frac,
                             ba_subject_mean_frac=r.ba_subject_mean_frac, f1_weighted_pooled=r.f1_weighted_pooled,
                             kappa_pooled=r.kappa_pooled, checkpoint=r.checkpoint, sources=sources(main=(f, dict(model=NAME[m])))))
    return pd.DataFrame(rows)


# ==== table 02: ablation of the principal components ===================================================================
def table_02():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            for meth in ('zero', 'mean'):
                f = split_path(sp, f'{m}/{ABL_DIR[meth]}/summary.csv')
                for lab, t in COMPONENTS:
                    r = one(read(f), target_id=t)
                    rows.append(dict(
                        model=NAME[m], split=sp, method=f'{meth} ablation', component=lab, target_id=t, n_heads=r.n_heads, n_ffn=r.n_ffn,
                        n_replaced_values_per_trial=r.n_replaced_values_per_trial, n_trials=r.n_trials, n_subjects=r.n_subjects,
                        clean_ba_pooled_frac=r.clean_ba_pooled_frac, ablated_ba_pooled_frac=r.ablated_ba_pooled_frac,
                        ba_loss_pooled_pp=r.ba_loss_pooled_pp, clean_ba_subject_mean_frac=r.clean_ba_subject_mean_frac,
                        ablated_ba_subject_mean_frac=r.ablated_ba_subject_mean_frac, ba_loss_subject_mean_pp=r.ba_loss_subject_mean_pp,
                        ba_loss_subject_mean_ci_low_pp=r.ba_loss_ci_low_pp, ba_loss_subject_mean_ci_high_pp=r.ba_loss_ci_high_pp,
                        p_sign_flip_ba_loss_subject_mean=r.p_sign_flip, q_bh_ba_loss_subject_mean=r.q_bh, test_family=r.test_family,
                        test_family_size=r.test_family_size, tested_metric='ba_loss_subject_mean_pp', p_note=r.p_note,
                        sources=sources(main=(f, dict(target_id=t)))))
    return pd.DataFrame(rows)


# ==== table 03: attention groups, separate and joint ===================================================================
GROUPS = {'cbramod': {'network': ('ALL-HEADS', 'ALL-S-HEADS', 'ALL-T-HEADS'), 'layer': ('L{:02d}-ST-ALL', 'L{:02d}-S-ALL', 'L{:02d}-T-ALL')},
          'labram': {'network': ('ALL-HEADS', 'ALL-HEADS-A', 'ALL-HEADS-B'), 'layer': ('L{:02d}-HEADS', 'L{:02d}-HEADS-A', 'L{:02d}-HEADS-B')}}
# per method: (file under the model folder, value column, ci low, ci high, p, q, test family) of the tested / reported metric
GROUP_METRIC = {
    'zero': ('zero_ablation/summary.csv', 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', 'p_sign_flip', 'q_bh', 'test_family'),
    'mean': ('mean_ablation/summary.csv', 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', 'p_sign_flip', 'q_bh', 'test_family'),
    'tracing': ('causal_tracing/summary.csv', 'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', 'p_sign_flip', 'q_bh', 'test_family'),
    'activation_patching': ('activation_patching/main_primary/aggregate_primary.csv', 'normalized_transfer_pooled',
                            'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', None, None, None)}
GROUP_METHODS = [('zero', ''), ('mean', ''), ('tracing', '3.0'), ('tracing', '5.0'), ('activation_patching', '')]


def group_file(sp, m, target, method):
    """The study file that holds a group target: LaBraM-Base's groups A / B are in the head-group supplement."""
    base = SUP if (m == 'labram' and re.search(r'-HEADS-[AB]$', target)) else m
    return split_path(sp, f'{base}/{GROUP_METRIC[method][0]}')


def table_03():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            fc = split_path(sp, 'comparison/head_group_collective.csv')
            coll = read(fc)
            for method, alpha in GROUP_METHODS:
                for scope, layer in [('network', '')] + [('layer', str(l)) for l in range(1, 13)]:
                    ckey = dict(model=NAME[m], scope=scope, layer=layer, method=method, alpha=alpha)
                    c = one(coll, **ckey)
                    ids = [t.format(int(layer)) if layer else t for t in GROUPS[m][scope]]
                    assert c.collective_target == ids[0] and c.half_targets == f'{ids[1]};{ids[2]}', (c.collective_target, c.half_targets, ids)
                    _, vcol, lo, hi, p, q, fam = GROUP_METRIC[method]
                    row = dict(model=NAME[m], split=sp, method=method if method != 'tracing' else 'causal tracing', alpha=alpha,
                               scope=scope, layer=layer, halves=c.halves, halves_kind=c.halves_kind, measure=c.measure, unit=c.unit,
                               estimator_parts=('subject mean' if method != 'activation_patching' else 'pooled; equal-weight mean of the 4 primary directions'),
                               estimator_contrast=c.estimator)
                    parts = {}
                    for part, t in zip(('joint', 'separate_1', 'separate_2'), ids):
                        f = group_file(sp, m, t, method)
                        key = dict(target_id=t) if method != 'tracing' else dict(alpha=alpha, target_id=t)
                        r = one(read(f), **key)
                        row.update({f'{part}_target': t, f'{part}_value': r[vcol], f'{part}_ci_low': r[lo], f'{part}_ci_high': r[hi],
                                    f'{part}_p_sign_flip': r[p] if p else '', f'{part}_q_bh': r[q] if q else '',
                                    f'{part}_test_family': r[fam] if fam else '', f'{part}_p_note': r['p_note'] if p else ''})
                        parts[part] = (f, key)
                    row.update(sum_of_separate=c.sum_of_halves, joint_minus_sum=c.collective_minus_sum, joint_minus_sum_ci_low=c.ci_low,
                               joint_minus_sum_ci_high=c.ci_high, joint_minus_sum_pooled=c.collective_minus_sum_pooled, n_subjects=c.n_subjects,
                               joint_minus_sum_tested='no (descriptive)', sources=sources(collective=(fc, ckey), **parts))
                    rows.append(row)
    return pd.DataFrame(rows)


# ==== table 04: causal tracing ==========================================================================================
TRC_COLS = ['n_trials', 'n_subjects', 'n_draws', 'p_note', 'clean_ba_pooled_frac', 'corrupted_ba_pooled_frac', 'restored_ba_pooled_frac',
            'ba_corruption_loss_pooled_pp', 'ba_recovery_pooled_pp', 'clean_ba_subject_mean_frac', 'corrupted_ba_subject_mean_frac',
            'restored_ba_subject_mean_frac', 'ba_recovery_subject_mean_pp', 'ba_recovery_ci_low_pp', 'ba_recovery_ci_high_pp',
            'te_fixed_subject_mean_logit', 'te_fixed_ci_low_logit', 'te_fixed_ci_high_logit', 'ie_fixed_subject_mean_logit',
            'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', 'recovery_fixed_pct', 'recovery_fixed_flag', 'p_sign_flip', 'q_bh',
            'test_family', 'test_family_size']


TRC_RENAME = {'p_sign_flip': 'p_sign_flip_ie', 'q_bh': 'q_bh_ie'}


def table_04():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            f = split_path(sp, f'{m}/causal_tracing/summary.csv')
            for alpha in ('3.0', '5.0'):
                for lab, t in COMPONENTS:
                    r = one(read(f), alpha=alpha, target_id=t)
                    rows.append(dict(model=NAME[m], split=sp, alpha=alpha, noise_std=r.noise_std, component=lab, target_id=t,
                                     **{TRC_RENAME.get(c, c): r[c] for c in TRC_COLS}, tested_metric='ie_fixed_subject_mean_logit',
                                     sources=sources(main=(f, dict(alpha=alpha, target_id=t)))))
    return pd.DataFrame(rows)


# ==== table 05: activation patching, principal components (mean of the 4 primary directions) ============================
PAT_AGG = ['n_directions', 'n_pairs', 'n_matched', 'gap_sum_logit',
           'normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high',
           'normalized_transfer_subject_balanced', 'normalized_transfer_subject_balanced_ci_low', 'normalized_transfer_subject_balanced_ci_high',
           'normalized_transfer_matched_pooled', 'normalized_transfer_matched_pooled_ci_low', 'normalized_transfer_matched_pooled_ci_high',
           'normalized_control_matched_pooled', 'normalized_control_matched_pooled_ci_low', 'normalized_control_matched_pooled_ci_high',
           'normalized_adjusted_pooled', 'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high',
           'normalized_adjusted_subject_balanced', 'normalized_adjusted_subject_balanced_ci_low', 'normalized_adjusted_subject_balanced_ci_high',
           'source_flip_rate', 'control_source_flip_rate']
CONTRAST_CATEGORY = {'L01-FFN': ('layer_ffn', '1'), 'ALL-FFN': ('network_ffn', '0'), 'ALL-HEADS': ('network_all_heads', '0'),
                     'ALL-HEADS+ALL-FFN': ('network_heads_and_ffn', '0')}
CONTRAST_STATS = ['normalized_transfer_pooled', 'normalized_transfer_subject_balanced', 'normalized_adjusted_pooled',
                  'normalized_adjusted_subject_balanced', 'source_flip_rate']


def strongest_head(sp, m):
    """Single head with the largest pooled normalized transfer (all main pairs, mean of the 4 primary directions)."""
    a = read(split_path(sp, f'{m}/activation_patching/main_primary/aggregate_primary.csv'))
    a = a[a.test_family == 'single_heads']
    return a.loc[a.normalized_transfer_pooled.astype(float).idxmax(), 'target_id']


def table_05():
    rows = []
    for m in MODELS:
        top_val = strongest_head('validation', m)
        for sp in SPLITS:
            f = split_path(sp, f'{m}/activation_patching/main_primary/aggregate_primary.csv')
            items = [(lab, t, '') for lab, t in COMPONENTS] + [('strongest single head', top_val, 'largest pooled transfer of the single heads on validation; the same head on test')]
            top_sp = strongest_head(sp, m)
            if sp == 'test' and top_sp != top_val:
                items.append(('strongest single head', top_sp, 'largest pooled transfer of the single heads on test (descriptive)'))
            for lab, t, sel in items:
                r = one(read(f), target_id=t)
                assert r.direction == MEAN4
                where = ('per-direction tests in table_06' if t in dict(COMPONENTS).values() else
                         f'per-direction tests of single heads in {split_path(sp, m)}/activation_patching/main_primary/summary.csv, not in table_06')
                rows.append(dict(row_type='model', model=NAME[m], split=sp, component=lab, target_id=t, head_selection=sel,
                                 **{c: r[c] for c in PAT_AGG}, **{'source_flip_rate_ci_low': '', 'source_flip_rate_ci_high': ''},
                                 aggregation=MEAN4, tested=f'no (4-direction aggregate; {where})',
                                 sources=sources(main=(f, dict(target_id=t)))))
    for sp in SPLITS:                                       # paired cross-model contrasts (same pairs in both models)
        f = split_path(sp, 'comparison/activation_patching/main_primary.csv')
        for lab, t in COMPONENTS:
            cat, layer = CONTRAST_CATEGORY[t]
            row = dict(row_type='paired contrast', model='LaBraM-Base minus CBraMod', split=sp, component=lab, target_id=t, head_selection='',
                       aggregation=MEAN4, tested='no (bootstrap CI of the paired difference only)')
            parts = {}
            for st in CONTRAST_STATS:
                key = dict(direction=MEAN4, statistic=st, category=cat, layer=layer)
                r = one(read(f), **key)
                assert r.cbramod_target_id == t and r.labram_target_id == t, (r.cbramod_target_id, r.labram_target_id)
                row.update({st: r.difference_labram_minus_cbramod, f'{st}_ci_low': r.difference_ci_low, f'{st}_ci_high': r.difference_ci_high})
                row['n_pairs'] = r.n_pairs
                parts[st] = (f, key)
            row['sources'] = sources(**parts)
            rows.append(row)
    cols = ['row_type', 'model', 'split', 'component', 'target_id', 'head_selection'] + PAT_AGG + ['source_flip_rate_ci_low', 'source_flip_rate_ci_high',
                                                                                                    'aggregation', 'tested', 'sources']
    return pd.DataFrame(rows).reindex(columns=cols).fillna('')


# ==== table 06: the four primary directions =============================================================================
DIR_COLS = ['base_class', 'source_class', 'n_pairs', 'n_subjects', 'n_matched', 'n_subjects_matched', 'gap_sum_logit', 'gap_sum_matched_logit',
            'gap_mean_logit', 'transfer_mean_logit', 'control_transfer_mean_logit',
            'normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high',
            'normalized_transfer_matched_pooled', 'normalized_transfer_matched_pooled_ci_low', 'normalized_transfer_matched_pooled_ci_high',
            'normalized_control_matched_pooled', 'normalized_control_matched_pooled_ci_low', 'normalized_control_matched_pooled_ci_high',
            'normalized_adjusted_pooled', 'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high',
            'transfer_subject_mean_logit', 'transfer_subject_mean_logit_ci_low', 'transfer_subject_mean_logit_ci_high',
            'control_subject_mean_logit', 'control_subject_mean_logit_ci_low', 'control_subject_mean_logit_ci_high',
            'adjusted_subject_mean_logit', 'adjusted_subject_mean_logit_ci_low', 'adjusted_subject_mean_logit_ci_high',
            'p_sign_flip', 'q_bh', 'test_family', 'test_note', 'source_flip_rate', 'control_source_flip_rate', 'base_retention_rate',
            'control_base_retention_rate']


DIR_RENAME = {'p_sign_flip': 'p_sign_flip_adjusted_subject_mean', 'q_bh': 'q_bh_adjusted_subject_mean'}


def table_06():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            f = split_path(sp, f'{m}/activation_patching/main_primary/summary.csv')
            for d in PRIMARY:
                for lab, t in COMPONENTS:
                    r = one(read(f), direction=d, target_id=t)
                    rows.append(dict(model=NAME[m], split=sp, direction=d, component=lab, target_id=t, **{DIR_RENAME.get(c, c): r[c] for c in DIR_COLS},
                                     tested_metric='adjusted_subject_mean_logit (unnormalized donor-adjusted margin transfer, subject mean, within direction)',
                                     sources=sources(main=(f, dict(direction=d, target_id=t)))))
    return pd.DataFrame(rows)


# ==== table 07: residual-stream positions ===============================================================================
RES_COLS = ['normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high',
            'normalized_adjusted_pooled', 'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high', 'n_pairs', 'n_matched']


def electrode_summary(agg, targets, prefix):
    """Descriptive summary of the 64 single-electrode rows whose target id starts with prefix (e.g. 'D00-E')."""
    e = agg[agg.target_id.str.startswith(prefix)].copy()
    assert len(e) == 64, (prefix, len(e))
    e['v'] = e.normalized_transfer_pooled.astype(float)
    e['lo'] = e.normalized_transfer_pooled_ci_low.astype(float)
    lab = targets.set_index('target_id').label
    top = e.sort_values(['v', 'target_id'], ascending=[False, True])
    best = top.iloc[0]
    return best, dict(electrode_n=str(len(e)), electrode_mean=fmt(e.v.mean()), electrode_median=fmt(e.v.median()), electrode_min=fmt(e.v.min()),
                      electrode_sum=fmt(e.v.sum()), electrode_n_ci_low_above_zero=str(int((e.lo > 0).sum())),
                      electrode_top3=';'.join(f'{lab[t]}={v}' for t, v in zip(top.target_id[:3], top.normalized_transfer_pooled[:3])))


def depth_label(d):
    return 'input of layer 1' if d == 0 else f'output of layer {d}'


def table_07():
    rows = []
    for m in MODELS:
        for sp in SPLITS:
            f = split_path(sp, f'{m}/activation_patching/residual/aggregate_primary.csv')
            tf = split_path(sp, f'{m}/activation_patching/targets/residual_targets.csv')
            agg, tg = read(f), read(tf)
            for d in range(13):
                for kind, tid in [('full state (positive control)', f'D{d:02d}-FULL')] + [('one second, all 64 electrodes', f'D{d:02d}-T{s}') for s in (1, 2, 3, 4)]:
                    r = one(agg, target_id=tid)
                    t = one(tg, target_id=tid)
                    rows.append(dict(model=NAME[m], split=sp, row_type=kind, depth=str(d), depth_label=depth_label(d), position=t.position, label=t.label,
                                     target_id=tid, **{c: r[c] for c in RES_COLS}, aggregation=MEAN4,
                                     tested='no (4-direction aggregate)' + ('; transfer = 1 by construction' if tid.endswith('FULL') else ''),
                                     sources=sources(main=(f, dict(target_id=tid)), target=(tf, dict(target_id=tid)))))
                best, summ = electrode_summary(agg, tg, f'D{d:02d}-E')
                t = one(tg, target_id=best.target_id)
                rows.append(dict(model=NAME[m], split=sp, row_type='electrode summary (64 single electrodes, all 4 s)', depth=str(d), depth_label=depth_label(d),
                                 position=t.position, label=t.label, target_id=best.target_id, **{c: best[c] for c in RES_COLS}, **summ,
                                 aggregation=MEAN4, tested='no (descriptive summary of 4-direction aggregates); value columns: the strongest positive electrode',
                                 sources=sources(main=(f, dict(target_id=best.target_id)), target=(tf, dict(target_id=best.target_id)),
                                                 electrodes=(f, dict(target_id_prefix=f'D{d:02d}-E')))))
    df = pd.DataFrame(rows)
    lead = ['model', 'split', 'row_type', 'depth', 'depth_label', 'position', 'label', 'target_id'] + RES_COLS
    summ_cols = ['electrode_n', 'electrode_mean', 'electrode_median', 'electrode_min', 'electrode_sum', 'electrode_n_ci_low_above_zero', 'electrode_top3']
    return df.reindex(columns=lead + summ_cols + ['aggregation', 'tested', 'sources']).fillna('')


# ==== table 08: selected heads ==========================================================================================
SEL_COLS = ['normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high',
            'normalized_adjusted_pooled', 'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high', 'source_flip_rate', 'n_pairs', 'n_matched']
VARIANT_NAME = {'full': 'full head output (A and V from the source)', 'pattern': 'pattern only (A from the source)',
                'value': 'value only (V from the source)',
                'pattern+value': 'reconstructed: A_source @ V_source recomputed (equals the full head output by construction; a consistency check)'}


def table_08():
    rows = []
    for m in MODELS:
        rk_f = split_path('validation', f'{m}/activation_patching/selected_heads/ranking.csv')
        rk = read(rk_f)
        sel = rk[rk.selected == 'True'].sort_values('rank', key=lambda s: s.astype(int))
        for sp in SPLITS:
            f = split_path(sp, f'{m}/activation_patching/selected_heads/aggregate_primary.csv')
            tf = split_path(sp, f'{m}/activation_patching/targets/selected_head_targets.csv')
            agg, tg = read(f), read(tf)
            for _, h in sel.iterrows():
                head = h.target_id
                base = dict(model=NAME[m], split=sp, head=head, validation_rank=h['rank'],
                            ranking_statistic_validation=h.normalized_transfer_matched_subject_balanced)
                rsrc = (rk_f, dict(target_id=head))
                for v in ('full', 'pattern', 'value', 'pattern+value'):
                    tid = f'{head}/{v}'
                    r = one(agg, target_id=tid)
                    rows.append(dict(base, row_type='mechanism', variant=v, variant_description=VARIANT_NAME[v], target_id=tid,
                                     **{c: r[c] for c in SEL_COLS}, sources=sources(main=(f, dict(target_id=tid)), ranking=rsrc)))
                for s in (1, 2, 3, 4):
                    tid = f'{head}/T{s}'
                    r, t = one(agg, target_id=tid), one(tg, target_id=tid)
                    rows.append(dict(base, row_type='output second (all 64 electrodes)', variant=t.label, variant_description='head output at one second',
                                     target_id=tid, **{c: r[c] for c in SEL_COLS},
                                     sources=sources(main=(f, dict(target_id=tid)), ranking=rsrc, target=(tf, dict(target_id=tid)))))
                best, summ = electrode_summary(agg, tg, f'{head}/E')
                t = one(tg, target_id=best.target_id)
                rows.append(dict(base, row_type='output electrode summary (64 electrodes, all 4 s)', variant=t.label,
                                 variant_description='strongest positive single-electrode output position', target_id=best.target_id,
                                 **{c: best[c] for c in SEL_COLS}, **summ,
                                 sources=sources(main=(f, dict(target_id=best.target_id)), ranking=rsrc, target=(tf, dict(target_id=best.target_id)),
                                                 electrodes=(f, dict(target_id_prefix=f'{head}/E')))))
    df = pd.DataFrame(rows)
    lead = ['model', 'split', 'head', 'validation_rank', 'ranking_statistic_validation', 'row_type', 'variant', 'variant_description', 'target_id'] + SEL_COLS
    summ_cols = ['electrode_n', 'electrode_mean', 'electrode_median', 'electrode_min', 'electrode_sum', 'electrode_n_ci_low_above_zero', 'electrode_top3']
    df = df.reindex(columns=lead + summ_cols + ['sources']).fillna('')
    df.insert(df.columns.get_loc('sources'), 'aggregation', MEAN4)
    df.insert(df.columns.get_loc('sources'), 'tested', np.where(
        df.split == 'validation', "no (4-direction aggregate); the exports' per-direction p/q are exploratory: heads selected on this validation data",
        "no (4-direction aggregate); the exports' per-direction p/q are held-out tests: heads selected on validation, before the test run"))
    return df


# ==== tables 09-11: GPT-2 small, IOI reference ==========================================================================
GPT2 = 'results/gpt2'


def gpt2_pairs():
    m = re.search(r'(\d+) IOI pairs', (ROOT / GPT2 / 'README.md').read_text())
    return int(m.group(1))


def table_09():
    f = f'{GPT2}/subsystems.csv'
    d = read(f)
    clean = one(d, condition='Baseline (untouched)')
    rows = []
    for _, r in d.iterrows():
        rows.append(dict(model=NAME['gpt2'], task='IOI, 2 candidate names (reference experiment, separate from the EEG study)', condition=r.condition,
                         ioi_accuracy=r.ioi_acc, accuracy_loss_pp=fmt(100 * (num(clean.ioi_acc) - num(r.ioi_acc))), chance_accuracy='0.5',
                         mean_logit_gap=r.mean_gap, mean_logit_gap_change=fmt(num(r.mean_gap) - num(clean.mean_gap)),
                         n_prompt_pairs=str(gpt2_pairs()), n_prompts=str(2 * gpt2_pairs()),
                         uncertainty='not available (no CI, bootstrap or test exported for this experiment)',
                         sources=sources(main=(f, dict(condition=r.condition)), clean=(f, dict(condition='Baseline (untouched)')))))
    return pd.DataFrame(rows)


def table_10():
    rows = []
    heads = read(f'{GPT2}/heads.csv').copy()
    eff = heads.effect.astype(float)
    order_desc = eff.rank(ascending=False, method='first').astype(int)
    order_asc = eff.rank(ascending=True, method='first').astype(int)
    for i, r in heads.iterrows():
        l, h = map(int, r['name'][1:].split('H'))
        principal = []
        if order_desc[i] <= 5 and eff[i] > 0:
            principal.append(f'top {order_desc[i]} positive')
        if order_asc[i] <= 3 and eff[i] < 0:
            principal.append(f'top {order_asc[i]} negative')
        rows.append(dict(component_type='attention head', name=r['name'], layer=str(l), head=str(h), r=r, rank_desc=str(order_desc[i]),
                         rank_asc=str(order_asc[i]), principal='; '.join(principal), f=f'{GPT2}/heads.csv'))
    for _, r in read(f'{GPT2}/blocks.csv').iterrows():
        kind, l = re.match(r'(attn|ffn)(\d+)', r['name']).groups()
        rows.append(dict(component_type='attention block' if kind == 'attn' else 'MLP block', name=r['name'], layer=l, head='', r=r,
                         rank_desc='', rank_asc='', principal='layer-wise block', f=f'{GPT2}/blocks.csv'))
    out = [dict(model=NAME['gpt2'], task='IOI (reference experiment, separate from the EEG study)', component_type=x['component_type'], name=x['name'],
                layer_0_indexed=x['layer'], head_0_indexed=x['head'], normalized_transfer=x['r'].effect, ci_low=x['r'].lo, ci_high=x['r'].hi,
                p_bootstrap=x['r'].p, bh_significant_q05=x['r'].real, source_flip_rate=x['r'].flip, rank_by_transfer_descending=x['rank_desc'],
                rank_by_transfer_ascending=x['rank_asc'], principal=x['principal'],
                bh_family='single heads (144)' if x['component_type'] == 'attention head' else 'blocks (24: 12 attention + 12 MLP)',
                q_value='not exported (only the BH decision at q = 0.05)',
                sources=sources(main=(x['f'], dict(name=x['name'])))) for x in rows]
    return pd.DataFrame(out)


def table_11():
    f = f'{GPT2}/deep.csv'
    heads = read(f'{GPT2}/heads.csv')
    rank = heads.effect.astype(float).rank(ascending=False, method='first').astype(int)
    rank = dict(zip(heads['name'], rank))
    rows = []
    for _, r in read(f).iterrows():
        head, variant = r['name'].split('|')
        rows.append(dict(model=NAME['gpt2'], task='IOI (reference experiment, separate from the EEG study)', head=head,
                         selection=f'rank {rank[head]} of 144 by full-head normalized transfer (top 3 selected)', variant=variant,
                         normalized_transfer=r.effect, ci_low=r.lo, ci_high=r.hi, p_bootstrap=r.p, bh_significant_q05=r.real, source_flip_rate=r.flip,
                         q_value='not exported (only the BH decision at q = 0.05)',
                         reconstructed_pattern_plus_value='not run for GPT-2',
                         sources=sources(main=(f, dict(name=r['name'])), rank=(f'{GPT2}/heads.csv', dict(name=head)))))
    return pd.DataFrame(rows)


# ==== table 12: replication of the eight findings =======================================================================
def table_12():
    f = 'results_test/validation_vs_test/findings.csv'
    rows = []
    for i, r in read(f).iterrows():
        rows.append(dict(criterion_number=str(i + 1), finding=r.finding, statement=r.statement, criterion=r.part,
                         value_validation=r.value_validation, ci_low_validation=r.ci_low_validation, ci_high_validation=r.ci_high_validation,
                         verdict_validation=r.verdict_validation, value_test=r.value_test, ci_low_test=r.ci_low_test, ci_high_test=r.ci_high_test,
                         verdict_test=r.verdict_test, pass_validation=str(r.verdict_validation == 'reproduces'),
                         pass_test=str(r.verdict_test == 'reproduces'), overall_test_verdict=r.overall_test_verdict,
                         detail_validation=r.detail_validation, detail_test=r.detail_test,
                         sources=sources(main=(f, dict(finding=r.finding, part=r.part)))))
    return pd.DataFrame(rows)


# ==== table 13: experimental settings ===================================================================================
def notebook_cell(path, pattern):
    nb = json.loads((ROOT / path).read_text())
    for c in nb['cells']:
        src = ''.join(c['source'])
        if c['cell_type'] == 'code' and re.search(pattern, src):
            return src
    raise KeyError(pattern)


def assignments(src, names):
    """Values of simple top-level assignments (NAME = literal or tuple unpacking of literals) in a code string."""
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            tgt = node.targets[0]
            if isinstance(tgt, ast.Tuple) and isinstance(node.value, ast.Tuple):
                for t, v in zip(tgt.elts, node.value.elts):
                    if isinstance(t, ast.Name) and t.id in names:
                        out[t.id] = ast.literal_eval(v)
            elif isinstance(tgt, ast.Name) and tgt.id in names:
                try:
                    out[tgt.id] = ast.literal_eval(node.value)
                except ValueError:
                    out[tgt.id] = ast.get_source_segment(src, node.value)
    return out


def table_13():
    rows = []

    def add(section, setting, value, model='both EEG models', source=''):
        rows.append(dict(section=section, model=model, setting=setting, value=str(value), source=source))

    # data and splits
    for sp in SPLITS:
        man_f = split_path(sp, 'cbramod/baseline/trial_manifest.csv')
        man = read(man_f)
        subj = sorted(man.subject_id.unique())
        add('data', f'{sp} split: subjects', f'{len(subj)} ({subj[0]}-{subj[-1]})', source=man_f)
        add('data', f'{sp} split: trials', len(man), source=man_f)
        add('data', f'{sp} split: trials per class', '; '.join(f'{k} {v}' for k, v in man.label_name.value_counts().sort_index().items()), source=man_f)
    rc_f = 'results/cbramod/run_config.json'
    rc = json.loads((ROOT / rc_f).read_text())['shared']
    add('data', 'training split: trials', rc['n_train_trials'], source=f'{rc_f} (shared.n_train_trials)')
    ft_nb = 'notebooks/labram/01_LaBraM_MI_finetune.ipynb'
    ft_src = notebook_cell(ft_nb, r'EXPECTED_DATA')
    m = re.search(r"'train': dict\(n=(\d+), subjects=\['(S\d+)', '(S\d+)', (\d+)\]", ft_src)
    add('data', 'training split: subjects', f'{m.group(4)} ({m.group(2)}-{m.group(3)})', source=f'{ft_nb} (EXPECTED_DATA, the recorded LMDB)')
    add('data', 'dataset', 'PhysioNet EEG Motor Movement/Imagery, 4-class motor imagery (official CBraMod preprocessing and split)',
        source='notebooks/03_CBraMod_MI_explorer_simple_seeds.ipynb')
    eng = (ROOT / 'notebooks/final_reproduction/final_engine.py').read_text()
    add('data', 'classes (label 0-3)', ', '.join(ast.literal_eval(re.search(r'CLASS_NAMES = (\[.*?\])', eng).group(1))),
        source='notebooks/final_reproduction/final_engine.py (CLASS_NAMES)')
    add('data', 'chance balanced accuracy', '0.25 (4 classes)', source='4 classes')

    # architectures (recorded checks of the completed studies)
    for mm, check_name in (('cbramod', 'architecture_64x4x200_256_patches_200_features_12_layers_4S_4T_heads_dim25_4_logits'),
                           ('labram', 'architecture_64x4x200_257_tokens_200_features_12_layers_10_heads_dim20_ffn800_4_logits')):
        cf = f'results/{mm}/zero_ablation/checks.json'
        chk = next(c for c in json.loads((ROOT / cf).read_text())['checks'] if c['name'] == check_name)
        assert chk['passed']
        for k, v in chk.items():
            if k not in ('name', 'passed'):
                add('architecture', k, json.dumps(v) if isinstance(v, list) else v, model=NAME[mm], source=f'{cf} (check {check_name})')
    add('architecture', 'attention', '4 spatial heads (across the 64 electrodes of one second) + 4 temporal heads (across the 4 seconds of one electrode) per layer',
        model='CBraMod', source='results/cbramod/targets.csv; results/cbramod/activation_patching/README.md')
    add('architecture', 'attention', '10 heads per block over all 257 tokens (256 patches + class token)', model='LaBraM-Base',
        source='results/labram/activation_patching/README.md')
    add('architecture', 'ffn_hidden', 800, model='CBraMod',
        source=f"upstream CBraMod models/cbramod.py default dim_feedforward=800 at commit {rc['upstream_commit']} (not in this repository)")
    lm_f = 'notebooks/labram/labram_model.py'
    kw = re.search(r'BACKBONE_KWARGS = dict\((.*?)\)\n', (ROOT / lm_f).read_text(), re.S).group(1)
    add('architecture', 'LaBraM-Base encoder arguments', ' '.join(kw.split()), model='LaBraM-Base', source=f'{lm_f} (BACKBONE_KWARGS)')
    add('architecture', 'classifier', "CBraMod 'all_patch_reps' head on the [64, 4, 200] patch representations (dropout 0.1), the same for both models",
        source=f'{ft_nb} (CONFIG.model.classifier)')

    # fine-tuning (one recipe for both models: the official CBraMod defaults, recorded in the LaBraM notebook)
    s = assignments(ft_src, {'SEED', 'BATCH_SIZE', 'LR', 'WEIGHT_DECAY', 'CLIP_VALUE', 'DROPOUT', 'LABEL_SMOOTHING', 'ETA_MIN'})
    epochs = re.search(r"EPOCHS = (\d+) if MODE == 'full'", ft_src).group(1)
    head_lr = re.search(r'HEAD_LR = (.*?)\s+#', ft_src).group(1)
    src_ft = f'{ft_nb} (settings cell: "Training settings of our CBraMod run (official finetune_main.py / finetune_trainer.py defaults)")'
    for k, lab in (('SEED', 'seed'), ('BATCH_SIZE', 'batch size'), ('LR', 'learning rate, encoder'), ('WEIGHT_DECAY', 'weight decay (AdamW)'),
                   ('CLIP_VALUE', 'gradient clipping (max norm)'), ('DROPOUT', 'classifier dropout'), ('LABEL_SMOOTHING', 'label smoothing'),
                   ('ETA_MIN', 'cosine schedule minimum learning rate')):
        add('fine-tuning', lab, s[k], source=src_ft)
    add('fine-tuning', 'epochs', epochs, source=src_ft)
    add('fine-tuning', 'learning rate, classifier and non-encoder parameters', f'{head_lr} = {eval(head_lr, {"BATCH_SIZE": s["BATCH_SIZE"]}):g}', source=src_ft)
    add('fine-tuning', 'optimizer / schedule / loss', 'AdamW; CosineAnnealingLR stepped per batch over all epochs; cross-entropy with label smoothing; FP32',
        source=f'{ft_nb} (training cell)')
    add('fine-tuning', 'LaBraM-Base encoder regularization', 'drop_path 0.1, layer scale init 0.1 (BACKBONE_KWARGS)', model='LaBraM-Base', source=lm_f)
    add('fine-tuning', 'checkpoint selection', 'epoch with the highest validation kappa', source=f'{ft_nb}; upstream CBraMod finetune_trainer.py')
    for mm in MODELS:
        cfg_f = f'results/{mm}/run_config.json'
        ck = json.loads((ROOT / cfg_f).read_text())['shared']['checkpoint']
        add('fine-tuning', 'selected checkpoint', ck.split('/')[-1], model=NAME[mm], source=f'{cfg_f} (shared.checkpoint)')
    add('fine-tuning', 'checkpoint file names', "CBraMod's name carries its fine-tuning run's test-split metrics at the selected epoch (upstream trainer); "
        "LaBraM-Base's carries validation metrics; both were selected by validation kappa", source='results_test/README.md; upstream CBraMod finetune_trainer.py')

    # intervention targets and conditions
    for mm in MODELS:
        tf = f'results/{mm}/targets.csv'
        tg = read(tf)
        add('interventions', 'ablation / tracing targets', len(tg), model=NAME[mm], source=tf)
        add('interventions', 'targets by family', '; '.join(f'{k} {v}' for k, v in tg.family.value_counts().sort_index().items()), model=NAME[mm], source=tf)
        cc = read('results/comparison/condition_counts.csv')
        for _, r in cc[cc.model == NAME[mm]].iterrows():
            add('interventions', f"{r.method} conditions{' (alpha ' + r.alpha + ')' if r.alpha else ''}", f'{r.completed} of {r.expected} completed',
                model=NAME[mm], source='results/comparison/condition_counts.csv')
    add('interventions', 'head-group supplement (groups A = heads 1-5, B = heads 6-10)', f"{len(read('results/' + SUP + '/targets.csv'))} targets",
        model='LaBraM-Base', source=f'results/{SUP}/targets.csv')
    for mm in MODELS:
        for sp in SPLITS:
            cf = split_path(sp, f'{mm}/activation_patching/coverage.csv')
            for _, r in read(cf).iterrows():
                add('activation patching', f'{sp}: {r.family}', f'{r.directions} directions x {r.targets_per_direction} targets = {r.rows} rows; '
                    f'{r.pairs} pairs ({r.matched_pairs} with a matched same-class control)', model=NAME[mm], source=cf)
    pm = read('results/cbramod/activation_patching/pairs/pair_manifest.csv')
    stages = read('results/cbramod/activation_patching/pairs/selection_bias.csv').stage.unique().tolist()
    caps = {k: re.search(rf'{k} \(cap (\d+)\)', ' '.join(stages)).group(1) for k in ('selected', 'residual subset', 'selected-head subset')}
    add('activation patching', 'pair rules', 'same subject; primary directions: same recording run; both trials correctly classified by both models; '
        f"class gap >= {re.search(r'gap >= ([0-9.]+)', ' '.join(stages)).group(1)} logit in both models; identical pairs for both models; "
        f"at most {caps['selected']} pairs per subject and direction (main sweep), nested subsets of at most {caps['residual subset']} (residual) "
        f"and {caps['selected-head subset']} (selected heads)",
        source='results/cbramod/activation_patching/pairs/selection_bias.csv (stages); activation_patching_plan.md')
    add('activation patching', 'pair seed', ', '.join(sorted(pm.seed.unique())), source='results/cbramod/activation_patching/pairs/pair_manifest.csv (seed)')

    # causal tracing noise
    for mm in MODELS:
        nf = f'results/{mm}/causal_tracing/noise/noise_config.json'
        nz = json.loads((ROOT / nf).read_text())
        add('causal tracing', 'embedding sigma (SD of clean training patch embeddings)', nz['sigma'], model=NAME[mm], source=nf)
        for a in ('alpha3', 'alpha5'):
            add('causal tracing', f'noise SD at {a}', nz['noise_std'][a], model=NAME[mm], source=nf)
        add('causal tracing', 'noise draws per trial / noise seed', f"{nz['n_draws']} / {nz['noise_seed']}", model=NAME[mm], source=nf)
        add('causal tracing', 'corruption', nz['corruption'], model=NAME[mm], source=nf)

    # statistics
    readme = lambda p: (ROOT / p).read_text()
    for p, lab in (('results/cbramod/zero_ablation/README.md', 'ablation'), ('results/cbramod/causal_tracing/README.md', 'causal tracing'),
                   ('results/cbramod/activation_patching/README.md', 'activation patching')):
        mt = re.search(r'bootstrap \(([\d,]+), seed (\d+)\)', readme(p)) or re.search(r'([\d,]+)-sample subject bootstrap \(seed (\d+)\)', readme(p))
        add('statistics', f'{lab}: confidence intervals', f'95% paired subject bootstrap, {mt.group(1)} resamples, seed {mt.group(2)}', source=p)
    add('statistics', 'ablation: test', 'exact two-sided sign-flip test over subjects on the subject-mean BA loss; Benjamini-Hochberg within the test family',
        source='results/cbramod/zero_ablation/README.md')
    add('statistics', 'causal tracing: test', 'exact sign-flip test over subjects on the subject fixed-margin IE; BH within test family and alpha; controls not tested',
        source='results/cbramod/causal_tracing/README.md')
    add('statistics', 'activation patching: test', 'exact sign-flip test of the subject-mean adjusted transfer (logit) within each direction; BH per direction x test family; '
        '4-direction aggregates and full-state residual rows not tested; selected-head p/q exploratory on validation (heads chosen on the same data), '
        'held-out on test', source='results/cbramod/activation_patching/README.md; results_test/cbramod/activation_patching/README.md')
    add('statistics', 'test split', 'protocol and 27 criteria of 8 findings committed before the test run; same checkpoints, code and settings',
        source='notebooks/test_split/README.md; results_test/validation_vs_test/findings.csv')
    g = readme(f'{GPT2}/README.md')
    add('GPT-2 reference', 'model and task', 'GPT-2 small (openai-community/gpt2), indirect object identification (IOI), 2 candidate names; chance 0.5',
        model=NAME['gpt2'], source=f'{GPT2}/README.md')
    add('GPT-2 reference', 'prompt pairs', gpt2_pairs(), model=NAME['gpt2'], source=f'{GPT2}/README.md')
    mb = re.search(r'95%\s+bootstrap\s+over\s+pairs\s*\((\d+), seed (\d+)\)', g)
    add('GPT-2 reference', 'confidence intervals', f'95% bootstrap over prompt pairs, {mb.group(1)} resamples, seed {mb.group(2)}', model=NAME['gpt2'], source=f'{GPT2}/README.md')
    add('GPT-2 reference', 'test', 'two-sided bootstrap sign test (p floored at 1 / resamples); BH-FDR q = 0.05 within each experiment (decision only)',
        model=NAME['gpt2'], source=f'{GPT2}/README.md; notebooks/gpt2/01_gpt2_ioi_comparison.ipynb (sweep_ioi)')
    return pd.DataFrame(rows)


TABLES = {'table_01_baseline.csv': table_01, 'table_02_ablation.csv': table_02, 'table_03_attention_groups.csv': table_03,
          'table_04_causal_tracing.csv': table_04, 'table_05_activation_patching.csv': table_05, 'table_06_patching_directions.csv': table_06,
          'table_07_residual_patching.csv': table_07, 'table_08_selected_heads.csv': table_08, 'table_09_gpt2_ablation.csv': table_09,
          'table_10_gpt2_patching.csv': table_10, 'table_11_gpt2_selected_heads.csv': table_11, 'table_12_replication.csv': table_12,
          'table_13_experimental_settings.csv': table_13}

if __name__ == '__main__':
    only = sys.argv[1:]
    for name, fn in TABLES.items():
        if only and not any(o in name for o in only):
            continue
        df = fn()
        write_table(df, name)
        print(f'{name}: {len(df)} rows x {len(df.columns)} columns')
