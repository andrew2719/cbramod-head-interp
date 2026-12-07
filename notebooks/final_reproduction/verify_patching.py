"""Independent check of the activation-patching results (notebooks final_reproduction/04 and labram/05).

Fresh process, separate code: everything is recomputed from the saved logits (logits/*.npz), the pair manifest and the
completed studies' trial manifests and clean logits, then compared with the saved summaries, aggregates, subject effects,
coverage, ranking and the cross-model comparison. Writes verification.txt and a 'verification' section of run_config.json in
each model's folder. No model, GPU or EEG data needed. Run from the repository root (conda env `ml`):

    python notebooks/final_reproduction/verify_patching.py                 # validation
    python notebooks/final_reproduction/verify_patching.py --split test    # held-out test run (selected heads = the validation selection)
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIRS = {'cbramod': ROOT / 'CBraMod-MI', 'labram': ROOT / 'LaBraM-MI'}
SPLIT_DIR = 'test' if '--split' in sys.argv and sys.argv[sys.argv.index('--split') + 1] == 'test' else 'validation'
PATCH = {k: v / 'results' / 'activation_patching' / 'seed_3407' / SPLIT_DIR for k, v in DIRS.items()}
STUDY = {k: v / 'results' / 'final_three_methods' / 'seed_3407' / SPLIT_DIR for k, v in DIRS.items()}
VALIDATION_PATCH = {k: v / 'results' / 'activation_patching' / 'seed_3407' / 'validation' for k, v in DIRS.items()}
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
PRIMARY = ['left_fist<-right_fist', 'right_fist<-left_fist', 'both_fists<-both_feet', 'both_feet<-both_fists']
EXPLORATORY = [f'{CLASSES[b]}<-{CLASSES[s]}' for b, s in [(0, 2), (0, 3), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)]]
RUN_OF = {4: 6, 8: 10, 12: 14, 6: 4, 10: 8, 14: 12}
FAMILIES = {'main_primary': PRIMARY, 'residual': PRIMARY, 'selected_heads': PRIMARY, 'main_exploratory': EXPLORATORY}
PLANNED = {'cbramod': dict(main_primary=644, residual=3588, selected_heads=864, main_exploratory=1288),
           'labram': dict(main_primary=636, residual=3588, selected_heads=864, main_exploratory=1272)}
N_BOOT, SEED, RTOL, ATOL = 10_000, 7150, 1e-9, 1e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail=''):
        self.rows.append((name, bool(ok), detail))
        print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''))

    def text(self, title):
        body = '\n'.join(f'{"PASS" if ok else "FAIL"}  {n}' + (f'  ({d})' if d else '') for n, ok, d in self.rows)
        return f'{title} ({len(self.rows)} checks, {"all passed" if self.passed else "FAILURES"})\n\n{body}\n'

    @property
    def passed(self):
        return all(ok for _, ok, _ in self.rows)


def deviation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    same_nan = np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a) & ~np.isnan(b)
    rel = np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1.0)
    return (float(rel.max()) if rel.size else 0.0), same_nan


def weights(n):
    draws = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    return np.stack([np.bincount(row, minlength=n) for row in draws]).astype(float)


def exact_sign_flip(d):
    """p of the exact two-sided sign-flip test per column (meet in the middle: sums of both halves of the subjects)."""
    n, k = d.shape
    h = n // 2
    signs = lambda m: 1 - 2 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)
    p = np.empty(k)
    for j in range(k):
        a, b = signs(h) @ d[:h, j], np.sort(signs(n - h) @ d[h:, j])
        t = abs(d[:, j].sum()) - n * 1e-12
        if t <= 0:
            p[j] = 1.0
            continue
        count = (len(b) - np.searchsorted(b, t - a, 'left')).sum() + np.searchsorted(b, -t - a, 'right').sum()
        p[j] = count / 2 ** n
    return p


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    m = len(p)
    q_sorted = np.minimum(1.0, np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1])
    q = np.empty(m)
    q[order] = q_sorted
    return q


def direction_stats(t, c, g, mt, subj_idx, n_subj, W):
    """Statistics of one direction: t, c [targets, pairs] (c = 0 where unmatched), g [pairs]; returns point and bootstrap dicts."""
    T = t.shape[0]
    def sums(values):                                   # [pairs, ...] -> [subjects, ...]
        out = np.zeros((n_subj,) + values.shape[1:])
        np.add.at(out, subj_idx, values)
        return out
    n, nm = sums(np.ones(len(g))), sums(mt.astype(float))
    St, Stm, Sc = sums(t.T), sums((t * mt).T), sums(c.T)
    Sg, Sgm = sums(g), sums(g * mt)
    pres, presm = n > 0, nm > 0
    safe = lambda x, d: np.divide(x, d[:, None] if x.ndim == 2 else d, out=np.zeros_like(x, dtype=float),
                                  where=(d[:, None] if x.ndim == 2 else d) > 0)
    mean_t, mean_g, mean_tm, mean_gm, mean_c = safe(St, n), safe(Sg, n), safe(Stm, nm), safe(Sgm, nm), safe(Sc, nm)
    defs = {'normalized_transfer_pooled': (St, Sg), 'normalized_transfer_subject_balanced': (mean_t, mean_g),
            'normalized_transfer_matched_pooled': (Stm, Sgm), 'normalized_transfer_matched_subject_balanced': (mean_tm, mean_gm),
            'normalized_control_matched_pooled': (Sc, Sgm), 'normalized_adjusted_pooled': (Stm - Sc, Sgm),
            'normalized_adjusted_subject_balanced': (mean_tm - mean_c, mean_gm), 'transfer_subject_mean_logit': (mean_t, pres.astype(float)),
            'control_subject_mean_logit': (mean_c, presm.astype(float)), 'adjusted_subject_mean_logit': (mean_tm - mean_c, presm.astype(float))}
    point, boot = {}, {}
    with np.errstate(invalid='ignore', divide='ignore'):
        for k, (num, den) in defs.items():
            point[k] = num.sum(0) / den.sum()
            boot[k] = (W @ num) / (W @ den)[:, None]
    d = (mean_tm - mean_c)[presm]
    extra = dict(n_pairs=len(g), n_subjects=int(pres.sum()), n_matched=int(mt.sum()), n_subjects_matched=int(presm.sum()),
                 gap_sum_logit=Sg.sum(), gap_sum_matched_logit=Sgm.sum(), transfer_mean_logit=St.sum(0) / len(g))
    return point, boot, d, extra, dict(n=n, nm=nm, St=St, Stm=Stm, Sc=Sc, Sg=Sg, Sgm=Sgm)


def verify_family(key, family, directions, P, selection, subjects, W, cfg, rep):
    """Recompute one family of one model from its logits and compare with the saved tables."""
    out = PATCH[key]
    pairs = P[selection[family]].reset_index(drop=True)
    with np.load(out / 'logits' / f'{family}.npz') as f:
        L = {k: f[k] for k in f.files}
    rec = cfg[f'family_{family}']
    chunk_files = sorted((out / 'chunks' / family).glob('*.npz'))
    chunks = [dict(np.load(p)) for p in chunk_files]
    same_chunks = all(np.array_equal(np.concatenate([c[k] for c in chunks], axis=1 if k in ('real', 'control') else 0), L[k], equal_nan=True)
                      for k in ('real', 'control', 'base_clean', 'source_clean', 'control_clean'))
    rep.check(f'{key}/{family}: logits file hash, chunks merge to it, pair order and shapes', sha(out / 'logits' / f'{family}.npz') == rec['logits_sha256']
              and same_chunks and L['pair_ids'].tolist() == pairs.pair_id.tolist() and L['real'].shape == (len(L['target_ids']), len(pairs), 4),
              f'{len(pairs)} pairs x {len(L["target_ids"])} targets, {len(chunks)} chunks')
    i, b, s = np.arange(len(pairs)), pairs.base_class.to_numpy(), pairs.source_class.to_numpy()
    margin = lambda z: np.take_along_axis(z.astype(np.float64), s[:, None], -1)[..., 0] - np.take_along_axis(z.astype(np.float64), b[:, None], -1)[..., 0]
    base_m = margin(L['base_clean'])
    gap = margin(L['source_clean']) - base_m
    transfer = np.stack([margin(L['real'][j]) for j in range(len(L['real']))]) - base_m
    control = np.stack([margin(L['control'][j]) for j in range(len(L['control']))]) - base_m
    matched = pairs.matched_control.to_numpy()
    rep.check(f'{key}/{family}: control logits NaN exactly for unmatched pairs', bool(np.isnan(control[:, ~matched]).all()
                                                                                   and np.isfinite(control[:, matched]).all() and np.isfinite(transfer).all()))
    summary = pd.read_csv(out / family / 'summary.csv', keep_default_na=False, na_values=[''])
    subj_saved = pd.read_csv(out / family / 'subject_effects.csv')
    pairs_saved = pd.read_csv(out / family / 'subject_pairs.csv')
    targets = list(L['target_ids'])
    pred = L['real'].argmax(-1)
    worst, worst_ci, p_dev, q_dev, rows_ok = 0.0, 0.0, 0.0, 0.0, True
    acc = {}
    mine_rows = []
    for d in directions:
        sel = (pairs.direction == d).to_numpy()
        got = summary[summary.direction == d].set_index('target_id').loc[targets]
        if not sel.any():
            rows_ok &= bool((got.status != 'complete').all())
            continue
        subj_idx = np.searchsorted(subjects, pairs.subject_id[sel].to_numpy())
        t, c = transfer[:, sel], np.where(matched[sel], control[:, sel], 0.0)
        point, boot, dmat, extra, sums = direction_stats(t, c, gap[sel], matched[sel], subj_idx, len(subjects), W)
        for k2, v in point.items():
            dev, same_nan = deviation(v, got[k2])
            worst = max(worst, dev)
            rows_ok &= same_nan
            lo, hi = np.nanpercentile(boot[k2], [2.5, 97.5], axis=0)
            worst_ci = max(worst_ci, deviation(lo, got[f'{k2}_ci_low'])[0], deviation(hi, got[f'{k2}_ci_high'])[0])
            acc[k2] = acc.get(k2, 0) + v
            acc[k2 + '_boot'] = acc.get(k2 + '_boot', 0) + boot[k2]
        for k2, v in extra.items():
            worst = max(worst, deviation(np.broadcast_to(v, len(targets)), got[k2])[0])
        ps, pb = pred[:, sel], None
        flips = dict(source_flip_rate=(ps == s[sel]).mean(1), base_retention_rate=(ps == b[sel]).mean(1),
                     other_flip_rate=((ps != s[sel]) & (ps != b[sel])).mean(1))
        for k2, v in flips.items():
            worst = max(worst, deviation(v, got[k2])[0])
            acc[k2] = acc.get(k2, 0) + v
        for cls in range(4):
            worst = max(worst, deviation((ps == cls).sum(1), got[f'n_pred_{CLASSES[cls]}'])[0])
        tested = (got.test_family != 'residual_full').to_numpy()
        p = np.full(len(targets), np.nan)
        p[tested] = exact_sign_flip(dmat[:, tested])
        p_dev = max(p_dev, deviation(p, got.p_sign_flip)[0])
        mine_rows.append(pd.DataFrame(dict(direction=d, target_id=targets, test_family=got.test_family.to_numpy(), p=p)))
        sub = subj_saved[subj_saved.direction == d]
        present = np.flatnonzero(sums['n'] > 0)
        expect = pd.DataFrame(dict(target_id=np.repeat(targets, len(present)), subject_id=np.tile(np.array(subjects)[present], len(targets)),
                                   transfer_sum_logit=sums['St'][present].T.ravel(), transfer_sum_matched_logit=sums['Stm'][present].T.ravel(),
                                   control_sum_matched_logit=sums['Sc'][present].T.ravel()))
        merged = expect.merge(sub, on=['target_id', 'subject_id'], suffixes=('', '_saved'))
        rows_ok &= len(merged) == len(expect) == len(sub)
        for col in ('transfer_sum_logit', 'transfer_sum_matched_logit', 'control_sum_matched_logit'):
            worst = max(worst, deviation(merged[col], merged[f'{col}_saved'])[0])
        saved_pairs = pairs_saved[pairs_saved.direction == d].set_index('subject_id')
        rows_ok &= sorted(saved_pairs.index) == sorted(np.array(subjects)[present])
        for col, mine_ in (('n_pairs', sums['n']), ('n_matched', sums['nm']), ('gap_sum_logit', sums['Sg']), ('gap_sum_matched_logit', sums['Sgm'])):
            worst = max(worst, deviation(mine_[present], saved_pairs.loc[np.array(subjects)[present], col])[0])
    mine = pd.concat(mine_rows, ignore_index=True)
    mine['q'] = np.nan
    for _, g in mine[mine.p.notna()].groupby(['direction', 'test_family']):
        mine.loc[g.index, 'q'] = bh(g.p.to_numpy())
    saved = summary.set_index(['direction', 'target_id']).loc[list(zip(mine.direction, mine.target_id))]
    q_dev = deviation(mine.q.to_numpy(), saved.q_bh.to_numpy())[0]
    rep.check(f'{key}/{family}: summary point estimates, counts, flip rates and subject sums recomputed', worst <= RTOL and rows_ok,
              f'max relative deviation {worst:.1e}')
    rep.check(f'{key}/{family}: subject-bootstrap CIs recomputed (10,000 resamples, seed 7150)', worst_ci <= 1e-8, f'max {worst_ci:.1e}')
    rep.check(f'{key}/{family}: exact sign-flip p (independent algorithm) and BH q recomputed', p_dev <= 1e-9 and q_dev <= 1e-9,
              f'p {p_dev:.1e}, q {q_dev:.1e}')
    n_dir = sum((pairs.direction == d).any() for d in directions)
    if family != 'main_exploratory':
        agg = pd.read_csv(out / family / 'aggregate_primary.csv').set_index('target_id').loc[targets]
        dev_a = max(deviation(acc[k2] / n_dir, agg[k2])[0] for k2 in acc if not k2.endswith('_boot'))
        dev_ci = max(max(deviation(np.nanpercentile(acc[k2 + '_boot'] / n_dir, q, axis=0), agg[f'{k2}_ci_{side}'])[0]
                         for q, side in ((2.5, 'low'), (97.5, 'high'))) for k2 in acc if k2 + '_boot' in acc)
        rep.check(f'{key}/{family}: equal-weight aggregate of the {n_dir} primary directions recomputed', dev_a <= RTOL and dev_ci <= 1e-8,
                  f'point {dev_a:.1e}, CI {dev_ci:.1e}')
    cond = pd.read_csv(out / 'conditions.csv')
    c = cond[cond.family == family]
    rep.check(f'{key}/{family}: coverage {len(targets)} targets x {len(directions)} directions = {PLANNED[key][family]} rows',
              len(c) == PLANNED[key][family] == len(targets) * len(directions) == len(summary)
              and int((c.status == 'complete').sum()) == len(targets) * n_dir, f'{int((c.status == "complete").sum())} complete')
    return acc, n_dir, targets


def verify_model(key, rep):
    out = PATCH[key]
    cfg = json.loads((out / 'run_config.json').read_text())
    trials = pd.read_csv(STUDY[key] / 'baseline' / 'trial_manifest.csv').set_index('trial_id')
    subjects = sorted(trials.subject_id.unique())
    pairs_all = pd.read_csv(out / 'pairs' / 'pair_manifest.csv', keep_default_na=False, na_values=[''])
    W = weights(len(subjects))
    checks = json.loads((out / 'checks.json').read_text())
    rep.check(f'{key}: notebook checks all passed and run complete', checks['all_passed'] and cfg['final']['status'] == 'complete'
              and cfg['final']['all_checks_passed'], f'{checks["n_checks"]} notebook checks')
    # pair manifest rules, from the trial manifest and both models' saved clean logits (aligned by trial ID)
    clean = {}
    for k in DIRS:
        with np.load(STUDY[k] / 'baseline' / 'clean_logits.npz') as f:
            clean[k] = pd.DataFrame(f['logits'].astype(np.float64), index=f['trial_ids'], columns=range(4))
    correct = {k: pd.Series(v.values.argmax(1) == trials.loc[v.index, 'label_id'].values, index=v.index) for k, v in clean.items()}
    P = pairs_all
    lab = lambda col: trials.loc[P[col], 'label_id'].to_numpy()
    rules = (np.array_equal(lab('base_trial_id'), P.base_class) and np.array_equal(lab('source_trial_id'), P.source_class)
             and np.array_equal(trials.loc[P.base_trial_id, 'subject_id'].to_numpy(), trials.loc[P.source_trial_id, 'subject_id'].to_numpy())
             and all(correct[k][P[c]].all() for k in DIRS for c in ('base_trial_id', 'source_trial_id')))
    runs_ok = np.where(P.family == 'primary', trials.loc[P.base_trial_id, 'run'].to_numpy() == trials.loc[P.source_trial_id, 'run'].to_numpy(),
                       pd.Series(trials.loc[P.base_trial_id, 'run'].to_numpy()).map(RUN_OF).to_numpy() == trials.loc[P.source_trial_id, 'run'].to_numpy())
    gaps_ok = True
    for k in DIRS:
        zb, zs = clean[k].loc[P.base_trial_id].to_numpy(), clean[k].loc[P.source_trial_id].to_numpy()
        i = np.arange(len(P))
        gap = (zs[i, P.source_class] - zs[i, P.base_class]) - (zb[i, P.source_class] - zb[i, P.base_class])
        gaps_ok &= bool(np.allclose(gap, P[f'{k}_gap'], rtol=0, atol=1e-9) and (gap >= 1.0).all())
    m = P[P.matched_control]
    donors_ok = (bool((m.control_trial_id != m.base_trial_id).all()) and np.array_equal(trials.loc[m.control_trial_id, 'label_id'].to_numpy(), m.base_class)
                 and np.array_equal(trials.loc[m.control_trial_id, 'subject_id'].to_numpy(), m.subject_id)
                 and np.array_equal(trials.loc[m.control_trial_id, 'run'].to_numpy(), m.base_run)
                 and all(correct[k][m.control_trial_id].all() for k in DIRS))
    rep.check(f'{key}: pairs jointly correct, same subject, run rule, gap >= 1 in both models (recomputed)', rules and runs_ok.all() and gaps_ok,
              f'{len(P)} pairs')
    rep.check(f'{key}: control donors distinct, same class / subject / run, jointly correct', donors_ok,
              f'{len(m)} matched, {int((~P.matched_control).sum())} unmatched')
    rep.check(f'{key}: pair manifest identical in both model folders', sha(PATCH['cbramod'] / 'pairs' / 'pair_manifest.csv')
              == sha(PATCH['labram'] / 'pairs' / 'pair_manifest.csv') == cfg['final']['pairs_sha256'])
    selection = {'main_primary': P.family == 'primary', 'residual': P.in_residual_subset, 'selected_heads': P.in_selected_head_subset,
                 'main_exploratory': P.family == 'exploratory'}
    results = {family: verify_family(key, family, directions, P, selection, subjects, W, cfg, rep) for family, directions in FAMILIES.items()}
    acc, n_dir, targets = results['main_primary']
    heads = [t for t in targets if t.count('-') == (2 if key == 'cbramod' else 1) and '-H' in t and 'HEADS' not in t]
    rank = pd.DataFrame(dict(target_id=targets, v=acc['normalized_transfer_matched_subject_balanced'] / n_dir, order=range(len(targets))))
    top = rank[rank.target_id.isin(heads)].sort_values(['v', 'order'], ascending=[False, True]).target_id.head(3).tolist()
    if SPLIT_DIR == 'test':           # held-out test: the heads were selected on validation; the test ranking is information only
        chosen = json.loads((VALIDATION_PATCH[key] / 'run_config.json').read_text())['final']['selected_heads']
        ranking = pd.read_csv(PATCH[key] / 'selected_heads' / 'ranking.csv')
        rep.check(f'{key}: selected heads = the validation selection; saved test_top3 = top 3 of the recomputed test ranking',
                  cfg['final']['selected_heads'] == chosen and ranking[ranking.test_top3].sort_values('rank').target_id.tolist() == top
                  and ranking[ranking.selected].target_id.tolist() == [t for t in ranking.target_id if t in chosen],
                  f'used {", ".join(chosen)}; test top 3 {", ".join(top)}')
    else:
        rep.check(f'{key}: selected heads = top 3 of the recomputed ranking', top == cfg['final']['selected_heads'], ', '.join(top))
    return rep


def verify_comparison(rep):
    folder = PATCH['labram'] / 'comparison'
    if not (folder / 'main_primary.csv').is_file():
        rep.check('comparison tables present', False)
        return
    trials = pd.read_csv(STUDY['cbramod'] / 'baseline' / 'trial_manifest.csv')
    subjects = sorted(trials.subject_id.unique())
    W = weights(len(subjects))
    P = pd.read_csv(PATCH['labram'] / 'pairs' / 'pair_manifest.csv', keep_default_na=False, na_values=[''])
    pairs = P[P.family == 'primary'].reset_index(drop=True)
    comp = pd.read_csv(folder / 'main_primary.csv', keep_default_na=False, na_values=[''])
    comp = comp[comp.statistic == 'normalized_transfer_pooled']
    worst = 0.0
    for d in PRIMARY + ['mean']:
        rows = comp[comp.direction.str.startswith(d)] if d == 'mean' else comp[comp.direction == d]
        point, boot = {}, {}
        for key in DIRS:
            with np.load(PATCH[key] / 'logits' / 'main_primary.npz') as f:
                L = {k: f[k] for k in ('real', 'base_clean', 'source_clean', 'target_ids')}
            pos = {t: i for i, t in enumerate(L['target_ids'])}
            cols = [pos[t] for t in rows[f'{key}_target_id']]
            b, s = pairs.base_class.to_numpy(), pairs.source_class.to_numpy()
            i = np.arange(len(pairs))
            base_m = L['base_clean'][i, s].astype(float) - L['base_clean'][i, b]
            gap = L['source_clean'][i, s].astype(float) - L['source_clean'][i, b] - base_m
            t = L['real'][cols][:, i, s].astype(float) - L['real'][cols][:, i, b] - base_m
            per_dir = []
            for dd in (PRIMARY if d == 'mean' else [d]):
                sel = (pairs.direction == dd).to_numpy()
                idx = np.searchsorted(subjects, pairs.subject_id[sel])
                St, Sg = np.zeros((len(subjects), len(cols))), np.zeros(len(subjects))
                np.add.at(St, idx, t[:, sel].T)
                np.add.at(Sg, idx, gap[sel])
                per_dir.append((St.sum(0) / Sg.sum(), (W @ St) / (W @ Sg)[:, None]))
            point[key] = np.mean([x for x, _ in per_dir], axis=0)
            boot[key] = np.mean([y for _, y in per_dir], axis=0)
        lo, hi = np.nanpercentile(boot['labram'] - boot['cbramod'], [2.5, 97.5], axis=0)
        worst = max(worst, deviation(point['cbramod'], rows.cbramod)[0], deviation(point['labram'], rows.labram)[0],
                    deviation(point['labram'] - point['cbramod'], rows.difference_labram_minus_cbramod)[0],
                    deviation(lo, rows.difference_ci_low)[0], deviation(hi, rows.difference_ci_high)[0])
    rep.check('comparison: both models and the paired-bootstrap difference (main primary, common targets) recomputed', worst <= 1e-8,
              f'max relative deviation {worst:.1e}')


if __name__ == '__main__':
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    all_ok = True
    for key in DIRS:
        rep = verify_model(key, Report())
        if key == 'labram':
            verify_comparison(rep)
        (PATCH[key] / 'verification.txt').write_text(rep.text(f'Independent verification of the {key} activation-patching results, {stamp}'))
        cfg = json.loads((PATCH[key] / 'run_config.json').read_text())
        cfg['verification'] = dict(passed=rep.passed, n_checks=len(rep.rows), script='notebooks/final_reproduction/verify_patching.py', utc=stamp)
        (PATCH[key] / 'run_config.json').write_text(json.dumps(cfg, indent=2))
        all_ok &= rep.passed
    print('all verification checks passed' if all_ok else 'VERIFICATION FAILED')
    raise SystemExit(0 if all_ok else 1)
