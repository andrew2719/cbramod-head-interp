"""Independent recomputation of the final three-method results (notebooks/final_reproduction 01-03) from the saved files.

Usage (fresh process):  python verify_results.py RESULTS_DIR [ARCHIVE_DIR]
  RESULTS_DIR  CBraMod-MI/results/final_three_methods/seed_3407/validation
  ARCHIVE_DIR  CBraMod-MI/results (optional): outputs of notebooks 04-07, for the overlap check
Every statistic is re-implemented here with plain numpy / scikit-learn (no code shared with the notebooks) and compared
with the saved tables. Nothing is written. Exit code 0 only if every structural check passes and every deviation is
below 1e-9 (the bootstrap uses the notebooks' resampling scheme, so CIs reproduce exactly).
"""
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

R = Path(sys.argv[1]).resolve()
ARCHIVE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
TOL, SEED, N_BOOT, MIN_TE = 1e-9, 3407, 10_000, 0.1
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
FAILED, DEVIATIONS = [], []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''), flush=True)
    if not ok:
        FAILED.append(name)


def compare(table, column, saved, recomputed):
    a, b = np.asarray(saved, dtype=float).ravel(), np.asarray(recomputed, dtype=float).ravel()
    if a.shape != b.shape or (np.isnan(a) ^ np.isnan(b)).any():
        dev = np.inf
    else:
        ok = ~np.isnan(a)
        dev = float(np.max(np.abs(a[ok] - b[ok]), initial=0.0))
    DEVIATIONS.append((table, column, a.size, dev))


def compare_table(table, frame, columns):
    for column, values in columns.items():
        compare(table, column, frame[column], values)


# ---- independent statistics -------------------------------------------------------------------------------------
def boot_ci(values):
    """95% percentile CI of the mean over rows (subjects) for every column: 10,000 resamples, numpy default_rng(3407)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v).any(axis=1)]
    idx = np.random.default_rng(SEED).integers(0, len(v), size=(N_BOOT, len(v)))
    lo, hi = [], []
    for start in range(0, v.shape[1], 16):                         # 16 columns at a time keeps memory small
        means = v[idx, start:start + 16].mean(axis=1)
        lo.append(np.percentile(means, 2.5, axis=0))
        hi.append(np.percentile(means, 97.5, axis=0))
    return np.concatenate(lo), np.concatenate(hi)


SIGNS = {}


def sign_flip(d):
    """Exact two-sided sign-flip p per column: share of all 2^n sign patterns with |mean| >= observed |mean| (tie tolerance 1e-12)."""
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    if n not in SIGNS:
        SIGNS[n] = np.array(list(itertools.product((1.0, -1.0), repeat=n)), dtype=np.int8)
    observed = np.abs(d.mean(axis=0)) - 1e-12
    count = np.zeros(d.shape[1])
    for chunk in np.array_split(SIGNS[n], 32):
        count += (np.abs(chunk.astype(float) @ d) / n >= observed).sum(axis=0)
    return count / len(SIGNS[n])


def bh(p):
    p = np.asarray(p, dtype=float)
    m, order = len(p), np.argsort(p)
    q = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        q[i] = running
    return q


def true_margin(z, y):
    rows = np.arange(len(y))
    other = np.where(np.eye(4, dtype=bool)[y], -np.inf, z)
    return z[..., rows, y] - other.max(axis=-1)


def fixed_margin(z, y, k):
    rows = np.arange(len(y))
    return z[..., rows, y] - z[..., rows, k]


def true_prob(z, y):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True))[..., np.arange(len(y)), y]


# ---- data -----------------------------------------------------------------------------------------------------------
print(f'Independent recomputation of {R}\n')
targets = pd.read_csv(R / 'targets.csv', dtype=str, keep_default_na=False)
IDS = targets.target_id.tolist()
manifest = pd.read_csv(R / 'baseline' / 'trial_manifest.csv')
with np.load(R / 'baseline' / 'clean_logits.npz') as f:
    CLEAN32, base_ids = f['logits'], f['trial_ids'].tolist()
Y, SUBJ = manifest.label_id.to_numpy(), manifest.subject_id.to_numpy()
N, SUBJECTS = len(Y), sorted(set(SUBJ))
MASKS = np.array([SUBJ == s for s in SUBJECTS])
W = MASKS / MASKS.sum(axis=1, keepdims=True)                     # subject-mean weights [S, N]
ELIG = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(4)) for s in SUBJECTS])
CONTROLS = ['EMB'] + [f'L{l:02d}-STATE' for l in range(1, 13)]
SPLIT = json.loads((R / 'run_config.json').read_text())['shared']['split']          # 'val' or 'test' (held-out test run)
EXPECTED_N, EXPECTED_SUBJECTS = {'val': (1734, 19), 'test': (1803, 20)}[SPLIT]
check(f'baseline ({SPLIT}): {EXPECTED_N} trials, {EXPECTED_SUBJECTS} subjects, clean logits finite and in manifest order',
      N == EXPECTED_N and len(SUBJECTS) == EXPECTED_SUBJECTS and base_ids == manifest.trial_id.tolist() and CLEAN32.shape == (N, 4) and np.isfinite(CLEAN32).all())


def members_from_id(tid):
    if re.fullmatch(r'L\d\d-[ST]-H0[1-4]', tid):
        return [tid], []
    m = re.fullmatch(r'L(\d\d)-(S|T|ST)-ALL(\+FFN)?', tid)
    if m:
        return [f'L{m[1]}-{b}-H{h:02d}' for b in m[2] for h in range(1, 5)], [int(m[1])] if m[3] else []
    m = re.fullmatch(r'L(\d\d)-FFN', tid)
    if m:
        return [], [int(m[1])]
    heads = {b: [f'L{l:02d}-{b}-H{h:02d}' for l in range(1, 13) for h in range(1, 5)] for b in 'ST'}
    every = [f'L{l:02d}-{b}-H{h:02d}' for l in range(1, 13) for b in 'ST' for h in range(1, 5)]
    return {'ALL-S-HEADS': (heads['S'], []), 'ALL-T-HEADS': (heads['T'], []), 'ALL-HEADS': (every, []), 'ALL-FFN': ([], list(range(1, 13))),
            'ALL-HEADS+ALL-FFN': (every, list(range(1, 13)))}[tid]


membership = all(sorted(h for h in r['head_ids'].split(';') if h) == sorted(members_from_id(r['target_id'])[0])
                 and [int(x) for x in r['ffn_layers'].split(';') if x] == members_from_id(r['target_id'])[1] for _, r in targets.iterrows())
sizes = targets.family.value_counts().to_dict()
check('targets: 161 unique IDs, exact head / FFN membership implied by each ID, family sizes 48/48/12x5/1x5',
      len(IDS) == 161 == len(set(IDS)) and membership and sorted(sizes.values()) == [1] * 5 + [12] * 5 + [48] * 2
      and targets.n_replaced_values_per_trial.astype(int).tolist() == [6400 * len(members_from_id(t)[0]) + 51200 * len(members_from_id(t)[1]) for t in IDS])
check('head column holds only blanks or 1-4 (no pandas method repr)', set(targets['head']) <= {'', '1', '2', '3', '4'})


# ---- ablation (zero, mean) --------------------------------------------------------------------------------------------
def ablation(method):
    print(f'\n== {method} ablation')
    S = pd.read_csv(R / method / 'summary.csv')
    with np.load(R / method / 'logits.npz') as f:
        L32, tids, clean32, trial_ids = f['logits'], f['target_ids'].tolist(), f['clean'], f['trial_ids'].tolist()
    check(f'{method}: 161 targets in manifest order, logits [161, {N}, 4] finite, trial order, clean = baseline',
          tids == IDS and S.target_id.tolist() == IDS and S.logits_row.tolist() == list(range(161)) and L32.shape == (161, N, 4)
          and np.isfinite(L32).all() and trial_ids == manifest.trial_id.tolist() and np.array_equal(clean32, CLEAN32)
          and set(S['head'].dropna().astype(int)) <= {1, 2, 3, 4})
    L, C = L32.astype(np.float64), CLEAN32.astype(np.float64)
    P, pc = L.argmax(-1), C.argmax(-1)
    rec = np.stack([(P[:, Y == c] == c).mean(axis=1) for c in range(4)], axis=1)                         # [161, 4]
    rec_c = np.array([(pc[Y == c] == c).mean() for c in range(4)])
    srec = np.stack([np.stack([(P[:, MASKS[s] & (Y == c)] == c).mean(axis=1) for c in range(4)], axis=1) for s in range(len(SUBJECTS))], axis=1)
    srec_c = np.array([[(pc[MASKS[s] & (Y == c)] == c).mean() for c in range(4)] for s in range(len(SUBJECTS))])
    sba, sba_c = np.where(ELIG, srec.mean(-1), np.nan), np.where(ELIG, srec_c.mean(-1), np.nan)
    mg, mg_c = true_margin(L, Y), true_margin(C, Y)
    vec = {'ba': 100 * (sba_c - sba), 'margin': (mg_c - mg) @ W.T, 'abs_margin': np.abs(mg_c - mg) @ W.T}                 # [161, S]
    for c, name in enumerate(CLASSES):
        vec[f'recall_{name}'] = 100 * (srec_c[:, c] - srec[:, :, c])
    cols = {'clean_ba_pooled_frac': np.full(161, rec_c.mean()), 'ablated_ba_pooled_frac': rec.mean(1), 'ba_loss_pooled_pp': 100 * (rec_c.mean() - rec.mean(1)),
            'clean_ba_subject_mean_frac': np.full(161, np.nanmean(sba_c)), 'ablated_ba_subject_mean_frac': np.nanmean(sba, axis=1),
            'clean_margin_trial_mean_logit': np.full(161, mg_c.mean()), 'ablated_margin_trial_mean_logit': mg.mean(1),
            'margin_drop_trial_mean_logit': (mg_c - mg).mean(1), 'abs_margin_change_trial_mean_logit': np.abs(mg_c - mg).mean(1)}
    for key, stem, unit in [('ba', 'ba_loss', 'pp'), ('margin', 'margin_drop', 'logit'), ('abs_margin', 'abs_margin_change', 'logit')] + [
            (f'recall_{c}', f'recall_loss_{c}', 'pp') for c in CLASSES]:
        v = vec[key].T
        keep = ~np.isnan(v).any(axis=1)
        lo, hi = boot_ci(v)
        name = f'{stem}_subject_mean_{unit}'
        cols.update({name: v[keep].mean(0), f'{stem}_ci_low_{unit}': lo, f'{stem}_ci_high_{unit}': hi})
    for c, name in enumerate(CLASSES):
        cols.update({f'clean_recall_{name}_frac': np.full(161, rec_c[c]), f'ablated_recall_{name}_frac': rec[:, c],
                     f'recall_loss_{name}_pooled_pp': 100 * (rec_c[c] - rec[:, c])})
    p, q = np.full(161, np.nan), np.full(161, np.nan)
    for family in dict.fromkeys(targets.test_family):
        ks = np.flatnonzero(targets.test_family == family)
        p[ks] = sign_flip(vec['ba'][ks].T[ELIG])
        q[ks] = bh(p[ks])
    cols.update(p_sign_flip=p, q_bh=q, test_family_size=targets.test_family.map(targets.test_family.value_counts()).to_numpy())
    changed, ok_c, ok = P != pc, pc == Y, P == Y
    cols.update(n_pred_changed=changed.sum(1), n_correct_to_wrong=(ok_c & ~ok).sum(1), n_wrong_to_correct=(~ok_c & ok).sum(1),
                n_wrong_to_other_wrong=(~ok_c & ~ok & changed).sum(1),
                clean_f1_weighted=np.full(161, f1_score(Y, pc, average='weighted')), ablated_f1_weighted=[f1_score(Y, p_, average='weighted') for p_ in P],
                clean_kappa=np.full(161, cohen_kappa_score(Y, pc)), ablated_kappa=[cohen_kappa_score(Y, p_) for p_ in P])
    cols.update(f1_weighted_loss_pp=100 * (cols['clean_f1_weighted'] - np.array(cols['ablated_f1_weighted'])),
                kappa_loss=cols['clean_kappa'] - np.array(cols['ablated_kappa']))
    compare_table(f'{method}/summary.csv', S, cols)

    E = pd.read_csv(R / method / 'subject_effects.csv')
    check(f'{method}: subject_effects.csv rows = 161 targets x {len(SUBJECTS)} subjects in order',
          E.target_id.tolist() == [t for t in IDS for _ in SUBJECTS] and E.subject_id.tolist() == SUBJECTS * 161)
    compare_table(f'{method}/subject_effects.csv', E, {'ba_loss_pp': vec['ba'].ravel(), 'margin_drop_logit': vec['margin'].ravel(),
                  'abs_margin_change_logit': vec['abs_margin'].ravel(), 'ablated_ba_frac': sba.ravel(),
                  **{f'recall_loss_{c}_pp': vec[f'recall_{c}'].ravel() for c in CLASSES},
                  'n_pred_changed': (changed[:, None, :] & MASKS[None]).sum(-1).ravel(),
                  'n_correct_to_wrong': ((ok_c & ~ok)[:, None, :] & MASKS[None]).sum(-1).ravel()})
    CM = pd.read_csv(R / method / 'confusion_matrices.csv')
    counts = [np.bincount(Y * 4 + pc, minlength=16)] + [np.bincount(Y * 4 + p_, minlength=16) for p_ in P]
    check(f'{method}: confusion_matrices.csv = clean + 161 targets', CM.target_id.tolist() == [k for k in ['clean'] + IDS for _ in range(16)])
    compare(f'{method}/confusion_matrices.csv', 'count', CM['count'], np.concatenate(counts))

    NA = pd.read_csv(R / method / 'nonadditivity.csv', keep_default_na=False, na_values=[''])
    idx = {t: k for k, t in enumerate(IDS)}
    heads_of = {t: members_from_id(t)[0] for t in IDS}
    rule = {'group_minus_sum_of_heads': lambda o: heads_of[o], 'network_minus_sum_of_heads': lambda o: heads_of[o],
            'all_heads_minus_branches': lambda o: [o.replace('ST-ALL', 'S-ALL'), o.replace('ST-ALL', 'T-ALL')],
            'joint_minus_heads_and_ffn': lambda o: [o.replace('+FFN', ''), o[:4] + 'FFN'],
            'network_heads_minus_branches': lambda o: ['ALL-S-HEADS', 'ALL-T-HEADS'],
            'network_ffn_minus_sum_of_ffns': lambda o: [f'L{l:02d}-FFN' for l in range(1, 13)],
            'network_joint_minus_heads_and_ffn': lambda o: ['ALL-HEADS', 'ALL-FFN']}
    parts = [r['components'].split(';') for _, r in NA.iterrows()]
    check(f'{method}: nonadditivity.csv: 66 contrasts, components follow the declared rule',
          len(NA) == 66 and all(p_ == rule[r['contrast_type']](r['observed_target']) for p_, (_, r) in zip(parts, NA.iterrows())))
    obs = [idx[o] for o in NA.observed_target]
    loss_pooled, mdrop = 100 * (rec_c.mean() - rec.mean(1)), (mg_c - mg).mean(1)
    j_ba = np.array([vec['ba'][o] - sum(vec['ba'][idx[c]] for c in p_) for o, p_ in zip(obs, parts)]).T
    j_m = np.array([vec['margin'][o] - sum(vec['margin'][idx[c]] for c in p_) for o, p_ in zip(obs, parts)]).T
    lo_b, hi_b = boot_ci(j_ba)
    lo_m, hi_m = boot_ci(j_m)
    compare_table(f'{method}/nonadditivity.csv', NA, {
        'observed_ba_loss_pooled_pp': loss_pooled[obs], 'sum_of_parts_ba_loss_pooled_pp': [sum(loss_pooled[idx[c]] for c in p_) for p_ in parts],
        'nonadditivity_ba_pooled_pp': [loss_pooled[o] - sum(loss_pooled[idx[c]] for c in p_) for o, p_ in zip(obs, parts)],
        'nonadditivity_ba_subject_mean_pp': np.nanmean(j_ba, axis=0), 'nonadditivity_ba_ci_low_pp': lo_b, 'nonadditivity_ba_ci_high_pp': hi_b,
        'nonadditivity_margin_trial_mean_logit': [mdrop[o] - sum(mdrop[idx[c]] for c in p_) for o, p_ in zip(obs, parts)],
        'nonadditivity_margin_subject_mean_logit': j_m.mean(0), 'nonadditivity_margin_ci_low_logit': lo_m, 'nonadditivity_margin_ci_high_logit': hi_m})
    verify_contrasts(f'{method}/paired_contrasts.csv', pd.read_csv(R / method / 'paired_contrasts.csv'),
                     {t: {'pp': vec['ba'][k], 'logit': vec['margin'][k]} for k, t in enumerate(IDS)}, test_unit='pp', mask=ELIG)
    return {t: {'pp': vec['ba'][k], 'logit': vec['margin'][k]} for k, t in enumerate(IDS)}, L32


def verify_contrasts(name, C, vectors, test_unit, mask=None, metric_units=None):
    """Rows: left - right of per-subject vectors (selected by unit, or by metric for tracing); primary rows also p and q."""
    pick = (lambda r: r['unit']) if metric_units is None else (lambda r: metric_units[r['metric']])
    diff, left_m, right_m, lo, hi = [], [], [], [], []
    for _, r in C.iterrows():
        a, b = vectors[r['left']][pick(r)], vectors[r['right']][pick(r)]
        d = a - b
        keep = ~np.isnan(d)
        diff.append(d[keep].mean())
        left_m.append(a[keep].mean())
        right_m.append(b[keep].mean())
        ci = boot_ci(d[:, None])
        lo.append(ci[0][0])
        hi.append(ci[1][0])
    compare_table(name, C, {'difference_subject_mean': diff, 'left_subject_mean': left_m, 'right_subject_mean': right_m, 'ci_low': lo, 'ci_high': hi})
    primary = C[C.role == 'primary']
    groups = [primary] if 'alpha' not in C else [g for _, g in primary.groupby('alpha', sort=False)]
    for g in groups:
        d = np.column_stack([vectors[r['left']][pick(r)] - vectors[r['right']][pick(r)] for _, r in g.iterrows()])
        p = sign_flip(d if mask is None else d[mask])
        compare(name, 'p_sign_flip (primary)', g.p_sign_flip, p)
        compare(name, 'q_bh_two_primary', g.q_bh_two_primary, bh(p))
    check(f'{name}: primary contrasts are all FFNs vs all heads and L01 FFN vs L01 heads, tested on {test_unit}',
          sorted(set(primary.contrast_id)) == ['ALL-FFN - ALL-HEADS', 'L01-FFN - L01-ST-ALL'] and (primary.unit == test_unit).all())


zero_vec, ZERO_L = ablation('zero')
mean_vec, MEAN_L = ablation('mean')

print('\n== zero versus mean')
ZM = pd.read_csv(R / 'mean' / 'zero_vs_mean.csv')
check('zero_vs_mean.csv: 161 targets x 2 metrics', len(ZM) == 322 and ZM.target_id.tolist() == [t for t in IDS for _ in range(2)])
diff, lo, hi = [], [], []
for _, r in ZM.iterrows():
    d = zero_vec[r['target_id']][r['unit']] - mean_vec[r['target_id']][r['unit']]
    keep = ~np.isnan(d)
    ci = boot_ci(d[:, None])
    diff.append(d[keep].mean())
    lo.append(ci[0][0])
    hi.append(ci[1][0])
compare_table('mean/zero_vs_mean.csv', ZM, {'difference_subject_mean': diff, 'ci_low': lo, 'ci_high': hi})
EQ = pd.read_csv(R / 'mean' / 'equal_size_attention_vs_ffn.csv')
check('equal_size_attention_vs_ffn.csv: 2 methods x 13 pairs x 2 metrics, equal value counts',
      len(EQ) == 52 and all(members_from_id(a)[1] and len(members_from_id(b)[0]) * 6400 == len(members_from_id(a)[1]) * 51200 for a, b in zip(EQ.left, EQ.right)))
diff = [np.nanmean((zero_vec if r['method'] == 'zero' else mean_vec)[r['left']][r['unit']] - (zero_vec if r['method'] == 'zero' else mean_vec)[r['right']][r['unit']])
        for _, r in EQ.iterrows()]
compare('mean/equal_size_attention_vs_ffn.csv', 'difference_subject_mean', EQ.difference_subject_mean, diff)

# ---- causal tracing -----------------------------------------------------------------------------------------------------
print('\n== causal tracing')
T = pd.read_csv(R / 'tracing' / 'summary.csv', keep_default_na=False, na_values=[''])
cond = pd.read_csv(R / 'tracing' / 'conditions.csv', keep_default_na=False, na_values=[''])
with np.load(R / 'tracing' / 'restored_logits.npz') as f:
    RL32, r_ids, r_alphas, r_trials = f['logits'], f['target_ids'].tolist(), f['alphas'].tolist(), f['trial_ids'].tolist()
with np.load(R / 'tracing' / 'corrupted_logits.npz') as f:
    XL32, x_alphas, k_saved = f['logits'], f['alphas'].tolist(), f['fixed_competitor']
ROWS = [(a, t) for a in (3.0, 5.0) for t in IDS + CONTROLS]
check(f'tracing: 348 restorations = (alpha 3, 5) x (161 targets + 13 controls) in order; [348, 3, {N}, 4] and [2, 3, {N}, 4] finite',
      list(zip(r_alphas, r_ids)) == ROWS == list(zip(T.alpha, T.target_id)) == list(zip(cond.alpha, cond.target_id))
      and T.restored_row.tolist() == list(range(348)) and RL32.shape == (348, 3, N, 4) and XL32.shape == (2, 3, N, 4)
      and x_alphas == [3.0, 5.0] and np.isfinite(RL32).all() and np.isfinite(XL32).all() and r_trials == manifest.trial_id.tolist()
      and (cond.is_control == cond.target_id.isin(CONTROLS)).all())
C64, X, Rz = CLEAN32.astype(np.float64), XL32.astype(np.float64), RL32.astype(np.float64)
K = np.where(np.eye(4, dtype=bool)[Y], -np.inf, C64).argmax(1)
check('tracing: fixed competitor = strongest incorrect clean class', np.array_equal(K, k_saved))
A = np.array([0 if a == 3.0 else 1 for a, _ in ROWS])
fc, fx, fr = fixed_margin(C64, Y, K), fixed_margin(X, Y, K), fixed_margin(Rz, Y, K)
dc, dx, dr = true_margin(C64, Y), true_margin(X, Y), true_margin(Rz, Y)
te_s, dte_s = (fc - fx).mean(1) @ W.T, (dc - dx).mean(1) @ W.T                   # [2, S]
ie_s, die_s = (fr - fx[A]).mean(1) @ W.T, (dr - dx[A]).mean(1) @ W.T             # [348, S]
abs_s = np.abs(fr - fx[A]).mean(1) @ W.T
prob_s = 100 * (true_prob(Rz, Y) - true_prob(X, Y)[A]).mean(1) @ W.T
te, dte, ie, die = te_s.mean(1), dte_s.mean(1), ie_s.mean(1), die_s.mean(1)


def per_draw(Z):
    """Pooled BA, recalls, subject BA (eligible subjects), weighted F1 and kappa of every [N, 4] slice; averaged over draws."""
    pred = Z.argmax(-1)
    rec = np.stack([(pred[..., Y == c] == c).mean(-1) for c in range(4)], -1)
    srec = np.stack([np.stack([(pred[..., MASKS[s] & (Y == c)] == c).mean(-1) for c in range(4)], -1) for s in range(len(SUBJECTS))], -2)
    sba = np.where(ELIG, srec.mean(-1), np.nan)
    f1 = np.vectorize(lambda i, j: f1_score(Y, pred[i, j], average='weighted'))(*np.indices(pred.shape[:2]))
    kappa = np.vectorize(lambda i, j: cohen_kappa_score(Y, pred[i, j]))(*np.indices(pred.shape[:2]))
    return rec.mean(-1).mean(1), rec.mean(1), sba.mean(1), f1.mean(1), kappa.mean(1)


ba_x, rec_x, sba_x, f1_x, k_x = per_draw(X)
ba_r, rec_r, sba_r, f1_r, k_r = per_draw(Rz)
pc = C64.argmax(-1)
rec_c = np.array([(pc[Y == c] == c).mean() for c in range(4)])
ba_rec_s = 100 * (sba_r - sba_x[A])
p, q = np.full(348, np.nan), np.full(348, np.nan)
fam = cond.test_family.fillna('').to_numpy()
for a in (0, 1):
    for family in dict.fromkeys(targets.test_family):
        ks = np.flatnonzero((A == a) & (fam == family))
        p[ks] = sign_flip(ie_s[ks].T)
        q[ks] = bh(p[ks])
cols = {'te_fixed_subject_mean_logit': te[A], 'ie_fixed_subject_mean_logit': ie, 'ie_fixed_trial_mean_logit': (fr - fx[A]).mean(1).mean(1),
        'te_dynamic_subject_mean_logit': dte[A], 'ie_dynamic_subject_mean_logit': die, 'abs_fixed_margin_change_subject_mean_logit': abs_s.mean(1),
        'prob_recovery_subject_mean_pp': prob_s.mean(1), 'p_sign_flip': p, 'q_bh': q,
        'recovery_fixed_pct': np.where(te[A] >= MIN_TE, 100 * ie / te[A], np.nan), 'recovery_dynamic_pct': np.where(dte[A] >= MIN_TE, 100 * die / dte[A], np.nan),
        'clean_ba_pooled_frac': np.full(348, rec_c.mean()), 'corrupted_ba_pooled_frac': ba_x[A], 'restored_ba_pooled_frac': ba_r,
        'ba_corruption_loss_pooled_pp': 100 * (rec_c.mean() - ba_x[A]), 'ba_recovery_pooled_pp': 100 * (ba_r - ba_x[A]),
        'corrupted_ba_subject_mean_frac': np.nanmean(sba_x, axis=1)[A], 'restored_ba_subject_mean_frac': np.nanmean(sba_r, axis=1),
        'ba_recovery_subject_mean_pp': np.nanmean(ba_rec_s, axis=1), 'corrupted_f1_weighted': f1_x[A], 'restored_f1_weighted': f1_r,
        'corrupted_kappa': k_x[A], 'restored_kappa': k_r}
for name, v in (('te_fixed', te_s), ('ie_fixed', ie_s), ('ie_dynamic', die_s), ('abs_fixed_margin_change', abs_s), ('prob_recovery', prob_s), ('ba_recovery', ba_rec_s)):
    unit = 'pp' if name in ('prob_recovery', 'ba_recovery') else 'logit'
    lo, hi = boot_ci(v.T)
    cols.update({f'{name}_ci_low_{unit}': lo[A] if name == 'te_fixed' else lo, f'{name}_ci_high_{unit}': hi[A] if name == 'te_fixed' else hi})
for c, name in enumerate(CLASSES):
    cols.update({f'corrupted_recall_{name}_frac': rec_x[A, c], f'restored_recall_{name}_frac': rec_r[:, c],
                 f'recall_recovery_{name}_pp': 100 * (rec_r[:, c] - rec_x[A, c])})
px, pr = X.argmax(-1), Rz.argmax(-1)
cases = (pc == Y) & (px != Y)
n_cases = cases[A].sum((1, 2))
cols.update(n_pred_changed=(pr != px[A]).sum((1, 2)), n_wrong_to_correct=((px[A] != Y) & (pr == Y)).sum((1, 2)),
            n_correct_to_wrong=((px[A] == Y) & (pr != Y)).sum((1, 2)), n_clean_correct_corrupted_wrong=n_cases,
            correct_restoration_rate=np.where(n_cases > 0, ((pr == Y) & cases[A]).sum((1, 2)) / np.maximum(n_cases, 1), np.nan))
compare_table('tracing/summary.csv', T, cols)
check('tracing: controls are never tested; every target row has p and q', T.p_sign_flip[T.is_control].isna().all() and T.p_sign_flip[~T.is_control].notna().all())

E = pd.read_csv(R / 'tracing' / 'subject_effects.csv')
compare_table('tracing/subject_effects.csv', E, {'ie_fixed_logit': ie_s.ravel(), 'te_fixed_logit': te_s[A].ravel(), 'ie_dynamic_logit': die_s.ravel(),
              'prob_recovery_pp': prob_s.ravel(), 'ba_recovery_pp': ba_rec_s.ravel()})
CR = pd.read_csv(R / 'tracing' / 'class_recovery.csv', keep_default_na=False, na_values=[''])
ie_cls, te_cls, lo_cls, hi_cls = [], [], [], []
for c in range(4):
    Wc = (MASKS & (Y == c)) / (MASKS & (Y == c)).sum(1, keepdims=True)
    iec, tec = (fr - fx[A]).mean(1) @ Wc.T, (fc - fx).mean(1) @ Wc.T
    lo, hi = boot_ci(iec.T)
    ie_cls.append(iec.mean(1))
    te_cls.append(tec.mean(1)[A])
    lo_cls.append(lo)
    hi_cls.append(hi)
order = lambda parts: np.stack(parts).ravel()                                     # class-major, as saved
compare_table('tracing/class_recovery.csv', CR, {'ie_fixed_subject_mean_logit': order(ie_cls), 'te_fixed_subject_mean_logit': order(te_cls),
              'ie_fixed_ci_low_logit': order(lo_cls), 'ie_fixed_ci_high_logit': order(hi_cls),
              'recovery_fixed_pct': np.where(order(te_cls) >= MIN_TE, 100 * order(ie_cls) / order(te_cls), np.nan)})
CO = pd.read_csv(R / 'tracing' / 'sensitivity_correct_only.csv', keep_default_na=False, na_values=[''])
Wcc = (MASKS & (pc == Y)) / (MASKS & (pc == Y)).sum(1, keepdims=True)
iecc, tecc = (fr - fx[A]).mean(1) @ Wcc.T, (fc - fx).mean(1) @ Wcc.T
lo, hi = boot_ci(iecc.T)
compare_table('tracing/sensitivity_correct_only.csv', CO, {'ie_fixed_subject_mean_logit': iecc.mean(1), 'te_fixed_subject_mean_logit': tecc.mean(1)[A],
              'ie_fixed_ci_low_logit': lo, 'ie_fixed_ci_high_logit': hi})
CT = pd.read_csv(R / 'tracing' / 'controls.csv')
ctrl = [k for k, (_, t) in enumerate(ROWS) if t in CONTROLS]
compare_table('tracing/controls.csv', CT, {'ie_fixed_subject_mean_logit': ie[ctrl], 'max_abs_logit_diff_vs_clean': [np.abs(RL32[k] - CLEAN32).max() for k in ctrl]})
check('tracing: 26 control restorations recover the clean logits (FP32 tolerance) and IE = TE',
      len(CT) == 26 and max(np.abs(RL32[k] - CLEAN32).max() for k in ctrl) < 1e-4 and np.allclose(ie[ctrl], te[A[ctrl]], atol=1e-4, rtol=0))
tvec = {}
for k, (a, t) in enumerate(ROWS):
    tvec.setdefault(a, {})[t] = {'ie': ie_s[k], 'die': die_s[k], 'ba': ba_rec_s[k]}
PCT = pd.read_csv(R / 'tracing' / 'paired_contrasts.csv')
units = {'fixed-margin recovery IE, subject mean': 'ie', 'dynamic-margin recovery, subject mean': 'die', 'BA recovery, subject mean': 'ba'}
for a in (3.0, 5.0):
    verify_contrasts(f'tracing/paired_contrasts.csv (alpha {a:g})', PCT[PCT.alpha == a].reset_index(drop=True), tvec[a], test_unit='logit',
                     metric_units=units)

# ---- consolidated files --------------------------------------------------------------------------------------------------
print('\n== consolidated files')
AC = pd.read_csv(R / 'all_conditions.csv', keep_default_na=False, na_values=[''])
ZS, MS = pd.read_csv(R / 'zero' / 'summary.csv'), pd.read_csv(R / 'mean' / 'summary.csv')
keys = ([f'zero/{t}' for t in IDS] + [f'mean/{t}' for t in IDS] + [f'tracing/alpha{a:g}/{t}' for a, t in ROWS])
check('all_conditions.csv: 670 unique keys in order (161 zero, 161 mean, 174 + 174 tracing)', AC.key.tolist() == keys and AC.key.is_unique)
compare('all_conditions.csv', 'ba_loss_subject_mean_pp', AC.ba_loss_subject_mean_pp[:322], np.concatenate([ZS.ba_loss_subject_mean_pp, MS.ba_loss_subject_mean_pp]))
compare('all_conditions.csv', 'ie_fixed_subject_mean_logit', AC.ie_fixed_subject_mean_logit[322:], ie)
compare('all_conditions.csv', 'q_bh', AC.q_bh, np.concatenate([ZS.q_bh, MS.q_bh, q]))
compare('all_conditions.csv', 'intervened_ba_pooled_frac', AC.intervened_ba_pooled_frac, np.concatenate([ZS.ablated_ba_pooled_frac, MS.ablated_ba_pooled_frac, ba_r]))
check('all_conditions.csv: logits rows point to the right arrays', AC.logits_row.tolist() == list(range(161)) * 2 + list(range(348)))
COV = pd.read_csv(R / 'coverage.csv')
tot = COV[COV.family == 'total']
check('coverage.csv: 161 / 161 / 174 / 174 completed, nothing failed or missing',
      tot.completed.tolist() == [161, 161, 174, 174] == tot.expected.tolist() and (COV.failed == 0).all() and (COV.missing == 0).all()
      and np.isfinite(ZERO_L).all() and np.isfinite(MEAN_L).all() and np.isfinite(RL32).all())

ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(R / 'results_master.xlsx') as z:
    names = [s.get('name') for s in ElementTree.fromstring(z.read('xl/workbook.xml')).find('m:sheets', ns)]
    sheets = {}
    for i, name in enumerate(names):
        rows = ElementTree.fromstring(z.read(f'xl/worksheets/sheet{i + 1}.xml')).find('m:sheetData', ns)
        table = []
        for row in rows:
            cells = {}
            for c in row:
                col = re.match(r'[A-Z]+', c.get('r'))[0]
                v = c.find('m:v', ns)
                t = c.find('m:is/m:t', ns)
                cells[col] = v.text if v is not None else (t.text if t is not None else '')
            table.append(cells)
        sheets[name] = table
expected_sheets = {'Zero': ZS, 'Mean': MS, 'Tracing 3': T[T.alpha == 3.0], 'Tracing 5': T[T.alpha == 5.0], 'Coverage': COV}
check('results_master.xlsx: tabs Zero, Mean, Tracing 3, Tracing 5, Coverage with one row per table row',
      names == list(expected_sheets) and all(len(sheets[n]) == len(df) + 1 for n, df in expected_sheets.items()))


def letters(i):
    s = ''
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


for name, df, column in (('Zero', ZS, 'ba_loss_subject_mean_pp'), ('Mean', MS, 'ba_loss_subject_mean_pp'),
                         ('Tracing 3', T[T.alpha == 3.0], 'ie_fixed_subject_mean_logit'), ('Tracing 5', T[T.alpha == 5.0], 'ie_fixed_subject_mean_logit')):
    col = letters(list(df.columns).index(column))
    check(f'results_master.xlsx [{name}]: header of column {col} is {column}', sheets[name][0].get(col) == column)
    compare(f'results_master.xlsx [{name}]', column, [float(r.get(col, 'nan') or 'nan') for r in sheets[name][1:]], df[column])

# ---- overlap with the archived notebooks 04-07 -----------------------------------------------------------------------------
if ARCHIVE is not None and (ARCHIVE / 'head_ablation').is_dir() and SPLIT == 'val':      # the archived runs are validation runs
    print('\n== overlap with archived notebooks 04-07 (recomputed from their saved logits)')
    old07 = np.load(ARCHIVE / 'final_diagnostics' / 'seed_3407' / 'epoch32' / 'validation' / 'logits.npz')
    old07 = dict(zip(old07['condition_ids'].tolist(), old07['logits']))
    for method, L32 in (('zero', ZERO_L), ('mean', MEAN_L)):
        AR = pd.read_csv(R / method / 'archived_comparison.csv')
        diffs, preds = [], []
        for _, r in AR.iterrows():
            new = L32[IDS.index(r['target_id'])]
            if r['source'] == 'notebook 07':
                old = old07[f'A-{method}-{r["target_id"]}']
            else:
                folder = 'head_ablation' if r['source'] == 'notebook 04' else 'group_ablation'
                df = pd.read_csv(ARCHIVE / folder / 'seed_3407' / 'validation' / 'trial_logits' / method / f'{r["target_id"]}.csv.gz')
                assert df.trial_id.tolist() == manifest.trial_id.tolist()
                old = df[[f'logit_{c}' for c in CLASSES]].to_numpy(np.float64).astype(np.float32)
            diffs.append(np.abs(new.astype(np.float64) - old.astype(np.float64)).max())
            preds.append(int((new.argmax(1) != old.argmax(1)).sum()))
        compare(f'{method}/archived_comparison.csv', 'logits_max_abs_diff', AR.logits_max_abs_diff, diffs)
        compare(f'{method}/archived_comparison.csv', 'n_prediction_differences', AR.n_prediction_differences, preds)
        check(f'{method}: archived overlap covers 96 heads (04), 36 groups (05), 16 FFN / network targets (07); max |logit diff| {max(diffs):.1e}',
              AR.source.value_counts().to_dict() == {'notebook 04': 96, 'notebook 05': 36, 'notebook 07': 16} and max(diffs) < 1e-3)
    TA = pd.read_csv(R / 'tracing' / 'archived_comparison.csv')
    with np.load(ARCHIVE / 'causal_tracing' / 'seed_3407' / 'validation' / 'restored_logits.npz') as f:
        old_rest = f['logits']
    diffs = [np.abs(RL32[int(r['restored_row'])].astype(np.float64) - old_rest[int(r['archived_row'])]).max() for _, r in TA.iterrows()]
    compare('tracing/archived_comparison.csv', 'logits_max_abs_diff', TA.logits_max_abs_diff, diffs)
    check(f'tracing: all {len(TA)} notebook-06 restorations reproduced bit for bit', len(TA) == 197 and max(diffs) == 0.0)
else:
    print('\n(archive not given: overlap with notebooks 04-07 not re-checked)')

# ---- verdict ---------------------------------------------------------------------------------------------------------
dev = pd.DataFrame(DEVIATIONS, columns=['table', 'quantity', 'n_values', 'max_abs_deviation'])
bad = dev[~(dev.max_abs_deviation < TOL)]
print(f'\n{len(dev)} recomputed quantities ({int(dev.n_values.sum()):,} values); largest deviations:')
print(dev.sort_values('max_abs_deviation', ascending=False).head(15).to_string(index=False))
if len(bad):
    print('\nQuantities above tolerance:\n' + bad.to_string(index=False))
ok = not FAILED and bad.empty
print(f'\n{"VERIFIED" if ok else "NOT VERIFIED"}: {len(dev)} quantities, worst deviation {dev.max_abs_deviation.max():.2e} (tolerance {TOL:g}); '
      f'structural checks failed: {len(FAILED)}')
sys.exit(0 if ok else 1)
