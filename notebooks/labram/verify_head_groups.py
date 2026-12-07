"""Independent check of the LaBraM-Base head-group supplement (notebook 06), in a fresh process with separate code.

Every saved table is recomputed from the saved logits with the numpy / scikit-learn code below (activation patching with
verify_patching.py's verify_family) and compared; the targets, the reuse of the completed studies' data (bit-identical corrupted
runs and control restorations, identical pairs), the coverage and the unchanged completed-study files are checked. Writes
verification.txt and the 'verification' section of run_config.json. No model, GPU or EEG data needed. Run from the repository
root (conda env `ml`):

    python notebooks/labram/verify_head_groups.py                  # validation
    python notebooks/labram/verify_head_groups.py --split test     # held-out test run
"""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'notebooks' / 'final_reproduction'))
import verify_patching as VP                    # Report, exact_sign_flip (meet in the middle), bh, weights, sha, verify_family

RESULTS = ROOT / 'LaBraM-MI' / 'results'
SPLIT_DIR = VP.SPLIT_DIR                       # 'validation', or 'test' with --split test (read by verify_patching.py)
SUP = RESULTS / 'head_group_supplement' / 'seed_3407' / SPLIT_DIR
STUDY = RESULTS / 'final_three_methods' / 'seed_3407' / SPLIT_DIR
PATCH = RESULTS / 'activation_patching' / 'seed_3407' / SPLIT_DIR
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
CONTROLS = ['EMB'] + [f'L{l:02d}-STATE' for l in range(1, 13)]
FAMILY, SEED, N_BOOT, MIN_TE, TOL = 'supplement_head_groups', 3407, 10_000, 0.1, 1e-9
REP, DEV = VP.Report(), []


def compare(table, column, saved, mine):
    a, b = np.asarray(saved, dtype=float).ravel(), np.asarray(mine, dtype=float).ravel()
    same = a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
    DEV.append((table, column, a.size, float(np.max(np.abs(a - b)[~np.isnan(a)], initial=0.0)) if same else np.inf))


def compare_table(table, frame, columns):
    for column, values in columns.items():
        compare(table, column, frame[column], values)
    worst = max(d[3] for d in DEV if d[0] == table)
    REP.check(f'{table}: {sum(d[0] == table for d in DEV)} quantities recomputed', worst <= TOL, f'max abs deviation {worst:.1e}')


def boot_ci(v):
    """95% percentile CI of the mean over rows (subjects) per column: 10,000 resamples of the rows, numpy default_rng(3407)."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v).any(axis=1)]
    idx = np.random.default_rng(SEED).integers(0, len(v), size=(N_BOOT, len(v)))
    means = v[idx].mean(axis=1)
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def true_margin(z, y):
    return z[..., np.arange(len(y)), y] - np.where(np.eye(4, dtype=bool)[y], -np.inf, z).max(axis=-1)


def fixed_margin(z, y, k):
    rows = np.arange(len(y))
    return z[..., rows, y] - z[..., rows, k]


def true_prob(z, y):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True))[..., np.arange(len(y)), y]


def members(tid):
    """Heads implied by a supplement target ID: Lxx-HEADS-A = heads 1-5 of block xx, -B = heads 6-10; ALL-HEADS-A/B = all 12 blocks."""
    m = re.fullmatch(r'L(\d\d)-HEADS-([AB])', tid)
    layers = [int(m[1])] if m else range(1, 13)
    return [f'L{l:02d}-H{h:02d}' for l in layers for h in (range(1, 6) if tid.endswith('A') else range(6, 11))]


# ---- data and targets -----------------------------------------------------------------------------------------------------
print(f'Independent recomputation of {SUP.relative_to(ROOT)}\n')
config = json.loads((SUP / 'run_config.json').read_text())
manifest = pd.read_csv(STUDY / 'baseline' / 'trial_manifest.csv')
with np.load(STUDY / 'baseline' / 'clean_logits.npz') as f:
    CLEAN32 = f['logits']
Y, SUBJ = manifest.label_id.to_numpy(), manifest.subject_id.to_numpy()
N, SUBJECTS = len(Y), sorted(set(SUBJ))
MASKS = np.array([SUBJ == s for s in SUBJECTS])
W = MASKS / MASKS.sum(axis=1, keepdims=True)                     # subject-mean weights [S, N]
ELIG = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(4)) for s in SUBJECTS])
checks = json.loads((SUP / 'checks.json').read_text())
REP.check('notebook 06: every check recorded so far passed', checks['all_passed'] and checks['n_checks'] > 0, f'{checks["n_checks"]} checks')

targets = pd.read_csv(SUP / 'targets.csv', dtype=str, keep_default_na=False)
IDS = targets.target_id.tolist()
heads = dict(zip(IDS, targets.head_ids.str.split(';')))
original = pd.read_csv(STUDY / 'targets.csv', dtype=str, keep_default_na=False).set_index('target_id')
wholes = {f'L{l:02d}-HEADS': (f'L{l:02d}-HEADS-A', f'L{l:02d}-HEADS-B') for l in range(1, 13)} | {'ALL-HEADS': ('ALL-HEADS-A', 'ALL-HEADS-B')}
REP.check('targets: the 26 IDs in order, heads implied by each ID, 25,700 / 308,400 values per trial, one separate test family',
          IDS == [f'L{l:02d}-HEADS-{g}' for g in 'AB' for l in range(1, 13)] + ['ALL-HEADS-A', 'ALL-HEADS-B']
          and all(heads[t] == members(t) for t in IDS) and set(targets.test_family) == {FAMILY} and set(targets.n_ffn) == {'0'}
          and targets.n_replaced_values_per_trial.astype(int).tolist() == [257 * 20 * len(members(t)) for t in IDS] and not set(IDS) & set(original.index))
REP.check("targets: A and B disjoint and together exactly the completed study's 10-head block targets and ALL-HEADS",
          all(not set(heads[a]) & set(heads[b]) and sorted(heads[a] + heads[b]) == sorted(original.loc[w, 'head_ids'].split(';')) for w, (a, b) in wholes.items()))


# ---- zero and mean ablation ------------------------------------------------------------------------------------------------
def ablation(method):
    print(f'\n== {method} ablation')
    S = pd.read_csv(SUP / method / 'summary.csv')
    with np.load(SUP / method / 'logits.npz') as f:
        L32, tids, clean32, trial_ids = f['logits'], f['target_ids'].tolist(), f['clean'], f['trial_ids'].tolist()
    n = len(IDS)
    REP.check(f'{method}: 26 targets in order, logits [26, {N}, 4] finite, trial order, clean = the completed baseline (bit for bit)',
              tids == IDS == S.target_id.tolist() and S.logits_row.tolist() == list(range(n)) and L32.shape == (n, N, 4)
              and bool(np.isfinite(L32).all()) and trial_ids == manifest.trial_id.tolist() and np.array_equal(clean32, CLEAN32))
    L, C = L32.astype(np.float64), CLEAN32.astype(np.float64)
    P, pc = L.argmax(-1), C.argmax(-1)
    rec = np.stack([(P[:, Y == c] == c).mean(axis=1) for c in range(4)], axis=1)                         # [26, 4]
    rec_c = np.array([(pc[Y == c] == c).mean() for c in range(4)])
    srec = np.stack([np.stack([(P[:, MASKS[s] & (Y == c)] == c).mean(axis=1) for c in range(4)], axis=1) for s in range(len(SUBJECTS))], axis=1)
    srec_c = np.array([[(pc[MASKS[s] & (Y == c)] == c).mean() for c in range(4)] for s in range(len(SUBJECTS))])
    sba, sba_c = np.where(ELIG, srec.mean(-1), np.nan), np.where(ELIG, srec_c.mean(-1), np.nan)
    mg, mg_c = true_margin(L, Y), true_margin(C, Y)
    vec = {'ba': 100 * (sba_c - sba), 'margin': (mg_c - mg) @ W.T, 'abs_margin': np.abs(mg_c - mg) @ W.T}          # [26, S]
    for c, name in enumerate(CLASSES):
        vec[f'recall_{name}'] = 100 * (srec_c[:, c] - srec[:, :, c])
    cols = {'clean_ba_pooled_frac': np.full(n, rec_c.mean()), 'ablated_ba_pooled_frac': rec.mean(1), 'ba_loss_pooled_pp': 100 * (rec_c.mean() - rec.mean(1)),
            'clean_ba_subject_mean_frac': np.full(n, np.nanmean(sba_c)), 'ablated_ba_subject_mean_frac': np.nanmean(sba, axis=1),
            'clean_margin_trial_mean_logit': np.full(n, mg_c.mean()), 'ablated_margin_trial_mean_logit': mg.mean(1),
            'margin_drop_trial_mean_logit': (mg_c - mg).mean(1), 'abs_margin_change_trial_mean_logit': np.abs(mg_c - mg).mean(1)}
    for key, stem, unit in [('ba', 'ba_loss', 'pp'), ('margin', 'margin_drop', 'logit'), ('abs_margin', 'abs_margin_change', 'logit')] + [
            (f'recall_{c}', f'recall_loss_{c}', 'pp') for c in CLASSES]:
        v = vec[key].T
        lo, hi = boot_ci(v)
        cols.update({f'{stem}_subject_mean_{unit}': v[~np.isnan(v).any(axis=1)].mean(0), f'{stem}_ci_low_{unit}': lo, f'{stem}_ci_high_{unit}': hi})
    for c, name in enumerate(CLASSES):
        cols.update({f'clean_recall_{name}_frac': np.full(n, rec_c[c]), f'ablated_recall_{name}_frac': rec[:, c],
                     f'recall_loss_{name}_pooled_pp': 100 * (rec_c[c] - rec[:, c])})
    p = VP.exact_sign_flip(vec['ba'].T[ELIG])                     # one family: the 26 supplement targets
    cols.update(p_sign_flip=p, q_bh=VP.bh(p), test_family_size=np.full(n, n))
    changed, ok_c, ok = P != pc, pc == Y, P == Y
    f1 = np.array([f1_score(Y, q, average='weighted') for q in P])
    kappa = np.array([cohen_kappa_score(Y, q) for q in P])
    cols.update(n_pred_changed=changed.sum(1), n_correct_to_wrong=(ok_c & ~ok).sum(1), n_wrong_to_correct=(~ok_c & ok).sum(1),
                n_wrong_to_other_wrong=(~ok_c & ~ok & changed).sum(1), ablated_f1_weighted=f1, ablated_kappa=kappa,
                f1_weighted_loss_pp=100 * (f1_score(Y, pc, average='weighted') - f1), kappa_loss=cohen_kappa_score(Y, pc) - kappa)
    note = 'exploratory' if SPLIT_DIR == 'validation' else 'held-out test'          # the p note of the split's study
    REP.check(f'{method}: summary rows carry the supplement test family and {note} p note', (S.test_family == FAMILY).all()
              and S.p_note.str.startswith(note).all())
    compare_table(f'{method}/summary.csv', S, cols)
    E = pd.read_csv(SUP / method / 'subject_effects.csv')
    REP.check(f'{method}: subject_effects.csv = 26 targets x {len(SUBJECTS)} subjects in order',
              E.target_id.tolist() == [t for t in IDS for _ in SUBJECTS] and E.subject_id.tolist() == SUBJECTS * n)
    compare_table(f'{method}/subject_effects.csv', E, {'ba_loss_pp': vec['ba'].ravel(), 'margin_drop_logit': vec['margin'].ravel(),
                  'abs_margin_change_logit': vec['abs_margin'].ravel(), 'ablated_ba_frac': sba.ravel(),
                  **{f'recall_loss_{c}_pp': vec[f'recall_{c}'].ravel() for c in CLASSES},
                  'n_pred_changed': (changed[:, None, :] & MASKS[None]).sum(-1).ravel(), 'n_correct_to_wrong': ((ok_c & ~ok)[:, None, :] & MASKS[None]).sum(-1).ravel()})
    CM = pd.read_csv(SUP / method / 'confusion_matrices.csv')
    REP.check(f'{method}: confusion_matrices.csv = clean + 26 targets', CM.target_id.tolist() == [k for k in ['clean'] + IDS for _ in range(16)])
    compare_table(f'{method}/confusion_matrices.csv', CM, {'count': np.concatenate([np.bincount(Y * 4 + q, minlength=16) for q in [pc, *P]])})
    return S


ZS, MS = ablation('zero'), ablation('mean')

# ---- causal tracing --------------------------------------------------------------------------------------------------------
print('\n== causal tracing')
T = pd.read_csv(SUP / 'tracing' / 'summary.csv', keep_default_na=False, na_values=[''])
cond = pd.read_csv(SUP / 'tracing' / 'conditions.csv', keep_default_na=False, na_values=[''])
with np.load(SUP / 'tracing' / 'restored_logits.npz') as f:
    RL32, r_ids, r_alphas, r_trials = f['logits'], f['target_ids'].tolist(), f['alphas'].tolist(), f['trial_ids'].tolist()
with np.load(SUP / 'tracing' / 'corrupted_logits.npz') as f:
    XL32, x_alphas, k_saved = f['logits'], f['alphas'].tolist(), f['fixed_competitor']
ROWS = [(a, t) for a in (3.0, 5.0) for t in IDS + CONTROLS]
NR = len(ROWS)
REP.check(f'tracing: 78 restorations = (alpha 3, 5) x (26 targets + 13 controls) in order; [78, 3, {N}, 4] and [2, 3, {N}, 4] finite',
          list(zip(r_alphas, r_ids)) == ROWS == list(zip(T.alpha, T.target_id)) == list(zip(cond.alpha, cond.target_id)) and NR == 78
          and T.restored_row.tolist() == list(range(NR)) and RL32.shape == (NR, 3, N, 4) and XL32.shape == (2, 3, N, 4) and x_alphas == [3.0, 5.0]
          and bool(np.isfinite(RL32).all() and np.isfinite(XL32).all()) and r_trials == manifest.trial_id.tolist()
          and (cond.is_control == cond.target_id.isin(CONTROLS)).all())
with np.load(STUDY / 'tracing' / 'corrupted_logits.npz') as f:
    same_corrupted = np.array_equal(XL32, f['logits']) and np.array_equal(k_saved, f['fixed_competitor'])
with np.load(STUDY / 'tracing' / 'restored_logits.npz') as f:
    row_of = {(a, t): k for k, (a, t) in enumerate(zip(f['alphas'].tolist(), f['target_ids'].tolist()))}
    ctrl = [k for k, (_, t) in enumerate(ROWS) if t in CONTROLS]
    same_controls = np.array_equal(RL32[ctrl], f['logits'][[row_of[ROWS[k]] for k in ctrl]])
REP.check("tracing: corrupted runs, fixed competitor and the 26 control restorations bit-identical to the completed run's", same_corrupted and same_controls)
C64, X, Rz = CLEAN32.astype(np.float64), XL32.astype(np.float64), RL32.astype(np.float64)
K = np.where(np.eye(4, dtype=bool)[Y], -np.inf, C64).argmax(1)
REP.check('tracing: fixed competitor = strongest incorrect clean class', np.array_equal(K, k_saved))
A = np.array([0 if a == 3.0 else 1 for a, _ in ROWS])
fc, fx, fr = fixed_margin(C64, Y, K), fixed_margin(X, Y, K), fixed_margin(Rz, Y, K)
dc, dx, dr = true_margin(C64, Y), true_margin(X, Y), true_margin(Rz, Y)
te_s, dte_s = (fc - fx).mean(1) @ W.T, (dc - dx).mean(1) @ W.T                   # [2, S]
ie_s, die_s = (fr - fx[A]).mean(1) @ W.T, (dr - dx[A]).mean(1) @ W.T             # [78, S]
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
p, q = np.full(NR, np.nan), np.full(NR, np.nan)
for a in (0, 1):                                                                  # one family per alpha: the 26 targets
    ks = np.flatnonzero((A == a) & ~np.isin([t for _, t in ROWS], CONTROLS))
    p[ks] = VP.exact_sign_flip(ie_s[ks].T)
    q[ks] = VP.bh(p[ks])
cols = {'te_fixed_subject_mean_logit': te[A], 'ie_fixed_subject_mean_logit': ie, 'ie_fixed_trial_mean_logit': (fr - fx[A]).mean(1).mean(1),
        'te_dynamic_subject_mean_logit': dte[A], 'ie_dynamic_subject_mean_logit': die, 'abs_fixed_margin_change_subject_mean_logit': abs_s.mean(1),
        'prob_recovery_subject_mean_pp': prob_s.mean(1), 'p_sign_flip': p, 'q_bh': q,
        'test_family_size': np.where(np.isnan(p), np.nan, 26.0),
        'recovery_fixed_pct': np.where(te[A] >= MIN_TE, 100 * ie / te[A], np.nan), 'recovery_dynamic_pct': np.where(dte[A] >= MIN_TE, 100 * die / dte[A], np.nan),
        'clean_ba_pooled_frac': np.full(NR, rec_c.mean()), 'corrupted_ba_pooled_frac': ba_x[A], 'restored_ba_pooled_frac': ba_r,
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
REP.check('tracing: controls never tested; every target row has p and q in the supplement family',
          T.p_sign_flip[T.is_control].isna().all() and T.p_sign_flip[~T.is_control].notna().all() and (T.test_family[~T.is_control] == FAMILY).all())
E = pd.read_csv(SUP / 'tracing' / 'subject_effects.csv')
compare_table('tracing/subject_effects.csv', E, {'ie_fixed_logit': ie_s.ravel(), 'te_fixed_logit': te_s[A].ravel(), 'ie_dynamic_logit': die_s.ravel(),
              'abs_fixed_margin_change_logit': abs_s.ravel(), 'prob_recovery_pp': prob_s.ravel(), 'ba_recovery_pp': ba_rec_s.ravel()})
CR = pd.read_csv(SUP / 'tracing' / 'class_recovery.csv', keep_default_na=False, na_values=[''])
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
              'recovery_fixed_pct': np.where(order(te_cls) >= MIN_TE, 100 * order(ie_cls) / order(te_cls), np.nan),
              'restored_recall_frac': rec_r.T.ravel(), 'recall_recovery_pp': 100 * (rec_r - rec_x[A]).T.ravel()})
CO = pd.read_csv(SUP / 'tracing' / 'sensitivity_correct_only.csv', keep_default_na=False, na_values=[''])
Wcc = (MASKS & (pc == Y)) / (MASKS & (pc == Y)).sum(1, keepdims=True)
iecc, tecc = (fr - fx[A]).mean(1) @ Wcc.T, (fc - fx).mean(1) @ Wcc.T
lo, hi = boot_ci(iecc.T)
compare_table('tracing/sensitivity_correct_only.csv', CO, {'ie_fixed_subject_mean_logit': iecc.mean(1), 'te_fixed_subject_mean_logit': tecc.mean(1)[A],
              'ie_fixed_ci_low_logit': lo, 'ie_fixed_ci_high_logit': hi})
CT = pd.read_csv(SUP / 'tracing' / 'controls.csv')
compare_table('tracing/controls.csv', CT, {'ie_fixed_subject_mean_logit': ie[ctrl], 'max_abs_logit_diff_vs_clean': [np.abs(RL32[k] - CLEAN32).max() for k in ctrl]})
CMT = pd.read_csv(SUP / 'tracing' / 'confusion_matrices.csv', keep_default_na=False)
counts = [np.bincount(Y * 4 + pc, minlength=16)] + [sum(np.bincount(Y * 4 + d, minlength=16) for d in px[s]) for s in range(2)] \
    + [sum(np.bincount(Y * 4 + d, minlength=16) for d in pr[k]) for k in range(NR)]
compare_table('tracing/confusion_matrices.csv', CMT, {'count': np.concatenate(counts)})

# ---- activation patching (verify_patching.verify_family on the supplement folder) --------------------------------------------
print('\n== activation patching')
VP.PATCH = dict(VP.PATCH, supplement=SUP / 'activation_patching')
VP.PLANNED = dict(VP.PLANNED, supplement=dict(main_primary=26 * 4, main_exploratory=26 * 8))
patch_cfg = json.loads((SUP / 'activation_patching' / 'run_config.json').read_text())
P = pd.read_csv(PATCH / 'pairs' / 'pair_manifest.csv', keep_default_na=False, na_values=[''])
REP.check("activation patching: pairs and control donors = the completed study's manifest (SHA-256, identical in both models)",
          VP.sha(PATCH / 'pairs' / 'pair_manifest.csv') == patch_cfg['final']['pairs_sha256'] == json.loads((PATCH / 'run_config.json').read_text())['final']['pairs_sha256']
          == VP.sha(VP.PATCH['cbramod'] / 'pairs' / 'pair_manifest.csv'), f'{len(P)} pairs')
selection = {'main_primary': P.family == 'primary', 'main_exploratory': P.family == 'exploratory'}
for family, directions in (('main_primary', VP.PRIMARY), ('main_exploratory', VP.EXPLORATORY)):
    VP.verify_family('supplement', family, directions, P, selection, SUBJECTS, VP.weights(len(SUBJECTS)), patch_cfg, REP)
    summary = pd.read_csv(SUP / 'activation_patching' / family / 'summary.csv')
    REP.check(f'supplement/{family}: the 26 targets in every direction, all in the supplement test family',
              (summary.test_family == FAMILY).all() and sorted(set(summary.target_id)) == sorted(IDS) and len(summary) == 26 * len(directions))

# ---- consolidated files, coverage, completed studies unchanged -----------------------------------------------------------------
print('\n== consolidated files')
AC = pd.read_csv(SUP / 'all_conditions.csv', keep_default_na=False, na_values=[''])
REP.check("all_conditions.csv: 130 unique keys in order, the completed study's columns",
          AC.key.tolist() == [f'zero/{t}' for t in IDS] + [f'mean/{t}' for t in IDS] + [f'tracing/alpha{a:g}/{t}' for a, t in ROWS]
          and AC.columns.tolist() == pd.read_csv(STUDY / 'all_conditions.csv', nrows=0).columns.tolist())
compare_table('all_conditions.csv', AC, {'q_bh': np.concatenate([ZS.q_bh, MS.q_bh, q]),
              'intervened_ba_pooled_frac': np.concatenate([ZS.ablated_ba_pooled_frac, MS.ablated_ba_pooled_frac, ba_r])})
COV = pd.read_csv(SUP / 'coverage.csv', keep_default_na=False)
tot = COV[COV.family == 'total']
REP.check('coverage.csv: zero 26, mean 26, tracing 26 + 26, patching 312 = 416 target conditions; 26 control restorations; none failed or missing',
          tot.method.tolist() == ['zero', 'mean', 'tracing', 'tracing', 'activation_patching', 'all']
          and tot.completed.tolist() == tot.expected.tolist() == [26, 26, 26, 26, 312, 416] and COV[COV.kind == 'control'].completed.sum() == 26
          and (COV.failed == 0).all() and (COV.missing == 0).all())
ro = config['supplement']['read_only_files']
hashes = {p.relative_to(ROOT).as_posix(): VP.sha(p) for folder in ro['folders'] for p in sorted((ROOT / folder).rglob('*')) if p.is_file()}
combined = hashlib.sha256('\n'.join(f'{k}  {v}' for k, v in sorted(hashes.items())).encode()).hexdigest()
REP.check('completed studies: every file unchanged since the supplement started (combined SHA-256)', combined == ro['combined_sha256']
          and len(hashes) == ro['n_files'], f'{len(hashes)} files in {len(ro["folders"])} folders')

# ---- verdict --------------------------------------------------------------------------------------------------------------
dev = pd.DataFrame(DEV, columns=['table', 'quantity', 'n_values', 'max_abs_deviation'])
print(f'\n{len(dev)} recomputed quantities ({int(dev.n_values.sum()):,} values); largest deviations:')
print(dev.sort_values('max_abs_deviation', ascending=False).head(10).to_string(index=False))
stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
(SUP / 'verification.txt').write_text(REP.text(f'Independent verification of the LaBraM-Base head-group supplement, {stamp}')
                                      + f'\n{len(dev)} recomputed quantities ({int(dev.n_values.sum()):,} values), worst absolute deviation '
                                        f'{dev.max_abs_deviation.max():.1e} (tolerance {TOL:g}; activation patching: relative 1e-9, CIs 1e-8).\n')
config = json.loads((SUP / 'run_config.json').read_text())
config['verification'] = dict(passed=REP.passed, n_checks=len(REP.rows), n_quantities=len(dev), worst_abs_deviation=float(dev.max_abs_deviation.max()),
                              script='notebooks/labram/verify_head_groups.py', utc=stamp)
(SUP / 'run_config.json').write_text(json.dumps(config, indent=2))
print(f'\n{"VERIFIED" if REP.passed else "NOT VERIFIED"}: {len(REP.rows)} checks, {len(dev)} recomputed quantities, worst deviation '
      f'{dev.max_abs_deviation.max():.2e}')
sys.exit(0 if REP.passed else 1)
