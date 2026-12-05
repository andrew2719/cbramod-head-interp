"""Export the completed CBraMod and LaBraM-Base intervention results (validation split) from the local study folders
(CBraMod-MI/ and LaBraM-MI/, never in Git) into this Git-tracked results/ folder, build the side-by-side tables in
results/comparison/, and verify everything.

Files are copied byte for byte (same numbers, column names and condition IDs); nothing is recomputed or rerun. Raw logits and
training-mean arrays (.npz) and resume chunks stay local. Folder mapping: zero -> zero_ablation, mean -> mean_ablation,
tracing -> causal_tracing, means/means_provenance.json -> mean_ablation/. Activation patching (the fourth method): each model's
activation_patching/seed_3407/validation/ -> <model>/activation_patching/, the cross-model tables and figures (written by the
LaBraM notebook in its comparison/ folder) -> comparison/activation_patching/. The LaBraM-Base head-group supplement (notebook
labram/06: groups A / B, all four methods): head_group_supplement/seed_3407/validation/ -> labram/head_group_supplement/, with the
same folder names (zero -> zero_ablation, mean -> mean_ablation, tracing -> causal_tracing). Every results file that existed before an
export must be byte-identical afterwards, except the index files this script rewrites. Run from the repository root (conda env `ml`):

    python results/export_results.py
"""
import filecmp
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
STUDIES = {'cbramod': ROOT / 'CBraMod-MI' / 'results' / 'final_three_methods' / 'seed_3407' / 'validation',
           'labram': ROOT / 'LaBraM-MI' / 'results' / 'final_three_methods' / 'seed_3407' / 'validation'}
MODEL = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
EXPECTED_CONDITIONS = {'cbramod': 670, 'labram': 662}
PATCHING = {k: v.parent.parent.parent / 'activation_patching' / 'seed_3407' / 'validation' for k, v in STUDIES.items()}
PATCHING_COMPARISON = PATCHING['labram'] / 'comparison'
EXPECTED_PATCH_ROWS = {'cbramod': 6384, 'labram': 6360}          # target-direction rows of the plan (real patches)
SUPPLEMENT = ROOT / 'LaBraM-MI' / 'results' / 'head_group_supplement' / 'seed_3407' / 'validation'      # LaBraM head groups A / B
SUPPLEMENT_DIR = {'zero': 'zero_ablation', 'mean': 'mean_ablation', 'tracing': 'causal_tracing', 'activation_patching': 'activation_patching'}
EXPECTED_SUPPLEMENT = {'zero': 26, 'mean': 26, 'tracing': 52, 'activation_patching': 312, 'all': 416}     # target conditions
REWRITTEN = {'manifest.csv', 'export_verification.txt', 'comparison/README.md'}           # index files this script rewrites
FOLDERS = {'baseline': 'baseline', 'zero': 'zero_ablation', 'mean': 'mean_ablation', 'tracing': 'causal_tracing', 'means': 'mean_ablation'}
METHOD_DIR = {'zero': 'zero_ablation', 'mean': 'mean_ablation'}
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
# the same components in both models: CBraMod's 8 heads of a layer (4 spatial + 4 temporal) <-> LaBraM's 10 heads of a block
LAYER_TARGET = {'cbramod': {'all_heads': 'L{:02d}-ST-ALL', 'ffn': 'L{:02d}-FFN', 'all_heads_and_ffn': 'L{:02d}-ST-ALL+FFN'},
                'labram': {'all_heads': 'L{:02d}-HEADS', 'ffn': 'L{:02d}-FFN', 'all_heads_and_ffn': 'L{:02d}-HEADS+FFN'}}
NETWORK_TARGET = {'all_heads': 'ALL-HEADS', 'ffn': 'ALL-FFN', 'all_heads_and_ffn': 'ALL-HEADS+ALL-FFN'}   # same IDs in both models
CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), detail))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


# ---- 1. byte-for-byte export --------------------------------------------------------------------------------------------
def local_only(rel):
    return 'chunks' in rel.parts or 'logits' in rel.parts or rel.suffix in ('.npz', '.tmp')


def snapshot():
    """SHA-256 of every file now in results/ (to prove that an export leaves earlier results unchanged)."""
    return {p.relative_to(OUT).as_posix(): sha256(p) for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


def export():
    rows = []
    for key, src in STUDIES.items():
        config = json.loads((src / 'run_config.json').read_text())
        check(f'{key}: local study complete and verified', config['final']['status'] == 'complete' and config['final']['verification_passed'],
              f"{config['final']['n_conditions']} conditions")
        for path in sorted(p for p in src.rglob('*') if p.is_file()):
            rel = path.relative_to(src)
            if 'chunks' in rel.parts or path.suffix in ('.npz', '.tmp'):
                continue                                         # raw logits, activation arrays, resume chunks: local only
            dest = OUT / key / (Path(FOLDERS[rel.parts[0]], *rel.parts[1:]) if len(rel.parts) > 1 else rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            rows.append(dict(file=dest.relative_to(OUT).as_posix(), source=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                             sha256=sha256(path)))
    for key, src in PATCHING.items():
        config = json.loads((src / 'run_config.json').read_text())
        check(f'{key}: activation patching complete and independently verified', config['final']['status'] == 'complete'
              and config['final']['all_checks_passed'] and config['verification']['passed'],
              f"{config['verification']['n_checks']} verification checks")
        for path in sorted(p for p in src.rglob('*') if p.is_file()):
            rel = path.relative_to(src)
            if local_only(rel):
                continue
            dest = (OUT / 'comparison' / 'activation_patching' / Path(*rel.parts[1:]) if rel.parts[0] == 'comparison'
                    else OUT / key / 'activation_patching' / rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            rows.append(dict(file=dest.relative_to(OUT).as_posix(), source=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                             sha256=sha256(path)))
    config = json.loads((SUPPLEMENT / 'run_config.json').read_text())
    check('labram: head-group supplement complete and independently verified', config['final']['status'] == 'complete'
          and config['final']['all_checks_passed'] and config['verification']['passed'],
          f"{config['final']['n_target_conditions']} target conditions, {config['verification']['n_checks']} verification checks")
    for path in sorted(p for p in SUPPLEMENT.rglob('*') if p.is_file()):
        rel = path.relative_to(SUPPLEMENT)
        if local_only(rel):
            continue
        dest = OUT / 'labram' / 'head_group_supplement' / (Path(SUPPLEMENT_DIR[rel.parts[0]], *rel.parts[1:]) if len(rel.parts) > 1 else rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        rows.append(dict(file=dest.relative_to(OUT).as_posix(), source=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                         sha256=sha256(path)))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUT / 'manifest.csv', index=False)
    return manifest


# ---- 2. comparison tables (values looked up in the exported tables; no experiment is recomputed) ---------------------------
def baseline_table():
    rows = []
    for key in STUDIES:
        b = pd.read_csv(OUT / key / 'baseline' / 'baseline_metrics.csv').iloc[0]
        rows.append(dict(model=MODEL[key], checkpoint=b.checkpoint, split=b.split, n_trials=b.n_trials, n_subjects=b.n_subjects,
                         ba_pooled_frac=b.ba_pooled_frac, ba_subject_mean_frac=b.ba_subject_mean_frac, f1_weighted_pooled=b.f1_weighted,
                         kappa_pooled=b.kappa, **{f'recall_{c}_pooled_frac': b[f'recall_{c}_frac'] for c in CLASSES},
                         margin_trial_mean_logit=b.margin_trial_mean_logit, margin_subject_mean_logit=b.margin_subject_mean_logit,
                         n_correct=b.n_correct))
    return pd.DataFrame(rows)


def condition_counts():
    rows = []
    for key in STUDIES:
        cov = pd.read_csv(OUT / key / 'coverage.csv', keep_default_na=False)
        tot = cov[cov.family == 'total']
        for _, r in tot.iterrows():
            rows.append(dict(model=MODEL[key], method=r.method, alpha=r.alpha, expected=r.expected, completed=r.completed, failed=r.failed,
                             missing=r.missing))
        rows.append(dict(model=MODEL[key], method='all', alpha='', expected=int(tot.expected.sum()), completed=int(tot.completed.sum()),
                         failed=int(tot.failed.sum()), missing=int(tot.missing.sum())))
    return pd.DataFrame(rows)


def components():
    """(scope, layer, component, target_id) of every comparable component target, per model."""
    out = {}
    for key in STUDIES:
        out[key] = ([('network', '', c, t) for c, t in NETWORK_TARGET.items()]
                    + [('layer', l, c, LAYER_TARGET[key][c].format(l)) for l in range(1, 13) for c in LAYER_TARGET[key]])
    return out


ABLATION_COLS = {  # comparison column <- summary.csv column (f1 and kappa are pooled over all trials)
    'n_heads': 'n_heads', 'n_ffn': 'n_ffn', 'n_replaced_values_per_trial': 'n_replaced_values_per_trial',
    'clean_ba_pooled_frac': 'clean_ba_pooled_frac', 'ablated_ba_pooled_frac': 'ablated_ba_pooled_frac', 'ba_loss_pooled_pp': 'ba_loss_pooled_pp',
    'clean_ba_subject_mean_frac': 'clean_ba_subject_mean_frac', 'ablated_ba_subject_mean_frac': 'ablated_ba_subject_mean_frac',
    'ba_loss_subject_mean_pp': 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp': 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp': 'ba_loss_ci_high_pp',
    'p_sign_flip': 'p_sign_flip', 'q_bh': 'q_bh', 'test_family': 'test_family', 'test_family_size': 'test_family_size',
    'margin_drop_trial_mean_logit': 'margin_drop_trial_mean_logit', 'margin_drop_subject_mean_logit': 'margin_drop_subject_mean_logit',
    'margin_drop_ci_low_logit': 'margin_drop_ci_low_logit', 'margin_drop_ci_high_logit': 'margin_drop_ci_high_logit',
    'ablated_f1_weighted_pooled': 'ablated_f1_weighted', 'f1_weighted_loss_pooled_pp': 'f1_weighted_loss_pp',
    'ablated_kappa_pooled': 'ablated_kappa', 'kappa_loss_pooled': 'kappa_loss', 'n_pred_changed': 'n_pred_changed'}

TRACING_COLS = {  # comparison column <- causal_tracing/summary.csv column
    'n_heads': 'n_heads', 'n_ffn': 'n_ffn', 'n_restored_values_per_trial': 'n_restored_values_per_trial',
    'te_fixed_subject_mean_logit': 'te_fixed_subject_mean_logit', 'ie_fixed_subject_mean_logit': 'ie_fixed_subject_mean_logit',
    'ie_fixed_ci_low_logit': 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit': 'ie_fixed_ci_high_logit',
    'ie_fixed_trial_mean_logit': 'ie_fixed_trial_mean_logit', 'recovery_fixed_pct': 'recovery_fixed_pct', 'recovery_fixed_flag': 'recovery_fixed_flag',
    'ie_dynamic_subject_mean_logit': 'ie_dynamic_subject_mean_logit', 'corrupted_ba_pooled_frac': 'corrupted_ba_pooled_frac',
    'restored_ba_pooled_frac': 'restored_ba_pooled_frac', 'ba_recovery_pooled_pp': 'ba_recovery_pooled_pp',
    'corrupted_ba_subject_mean_frac': 'corrupted_ba_subject_mean_frac', 'restored_ba_subject_mean_frac': 'restored_ba_subject_mean_frac',
    'ba_recovery_subject_mean_pp': 'ba_recovery_subject_mean_pp', 'ba_recovery_ci_low_pp': 'ba_recovery_ci_low_pp',
    'ba_recovery_ci_high_pp': 'ba_recovery_ci_high_pp', 'p_sign_flip': 'p_sign_flip', 'q_bh': 'q_bh', 'test_family': 'test_family',
    'test_family_size': 'test_family_size', 'restored_f1_weighted_pooled': 'restored_f1_weighted', 'restored_kappa_pooled': 'restored_kappa'}


def ablation_components():
    rows = []
    for key, comps in components().items():
        for method, folder in METHOD_DIR.items():
            s = pd.read_csv(OUT / key / folder / 'summary.csv', keep_default_na=False, na_values=['']).set_index('target_id')
            for scope, layer, comp, tid in comps:
                rows.append(dict(model=MODEL[key], method=method, scope=scope, layer=layer, component=comp, target_id=tid,
                                 **{new: s.loc[tid, old] for new, old in ABLATION_COLS.items()}))
    return pd.DataFrame(rows)


def tracing_components():
    rows = []
    for key, comps in components().items():
        s = pd.read_csv(OUT / key / 'causal_tracing' / 'summary.csv', keep_default_na=False, na_values=[''])
        controls = s[s.is_control.astype(str) == 'True'].target_id.drop_duplicates().tolist()
        for alpha in (3.0, 5.0):
            sa = s[s.alpha == alpha].set_index('target_id')
            items = comps + [('control', int(t[1:3]) if t != 'EMB' else '', 'layer_output' if t != 'EMB' else 'clean_embedding', t) for t in controls]
            for scope, layer, comp, tid in items:
                rows.append(dict(model=MODEL[key], alpha=alpha, noise_std=sa.loc[tid, 'noise_std'], scope=scope, layer=layer, component=comp,
                                 target_id=tid, **{new: sa.loc[tid, old] for new, old in TRACING_COLS.items()}))
    return pd.DataFrame(rows)


def single_heads():
    rows = []
    for key in STUDIES:
        tables = [(m, '', pd.read_csv(OUT / key / f / 'summary.csv'), 'ba_loss_subject_mean_pp') for m, f in METHOD_DIR.items()]
        t = pd.read_csv(OUT / key / 'causal_tracing' / 'summary.csv')
        tables += [('tracing', a, t[t.alpha == a], 'ie_fixed_subject_mean_logit') for a in (3.0, 5.0)]
        for method, alpha, s, col in tables:
            h = s[s.scope == 'single']
            v = h[col].to_numpy(float)
            rows.append(dict(model=MODEL[key], method=method, alpha=alpha, n_heads=len(h), metric=col, mean=v.mean(), median=np.median(v),
                             min=v.min(), max=v.max(), max_target_id=h.target_id.iloc[int(v.argmax())], n_q_bh_below_0_05=int((h.q_bh < 0.05).sum()),
                             test_family_size=int(h.test_family_size.iloc[0])))
    return pd.DataFrame(rows)


def tracing_corruption():
    rows = []
    for key in STUDIES:
        cb = pd.read_csv(OUT / key / 'causal_tracing' / 'corruption_baseline.csv', keep_default_na=False, na_values=[''])
        sigma = json.loads((OUT / key / 'causal_tracing' / 'noise' / 'embedding_stats.json').read_text())['std']
        s = pd.read_csv(OUT / key / 'causal_tracing' / 'summary.csv')
        clean = cb[cb.condition == 'clean'].iloc[0]
        for alpha in (3.0, 5.0):
            r = cb[(cb.condition == 'corrupted') & (cb.alpha == alpha) & (cb.draw.astype(str) == 'mean')].iloc[0]
            first = s[s.alpha == alpha].iloc[0]
            rows.append(dict(model=MODEL[key], alpha=alpha, embedding_sigma=sigma, noise_std=r.noise_std,
                             clean_ba_pooled_frac=clean.ba_pooled_fraction, corrupted_ba_pooled_frac=r.ba_pooled_fraction, ba_drop_pooled_pp=r.ba_drop_pp,
                             clean_ba_subject_mean_frac=clean.ba_subject_mean_fraction, corrupted_ba_subject_mean_frac=r.ba_subject_mean_fraction,
                             ba_drop_subject_mean_pp=100 * (clean.ba_subject_mean_fraction - r.ba_subject_mean_fraction),
                             te_fixed_subject_mean_logit=r.te_subject_mean_logit, te_fixed_ci_low_logit=r.te_ci_low_logit,
                             te_fixed_ci_high_logit=r.te_ci_high_logit, te_fixed_trial_mean_logit=r.te_trial_mean_logit,
                             te_dynamic_subject_mean_logit=first.te_dynamic_subject_mean_logit,
                             clean_p_true_pooled=clean.p_true_mean, corrupted_p_true_pooled=r.p_true_mean, n_draws=3))
    return pd.DataFrame(rows)


def paired_contrasts():
    rows = []
    for key in STUDIES:
        sources = [(m, '', OUT / key / f / 'paired_contrasts.csv') for m, f in METHOD_DIR.items()]
        sources += [('tracing', a, OUT / key / 'causal_tracing' / 'paired_contrasts.csv') for a in (3.0, 5.0)]
        for method, alpha, path in sources:
            c = pd.read_csv(path)
            c = c[c.role == 'primary'] if method != 'tracing' else c[(c.role == 'primary') & (c.alpha == alpha)]
            for _, r in c.iterrows():
                rows.append(dict(model=MODEL[key], method=method, alpha=alpha,
                                 contrast='all FFNs - all heads' if r.left == 'ALL-FFN' else 'L01 FFN - L01 all heads', contrast_id=r.contrast_id,
                                 metric=r.metric, unit=r.unit, aggregation='subject_mean (paired, per subject)', n_subjects=r.n_subjects,
                                 left_subject_mean=r.left_subject_mean, right_subject_mean=r.right_subject_mean,
                                 difference_subject_mean=r.difference_subject_mean, ci_low=r.ci_low, ci_high=r.ci_high, p_sign_flip=r.p_sign_flip,
                                 q_bh_two_primary=r.q_bh_two_primary))
    return pd.DataFrame(rows)


# ---- head groups: CBraMod's spatial / temporal branches beside LaBraM's arbitrary halves A / B (supplement) ---------------------
SUP = OUT / 'labram' / 'head_group_supplement'
HALVES = {'cbramod': [('spatial heads', 'genuine spatial branch', 'L{:02d}-S-ALL', 'ALL-S-HEADS', 'original study'),
                      ('temporal heads', 'genuine temporal branch', 'L{:02d}-T-ALL', 'ALL-T-HEADS', 'original study')],
          'labram': [('group A: heads 1-5', 'arbitrary fixed half', 'L{:02d}-HEADS-A', 'ALL-HEADS-A', 'head-group supplement'),
                     ('group B: heads 6-10', 'arbitrary fixed half', 'L{:02d}-HEADS-B', 'ALL-HEADS-B', 'head-group supplement')]}
WHOLE = {'cbramod': ('L{:02d}-ST-ALL', 'ALL-HEADS'), 'labram': ('L{:02d}-HEADS', 'ALL-HEADS')}
HEADS_PER_HALF = {'cbramod': 4, 'labram': 5}                 # x 25 / x 20 dimensions = 100 features per token in both models
SEED, PATCH_SEED, N_BOOT = 3407, 7150, 10_000
PRIMARY_DIRECTIONS = ['left_fist<-right_fist', 'right_fist<-left_fist', 'both_fists<-both_feet', 'both_feet<-both_fists']
GROUP_MEASURES = {  # method -> (folder, file, [(measure, unit, estimator, column, ci low, ci high, tested column)])
    m: (f, 'summary.csv', [('BA loss', 'pp', 'subject mean', 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', True),
                           ('BA loss', 'pp', 'pooled', 'ba_loss_pooled_pp', None, None, False),
                           ('true-class margin drop', 'logit', 'subject mean', 'margin_drop_subject_mean_logit', 'margin_drop_ci_low_logit',
                            'margin_drop_ci_high_logit', False)]) for m, f in METHOD_DIR.items()}
GROUP_MEASURES['tracing'] = ('causal_tracing', 'summary.csv', [
    ('indirect effect IE, fixed margin', 'logit', 'subject mean', 'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', True),
    ('recovery, fixed margin', '% of TE', 'ratio of subject means', 'recovery_fixed_pct', None, None, False),
    ('BA recovery', 'pp', 'subject mean', 'ba_recovery_subject_mean_pp', 'ba_recovery_ci_low_pp', 'ba_recovery_ci_high_pp', False)])
GROUP_MEASURES['activation_patching'] = ('activation_patching/main_primary', 'aggregate_primary.csv', [
    ('normalized transfer', 'fraction of clean gap', 'pooled; equal-weight mean of the 4 primary directions', 'normalized_transfer_pooled',
     'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', False),
    ('control-adjusted normalized transfer', 'fraction of clean gap', 'pooled over matched pairs; equal-weight mean of the 4 primary directions',
     'normalized_adjusted_pooled', 'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high', False),
    ('source-class flip rate', 'fraction of pairs', 'pair-pooled; equal-weight mean of the 4 primary directions', 'source_flip_rate', None, None, False)])
_CACHE = {}


def read(path):
    if path not in _CACHE:
        _CACHE[path] = pd.read_csv(path, keep_default_na=False, na_values=[''])
    return _CACHE[path]


def method_dir(key, study, folder):
    return (SUP if study == 'head-group supplement' else OUT / key) / folder


def group_targets():
    """(model key, scope, layer, grouping, kind, target_id, study, n_heads) of each size-matched half and each model's all-heads target."""
    rows = []
    for key in STUDIES:
        for layer in list(range(1, 13)) + ['']:
            scope, n = ('network', 12) if layer == '' else ('layer', 1)
            for name, kind, lid, nid, study in HALVES[key]:
                rows.append((key, scope, layer, name, kind, nid if layer == '' else lid.format(layer), study, HEADS_PER_HALF[key] * n))
            whole = WHOLE[key][1] if layer == '' else WHOLE[key][0].format(layer)
            rows.append((key, scope, layer, 'all heads', 'all heads of the layer / network', whole, 'original study', 2 * HEADS_PER_HALF[key] * n))
    return rows


def head_groups():
    """Size-matched head groups of both models, every method: values looked up in the exported tables (no recomputation)."""
    rows = []
    for method, (folder, file, measures) in GROUP_MEASURES.items():
        for key, scope, layer, grouping, kind, tid, study, n_heads in group_targets():
            path = method_dir(key, study, folder) / file
            t = read(path)
            for alpha in ((3.0, 5.0) if method == 'tracing' else ('',)):
                sel = t[t.target_id == tid] if alpha == '' else t[(t.target_id == tid) & (t.alpha == alpha)]
                assert len(sel) == 1, (key, method, tid, alpha)
                r = sel.iloc[0]
                for measure, unit, estimator, col, lo, hi, tested in measures:
                    rows.append(dict(model=MODEL[key], method=method, alpha=alpha, scope=scope, layer=layer, grouping=grouping, grouping_kind=kind,
                                     target_id=tid, study=study, n_heads=n_heads, features_per_token=200 if grouping == 'all heads' else 100,
                                     measure=measure, unit=unit, estimator=estimator, value=r[col], ci_low=r[lo] if lo else np.nan,
                                     ci_high=r[hi] if hi else np.nan, p_sign_flip=r['p_sign_flip'] if tested else np.nan,
                                     q_bh=r['q_bh'] if tested else np.nan, test_family=r['test_family'] if tested else '',
                                     test_family_size=r['test_family_size'] if tested else np.nan, source_file=path.relative_to(OUT).as_posix()))
    return pd.DataFrame(rows)


def boot_ci(v):
    """The engines' bootstrap_ci: 95% percentile CI of the subject mean, 10,000 subject resamples, numpy default_rng(3407)."""
    v = np.asarray(v, dtype=float).reshape(len(v), -1)
    v = v[~np.isnan(v).any(axis=1)]
    n = len(v)
    draws = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    counts = np.zeros((N_BOOT, n))
    np.add.at(counts, (np.repeat(np.arange(N_BOOT), n), draws.ravel()), 1)
    boot = counts @ v / n
    return np.percentile(boot, 2.5, axis=0)[0], np.percentile(boot, 97.5, axis=0)[0]


def patch_weights(n):
    """patching_common.boot_weights: the shared [10,000, subjects] resample counts (default_rng(7150))."""
    draws = np.random.default_rng(PATCH_SEED).integers(0, n, size=(N_BOOT, n))
    w = np.zeros((N_BOOT, n))
    np.add.at(w, (np.repeat(np.arange(N_BOOT), n), draws.ravel()), 1)
    return w


def head_group_collective():
    """Collective minus the sum of the two halves (all heads - (half 1 + half 2)), per layer and network-wide, each method: the
    original nonadditivity definition (subject mean of within-subject contrasts, paired subject-bootstrap CI; descriptive, no
    test), from the exported subject-level tables. Patching: normalized transfer, pooled per direction, equal-weight mean of the
    4 primary directions, CI from the shared subject resamples (seed 7150), as the original aggregates."""
    subjects = sorted(pd.read_csv(OUT / 'labram' / 'baseline' / 'trial_manifest.csv').subject_id.unique())
    W = patch_weights(len(subjects))
    rows = []
    for key in STUDIES:
        (n1, _, l1, g1, s1), (n2, _, l2, g2, s2) = HALVES[key]
        for layer in list(range(1, 13)) + ['']:
            whole = WHOLE[key][1] if layer == '' else WHOLE[key][0].format(layer)
            h1, h2 = (g1, g2) if layer == '' else (l1.format(layer), l2.format(layer))
            parts = ((whole, 'original study'), (h1, s1), (h2, s2))
            base = dict(model=MODEL[key], scope='network' if layer == '' else 'layer', layer=layer, halves=f'{n1} + {n2}',
                        halves_kind='genuine spatial / temporal branches' if key == 'cbramod' else 'arbitrary fixed halves (heads 1-5 / 6-10)',
                        collective_target=whole, half_targets=f'{h1};{h2}')
            for method, folder in METHOD_DIR.items():
                v = {}
                for t, s in parts:
                    e = read(method_dir(key, s, folder) / 'subject_effects.csv')
                    v[t] = e[e.target_id == t].set_index('subject_id').loc[subjects, 'ba_loss_pp'].to_numpy()
                pooled = {t: read(method_dir(key, s, folder) / 'summary.csv').set_index('target_id').loc[t, 'ba_loss_pooled_pp'] for t, s in parts}
                d = v[whole] - v[h1] - v[h2]
                lo, hi = boot_ci(d)
                rows.append(dict(base, method=method, alpha='', measure='BA loss', unit='pp', estimator='subject mean of within-subject contrasts',
                                 collective=v[whole].mean(), half_1=v[h1].mean(), half_2=v[h2].mean(), sum_of_halves=(v[h1] + v[h2]).mean(),
                                 collective_minus_sum=d.mean(), ci_low=lo, ci_high=hi, n_subjects=len(d),
                                 collective_minus_sum_pooled=pooled[whole] - pooled[h1] - pooled[h2],
                                 source_files=';'.join(sorted({(method_dir(key, s, folder) / 'subject_effects.csv').relative_to(OUT).as_posix() for _, s in parts}))))
            for alpha in (3.0, 5.0):
                v, te = {}, None
                for t, s in parts:
                    e = read(method_dir(key, s, 'causal_tracing') / 'subject_effects.csv')
                    v[t] = e[(e.target_id == t) & (e.alpha == alpha)].set_index('subject_id').loc[subjects, 'ie_fixed_logit'].to_numpy()
                    sm = read(method_dir(key, s, 'causal_tracing') / 'summary.csv')
                    srow = sm[(sm.target_id == t) & (sm.alpha == alpha)].iloc[0]
                    te = srow.te_fixed_subject_mean_logit if te is None else te
                    assert np.isclose(te, srow.te_fixed_subject_mean_logit, rtol=0, atol=1e-12)
                d = v[whole] - v[h1] - v[h2]
                lo, hi = boot_ci(d)
                rows.append(dict(base, method='tracing', alpha=alpha, measure='indirect effect IE, fixed margin', unit='logit',
                                 estimator='subject mean of within-subject contrasts', collective=v[whole].mean(), half_1=v[h1].mean(), half_2=v[h2].mean(),
                                 sum_of_halves=(v[h1] + v[h2]).mean(), collective_minus_sum=d.mean(), ci_low=lo, ci_high=hi, n_subjects=len(d),
                                 collective_minus_sum_pct_of_te=100 * d.mean() / te, te_fixed_subject_mean_logit=te,
                                 source_files=';'.join(sorted({(method_dir(key, s, 'causal_tracing') / 'subject_effects.csv').relative_to(OUT).as_posix() for _, s in parts}))))
            point, boot = {t: 0.0 for t in (*dict(parts), 'difference')}, 0.0
            for direction in PRIMARY_DIRECTIONS:
                sums = {}
                for t, s in parts:
                    e = read(method_dir(key, s, 'activation_patching/main_primary') / 'subject_effects.csv')
                    e = e[(e.direction == direction) & (e.target_id == t)].set_index('subject_id').transfer_sum_logit
                    sums[t] = e.reindex(subjects).fillna(0.0).to_numpy()              # subjects without pairs: zero rows, as the original
                gaps = {}
                for _, s in parts:
                    sp = read(method_dir(key, s, 'activation_patching/main_primary') / 'subject_pairs.csv')
                    gaps[s] = sp[sp.direction == direction].set_index('subject_id').gap_sum_logit.reindex(subjects).fillna(0.0).to_numpy()
                g = gaps['original study']
                assert all(np.allclose(x, g, rtol=1e-9, atol=0) for x in gaps.values())
                for t in sums:
                    point[t] += sums[t].sum() / g.sum() / len(PRIMARY_DIRECTIONS)
                num = sums[whole] - sums[h1] - sums[h2]
                point['difference'] += num.sum() / g.sum() / len(PRIMARY_DIRECTIONS)
                boot = boot + (W @ num) / (W @ g) / len(PRIMARY_DIRECTIONS)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(base, method='activation_patching', alpha='', measure='normalized transfer', unit='fraction of clean gap',
                             estimator='pooled per direction; equal-weight mean of the 4 primary directions', collective=point[whole], half_1=point[h1],
                             half_2=point[h2], sum_of_halves=point[h1] + point[h2], collective_minus_sum=point['difference'], ci_low=lo, ci_high=hi,
                             n_subjects=len(subjects),
                             source_files=';'.join(sorted({(method_dir(key, s, 'activation_patching/main_primary') / f).relative_to(OUT).as_posix()
                                                           for _, s in parts for f in ('subject_effects.csv', 'subject_pairs.csv')}))))
    table = pd.DataFrame(rows)
    table['note'] = ('descriptive (original nonadditivity definition, as in nonadditivity.csv): collective - (half 1 + half 2); CBraMod halves '
                     'are its genuine spatial / temporal branches, LaBraM halves arbitrary fixed groups of 5 heads; equal size is not functional '
                     'equivalence; not a test')
    return table


def comparison_readme(tables):
    tc = tables['tracing_corruption.csv'].set_index(['model', 'alpha'])
    cc = tables['condition_counts.csv']
    total = {m: int(cc[(cc.model == m) & (cc.method == 'all')].completed.iloc[0]) for m in MODEL.values()}
    sigma = {m: tc.loc[(m, 3.0), 'embedding_sigma'] for m in MODEL.values()}
    lines = ['# Comparison tables: CBraMod vs LaBraM-Base (validation, seed 3407)', '',
             'Side-by-side values taken from the exported per-model tables (`../cbramod/`, `../labram/`); built by `../export_results.py`. '
             f'Completed conditions: CBraMod {total["CBraMod"]}, LaBraM-Base {total["LaBraM-Base"]}.', '',
             '**Aggregation.** `*_pooled_*` = computed over all 1734 validation trials pooled. `*_subject_mean_*` = computed per subject, then '
             'averaged over the 19 subjects (each subject weighs the same). `*_trial_mean_*` = mean over trials (pooled). Weighted F1, Cohen\'s kappa '
             'and class recalls are pooled. CIs: 95% paired subject bootstrap (10,000 resamples). `p_sign_flip`: exact two-sided sign-flip test over '
             'subjects; `q_bh`: Benjamini-Hochberg within each model\'s own test family (`test_family_size` differs between models), so q values '
             'are not directly comparable across models. Exploratory validation results.', '',
             '| file | contents |', '|---|---|',
             '| `baseline.csv` | clean validation metrics of each model |',
             '| `condition_counts.csv` | expected / completed / failed / missing conditions per method and α |',
             '| `ablation_components.csv` | zero and mean ablation of comparable components: every layer\'s attention heads, FFN, heads + FFN, and the network-wide targets |',
             '| `single_heads.csv` | summary over each model\'s single heads (CBraMod 96, LaBraM 120) per method and α |',
             '| `tracing_corruption.csv` | causal-tracing noise and the corruption it causes, per model and α |',
             '| `tracing_components.csv` | causal-tracing restoration of the same components, plus the 13 positive controls |',
             '| `paired_contrasts.csv` | the two predefined contrasts (all FFNs − all heads; L01 FFN − L01 heads) per method and α |',
             '| `head_groups.csv` | size-matched head groups, every method: CBraMod\'s spatial / temporal branches and LaBraM-Base\'s arbitrary '
             'groups A (heads 1-5) / B (heads 6-10) of the head-group supplement, per layer and network-wide, beside each model\'s all-heads '
             'target (values, CIs, p, q and test family as recorded) |',
             '| `head_group_collective.csv` | all heads minus the sum of the two halves (S + T; A + B), per layer and network-wide, every method: the '
             'original nonadditivity definition, subject-paired bootstrap CIs, descriptive (no test) |',
             '| `activation_patching/` | activation patching: `cohort.csv` (identical pairs in both models), `main_primary.csv`, `main_exploratory.csv`, '
             '`residual_primary_mean.csv` (common targets: each model, LaBraM − CBraMod difference, paired subject-bootstrap CI), '
             '`selected_heads.csv`, `figures/` (both models on shared scales); copied from the LaBraM notebook\'s output |', '',
             '**Components.** CBraMod attention per layer = 4 spatial + 4 temporal heads (`Lxx-ST-ALL`); LaBraM-Base attention per block = 10 heads '
             '(`Lxx-HEADS`). In each model, a layer\'s heads replace as many values per trial as that layer\'s FFN (CBraMod 51,200; '
             'LaBraM-Base 51,400). '
             'CBraMod\'s spatial-only and temporal-only targets have no LaBraM counterpart; they are in `../cbramod/`.', '',
             '**Causal-tracing noise.** Both models use the same noise multipliers, α = 3 and 5, applied to each model\'s own patch-embedding '
             f'standard deviation σ (CBraMod σ = {sigma["CBraMod"]:.4f}, LaBraM-Base σ = {sigma["LaBraM-Base"]:.4f}). The same multipliers produce different '
             'corruption-induced performance degradation (validation, pooled balanced accuracy):', '',
             '| model | α | noise std | clean BA (pooled) | corrupted BA (pooled) | BA drop, pooled (pp) | BA drop, subject mean (pp) | TE, subject mean (logits) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for (model, alpha), r in tc.iterrows():
        lines.append(f'| {model} | {alpha:g} | {r.noise_std:.4f} | {r.clean_ba_pooled_frac:.4f} | {r.corrupted_ba_pooled_frac:.4f} | '
                     f'{r.ba_drop_pooled_pp:.2f} | {r.ba_drop_subject_mean_pp:.2f} | {r.te_fixed_subject_mean_logit:.3f} |')
    lines += ['', 'Recovery percentages (`recovery_fixed_pct`) are relative to each model\'s own total effect (TE) at that α.', '',
              '**Head groups (supplement).** LaBraM-Base\'s groups A / B are fixed, arbitrary halves of each block\'s 10 heads, chosen before any '
              'result; they match the size of CBraMod\'s spatial / temporal branches (100 features per token) but are not spatial, temporal or '
              'otherwise functional counterparts. Their p / q values come from the supplement\'s own exploratory test family '
              '(`supplement_head_groups`, 26 targets), separate from every original family; no family is pooled with another. '
              '`head_group_collective.csv` is descriptive.', '']
    return '\n'.join(lines)


def build_comparison():
    (OUT / 'comparison').mkdir(exist_ok=True)
    tables = {'baseline.csv': baseline_table(), 'condition_counts.csv': condition_counts(), 'ablation_components.csv': ablation_components(),
              'single_heads.csv': single_heads(), 'tracing_corruption.csv': tracing_corruption(), 'tracing_components.csv': tracing_components(),
              'paired_contrasts.csv': paired_contrasts(), 'head_groups.csv': head_groups(), 'head_group_collective.csv': head_group_collective()}
    for name, table in tables.items():
        table.to_csv(OUT / 'comparison' / name, index=False)
    (OUT / 'comparison' / 'README.md').write_text(comparison_readme(tables))
    return tables


# ---- 3. verification ----------------------------------------------------------------------------------------------------
def verify(manifest, tables, before, before_manifest):
    same = [filecmp.cmp(ROOT / r.source, OUT / r.file, shallow=False) and sha256(OUT / r.file) == r.sha256 for r in manifest.itertuples()]
    check('every exported file is byte-identical to its source (SHA-256 and full comparison)', all(same),
          f'{len(manifest)} files, {manifest.bytes.sum() / 2**20:.1f} MiB')
    for key, src in STUDIES.items():
        expected = {p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file() and 'chunks' not in p.relative_to(src).parts
                    and p.suffix not in ('.npz', '.tmp')}
        exported = set(manifest[manifest.file.str.startswith(f'{key}/') & ~manifest.file.str.startswith(f'{key}/activation_patching/')
                                & ~manifest.file.str.startswith(f'{key}/head_group_supplement/')]
                       .source.str.replace(src.relative_to(ROOT).as_posix() + '/', '', regex=False))
        check(f'{key}: every result file except raw logits / arrays / chunks exported', expected == exported, f'{len(exported)} files')
    for key, src in PATCHING.items():
        expected = {p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file() and not local_only(p.relative_to(src))}
        exported = set(manifest.source[manifest.source.str.startswith(src.relative_to(ROOT).as_posix() + '/')]
                       .str.replace(src.relative_to(ROOT).as_posix() + '/', '', regex=False))
        check(f'{key}: every activation-patching file except logits, chunks and arrays exported', expected == exported, f'{len(exported)} files')
        cov = pd.read_csv(OUT / key / 'activation_patching' / 'coverage.csv')
        check(f'{key}: activation patching {EXPECTED_PATCH_ROWS[key]} target-direction rows, all complete or flagged empty, none failed',
              int(cov.planned_rows.sum()) == int(cov.rows.sum()) == EXPECTED_PATCH_ROWS[key] and int((cov.complete + cov['empty']).sum()) == EXPECTED_PATCH_ROWS[key]
              and int(cov.failed.sum()) == 0 and int(cov.not_run.sum()) == 0, f'{int(cov.complete.sum())} complete, {int(cov["empty"].sum())} empty')
    expected = {p.relative_to(SUPPLEMENT).as_posix() for p in SUPPLEMENT.rglob('*') if p.is_file() and not local_only(p.relative_to(SUPPLEMENT))}
    exported = set(manifest.source[manifest.source.str.startswith(SUPPLEMENT.relative_to(ROOT).as_posix() + '/')]
                   .str.replace(SUPPLEMENT.relative_to(ROOT).as_posix() + '/', '', regex=False))
    check('labram: every head-group supplement file except logits, chunks and arrays exported', expected == exported, f'{len(exported)} files')
    cov = pd.read_csv(OUT / 'labram' / 'head_group_supplement' / 'coverage.csv', keep_default_na=False)
    tot = cov[cov.family == 'total'].groupby('method', sort=False)[['expected', 'completed']].sum()
    check('labram: head-group supplement 26 zero + 26 mean + 52 tracing + 312 patching = 416 target conditions, none failed or missing',
          {m: int(r.completed) for m, r in tot.iterrows()} == EXPECTED_SUPPLEMENT == {m: int(r.expected) for m, r in tot.iterrows()}
          and int(cov.failed.sum()) == 0 and int(cov.missing.sum()) == 0, ', '.join(f'{m} {int(r.completed)}' for m, r in tot.iterrows()))
    after = snapshot()
    previous = pd.read_csv(io.StringIO(before_manifest)) if before_manifest else pd.DataFrame(columns=['file', 'sha256'])
    check('every file of the previous manifest.csv still has its recorded SHA-256', all(after.get(r.file) == r.sha256 for r in previous.itertuples()),
          f'{len(previous)} files')
    changed = sorted(f for f, h in before.items() if f not in REWRITTEN and after.get(f) != h)
    check('every results file that existed before this export is unchanged (except the index files it rewrites)', not changed,
          f'{len(before)} files before; changed: {changed[:5]}')
    check('no raw logits, activation arrays or checkpoints exported',
          not any(p.suffix in ('.npz', '.npy', '.pth', '.pt', '.mdb', '.zip') for p in OUT.rglob('*') if p.is_file()))
    cc = tables['condition_counts.csv']
    for key in STUDIES:
        n = int(cc[(cc.model == MODEL[key]) & (cc.method == 'all')].completed.iloc[0])
        check(f'{key}: completed conditions = {EXPECTED_CONDITIONS[key]}, none failed or missing', n == EXPECTED_CONDITIONS[key]
              and (cc[cc.model == MODEL[key]][['failed', 'missing']] == 0).all().all())
        ac = pd.read_csv(OUT / key / 'all_conditions.csv', keep_default_na=False, na_values=['']).set_index('key')
        check(f'{key}: all_conditions.csv has {EXPECTED_CONDITIONS[key]} unique keys', len(ac) == EXPECTED_CONDITIONS[key] and ac.index.is_unique)
        ab = tables['ablation_components.csv']
        ab = ab[ab.model == MODEL[key]]
        dev = max(max(abs(r[c] - ac.loc[f'{r.method}/{r.target_id}', c]) for c in ('ba_loss_subject_mean_pp', 'ba_loss_pooled_pp', 'q_bh'))
                  for _, r in ab.iterrows())
        check(f'{key}: comparison ablation values equal all_conditions.csv', dev == 0, f'{len(ab)} rows')
        tr = tables['tracing_components.csv']
        tr = tr[(tr.model == MODEL[key]) & (tr.scope != 'control')]
        dev = max(max(abs(r[c] - ac.loc[f'tracing/alpha{r.alpha:g}/{r.target_id}', c]) for c in ('ie_fixed_subject_mean_logit', 'ba_recovery_pooled_pp', 'q_bh'))
                  for _, r in tr.iterrows())
        check(f'{key}: comparison tracing values equal all_conditions.csv', dev == 0, f'{len(tr)} rows')
    hg = tables['head_groups.csv']
    check('comparison: head_groups.csv = 2 models x 13 scopes x 3 groupings x 15 measures (zero 3, mean 3, tracing 2 x 3, patching 3), no missing values',
          len(hg) == 2 * 13 * 3 * 15 and hg.value.notna().all() and set(hg[hg.model == 'LaBraM-Base'].study) == {'original study', 'head-group supplement'},
          f'{len(hg)} rows')
    col = tables['head_group_collective.csv']
    worst = 0.0
    for key in STUDIES:
        if key != 'cbramod':
            continue
        for method, folder in METHOD_DIR.items():
            na = read(OUT / key / folder / 'nonadditivity.csv')
            na = na[na.contrast_type.isin(['all_heads_minus_branches', 'network_heads_minus_branches'])].set_index('observed_target')
            mine = col[(col.model == MODEL[key]) & (col.method == method)].set_index('collective_target')
            for t, r in na.iterrows():
                worst = max(worst, abs(mine.loc[t, 'collective_minus_sum'] - r.nonadditivity_ba_subject_mean_pp),
                            abs(mine.loc[t, 'ci_low'] - r.nonadditivity_ba_ci_low_pp), abs(mine.loc[t, 'ci_high'] - r.nonadditivity_ba_ci_high_pp),
                            abs(mine.loc[t, 'collective_minus_sum_pooled'] - r.nonadditivity_ba_pooled_pp))
    check('comparison: head_group_collective.csv reproduces the original CBraMod nonadditivity rows (all heads - (S + T), 13 scopes, zero and mean)',
          worst < 1e-9, f'max abs deviation {worst:.1e}')
    patch = col[col.method == 'activation_patching']
    dev = 0.0
    for _, r in patch.iterrows():
        key = 'cbramod' if r.model == 'CBraMod' else 'labram'
        for t, v in zip([r.collective_target] + r.half_targets.split(';'), (r.collective, r.half_1, r.half_2)):
            study = 'original study' if t == r.collective_target or key == 'cbramod' else 'head-group supplement'
            agg = read(method_dir(key, study, 'activation_patching/main_primary') / 'aggregate_primary.csv').set_index('target_id')
            dev = max(dev, abs(v - agg.loc[t, 'normalized_transfer_pooled']) / max(abs(agg.loc[t, 'normalized_transfer_pooled']), 1e-3))
    check('comparison: patching collective and half values recomputed from subject sums equal aggregate_primary.csv', dev < 1e-8,
          f'{len(patch)} rows, max relative deviation {dev:.1e}')
    check('comparison: head_group_collective.csv = 2 models x 13 scopes x (zero, mean, tracing alpha 3 and 5, patching)', len(col) == 2 * 13 * 5
          and col[['collective_minus_sum', 'ci_low', 'ci_high']].notna().all().all(), f'{len(col)} rows')
    report = '\n'.join(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else '') for name, ok, detail in CHECKS)
    (OUT / 'export_verification.txt').write_text(f'results/ export check ({len(CHECKS)} checks)\n\n{report}\n')
    assert all(ok for _, ok, _ in CHECKS), 'export verification failed'


if __name__ == '__main__':
    BEFORE = snapshot()
    BEFORE_MANIFEST = (OUT / 'manifest.csv').read_text() if (OUT / 'manifest.csv').is_file() else ''
    MANIFEST = export()
    TABLES = build_comparison()
    verify(MANIFEST, TABLES, BEFORE, BEFORE_MANIFEST)
    print(f'exported {len(MANIFEST)} files; comparison tables: {", ".join(TABLES)}')
