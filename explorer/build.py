"""Data builder of the CBraMod x LaBraM research explorer (explorer/index.html; the website's front page is index.html at the root).

    python explorer/build.py            # study index + offline copies of results/ and results_test/ + local trial-level data (if present)
    python explorer/build.py --share    # also writes the offline, aggregate-only bundle explorer/dist/ (+ .zip)

Everything the website shows comes from files written by the completed studies: the Git-tracked results/ (validation split) and
results_test/ (held-out test split, plus results_test/validation_vs_test/) trees, which hold the aggregate tables and the source of
every statistic, and, for the local presentation build only, the raw arrays kept outside Git (EEG from the LMDB, saved logits,
stored training means). Nothing is recomputed or rerun; no model or GPU is used. The GPT-2 language-model reference
(results/gpt2/, notebooks/gpt2/) is indexed too and shown on its own page; its 120 IOI prompt pairs are regenerated here with the
notebook's seeded generator and checked against the example the notebook printed (no model is run).

Outputs:
  explorer/data/core.js          study index (both splits: registry, trials, baselines, noise, configs; catalog); deterministic,
                                 committed: GitHub Pages needs it
  explorer/data/files/, raw/     copies of results/ and results_test/ as script files, for pages opened from disk (file://); not in Git
  explorer/local/                trial-level example data of both splits (private); not in Git
  explorer/dist/                 offline bundle and zip (front page + poster/data.js, project page + images, explorer); not in Git
Over HTTP (GitHub Pages, python -m http.server) the explorer reads the tables directly from ../results/ and ../results_test/.
"""
import argparse
import base64
import gzip
import hashlib
import json
import pickle
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, LOCAL, DIST = HERE / 'data', HERE / 'local', HERE / 'dist'
SPLITS = {'validation': 'results', 'test': 'results_test'}          # split -> Git-tracked export folder (repository root)
SPLIT_FOLDER = {'validation': 'validation', 'test': 'test'}         # split -> local study sub-folder
GPT2 = 'results/gpt2/'                                                # GPT-2 reference: catalog split 'reference', its own page
MODELS = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
STUDY = {'cbramod': ROOT / 'CBraMod-MI' / 'results', 'labram': ROOT / 'LaBraM-MI' / 'results'}
LMDB_DIR = ROOT / 'CBraMod-MI' / 'data' / 'physionet_mi' / 'processed_average'
UPSTREAM = {'cbramod': ROOT.parent / 'CBraMod', 'labram': ROOT.parent / 'LaBraM'}
EXPECTED = {'cbramod': 7054, 'labram_original': 7022, 'labram_supplement': 416, 'total': 14492}   # same for both splits
EXPECTED_TRIALS = {'validation': (1734, 19), 'test': (1803, 20)}
# GPT-2 small on IOI (notebooks/gpt2/01_gpt2_ioi_comparison.ipynb): the notebook's names, sentence frames, token positions and seed
GPT2_NOTEBOOK = ROOT / 'notebooks' / 'gpt2' / '01_gpt2_ioi_comparison.ipynb'
GPT2_NAMES = ['Mary', 'John', 'Sarah', 'James', 'Emily', 'David', 'Anna', 'Paul', 'Lisa', 'Mark', 'Laura', 'Peter', 'Emma', 'Luke', 'Rachel', 'Adam',
              'Grace', 'Alex', 'Claire', 'Ryan', 'Julia', 'Eric', 'Hannah', 'Brian']
GPT2_TEMPLATES = [('store', 'drink'), ('park', 'ball'), ('office', 'book'), ('cafe', 'letter')]
GPT2_POS_LABELS = ['When', '[N1]', 'and', '[N2]', 'went', 'to', 'the', '[PLACE]', ',', '[S2]', 'gave', 'a', '[OBJ]', 'to']
LOG = []


def log(msg):
    LOG.append(msg)
    print(msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def safe(name):
    return name.replace('/', '__').replace('+', '_plus_')


def write_payload(path, key, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'EX.register({json.dumps(key)}, {json.dumps(value, separators=(",", ":"), allow_nan=False)});\n')


def b64(array):
    a = np.ascontiguousarray(np.asarray(array, dtype='<f4'))
    return dict(shape=list(a.shape), dtype='float32', b64=base64.b64encode(a.tobytes()).decode())


def clean_json(obj):
    """NaN / inf -> None (JSON null), numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def git(repo, *args):
    try:
        return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ''


def study_dirs(split):
    """Local study folders of one split (raw arrays for the example panels; never in Git)."""
    sub = SPLIT_FOLDER[split]
    three = {k: v / 'final_three_methods' / 'seed_3407' / sub for k, v in STUDY.items()}
    patch = {k: v / 'activation_patching' / 'seed_3407' / sub for k, v in STUDY.items()}
    supp = STUDY['labram'] / 'head_group_supplement' / 'seed_3407' / sub
    return three, patch, supp


# ---- 1. catalog and mirrored files ------------------------------------------------------------------------------------------
DESCRIPTIONS = [  # (pattern on the repository-relative path, description); first match wins
    (r'^results/gpt2/', 'GPT-2 small language-model reference (IOI task, notebooks/gpt2; not EEG)'),
    (r'^results_test/validation_vs_test/', 'validation versus held-out test: every condition, agreement, findings F1-F8, checks'),
    (r'input_diagnostics/', 'earlier CBraMod input diagnostics (notebook 07): training-mean replacement of raw-input and embedding positions'),
    (r'head_group_supplement/', 'LaBraM-Base head-group supplement (groups A = heads 1-5, B = heads 6-10)'),
    (r'comparison/activation_patching/', 'cross-model activation-patching comparison (identical pairs, paired subject bootstrap)'),
    (r'comparison/head_group', 'size-matched head groups of both models (CBraMod S/T branches, LaBraM A/B halves)'),
    (r'comparison/', 'side-by-side comparison table of both models'),
    (r'activation_patching/pairs/', 'activation-patching pair manifest, strata, selection bias or joint correctness'),
    (r'activation_patching/', 'activation patching (natural cross-trial)'),
    (r'causal_tracing/noise/', 'causal-tracing noise: sigma, calibration audit, configuration'),
    (r'causal_tracing/', 'causal tracing (noise on the patch embedding, clean restoration)'),
    (r'mean_ablation/', 'mean ablation (train-only positional means)'),
    (r'zero_ablation/', 'zero ablation'),
    (r'baseline/', 'clean baseline'),
    (r'', 'study-level index, configuration or verification'),
]
FILE_ROLES = {'summary.csv': 'one row per condition (all metrics, CIs, p, q)', 'subject_effects.csv': 'per-subject effects of every condition',
              'confusion_matrices.csv': 'confusion counts per condition', 'conditions.csv': 'condition manifest', 'coverage.csv': 'coverage per family',
              'checks.json': 'every check of the notebook', 'run_config.json': 'configuration, hashes, fingerprints', 'verification.txt': 'independent verification report',
              'targets.csv': 'target definitions', 'all_conditions.csv': 'all conditions with the main metrics', 'aggregate_primary.csv': 'equal-weight mean of the 4 primary directions',
              'subject_pairs.csv': 'per-subject pair counts and gap sums', 'pair_manifest.csv': 'every base / source / control pair', 'nonadditivity.csv': 'observed minus sum of parts (descriptive)',
              'paired_contrasts.csv': 'predefined paired contrasts', 'class_recovery.csv': 'recovery per true class', 'controls.csv': 'positive controls', 'pilot.csv': 'pilot run',
              'cue_ablation_summary.csv': 'one row per masked input / embedding position set (BA drops, CIs)', 'conditions.csv.gz': 'every condition on both splits (gzip)',
              'findings.csv': 'predeclared findings F1-F8 on both splits', 'agreement.csv': 'agreement per model / method / family',
              'heads.csv': 'Exp 1: patching each of the 144 single heads', 'blocks.csv': 'Exp 2A: patching the 12 attention blocks and 12 MLPs',
              'subsystems.csv': 'Exp 2B: zero ablation (IOI accuracy, mean logit gap)', 'resid_pos.csv': 'Exp 3: residual stream, 13 depths x 14 token positions',
              'deep.csv': 'Exp 4: top-3 heads, whole head / pattern only / value only', 'comparison_three_way.csv': 'CBraMod vs LaBraM-Base vs GPT-2 summary table'}


def split_of(rel):
    if rel.startswith(GPT2):
        return 'reference'
    if rel.startswith('results_test/validation_vs_test/'):
        return 'comparison'
    return 'test' if rel.startswith('results_test/') else 'validation'


def describe(rel):
    area = next(d for p, d in DESCRIPTIONS if re.search(p, rel))
    role = FILE_ROLES.get(Path(rel).name, '')
    return f'{area}: {role}' if role else area


def catalog_paths():
    for base in SPLITS.values():
        for path in sorted(p for p in (ROOT / base).rglob('*') if p.is_file() and '__pycache__' not in p.parts):
            yield path.relative_to(ROOT).as_posix(), path


def build_catalog():
    entries = []
    for rel, path in catalog_paths():
        inner = rel.split('/', 1)[1]
        entry = dict(path=rel, split=split_of(rel), bytes=path.stat().st_size, sha256=sha256(path), kind=path.suffix[1:], description=describe(rel),
                     model='cbramod' if inner.startswith('cbramod/') else 'labram' if inner.startswith('labram/') else 'gpt2' if inner.startswith('gpt2/') else 'both',
                     study=('GPT-2 reference' if rel.startswith(GPT2) else 'input diagnostics' if 'input_diagnostics' in rel else 'head-group supplement' if 'head_group_supplement' in rel
                            else 'comparison' if inner.startswith(('comparison/', 'validation_vs_test/')) else 'original' if inner.startswith(('cbramod/', 'labram/')) else 'index'))
        if rel.endswith('.csv.gz'):                                                # read in the browser with DecompressionStream; script copy = text
            text = gzip.decompress(path.read_bytes()).decode()
            entry['kind'] = 'csv.gz'
            write_payload(DATA / 'files' / (rel + '.js'), 'file:' + rel, text)
            entry.update(rows=text.count('\n') - 1, columns=text.split('\n', 1)[0].split(','))
        elif path.suffix in ('.csv', '.json', '.txt', '.md', '.py'):
            text = path.read_text()
            write_payload(DATA / 'files' / (rel + '.js'), 'file:' + rel, text)
            if path.suffix == '.csv':
                head = pd.read_csv(path, nrows=0)
                entry.update(rows=sum(1 for _ in open(path)) - 1, columns=list(head.columns))
        else:                                                                       # png / xlsx: served as is
            (DATA / 'raw' / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, DATA / 'raw' / rel)
        entries.append(entry)
    for s in ('validation', 'test', 'comparison', 'reference'):
        sel = [e for e in entries if e['split'] == s]
        log(f'catalog: {len(sel)} {s} files ({sum(e["bytes"] for e in sel) / 2**20:.1f} MiB)')
    return entries


# ---- 2. condition registry from the manifests (one per split) --------------------------------------------------------------
def reader(split):
    base = ROOT / SPLITS[split]
    return lambda rel, **kw: pd.read_csv(base / rel, keep_default_na=False, na_values=[''], **kw)


def build_registry(split):
    """Every measured target condition of one split, from its result manifests (not a hand-written list): one 'set' per model /
    study / method / family (/ alpha), listing its targets (and directions with per-row status). Counts are checked against every
    coverage table of that split."""
    csv = reader(split)
    sets, counts = [], {}
    def add(model, study, method, family, source, targets, alpha=None, directions=None, status=None, controls=()):
        n = len(targets) * (len(directions) if directions else 1)
        sets.append(clean_json(dict(model=model, study=study, method=method, family=family, alpha=alpha, source=source, targets=list(targets),
                                    controls=list(controls), directions=directions, status=status, n=n)))
        key = f'{model}:{study}'
        counts[key] = counts.get(key, 0) + n
    for m in MODELS:
        for method, folder in (('zero', 'zero_ablation'), ('mean', 'mean_ablation')):
            s = csv(f'{m}/{folder}/summary.csv')
            add(m, 'original', method, 'main', f'{m}/{folder}/summary.csv', s.target_id)
        t = csv(f'{m}/causal_tracing/summary.csv')
        for alpha in (3.0, 5.0):
            ta = t[t.alpha == alpha]
            add(m, 'original', 'tracing', 'main', f'{m}/causal_tracing/summary.csv', ta.target_id, alpha=alpha,
                controls=ta[ta.is_control.astype(str) == 'True'].target_id)
        c = csv(f'{m}/activation_patching/conditions.csv')
        for family, g in c.groupby('family', sort=False):
            directions = list(dict.fromkeys(g.direction))
            targets = list(dict.fromkeys(g.target_id))
            status = {f'{r.direction}|{r.target_id}': r.status for r in g.itertuples() if r.status != 'complete'}
            add(m, 'original', 'patching', family, f'{m}/activation_patching/{family}/summary.csv', targets, directions=directions, status=status)
    sup = 'labram/head_group_supplement'
    for method, folder in (('zero', 'zero_ablation'), ('mean', 'mean_ablation')):
        add('labram', 'supplement', method, 'main', f'{sup}/{folder}/summary.csv', csv(f'{sup}/{folder}/summary.csv').target_id)
    t = csv(f'{sup}/causal_tracing/summary.csv')
    for alpha in (3.0, 5.0):
        ta = t[(t.alpha == alpha) & (t.is_control.astype(str) != 'True')]
        add('labram', 'supplement', 'tracing', 'main', f'{sup}/causal_tracing/summary.csv', ta.target_id, alpha=alpha)
    c = csv(f'{sup}/activation_patching/conditions.csv')
    for family, g in c.groupby('family', sort=False):
        status = {f'{r.direction}|{r.target_id}': r.status for r in g.itertuples() if r.status != 'complete'}
        add('labram', 'supplement', 'patching', family, f'{sup}/activation_patching/{family}/summary.csv', list(dict.fromkeys(g.target_id)),
            directions=list(dict.fromkeys(g.direction)), status=status)
    totals = {'cbramod': counts['cbramod:original'], 'labram_original': counts['labram:original'], 'labram_supplement': counts['labram:supplement']}
    totals['total'] = sum(totals.values())
    # cross-checks against every coverage / count table of this split
    cc = csv('comparison/condition_counts.csv')
    checks = []
    for m, name in MODELS.items():
        recorded = int(cc[(cc.model == name) & (cc.method == 'all')].completed.iloc[0])
        mine = sum(s['n'] for s in sets if s['model'] == m and s['study'] == 'original' and s['method'] != 'patching')
        checks.append((f'{m}: zero + mean + tracing conditions = comparison/condition_counts.csv', mine == recorded, f'{mine} vs {recorded}'))
        pc = csv(f'{m}/activation_patching/coverage.csv')
        mine = sum(s['n'] for s in sets if s['model'] == m and s['study'] == 'original' and s['method'] == 'patching')
        checks.append((f'{m}: patching target-direction rows = activation_patching/coverage.csv', mine == int(pc.rows.sum()) == int(pc.planned_rows.sum()),
                       f'{mine} vs {int(pc.rows.sum())}'))
        empty = sum(len(s['status'] or {}) for s in sets if s['model'] == m and s['method'] == 'patching')
        checks.append((f'{m}: patching rows not complete (empty or failed) = coverage.csv', empty == int(pc['empty'].sum() + pc.failed.sum()), f'{empty}'))
    sc = csv(f'{sup}/coverage.csv')
    checks.append(('supplement: 416 target conditions = head_group_supplement/coverage.csv', totals['labram_supplement'] ==
                   int(sc[(sc.method == 'all')].completed.iloc[0]) == 416, f'{totals["labram_supplement"]}'))
    for k, v in EXPECTED.items():
        checks.append((f'expected count {k} = {v} (verified from the manifests, not assumed)', totals[k] == v, f'{totals[k]}'))
    for name, ok, detail in checks:
        log(f'{"PASS" if ok else "FAIL"}  registry {split}: {name} ({detail})')
    return dict(sets=sets, totals=totals, checks=[dict(name=n, passed=bool(o), detail=d) for n, o, d in checks])


# ---- 3. study metadata ------------------------------------------------------------------------------------------------------
def run_config(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def split_core(split, registry):
    """Per-split part of the study index: trials, baselines, noise, configurations, registry."""
    csv, base = reader(split), ROOT / SPLITS[split]
    manifest = csv('labram/baseline/trial_manifest.csv')
    same = manifest.equals(csv('cbramod/baseline/trial_manifest.csv'))
    n, ns = EXPECTED_TRIALS[split]
    ok = same and len(manifest) == n and manifest.subject_id.nunique() == ns and manifest.label_id.isin(range(4)).all()
    log(f'{"PASS" if ok else "FAIL"}  {split}: trial manifests identical in both models ({len(manifest)} trials, {manifest.subject_id.nunique()} subjects)')
    baseline = {m: clean_json(csv(f'{m}/baseline/baseline_metrics.csv').iloc[0].to_dict()) for m in MODELS}
    noise = {}
    for m in MODELS:
        cfg = json.loads((base / m / 'causal_tracing' / 'noise' / 'noise_config.json').read_text())
        stats = json.loads((base / m / 'causal_tracing' / 'noise' / 'embedding_stats.json').read_text())
        pause = run_config(base / m / 'causal_tracing' / 'noise' / 'pause_rule.json')
        noise[m] = clean_json(dict(sigma=cfg.get('sigma', stats.get('std')), alphas=cfg.get('alphas'), noise_std=cfg.get('noise_std'),
                                   n_draws=cfg.get('n_draws'), noise_seed=cfg.get('noise_seed'), seed_rule=cfg.get('seed_rule'),
                                   generator=cfg.get('generator'), corruption=cfg.get('corruption'), quantity=stats.get('quantity'), pause_rule=pause or None))
    configs = {}
    for m in MODELS:
        rc = run_config(base / m / 'run_config.json')
        pc = run_config(base / m / 'activation_patching' / 'run_config.json')
        configs[m] = clean_json(dict(shared={k: v for k, v in rc.get('shared', {}).items() if k not in ('targets',)}, final=rc.get('final', {}),
                                     patching_final={k: v for k, v in pc.get('final', {}).items() if k not in ('coverage',)}, patching_verification=pc.get('verification', {})))
    sc = run_config(base / 'labram' / 'head_group_supplement' / 'run_config.json')
    configs['labram_supplement'] = clean_json(dict(supplement=sc.get('supplement', {}), final=sc.get('final', {}), verification=sc.get('verification', {})))
    pairs = csv('cbramod/activation_patching/pairs/pair_manifest.csv')
    pairs_same = pairs.equals(csv('labram/activation_patching/pairs/pair_manifest.csv'))
    log(f'{"PASS" if pairs_same else "FAIL"}  {split}: pair manifests identical in both models ({len(pairs)} pairs)')
    return dict(
        root=SPLITS[split] + '/', results_manifest_sha256=sha256(base / 'manifest.csv'),
        trials=dict(trial_id=manifest.trial_id.tolist(), subject_id=manifest.subject_id.tolist(), label_id=manifest.label_id.astype(int).tolist()),
        n_trials=len(manifest), subjects=sorted(manifest.subject_id.unique().tolist()), n_pairs=len(pairs),
        baseline=baseline, noise=noise, configs=configs, registry=registry,
        checks=[dict(name='trial manifests identical in both models', passed=bool(ok), detail=f'{len(manifest)} trials'),
                dict(name='pair manifests identical in both models', passed=bool(pairs_same), detail=f'{len(pairs)} pairs')])


def cross_split_checks(registries):
    """The two splits share one design: same targets, selected heads, electrodes, directions and condition sets."""
    v, t = reader('validation'), reader('test')
    checks = []
    for m in MODELS:
        checks.append((f'{m}: targets.csv identical on both splits', v(f'{m}/targets.csv').equals(t(f'{m}/targets.csv'))))
        for f in ('selected_head_targets.csv', 'residual_targets.csv'):
            checks.append((f'{m}: activation_patching/targets/{f} identical on both splits (validation-selected heads reused)',
                           v(f'{m}/activation_patching/targets/{f}').equals(t(f'{m}/activation_patching/targets/{f}'))))
    checks.append(('supplement targets.csv identical on both splits', v('labram/head_group_supplement/targets.csv').equals(t('labram/head_group_supplement/targets.csv'))))
    key = lambda s: (s['model'], s['study'], s['method'], s['family'], s['alpha'])
    a = {key(s): (s['targets'], s['directions'], s['controls']) for s in registries['validation']['sets']}
    b = {key(s): (s['targets'], s['directions'], s['controls']) for s in registries['test']['sets']}
    checks.append(('registry: the same condition sets, targets, directions and controls on both splits', a == b, f'{len(a)} sets'))
    for name, ok, *detail in checks:
        log(f'{"PASS" if ok else "FAIL"}  splits: {name}' + (f' ({detail[0]})' if detail else ''))
    return [dict(name=n, passed=bool(o), detail=d[0] if d else '') for n, o, *d in checks]


def build_gpt2():
    """GPT-2 reference metadata for its page: the architecture and calibration the notebook printed, and its 120 IOI prompt pairs,
    regenerated with the notebook's generator (same names, sentence frames, seed and loop) and checked against the example pair the
    notebook printed. The notebook kept every generated pair (all correct with a gap of at least 2 logits), in generation order.
    No model is run; the results themselves are read by the page from results/gpt2/."""
    import ast
    import random
    rng = random.Random(0)                                           # the notebook: SEED = 0; rng = random.Random(SEED)
    pairs = []
    for place, obj in GPT2_TEMPLATES:
        used = set()
        while len(used) < 30:
            n1, n2 = rng.sample(GPT2_NAMES, 2)
            if (n1, n2) not in used:
                used.add((n1, n2))
                pairs.append([n1, n2, place, obj])
    cells = json.loads(GPT2_NOTEBOOK.read_text())['cells']
    printed = '\n'.join(''.join(o.get('text', '')) for c in cells if c['cell_type'] == 'code' for o in c.get('outputs', []))
    find = lambda pattern: re.search(pattern, printed)
    n1, n2, place, obj = pairs[0]
    example, example_src = find(r'Example base: (.+)').group(1).strip(), find(r'Example src : (.+)').group(1).strip()
    kept = int(find(r'Kept (\d+) clean IOI pairs').group(1))
    ok = (example == f'When {n1} and {n2} went to the {place}, {n1} gave a {obj} to' and example_src == f'When {n1} and {n2} went to the {place}, {n2} gave a {obj} to'
          and kept == len(pairs) == len({tuple(p) for p in pairs}) == 120)
    check = dict(name='120 IOI prompt pairs regenerated with the notebook generator (seed 0): first pair = the example the notebook printed, all distinct',
                 passed=bool(ok), detail=example)
    log(f'{"PASS" if ok else "FAIL"}  gpt2: {check["name"]} ({example!r})')
    if not ok:
        raise SystemExit('GPT-2 prompt pairs do not match the notebook; not writing them')
    layers, heads, d_model, d_head = (int(find(r'(\d+) layers × (\d+) heads \(\d+\), d_model=(\d+), d_head=(\d+)').group(k)) for k in (1, 2, 3, 4))
    return dict(model='openai-community/gpt2', revision=find(r'openai-community/gpt2@(\w+)').group(1), layers=layers, heads=heads, d_model=d_model,
                d_head=d_head, task='indirect object identification (IOI; Wang et al., 2022), two candidate names: chance 50%', chance=0.5,
                pos_labels=GPT2_POS_LABELS, changed_pos=9, pairs=pairs, kept=kept,
                top3=ast.literal_eval(find(r'GPT-2 top 3 heads: (\[.*?\])').group(1)),
                calibration=ast.literal_eval(find(r"(\{'copy nothing'.*?\})").group(1)),
                notebook=GPT2_NOTEBOOK.relative_to(ROOT).as_posix(), checks=[check])


ARCH = {
    'cbramod': dict(name='CBraMod', checkpoint='epoch 32', layers=12, d_model=200, d_ffn=800, tokens=256, cls=False, branches=['S', 'T'],
                    heads_per_branch=4, head_dim=25, heads_per_layer=8, layer_scale=False, norm='pre-norm (norm_first=True)',
                    encoder='patch embedding: CNN on each 1-s patch + FFT magnitude spectrum, summed; asymmetric conditional positional encoding (depthwise conv over electrodes x seconds)',
                    attention='criss-cross: features 0-99 go to 4 spatial heads (attend across the 64 electrodes at each second), features 100-199 to 4 temporal heads (attend across the 4 seconds of each electrode); each branch has its own out_proj',
                    head_site='head output Z_h (input of the branch out_proj, bias kept)', ffn_site='linear2 output (bias included), before the residual addition',
                    noise_site='output of the patch embedding (after the positional encoding): E + alpha*sigma*epsilon, epsilon [64, 4, 200]',
                    residual='depth 0 = patch-embedding output (input of block 1); depth d = output of block d; [64, 4, 200]',
                    token_layout='[electrode 64, second 4, feature 200]', pretraining='TUEG (Temple University EEG corpus)'),
    'labram': dict(name='LaBraM-Base', checkpoint='epoch 49', layers=12, d_model=200, d_ffn=800, tokens=257, cls=True, branches=['A', 'B'],
                   heads_per_branch=5, head_dim=20, heads_per_layer=10, layer_scale=True, norm='pre-norm with learned layer scale gamma_1, gamma_2',
                   encoder='temporal convolution of each 1-s patch, class token, learned electrode and time embeddings',
                   attention='one 10-head attention over all 257 tokens (class token + 64 electrodes x 4 seconds); q/k normalisation; heads concatenated, then proj. Groups A (heads 1-5) and B (heads 6-10) are arbitrary fixed halves, not spatial / temporal branches',
                   head_site='head output Z_h (slice of the attn.proj input, proj bias kept), all 257 tokens incl. the class token',
                   ffn_site='mlp output (fc2 bias included), before gamma_2 and the residual addition',
                   noise_site='output of patch_embed (temporal convolution), before the class token and electrode / time embeddings: E + alpha*sigma*epsilon, epsilon [256, 200]',
                   residual='depth 0 = input of block 1 (after embeddings, class token included); depth d = output of block d; [257, 200]',
                   token_layout='[token 257 = class token + 64 electrodes x 4 seconds (token 1 + 4c + s), feature 200]',
                   pretraining='LaBraM pretraining corpus, which includes the EEG Motor Movement/Imagery Dataset (PhysioNet-MI source)'),
    'classifier': 'shared in this project: Rearrange [64, 4, 200] -> 51,200 -> Linear 800 -> ELU -> Linear 200 -> ELU -> Linear 4 (CBraMod all_patch_reps); LaBraM feeds its 256 patch tokens (class token dropped) reshaped to [64, 4, 200]',
    'input': '64 electrodes x 4 one-second patches x 200 samples (200 Hz), high-pass 0.3 Hz, 60 Hz notch; model input = microvolts / 100',
}


def build_core(catalog, registries, cross):
    v = reader('validation')
    electrodes = v('cbramod/activation_patching/targets/residual_targets.csv')
    electrodes = electrodes[electrodes.state_kind == 'electrode'].drop_duplicates('position').sort_values('position').label.tolist()
    targets = {m: clean_json(v(f'{m}/targets.csv').to_dict('list')) for m in MODELS}
    targets['labram_supplement'] = clean_json(v('labram/head_group_supplement/targets.csv').to_dict('list'))
    directions = []
    for b, s, kind in [(0, 1, 'primary'), (1, 0, 'primary'), (2, 3, 'primary'), (3, 2, 'primary'), (0, 2, 'exploratory'), (0, 3, 'exploratory'),
                       (1, 2, 'exploratory'), (1, 3, 'exploratory'), (2, 0, 'exploratory'), (2, 1, 'exploratory'), (3, 0, 'exploratory'), (3, 1, 'exploratory')]:
        directions.append(dict(id=f'{CLASSES[b]}<-{CLASSES[s]}', base=b, source=s, kind=kind))
    selected = {m: v(f'{m}/activation_patching/targets/selected_head_targets.csv').drop_duplicates('head')['head'].tolist() for m in MODELS}
    core = dict(
        # no build time or commit here: the file is committed (GitHub Pages) and must only change when the result folders change
        meta=dict(source='results/ (validation) and results_test/ (held-out test), Git-tracked aggregate tables; trial-level data only in the local build',
                  upstream=dict(cbramod=git(UPSTREAM['cbramod'], 'rev-parse', '--short', 'HEAD') or 'b9e9610', labram=git(UPSTREAM['labram'], 'rev-parse', '--short', 'HEAD') or 'c431221')),
        classes=CLASSES, class_short=['L fist', 'R fist', 'both fists', 'both feet'], electrodes=electrodes,
        targets=targets, directions=directions, selected_heads=selected, arch=ARCH, models=MODELS,
        splits={s: split_core(s, registries[s]) for s in SPLITS}, cross_split_checks=cross, catalog=catalog, gpt2=build_gpt2(),
    )
    write_payload(DATA / 'core.js', 'core', clean_json(core))
    log(f'core: {(DATA / "core.js").stat().st_size / 2**20:.2f} MiB')
    return core


# ---- 4. local trial-level data (never in Git, not in the shareable bundle) ---------------------------------------------------
def build_local(split, eeg_ids):
    three, patch, supp = study_dirs(split)
    if not all(p.is_dir() for p in (*three.values(), *patch.values(), supp)):
        log(f'local {split}: study folders not found -> aggregate-only for this split')
        return None
    csv = reader(split)
    manifest = csv('labram/baseline/trial_manifest.csv')
    ids = manifest.trial_id.tolist()
    out = LOCAL / split
    meta = dict(models={}, n_trials=len(ids))
    count = 0
    for m in MODELS:
        info = {}
        with np.load(three[m] / 'baseline' / 'clean_logits.npz') as f:
            assert f['trial_ids'].tolist() == ids
            info['clean'] = b64(f['logits'])
        with np.load(three[m] / 'tracing' / 'corrupted_logits.npz') as f:
            assert f['trial_ids'].tolist() == ids
            info['corrupted'] = b64(f['logits'])
            info['fixed_competitor'] = f['fixed_competitor'].tolist()
        for method in ('zero', 'mean'):
            sources = [three[m] / method / 'logits.npz'] + ([supp / method / 'logits.npz'] if m == 'labram' else [])
            for src in sources:
                with np.load(src) as f:
                    assert f['trial_ids'].tolist() == ids
                    for k, t in enumerate(f['target_ids'].tolist()):
                        write_payload(out / 'logits' / m / method / (safe(t) + '.js'), f'logits:{split}/{m}/{method}/{t}', b64(f['logits'][k]))
                        count += 1
        sources = [(three[m] / 'tracing' / 'restored_logits.npz', False)] + ([(supp / 'tracing' / 'restored_logits.npz', True)] if m == 'labram' else [])
        for src, supplement in sources:
            with np.load(src) as f:
                assert f['trial_ids'].tolist() == ids
                logits = f['logits']
                for k, (a, t) in enumerate(zip(f['alphas'].tolist(), f['target_ids'].tolist())):
                    if supplement and (t == 'EMB' or t.endswith('-STATE')):
                        continue                                                        # control re-runs: the original's (bit-identical) are used
                    write_payload(out / 'logits' / m / 'tracing' / f'alpha{a:g}' / (safe(t) + '.js'), f'logits:{split}/{m}/tracing/alpha{a:g}/{t}', b64(logits[k]))
                    count += 1
        families = {}
        for family in ('main_primary', 'main_exploratory', 'residual', 'selected_heads'):
            sources = [patch[m] / 'logits' / f'{family}.npz'] + ([supp / 'activation_patching' / 'logits' / f'{family}.npz']
                                                                  if m == 'labram' and family.startswith('main') else [])
            for i, src in enumerate(sources):
                with np.load(src) as f:
                    if i == 0:
                        families[family] = dict(pair_ids=f['pair_ids'].tolist(), base_clean=b64(f['base_clean']), source_clean=b64(f['source_clean']),
                                                control_clean=b64(f['control_clean']))
                    else:                                                               # the supplement used the same pairs, in the same order
                        assert f['pair_ids'].tolist() == families[family]['pair_ids']
                        assert np.array_equal(f['base_clean'], np.frombuffer(base64.b64decode(families[family]['base_clean']['b64']), '<f4').reshape(-1, 4))
                    for k, t in enumerate(f['target_ids'].tolist()):
                        write_payload(out / 'logits' / m / 'patching' / family / (safe(t) + '.js'), f'logits:{split}/{m}/patching/{family}/{t}',
                                      dict(real=b64(f['real'][k]), control=b64(f['control'][k])))
                        count += 1
        info['patching'] = families
        meta['models'][m] = info
        log(f'local {split} {m}: logits files written ({count} so far), clean / corrupted logits')
    eeg_ids.update(ids)
    meta['presets'] = presets(split, meta)
    write_payload(out / 'meta.js', f'local:{split}', clean_json(meta))
    log(f'local {split}: {count} logits files; {(out / "meta.js").stat().st_size / 2**20:.1f} MiB meta')
    return meta


def build_means():
    """Training means used by mean ablation (the same arrays served both splits); shown on the mean-ablation page (local build)."""
    three, _, _ = study_dirs('validation')
    if not all((three[m] / 'means').is_dir() for m in MODELS):
        return False
    for m in MODELS:
        with np.load(three[m] / 'means' / 'head_means.npz') as f:
            for h in f.files:
                write_payload(LOCAL / 'means' / m / (safe(h) + '.js'), f'mean:{m}/{h}', dict(b64(f[h]), axes='[token position, head dimension]'
                              if m == 'labram' else ('[second, electrode, head dimension]' if '-S-' in h else '[electrode, second, head dimension]')))
        with np.load(three[m] / 'means' / 'ffn_means.npz') as f:
            for layer in range(f['ffn'].shape[0]):
                write_payload(LOCAL / 'means' / m / f'L{layer + 1:02d}-FFN.js', f'mean:{m}/L{layer + 1:02d}-FFN', dict(b64(f['ffn'][layer]), axes=str(f['axes'])))
    log('local: training means of every head and FFN (both models)')
    return True


def build_eeg(ids):
    if not LMDB_DIR.is_dir() or not ids:
        return False
    import lmdb
    labels = {}
    for split in SPLITS:
        man = reader(split)('labram/baseline/trial_manifest.csv')
        labels.update(dict(zip(man.trial_id, man.label_id.astype(int))))
    env = lmdb.open(str(LMDB_DIR), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin(write=False) as txn:
            for trial in sorted(ids):                                                 # validation and test trials of the manifests only
                pair = pickle.loads(txn.get(trial.encode()))
                x = np.asarray(pair['sample'], dtype=np.float64) / 100                  # exactly the loader: sample / 100, then float32
                assert x.shape == (64, 4, 200) and int(pair['label']) == labels[trial]
                write_payload(LOCAL / 'eeg' / (trial + '.js'), f'eeg:{trial}', dict(b64(x.astype(np.float32)), unit='model input = microvolts / 100',
                                                                                     axes='[electrode 64, second 4, sample 200]', fs=200))
    finally:
        env.close()
    log(f'local: EEG of {len(ids)} trials (model input, float32)')
    return True


def presets(split, meta):
    """Reproducible example trials / pairs for the walkthroughs (rules recorded; illustrative, not evidence)."""
    csv = reader(split)
    manifest = csv('labram/baseline/trial_manifest.csv')
    y = manifest.label_id.to_numpy()
    clean = {m: np.frombuffer(base64.b64decode(meta['models'][m]['clean']['b64']), '<f4').reshape(-1, 4).astype(np.float64) for m in MODELS}
    def margin(z):
        rest = z.copy()
        rest[np.arange(len(y)), y] = -np.inf
        return z[np.arange(len(y)), y] - rest.max(1)
    mg = {m: margin(z) for m, z in clean.items()}
    correct = np.all([z.argmax(1) == y for z in clean.values()], axis=0)
    good = np.flatnonzero(correct & (mg['cbramod'] >= 1) & (mg['labram'] >= 1))
    wrong = np.flatnonzero(np.all([z.argmax(1) != y for z in clean.values()], axis=0))
    pairs = csv('labram/activation_patching/pairs/pair_manifest.csv')
    pair = pairs[pairs.in_residual_subset.astype(str).eq('True') & pairs.matched_control.astype(str).eq('True')].iloc[0]
    return dict(trial_correct=manifest.trial_id[good[0]], trial_incorrect=manifest.trial_id[wrong[0]], pair=pair.pair_id,
                rules=dict(trial_correct=f'first {split} trial (manifest order) that both models classify correctly with a true-class margin of at least 1 logit',
                           trial_incorrect=f'first {split} trial (manifest order) that both models misclassify',
                           pair=f'first {split} pair (pair_id order) of the residual subset with a matched same-class control donor (shared by both models)'))


# ---- 5. offline bundle (the website's layout: index.html + poster/, project/ + images, explorer/ + assets, data) -------------
def build_share(core):
    target = DIST / 'cbramod-labram-explorer'
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copy2(ROOT / 'index.html', target / 'index.html')                     # front page: the animated summary poster
    (target / 'poster').mkdir()
    shutil.copy2(ROOT / 'poster' / 'data.js', target / 'poster' / 'data.js')      # its numbers (poster/build_data.py)
    (target / 'project').mkdir()
    shutil.copy2(ROOT / 'project' / 'index.html', target / 'project' / 'index.html')   # project page (web poster)
    shutil.copytree(ROOT / 'project' / 'images', target / 'project' / 'images')
    (target / 'explorer').mkdir()
    shutil.copy2(HERE / 'index.html', target / 'explorer' / 'index.html')         # the explorer
    shutil.copytree(HERE / 'assets', target / 'explorer' / 'assets')
    shutil.copytree(DATA, target / 'explorer' / 'data', ignore=shutil.ignore_patterns('build_report.*'))
    # this copy reads everything from the script files next to it (no result folders): mark it as the offline bundle
    write_payload(target / 'explorer' / 'data' / 'core.js', 'core', clean_json(dict(core, meta=dict(core['meta'], bundle='share'))))
    (target / 'README.txt').write_text(
        'CBraMod x LaBraM research explorer - shareable aggregate-only build\n\n'
        'Open index.html in a web browser for the front page (an animated summary poster), project/index.html for the project\n'
        'page or explorer/index.html for the interactive explorer (double-click works; no GPU, model weights or Python needed;\n'
        'the project page loads its fonts from Google Fonts when online).\n'
        'Alternatively serve it locally:  python -m http.server 8000 --bind 127.0.0.1  and open http://127.0.0.1:8000/\n\n'
        'This bundle contains the complete recorded results for all trials of the validation and held-out test splits (aggregate\n'
        'tables from the Git-tracked results/ and results_test/ folders). Single-trial EEG and outputs are not included, so the\n'
        '"example trial" panels are omitted.\n')
    archive = DIST / 'cbramod-labram-explorer.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(target.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(DIST))
    log(f'share: {target.relative_to(ROOT)} ({sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 2**20:.1f} MiB), '
        f'zip {archive.stat().st_size / 2**20:.1f} MiB')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--share', action='store_true', help='also build the shareable aggregate-only bundle in explorer/dist/')
    parser.add_argument('--no-local', action='store_true', help='skip the local trial-level data')
    args = parser.parse_args()
    for d in (DATA,) + (() if args.no_local else (LOCAL,)):
        if d.exists():
            shutil.rmtree(d)
    catalog = build_catalog()
    registries = {s: build_registry(s) for s in SPLITS}
    cross = cross_split_checks(registries)
    core = build_core(catalog, registries, cross)
    local = {}
    if not args.no_local:
        eeg_ids = set()
        for s in SPLITS:
            meta = build_local(s, eeg_ids)
            if meta:
                local[s] = True
        if local:
            build_means()
            build_eeg(eeg_ids)
            write_payload(LOCAL / 'meta.js', 'local:meta', dict(splits=sorted(local), eeg=LMDB_DIR.is_dir(), means=(LOCAL / 'means').is_dir()))
    if args.share:
        build_share(core)
    checks = [c for s in SPLITS for c in registries[s]['checks']] + cross + [c for s in SPLITS for c in core['splits'][s]['checks']] + core['gpt2']['checks']
    report = dict(built_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), repo_commit=git(ROOT, 'rev-parse', '--short', 'HEAD'),
                  log=LOG, checks=checks, totals={s: registries[s]['totals'] for s in SPLITS}, local=sorted(local))
    (DATA / 'build_report.json').write_text(json.dumps(report, indent=2))
    failed = [c for c in checks if not c['passed']]
    print(f'\nbuild {"FAILED" if failed else "complete"}: {", ".join(f"{s} {registries[s]["totals"]["total"]}" for s in SPLITS)} target conditions; '
          f'local trial data: {", ".join(sorted(local)) or "none"}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
