"""Data builder of the CBraMod x LaBraM research explorer (the website is index.html at the repository root).

    python explorer/build.py            # study index + offline copies of results/ + local trial-level data (if present)
    python explorer/build.py --share    # also writes the offline, aggregate-only bundle explorer/dist/ (+ .zip)

Everything the website shows comes from files written by the completed studies: the Git-tracked results/ tree (aggregate tables,
the source of every statistic) and, for the local presentation build only, the raw arrays kept outside Git (validation EEG from the
LMDB, saved logits, stored training means). Nothing is recomputed or rerun; no model, GPU or test data is used.

Outputs:
  explorer/data/core.js          study index (registry, targets, trials, catalog); deterministic, committed: GitHub Pages needs it
  explorer/data/files/, raw/     copies of results/ as script files, for pages opened from disk (file://); not in Git
  explorer/local/                trial-level example data (private); not in Git
  explorer/dist/                 offline bundle and zip; not in Git
Over HTTP (GitHub Pages, python -m http.server) the website reads the tables directly from results/.
"""
import argparse
import base64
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
RESULTS = ROOT / 'results'
DATA, LOCAL, DIST = HERE / 'data', HERE / 'local', HERE / 'dist'
MODELS = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
CLASSES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']
STUDY = {'cbramod': ROOT / 'CBraMod-MI' / 'results', 'labram': ROOT / 'LaBraM-MI' / 'results'}
THREE = {k: v / 'final_three_methods' / 'seed_3407' / 'validation' for k, v in STUDY.items()}
PATCH = {k: v / 'activation_patching' / 'seed_3407' / 'validation' for k, v in STUDY.items()}
SUPP = STUDY['labram'] / 'head_group_supplement' / 'seed_3407' / 'validation'
LMDB_DIR = ROOT / 'CBraMod-MI' / 'data' / 'physionet_mi' / 'processed_average'
UPSTREAM = {'cbramod': ROOT.parent / 'CBraMod', 'labram': ROOT.parent / 'LaBraM'}
EXPECTED = {'cbramod': 7054, 'labram_original': 7022, 'labram_supplement': 416, 'gpt2': 363, 'total': 14855}

# GPT-2 small on IOI (language-model reference; notebooks/gpt2/01_gpt2_ioi_comparison.ipynb, results/gpt2/). The prompt generator
# below is the notebook's (same names, templates, seed and loop), so the 120 pairs are the exact experiment inputs; build_gpt2()
# checks them against the example the notebook printed. No model is run here.
GPT2_NOTEBOOK = ROOT / 'notebooks' / 'gpt2' / '01_gpt2_ioi_comparison.ipynb'
GPT2_NAMES = ['Mary', 'John', 'Sarah', 'James', 'Emily', 'David', 'Anna', 'Paul', 'Lisa', 'Mark', 'Laura', 'Peter', 'Emma', 'Luke', 'Rachel', 'Adam',
              'Grace', 'Alex', 'Claire', 'Ryan', 'Julia', 'Eric', 'Hannah', 'Brian']
GPT2_TEMPLATES = [('store', 'drink'), ('park', 'ball'), ('office', 'book'), ('cafe', 'letter')]
GPT2_POS_LABELS = ['When', '[N1]', 'and', '[N2]', 'went', 'to', 'the', '[PLACE]', ',', '[S2]', 'gave', 'a', '[OBJ]', 'to']
GPT2_ZERO = {'ALL-HEADS': 'Zero ALL 144 attention heads', 'ffn0': 'Zero ffn0 only (Layer 0 MLP)', 'ALL-FFN': 'Zero ALL 12 FFNs',
             'ALL-HEADS+ALL-FFN': 'Zero all heads + all FFNs'}
GPT2_BASELINE = 'Baseline (untouched)'
GPT2_FAMILIES = {'single_heads': 'gpt2/heads.csv', 'blocks': 'gpt2/blocks.csv', 'residual_positions': 'gpt2/resid_pos.csv', 'top3_heads': 'gpt2/deep.csv'}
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


# ---- 1. catalog and mirrored files ------------------------------------------------------------------------------------------
DESCRIPTIONS = [  # (pattern on the path, description); first match wins
    (r'^gpt2/', 'GPT-2 small language-model reference (IOI task; separate notebook, not EEG)'),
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
    (r'baseline/', 'clean validation baseline'),
    (r'', 'study-level index, configuration or verification'),
]
FILE_ROLES = {'heads.csv': 'Exp 1: patching each of the 144 heads (effect, 95% CI, p, FDR, flip)', 'blocks.csv': 'Exp 2A: patching each attention and MLP block',
              'subsystems.csv': 'Exp 2B: zero ablation (IOI accuracy, mean logit gap)', 'resid_pos.csv': 'Exp 3: residual stream, 13 depths x 14 token positions',
              'deep.csv': 'Exp 4: top-3 heads, full / pattern / value', 'comparison_three_way.csv': 'CBraMod vs LaBraM-Base vs GPT-2 summary table',
              'summary.csv': 'one row per condition (all metrics, CIs, p, q)', 'subject_effects.csv': 'per-subject effects of every condition',
              'confusion_matrices.csv': 'confusion counts per condition', 'conditions.csv': 'condition manifest', 'coverage.csv': 'coverage per family',
              'checks.json': 'every check of the notebook', 'run_config.json': 'configuration, hashes, fingerprints', 'verification.txt': 'independent verification report',
              'targets.csv': 'target definitions', 'all_conditions.csv': 'all conditions with the main metrics', 'aggregate_primary.csv': 'equal-weight mean of the 4 primary directions',
              'subject_pairs.csv': 'per-subject pair counts and gap sums', 'pair_manifest.csv': 'every base / source / control pair', 'nonadditivity.csv': 'observed minus sum of parts (descriptive)',
              'paired_contrasts.csv': 'predefined paired contrasts', 'class_recovery.csv': 'recovery per true class', 'controls.csv': 'positive controls', 'pilot.csv': 'pilot run'}


def describe(rel):
    area = next(d for p, d in DESCRIPTIONS if re.search(p, rel))
    role = FILE_ROLES.get(Path(rel).name, '')
    return f'{area}: {role}' if role else area


def build_catalog():
    entries = []
    for path in sorted(p for p in RESULTS.rglob('*') if p.is_file() and '__pycache__' not in p.parts):
        rel = path.relative_to(RESULTS).as_posix()
        entry = dict(path=rel, bytes=path.stat().st_size, sha256=sha256(path), kind=path.suffix[1:], description=describe(rel),
                     model='cbramod' if rel.startswith('cbramod/') else 'labram' if rel.startswith('labram/') else 'gpt2' if rel.startswith('gpt2/') else 'both',
                     study='head-group supplement' if 'head_group_supplement' in rel else 'comparison' if rel.startswith('comparison/') else
                     'GPT-2 reference' if rel.startswith('gpt2/') else 'original' if rel.startswith(('cbramod/', 'labram/')) else 'index')
        if path.suffix in ('.csv', '.json', '.txt', '.md', '.py'):
            text = path.read_text()
            write_payload(DATA / 'files' / (rel + '.js'), 'file:' + rel, text)
            if path.suffix == '.csv':
                head = pd.read_csv(path, nrows=0)
                entry.update(rows=sum(1 for _ in open(path)) - 1, columns=list(head.columns))
        else:                                                                       # png / xlsx: served as is
            (DATA / 'raw' / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, DATA / 'raw' / rel)
        entries.append(entry)
    log(f'catalog: {len(entries)} files from results/ ({sum(e["bytes"] for e in entries) / 2**20:.1f} MiB)')
    return entries


# ---- 2. condition registry from the manifests ------------------------------------------------------------------------------
def csv(rel, **kw):
    return pd.read_csv(RESULTS / rel, keep_default_na=False, na_values=[''], **kw)


def build_registry():
    """Every measured target condition, from the result manifests (not a hand-written list): one 'set' per model / study / method /
    family (/ alpha), listing its targets (and directions with per-row status). Counts are checked against every coverage table."""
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
    # GPT-2 reference: one set per exported table; zero ablation = the 4 intervention rows of subsystems.csv (baseline excluded)
    g_sub = csv('gpt2/subsystems.csv')
    add('gpt2', 'gpt2_reference', 'zero', 'main', 'gpt2/subsystems.csv', [t for t, label in GPT2_ZERO.items() if label in set(g_sub.condition)])
    for family, path in GPT2_FAMILIES.items():
        add('gpt2', 'gpt2_reference', 'patching', family, path, csv(path)['name'])
    totals = {'cbramod': counts['cbramod:original'], 'labram_original': counts['labram:original'], 'labram_supplement': counts['labram:supplement'],
              'gpt2': counts['gpt2:gpt2_reference']}
    totals['total'] = sum(totals.values())
    # cross-checks against every coverage / count table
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
    # GPT-2 has no coverage table: recount from the exported CSVs (every row a completed condition; values present)
    g_rows = {f: csv(p) for f, p in GPT2_FAMILIES.items()}
    shape_ok = (len(g_rows['single_heads']) == 144 and len(g_rows['blocks']) == 24 and len(g_rows['residual_positions']) == 13 * 14 and len(g_rows['top3_heads']) == 9
                and all(t['effect'].notna().all() and t['name'].is_unique for t in g_rows.values()))
    checks.append(('gpt2: 144 heads + 24 blocks + 13 x 14 residual positions + 9 top-3-head variants, all with values', shape_ok,
                   ' + '.join(str(len(t)) for t in g_rows.values())))
    checks.append(('gpt2: 4 zero-ablation rows + baseline in subsystems.csv', len(g_sub) == 5 and GPT2_BASELINE in set(g_sub.condition)
                   and set(GPT2_ZERO.values()) <= set(g_sub.condition), f'{len(g_sub) - 1} + baseline'))
    for k, v in EXPECTED.items():
        checks.append((f'expected count {k} = {v} (verified from the manifests, not assumed)', totals[k] == v, f'{totals[k]}'))
    for name, ok, detail in checks:
        log(f'{"PASS" if ok else "FAIL"}  registry: {name} ({detail})')
    return dict(sets=sets, totals=totals, checks=[dict(name=n, passed=bool(o), detail=d) for n, o, d in checks])


# ---- 3. study metadata ------------------------------------------------------------------------------------------------------
def build_gpt2():
    """GPT-2 reference metadata: architecture (printed by the notebook; MLP width, vocabulary and context from the GPT-2 small config),
    the 120 IOI prompt pairs (regenerated with the notebook's seeded generator, checked against what the notebook printed) and the
    calibration the notebook printed (not in the CSVs). No model is run."""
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
    n1, n2, place, obj = pairs[0]
    example = re.search(r'Example base: (.+)', printed).group(1).strip()
    example_src = re.search(r'Example src : (.+)', printed).group(1).strip()
    kept = int(re.search(r'Kept (\d+) clean IOI pairs', printed).group(1))
    arch = re.search(r'(\d+) layers × (\d+) heads \((\d+)\), d_model=(\d+), d_head=(\d+)', printed)
    ok = (example == f'When {n1} and {n2} went to the {place}, {n1} gave a {obj} to' and example_src == f'When {n1} and {n2} went to the {place}, {n2} gave a {obj} to'
          and kept == len(pairs) == len({tuple(p) for p in pairs}) == 120)
    log(f'{"PASS" if ok else "FAIL"}  gpt2: 120 IOI prompt pairs regenerated with the notebook generator (seed 0) match the notebook (first pair: {example!r})')
    if not ok:
        raise SystemExit('GPT-2 prompts do not match the notebook; not writing them')
    layers, heads, _, d_model, d_head = map(int, arch.groups())
    return dict(model='openai-community/gpt2', revision='607a30d', layers=layers, heads=heads, d_model=d_model, d_head=d_head,
                d_mlp=4 * d_model, vocab=50257, n_ctx=1024, task='IOI (Wang et al., 2022), two candidate names: chance 50%',
                pos_labels=GPT2_POS_LABELS, changed_pos=9, pairs=pairs, kept=kept,
                top3=ast.literal_eval(re.search(r'GPT-2 top 3 heads: (\[.*?\])', printed).group(1)),
                calibration=ast.literal_eval(re.search(r"(\{'copy nothing'.*?\})", printed).group(1)),
                zero=GPT2_ZERO, baseline=GPT2_BASELINE, notebook=GPT2_NOTEBOOK.relative_to(ROOT).as_posix(), families=GPT2_FAMILIES)


def run_config(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def build_core(catalog, registry):
    manifest = csv('labram/baseline/trial_manifest.csv')
    same = manifest.equals(csv('cbramod/baseline/trial_manifest.csv'))
    log(f'{"PASS" if same else "FAIL"}  trial manifests identical in both models ({len(manifest)} validation trials)')
    electrodes = csv('cbramod/activation_patching/targets/residual_targets.csv')
    electrodes = electrodes[electrodes.state_kind == 'electrode'].drop_duplicates('position').sort_values('position').label.tolist()
    baseline = {m: clean_json(csv(f'{m}/baseline/baseline_metrics.csv').iloc[0].to_dict()) for m in MODELS}
    targets = {m: clean_json(csv(f'{m}/targets.csv').to_dict('list')) for m in MODELS}
    targets['labram_supplement'] = clean_json(csv('labram/head_group_supplement/targets.csv').to_dict('list'))
    noise = {}
    for m in MODELS:
        cfg = json.loads((RESULTS / m / 'causal_tracing' / 'noise' / 'noise_config.json').read_text())
        stats = json.loads((RESULTS / m / 'causal_tracing' / 'noise' / 'embedding_stats.json').read_text())
        noise[m] = clean_json(dict(sigma=cfg.get('sigma', stats.get('std')), alphas=cfg.get('alphas'), noise_std=cfg.get('noise_std'),
                                   n_draws=cfg.get('n_draws'), noise_seed=cfg.get('noise_seed'), seed_rule=cfg.get('seed_rule'),
                                   generator=cfg.get('generator'), corruption=cfg.get('corruption'), quantity=stats.get('quantity')))
    configs = {}
    for m in MODELS:
        rc = run_config(RESULTS / m / 'run_config.json')
        pc = run_config(RESULTS / m / 'activation_patching' / 'run_config.json')
        configs[m] = clean_json(dict(shared=rc.get('shared', {}), final=rc.get('final', {}), patching_final={k: v for k, v in pc.get('final', {}).items()
                                     if k not in ('coverage',)}, patching_verification=pc.get('verification', {})))
    sc = run_config(RESULTS / 'labram' / 'head_group_supplement' / 'run_config.json')
    configs['labram_supplement'] = clean_json(dict(supplement=sc.get('supplement', {}), final=sc.get('final', {}), verification=sc.get('verification', {})))
    directions = []
    for b, s, kind in [(0, 1, 'primary'), (1, 0, 'primary'), (2, 3, 'primary'), (3, 2, 'primary'), (0, 2, 'exploratory'), (0, 3, 'exploratory'),
                       (1, 2, 'exploratory'), (1, 3, 'exploratory'), (2, 0, 'exploratory'), (2, 1, 'exploratory'), (3, 0, 'exploratory'), (3, 1, 'exploratory')]:
        directions.append(dict(id=f'{CLASSES[b]}<-{CLASSES[s]}', base=b, source=s, kind=kind))
    selected = {m: csv(f'{m}/activation_patching/targets/selected_head_targets.csv').drop_duplicates('head')['head'].tolist() for m in MODELS}
    arch = {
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
        'input': 'validation trial: 64 electrodes x 4 one-second patches x 200 samples (200 Hz), high-pass 0.3 Hz, 60 Hz notch; model input = microvolts / 100',
    }
    core = dict(
        # no build time or commit here: the file is committed (GitHub Pages) and must only change when results/ changes
        meta=dict(results_manifest_sha256=sha256(RESULTS / 'manifest.csv'), source='results/ (Git-tracked aggregate tables); trial-level data only in the local build',
                  upstream=dict(cbramod=git(UPSTREAM['cbramod'], 'rev-parse', '--short', 'HEAD') or 'b9e9610', labram=git(UPSTREAM['labram'], 'rev-parse', '--short', 'HEAD') or 'c431221')),
        classes=CLASSES, class_short=['L fist', 'R fist', 'both fists', 'both feet'], electrodes=electrodes,
        trials=clean_json(manifest.to_dict('list')), subjects=sorted(manifest.subject_id.unique().tolist()),
        baseline=baseline, targets=targets, noise=noise, configs=configs, directions=directions, selected_heads=selected, arch=arch,
        registry=registry, catalog=catalog, models=MODELS, gpt2=build_gpt2(),
    )
    write_payload(DATA / 'core.js', 'core', clean_json(core))
    log(f'core: {len(manifest)} trials, {len(directions)} directions -> {(DATA / "core.js").stat().st_size / 2**20:.1f} MiB')
    return core


# ---- 4. local trial-level data (never in Git, not in the shareable bundle) ---------------------------------------------------
def build_local(registry):
    if not all(p.is_dir() for p in (*THREE.values(), *PATCH.values(), SUPP)):
        log('local: study folders not found -> aggregate-only build')
        return None
    manifest = csv('labram/baseline/trial_manifest.csv')
    ids = manifest.trial_id.tolist()
    meta = dict(models={}, eeg=False, n_trials=len(ids))
    count = 0
    for m in MODELS:
        info = {}
        with np.load(THREE[m] / 'baseline' / 'clean_logits.npz') as f:
            assert f['trial_ids'].tolist() == ids
            info['clean'] = b64(f['logits'])
        with np.load(THREE[m] / 'tracing' / 'corrupted_logits.npz') as f:
            assert f['trial_ids'].tolist() == ids
            info['corrupted'] = b64(f['logits'])
            info['fixed_competitor'] = f['fixed_competitor'].tolist()
        for method in ('zero', 'mean'):
            sources = [THREE[m] / method / 'logits.npz'] + ([SUPP / method / 'logits.npz'] if m == 'labram' else [])
            for src in sources:
                with np.load(src) as f:
                    assert f['trial_ids'].tolist() == ids
                    for k, t in enumerate(f['target_ids'].tolist()):
                        write_payload(LOCAL / 'logits' / m / method / (safe(t) + '.js'), f'logits:{m}/{method}/{t}', b64(f['logits'][k]))
                        count += 1
        sources = [(THREE[m] / 'tracing' / 'restored_logits.npz', False)] + ([(SUPP / 'tracing' / 'restored_logits.npz', True)] if m == 'labram' else [])
        for src, supplement in sources:
            with np.load(src) as f:
                assert f['trial_ids'].tolist() == ids
                logits = f['logits']
                for k, (a, t) in enumerate(zip(f['alphas'].tolist(), f['target_ids'].tolist())):
                    if supplement and (t == 'EMB' or t.endswith('-STATE')):
                        continue                                                        # control re-runs: the original's (bit-identical) are used
                    write_payload(LOCAL / 'logits' / m / 'tracing' / f'alpha{a:g}' / (safe(t) + '.js'), f'logits:{m}/tracing/alpha{a:g}/{t}', b64(logits[k]))
                    count += 1
        families = {}
        for family in ('main_primary', 'main_exploratory', 'residual', 'selected_heads'):
            sources = [PATCH[m] / 'logits' / f'{family}.npz'] + ([SUPP / 'activation_patching' / 'logits' / f'{family}.npz']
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
                        write_payload(LOCAL / 'logits' / m / 'patching' / family / (safe(t) + '.js'), f'logits:{m}/patching/{family}/{t}',
                                      dict(real=b64(f['real'][k]), control=b64(f['control'][k])))
                        count += 1
        info['patching'] = families
        with np.load(THREE[m] / 'means' / 'head_means.npz') as f:
            for h in f.files:
                write_payload(LOCAL / 'means' / m / (safe(h) + '.js'), f'mean:{m}/{h}', dict(b64(f[h]), axes='[token position, head dimension]'
                              if m == 'labram' else ('[second, electrode, head dimension]' if '-S-' in h else '[electrode, second, head dimension]')))
        with np.load(THREE[m] / 'means' / 'ffn_means.npz') as f:
            for layer in range(f['ffn'].shape[0]):
                write_payload(LOCAL / 'means' / m / f'L{layer + 1:02d}-FFN.js', f'mean:{m}/L{layer + 1:02d}-FFN', dict(b64(f['ffn'][layer]), axes=str(f['axes'])))
        meta['models'][m] = info
        log(f'local {m}: logits files written ({count} so far), means, clean / corrupted logits')
    if LMDB_DIR.is_dir():
        import lmdb
        env = lmdb.open(str(LMDB_DIR), readonly=True, lock=False, readahead=False, meminit=False)
        try:
            with env.begin(write=False) as txn:
                for trial in ids:                                                       # validation trials of the manifest only
                    pair = pickle.loads(txn.get(trial.encode()))
                    x = np.asarray(pair['sample'], dtype=np.float64) / 100              # exactly the loader: sample / 100, then float32
                    assert x.shape == (64, 4, 200) and int(pair['label']) == int(manifest.label_id[manifest.trial_id == trial].iloc[0])
                    write_payload(LOCAL / 'eeg' / (trial + '.js'), f'eeg:{trial}', dict(b64(x.astype(np.float32)), unit='model input = microvolts / 100',
                                                                                         axes='[electrode 64, second 4, sample 200]', fs=200))
        finally:
            env.close()
        meta['eeg'] = True
        log(f'local: EEG of {len(ids)} validation trials (model input, float32)')
    meta['presets'] = presets(meta)
    write_payload(LOCAL / 'meta.js', 'local:meta', clean_json(meta))
    log(f'local: {count} logits files; {(LOCAL / "meta.js").stat().st_size / 2**20:.1f} MiB meta')
    return meta


def presets(meta):
    """Reproducible example trials / pairs for the walkthroughs (rules recorded; illustrative, not evidence)."""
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
                rules=dict(trial_correct='first validation trial (manifest order) that both models classify correctly with a true-class margin of at least 1 logit',
                           trial_incorrect='first validation trial (manifest order) that both models misclassify',
                           pair='first pair (pair_id order) of the residual subset with a matched same-class control donor (shared by both models)'))


# ---- 5. offline bundle (same layout as the repository: index.html + explorer/assets + explorer/data) -------------------------
def build_share(core):
    target = DIST / 'cbramod-labram-explorer'
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copy2(ROOT / 'index.html', target / 'index.html')
    shutil.copytree(HERE / 'assets', target / 'explorer' / 'assets')
    shutil.copytree(DATA, target / 'explorer' / 'data', ignore=shutil.ignore_patterns('build_report.*'))
    # this copy reads everything from the script files next to it (no results/ folder): mark it as the offline bundle
    write_payload(target / 'explorer' / 'data' / 'core.js', 'core', clean_json(dict(core, meta=dict(core['meta'], bundle='share'))))
    (target / 'README.txt').write_text(
        'CBraMod x LaBraM research explorer - shareable aggregate-only build\n\n'
        'Open index.html in a web browser (double-click works; no internet, GPU, model weights or Python needed).\n'
        'Alternatively serve it locally:  python -m http.server 8000 --bind 127.0.0.1  and open http://127.0.0.1:8000/\n\n'
        'This bundle contains the complete recorded results for all trials (aggregate tables from the Git-tracked results/ folder).\n'
        'Single-trial EEG and outputs are not included, so the "one example trial" panels are omitted. Validation split only; exploratory results.\n')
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
    registry = build_registry()
    core = build_core(catalog, registry)
    local = None if args.no_local else build_local(registry)
    if args.share:
        build_share(core)
    report = dict(built_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), repo_commit=git(ROOT, 'rev-parse', '--short', 'HEAD'),
                  log=LOG, registry_checks=registry['checks'], totals=registry['totals'], local=local is not None)
    (DATA / 'build_report.json').write_text(json.dumps(report, indent=2))
    failed = [c for c in registry['checks'] if not c['passed']]
    print(f'\nbuild {"FAILED" if failed else "complete"}: {registry["totals"]["total"]} target conditions; local trial data: {local is not None}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
