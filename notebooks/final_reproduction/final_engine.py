"""Shared code of notebooks 01 (zero ablation), 02 (mean ablation) and 03 (causal tracing) in notebooks/final_reproduction.

Each notebook runs this file with `%run -i final_engine.py`, so everything is defined in the notebook's namespace.
Functions in the "verbatim" blocks are copied unchanged from notebooks 04, 05 and 07; every notebook re-checks this
(syntax-tree comparison with the archived notebooks). Validation split only: the test split is never read.
"""
import ast, hashlib, inspect, json, math, os, pickle, platform, resource, subprocess, sys, textwrap, time, types
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import lmdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn.functional as F
from IPython.display import Markdown, display
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

NOTEBOOK_T0 = time.perf_counter()
STARTED_UTC = datetime.now(timezone.utc).isoformat(timespec='seconds')

# ==== fixed settings ================================================================================================
SEED = 3407
EXPECTED_CHECKPOINT = 'epoch32_acc_0.63069_kappa_0.50751_f1_0.63085.pth'
EXPECTED_CHECKPOINT_SHA256 = '83303323896217ad2725d90698394ae743e9687fac41dbdf751dc845bc9ef317'
EXPECTED_CLEAN_VALIDATION = dict(ba='0.58247', f1='0.58172', kappa='0.44329')      # notebooks 04-07
EXPECTED_COUNTS = dict(train_trials=6300, val_trials=1734, val_subjects=19)
PINNED_COMMIT = 'b9e961003214326972c567eff390e75b0287e32a'
CLASS_NAMES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']       # label_id 0, 1, 2, 3
N_CLASSES = len(CLASS_NAMES)
LOGIT_COLS = [f'logit_{c}' for c in CLASS_NAMES]
PILOT_N_SUBJECTS = 3            # pilot trials: the first 3 validation subjects (sorted IDs), as in notebooks 04-07
N_BOOTSTRAP = 10_000            # paired subject bootstrap, RNG seed = SEED
SIGN_FLIP_EXACT_MAX_N = 20      # exact two-sided sign-flip test (all 2**n sign patterns) up to n = 20 subjects
SIGN_FLIP_MC_DRAWS = 100_000
ATOL, RTOL = 1e-5, 1e-4         # FP32 tolerances of notebooks 04-07
BATCH_SIZE = 32                 # evaluation batch size of notebooks 06/07 (04/05 used 64)
MEANS_BATCH_SIZE = 64           # training-mean and sigma passes, as notebooks 04, 06 and 07
DEVICE = os.environ.get('FINAL_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
PIPELINE = 'cbramod-final-three-methods/v1'
P_NOTE = ('exploratory (validation): exact two-sided paired sign-flip test over subjects (assumes subject effects are '
          'symmetric about 0 under H0); BH within the test family; non-significance is not evidence of no effect')
PRIMARY_CONTRASTS = [('ALL-FFN', 'ALL-HEADS'), ('L01-FFN', 'L01-ST-ALL')]     # predefined paired comparisons

# ==== verbatim from notebook 04: utilities ===========================================================================
def find_repo_root(start):
    for p in [start, *start.parents]:
        if (p / 'notebooks').is_dir() and (p / 'README.md').is_file():
            return p
    raise FileNotFoundError('Start Jupyter inside the repository or set CBRAMOD_REPO_ROOT.')

def record_check(name, passed, **details):
    CHECKS.append(dict(name=name, passed=bool(passed), **details))
    print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not passed:
        print('      ', json.dumps(details, default=str)[:800])

def rel(path):
    """Path relative to the repository root (saved outputs contain no machine-specific absolute paths)."""
    return os.path.relpath(Path(path).resolve(), REPO_ROOT)

def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()

def write_atomic(path, write):
    """Write to a temporary file, then rename: an interrupted run never leaves a half-written output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    write(tmp)
    os.replace(tmp, path)

def write_json(path, obj):
    write_atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2, default=str)))

def write_csv(path, df, **kwargs):
    write_atomic(path, lambda p: df.to_csv(p, index=False, **kwargs))

def git_src(*args):
    return subprocess.run(['git', '-C', str(CBRAMOD_SRC), *args], check=True, capture_output=True, text=True).stdout.strip()

@contextmanager
def lmdb_txn():
    """Open the LMDB read-only for one block of work (py-lmdb refuses a second open handle in one process)."""
    env = lmdb.open(str(LMDB_DIR), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin(write=False) as txn:
            yield txn
    finally:
        env.close()

def load_trials(keys, txn):
    """The official CustomDataset transform: sample / 100 in float64, collated, then .float(); labels -> int64."""
    xs, ys = [], []
    for key in keys:
        pair = pickle.loads(txn.get(key.encode()))
        xs.append(pair['sample'] / 100)
        ys.append(pair['label'])
    return torch.from_numpy(np.array(xs)).float(), torch.from_numpy(np.array(ys)).float().long()

def weights_sha256():
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def predict(X, batch_size=BATCH_SIZE):
    """Logits of the official forward pass (plus any hook that is active): FP32, eval mode, no autograd."""
    assert not model.training
    return torch.cat([model(X[i:i + batch_size].to(DEVICE)).float().cpu() for i in range(0, len(X), batch_size)]).numpy()

def close(actual, expected):
    try:
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
        return True
    except AssertionError:
        return False

def max_err(a, b):
    return (a.double() - b.double()).abs().max().item()

def summarize(rows, name, **extra):
    df = pd.DataFrame(rows)
    details = dict(n_cases=len(df), n_failed=int((~df.ok).sum()), **extra)
    if 'max_abs_err' in df:
        details['max_abs_err'] = float(df.max_abs_err.max())
    if 'prediction_agreement' in df:
        details['min_prediction_agreement'] = float(df.prediction_agreement.min())
    if not df.ok.all():
        details['failed_cases'] = df[~df.ok].head(20).to_dict('records')
    record_check(name, df.ok.all(), **details)
    return df

# ==== paths (inputs read only; outputs only under OUT) ===============================================================
REPO_ROOT = Path(os.environ.get('CBRAMOD_REPO_ROOT') or find_repo_root(Path.cwd().resolve())).resolve()
PROJECT = Path(os.environ.get('CBRAMOD_PROJECT_DIR', REPO_ROOT / 'CBraMod-MI')).resolve()
CBRAMOD_SRC = Path(os.environ.get('CBRAMOD_SRC', REPO_ROOT.parent / 'CBraMod')).resolve()
LMDB_DIR = PROJECT / 'data' / 'physionet_mi' / 'processed_average'
SEED_DIR = PROJECT / 'results' / 'physionet_mi_4class' / f'seed_{SEED}'
ARCHIVE = PROJECT / 'results'                  # outputs of notebooks 04-07, compared with, never modified
OLD = dict(nb04=ARCHIVE / 'head_ablation' / f'seed_{SEED}' / 'validation',
           nb04_means=ARCHIVE / 'head_ablation' / f'seed_{SEED}' / 'means' / 'train_full',
           nb05=ARCHIVE / 'group_ablation' / f'seed_{SEED}' / 'validation',
           nb06=ARCHIVE / 'causal_tracing' / f'seed_{SEED}' / 'validation',
           nb06_calibration=ARCHIVE / 'causal_tracing' / f'seed_{SEED}' / 'calibration',
           nb07=ARCHIVE / 'final_diagnostics' / f'seed_{SEED}' / 'epoch32' / 'validation',
           nb07_means=ARCHIVE / 'final_diagnostics' / f'seed_{SEED}' / 'epoch32' / 'means')
OLD_NOTEBOOKS = {k: REPO_ROOT / 'notebooks' / v for k, v in (
    ('04', '04_CBraMod_MI_head_ablation.ipynb'), ('05', '05_CBraMod_MI_group_ablation.ipynb'),
    ('06', '06_CBraMod_MI_causal_tracing.ipynb'), ('07', '07_CBraMod_MI_ffn_and_cue_ablation.ipynb'))}
OUT = Path(os.environ.get('FINAL_RESULTS_DIR') or PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / 'validation').resolve()
for p in (LMDB_DIR / 'data.mdb', *[OLD[k] / 'run_config.json' for k in ('nb04', 'nb05', 'nb06', 'nb07')], *OLD_NOTEBOOKS.values()):
    assert p.is_file(), f'missing input: {p}'

# Deterministic FP32 inference, exactly as notebooks 04-07: eval mode, no autocast, TF32 off.
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):   # PyTorch >= 2.9
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
else:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

CHECKS, PER_CASE = [], {}       # every check of this notebook -> <method>/checks.json

def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def save_npz(path, compressed=False, **arrays):
    def write(tmp):
        with open(tmp, 'wb') as f:
            (np.savez_compressed if compressed else np.savez)(f, **arrays)
    write_atomic(path, write)

def save_checks(section):
    write_json(OUT / section / 'checks.json', dict(
        section=section, split='val', device=DEVICE_NAME, tolerances=dict(atol=ATOL, rtol=RTOL), n_checks=len(CHECKS),
        all_passed=all(c['passed'] for c in CHECKS), checks=CHECKS, per_case=PER_CASE, updated_utc=now_utc()))

def stop_if_failed(section, what):
    save_checks(section)
    failed = [c['name'] for c in CHECKS if not c['passed']]
    if failed:
        raise RuntimeError(f'Checks failed: {failed}. {what} See {rel(OUT / section / "checks.json")}.')

def hooks_left():
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())

# ==== setup shared by the three notebooks ============================================================================
def check_environment():
    """Package versions, the FP32 device check, the pinned official code and the source statements the interventions use."""
    global VERSIONS, DEVICE_NAME, UPSTREAM_COMMIT, SOURCE_SHA256, OfficialModel
    VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda_build': torch.version.cuda,
                'cudnn': torch.backends.cudnn.version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'lmdb': lmdb.__version__}
    print('conda env:', Path(sys.prefix).name, '|', ', '.join(f'{k} {v}' for k, v in VERSIONS.items()))
    A = torch.randn(512, 512, generator=torch.Generator().manual_seed(0))
    fp32_err = ((A.to(DEVICE) @ A.to(DEVICE)).cpu().double() - A.double() @ A.double()).abs().max().item()
    DEVICE_NAME = torch.cuda.get_device_name(torch.device(DEVICE)) if DEVICE.startswith('cuda') else (platform.processor() or 'cpu')
    assert fp32_err < 1e-3, f'FP32 matmul on {DEVICE} is off by {fp32_err:.1e} (TF32 still on?)'
    print(f'device {DEVICE} = {DEVICE_NAME}; FP32 matmul vs float64, max |error| = {fp32_err:.1e}')

    UPSTREAM_COMMIT = git_src('rev-parse', 'HEAD')
    clean_checkout = git_src('status', '--porcelain', '--untracked-files=no') == ''
    record_check('official_code_at_pinned_commit_unmodified', UPSTREAM_COMMIT == PINNED_COMMIT and clean_checkout, commit=UPSTREAM_COMMIT)
    assert UPSTREAM_COMMIT == PINNED_COMMIT and clean_checkout
    sys.dont_write_bytecode = True               # keep the official checkout free of __pycache__
    if str(CBRAMOD_SRC) not in sys.path:
        sys.path.insert(0, str(CBRAMOD_SRC))
    from models.model_for_physio import Model as OfficialModel
    from models.cbramod import CBraMod
    from models.criss_cross_transformer import TransformerEncoder, TransformerEncoderLayer
    assert Path(inspect.getsourcefile(OfficialModel)).resolve().is_relative_to(CBRAMOD_SRC)
    facts = {
        'Model.forward: backbone, then classifier': (OfficialModel.forward, ['feats = self.backbone(x)', 'out = self.classifier(feats)']),
        'CBraMod.forward: E = patch_embedding(x) is the encoder input': (CBraMod.forward, [
            'patch_emb = self.patch_embedding(x, mask)', 'feats = self.encoder(patch_emb)']),
        'TransformerEncoder.forward: the 12 layers in sequence': (TransformerEncoder.forward, [
            'for mod in self.layers:', 'output = mod(output, src_mask=mask)']),
        'TransformerEncoderLayer.__init__: spatial and temporal attention, d_model/2 features and nhead/2 heads each': (
            TransformerEncoderLayer.__init__, ['self.self_attn_s = nn.MultiheadAttention(d_model//2, nhead // 2',
                                               'self.self_attn_t = nn.MultiheadAttention(d_model//2, nhead // 2']),
        'TransformerEncoderLayer.forward: h = x + attention(LN(x)); y = h + FFN(LN(h))': (TransformerEncoderLayer.forward, [
            'x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)',
            'x = x + self._ff_block(self.norm2(x))']),
        'TransformerEncoderLayer._sa_block: spatial heads over channels (features 0-99), temporal heads over patches (100-199)': (
            TransformerEncoderLayer._sa_block, ['xs = x[:, :, :, :patch_size // 2]', 'xt = x[:, :, :, patch_size // 2:]',
                                                'xs = self.self_attn_s(xs, xs, xs,', 'xt = self.self_attn_t(xt, xt, xt,',
                                                'x = torch.concat((xs, xt), dim=3)', 'return self.dropout1(x)']),
        'TransformerEncoderLayer._ff_block: FFN contribution = dropout2(linear2(...)); dropout is the identity in eval': (
            TransformerEncoderLayer._ff_block, ['x = self.linear2(self.dropout(self.activation(self.linear1(x))))', 'return self.dropout2(x)']),
    }
    missing = {fact: [s for s in statements if s not in inspect.getsource(function)] for fact, (function, statements) in facts.items()}
    loader_ok = 'return data/100, label' in (CBRAMOD_SRC / 'datasets' / 'physio_dataset.py').read_text()
    for fact, (_, statements) in facts.items():
        print(fact + '\n' + '\n'.join(f'    {s}' for s in statements))
    record_check('architecture_statements_in_pinned_source', not any(missing.values()) and loader_ok,
                 missing={k: v for k, v in missing.items() if v}, loader_divides_by_100=loader_ok)
    assert not any(missing.values()) and loader_ok
    SOURCE_SHA256 = {f: sha256_file(CBRAMOD_SRC / f) for f in ('models/model_for_physio.py', 'models/cbramod.py',
                     'models/criss_cross_transformer.py', 'datasets/physio_dataset.py', 'preprocessing/preprocessing_physio.py')}

def check_provenance():
    """The checkpoint is the planned epoch-32 file; the archived runs of notebooks 04-07 used it and are complete."""
    global CKPT, CKPT_SHA256, OLD_CONFIG
    ckpts = sorted(SEED_DIR.glob('epoch*_acc_*_kappa_*_f1_*.pth'))
    assert len(ckpts) == 1, f'expected exactly one fine-tuned checkpoint in {rel(SEED_DIR)}'
    CKPT, CKPT_SHA256 = ckpts[0], sha256_file(ckpts[0])
    record_check('checkpoint_is_the_planned_epoch32_file', CKPT.name == EXPECTED_CHECKPOINT and CKPT_SHA256 == EXPECTED_CHECKPOINT_SHA256,
                 checkpoint=rel(CKPT), sha256=CKPT_SHA256)
    OLD_CONFIG = {k: json.loads((OLD[k] / 'run_config.json').read_text()) for k in ('nb04', 'nb05', 'nb06', 'nb07')}
    keys = {k: (c['fingerprint']['run_key'] if k == 'nb04' else c['run_key']) for k, c in OLD_CONFIG.items()}
    record_check('archived_runs_04_to_07_complete_same_checkpoint',
                 all(c['status'] == 'complete' and c['all_checks_passed'] for c in OLD_CONFIG.values())
                 and all(k['checkpoint_sha256'] == CKPT_SHA256 for k in keys.values()),
                 fingerprints={k: c['fingerprint_id'] for k, c in OLD_CONFIG.items()})
    assert CKPT_SHA256 == EXPECTED_CHECKPOINT_SHA256

def load_data():
    """All 1734 validation trials in the official order (notebook 04's manifest) and the 6300 training keys. Only the
    training and validation keys are used; no test trial is ever read."""
    global EVAL, X_VAL, TRAIN_KEYS, N, Y, SUBJ, SUBJECTS, SUBJ_MASKS, ELIGIBLE_MASK, PILOT_SUBJECTS, PILOT_POS, DATA_HASHES
    EVAL = pd.read_csv(OLD['nb04'] / 'manifest.csv')
    with lmdb_txn() as txn:
        keys = pickle.loads(txn.get(b'__keys__'))
        val_keys, train_keys = keys['val'], keys['train']
        X_VAL, y_val = load_trials(val_keys, txn)
    del keys
    TRAIN_KEYS = train_keys
    N, Y, SUBJ = len(EVAL), EVAL.label_id.to_numpy(), EVAL.subject_id.to_numpy()
    SUBJECTS = sorted(set(SUBJ))
    SUBJ_MASKS = [SUBJ == s for s in SUBJECTS]
    ELIGIBLE_MASK = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(N_CLASSES)) for s in SUBJECTS])   # notebook 04 rule
    PILOT_SUBJECTS = SUBJECTS[:PILOT_N_SUBJECTS]
    PILOT_POS = np.flatnonzero(np.isin(SUBJ, PILOT_SUBJECTS))
    DATA_HASHES = dict(val_trial_ids_sha256=sha256_text('\n'.join(val_keys)), val_data_sha256=hashlib.sha256(X_VAL.numpy().tobytes()).hexdigest(),
                       train_trial_ids_sha256=sha256_text('\n'.join(TRAIN_KEYS)))
    key04 = OLD_CONFIG['nb04']['fingerprint']['run_key']
    means04 = json.loads((OLD['nb04_means'] / 'head_means.json').read_text())
    record_check('validation_ids_labels_and_data_match_notebook04',
                 val_keys == EVAL.trial_id.tolist() and np.array_equal(y_val.numpy(), Y) and (EVAL.split == 'val').all()
                 and DATA_HASHES['val_trial_ids_sha256'] == key04['eval_trial_ids_sha256'] and DATA_HASHES['val_data_sha256'] == key04['eval_data_sha256']
                 and DATA_HASHES['train_trial_ids_sha256'] == means04['trial_ids_sha256'], **DATA_HASHES)
    counts = dict(train_trials=len(TRAIN_KEYS), val_trials=N, val_subjects=len(SUBJECTS))
    record_check('split_sizes_6300_1734_19_no_overlap', counts == EXPECTED_COUNTS and not set(TRAIN_KEYS) & set(val_keys) and ELIGIBLE_MASK.all(),
                 **counts, eligible_subjects=int(ELIGIBLE_MASK.sum()))
    assert tuple(X_VAL.shape) == (N, 64, 4, 200) and X_VAL.dtype == torch.float32
    print(f'validation: {N} trials (all, including ones the model gets wrong), {len(SUBJECTS)} subjects {SUBJECTS[0]}-{SUBJECTS[-1]}; '
          f'input [B, 64, 4, 200]; class counts {dict(zip(CLASS_NAMES, np.bincount(Y).tolist()))}; training keys {len(TRAIN_KEYS)}; '
          f'pilot subjects {PILOT_SUBJECTS} ({len(PILOT_POS)} trials)')

def load_model():
    """The official Model, strictly loaded from the checkpoint, eval mode, frozen; architecture asserted against the plan."""
    global model, LAYERS, EMB_MODULE, N_LAYERS, N_HEADS, HEAD_DIM, N_CHANNELS, N_PATCHES, PATCH_SIZE, D_MODEL, SHAPE, EMB_SHAPE
    global WEIGHTS_SHA256, ALL_HEADS, HEAD_LOOKUP
    params = types.SimpleNamespace(use_pretrained_weights=False, cuda=0, classifier='all_patch_reps', num_of_classes=N_CLASSES, dropout=0.1)
    model = OfficialModel(params)
    report = model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    model = model.to(DEVICE).eval()
    model.requires_grad_(False)
    LAYERS, EMB_MODULE = model.backbone.encoder.layers, model.backbone.patch_embedding
    N_LAYERS, N_HEADS, HEAD_DIM = len(LAYERS), LAYERS[0].self_attn_s.num_heads, LAYERS[0].self_attn_s.head_dim
    N_CHANNELS, N_PATCHES, PATCH_SIZE = X_VAL.shape[1:]
    D_MODEL = LAYERS[0].linear2.out_features
    SHAPE = EMB_SHAPE = (N_CHANNELS, N_PATCHES, D_MODEL)      # one trial's E, FFN contribution and layer state: [64, 4, 200]
    ALL_HEADS = [(l, b, h) for l in range(N_LAYERS) for b in 'ST' for h in range(N_HEADS)]      # notebook 04 order
    HEAD_LOOKUP = {head_id(l, b, h): (l, b, h) for l, b, h in ALL_HEADS}
    seen = {}
    handle = EMB_MODULE.register_forward_hook(lambda module, args, output: seen.__setitem__('E', output))
    try:
        with torch.inference_mode():
            out = model(X_VAL[:2].to(DEVICE))
    finally:
        handle.remove()
    mhas = [getattr(layer, BRANCH_MODULE[b]) for layer in LAYERS for b in 'ST']
    arch = dict(input=list(X_VAL.shape[1:]), patches=N_CHANNELS * N_PATCHES, embedding_features=D_MODEL, layers=N_LAYERS,
                heads_per_branch=sorted({m.num_heads for m in mhas}), head_dim=sorted({m.head_dim for m in mhas}),
                branch_features=sorted({m.embed_dim for m in mhas}), embedding_output=list(seen['E'].shape[1:]), logits=list(out.shape[1:]))
    ok = (arch == dict(input=[64, 4, 200], patches=256, embedding_features=200, layers=12, heads_per_branch=[4], head_dim=[25],
                       branch_features=[100], embedding_output=[64, 4, 200], logits=[4])
          and all(m.batch_first for m in mhas) and model.backbone.encoder.norm is None
          and isinstance(model.backbone.proj_out, torch.nn.Identity) and not model.training)
    record_check('architecture_64x4x200_256_patches_200_features_12_layers_4S_4T_heads_dim25_4_logits', ok, **arch)
    assert ok
    WEIGHTS_SHA256 = weights_sha256()
    weights04 = next(c['weights_sha256'] for c in json.loads((OLD['nb04'] / 'validation_checks.json').read_text())['checks']
                     if c['name'] == 'weights_unchanged')
    record_check('strict_load_same_weights_as_notebook04', not report.missing_keys and not report.unexpected_keys and WEIGHTS_SHA256 == weights04,
                 weights_sha256=WEIGHTS_SHA256)
    print(f'{CKPT.name}: {N_LAYERS} layers x ({N_HEADS} spatial + {N_HEADS} temporal heads of dim {HEAD_DIM}); FFN 200 -> '
          f'{LAYERS[0].linear1.out_features} -> 200; {sum(p.numel() for p in model.parameters()):,} parameters, frozen, eval mode')

def clean_baseline(create):
    """Clean logits of all validation trials. Notebook 01 saves them once in baseline/; notebooks 02 and 03 recompute
    them and require bit-identical values. Must reproduce notebook 04's baseline (predictions) and 07's (bit for bit)."""
    global CLEAN, BASE
    CLEAN = predict(X_VAL)
    old04 = pd.read_csv(OLD['nb04'] / 'trial_logits' / 'intact.csv.gz')
    old04_logits = old04[LOGIT_COLS].to_numpy(np.float64).astype(np.float32)       # exact float32 round trip of the CSV
    with np.load(OLD['nb07'] / 'logits.npz') as f:
        old07_logits = f['intact']
    pred = CLEAN.argmax(1)
    scores = dict(ba=balanced_accuracy_score(Y, pred), f1=f1_score(Y, pred, average='weighted'), kappa=cohen_kappa_score(Y, pred))
    record_check('clean_baseline_matches_archived_runs',
                 old04.trial_id.tolist() == EVAL.trial_id.tolist() and np.array_equal(pred, old04.pred_id.to_numpy())
                 and close(torch.from_numpy(CLEAN), torch.from_numpy(old04_logits)) and close(torch.from_numpy(CLEAN), torch.from_numpy(old07_logits)),
                 max_abs_err_vs_04=float(np.abs(CLEAN - old04_logits).max()), bitwise_vs_04_batch64=bool(np.array_equal(CLEAN, old04_logits)),
                 bitwise_vs_07_batch32=bool(np.array_equal(CLEAN, old07_logits)))
    record_check('clean_validation_ba_f1_kappa_reproduce', all(f'{scores[k]:.5f}' == v for k, v in EXPECTED_CLEAN_VALIDATION.items()),
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, expected=EXPECTED_CLEAN_VALIDATION)
    BASE = evaluate(CLEAN.astype(np.float64))               # metrics in float64 from the float32 logits, as notebooks 04-07
    path = OUT / 'baseline' / 'clean_logits.npz'
    if create and not path.is_file():
        save_npz(path, logits=CLEAN, trial_ids=EVAL.trial_id.to_numpy().astype(str), subject_ids=SUBJ.astype(str), label_ids=Y,
                 class_names=np.array(CLASS_NAMES), axes=np.array('trial (row of trial_manifest.csv), class'))
        write_csv(OUT / 'baseline' / 'trial_manifest.csv', EVAL.reset_index(names='row'))
        write_csv(OUT / 'baseline' / 'baseline_metrics.csv', pd.DataFrame([dict(
            split='val', n_trials=N, n_subjects=len(SUBJECTS), n_subjects_eligible=int(ELIGIBLE_MASK.sum()),
            ba_pooled_frac=BASE['ba'], ba_subject_mean_frac=np.nanmean(BASE['subj_ba']), f1_weighted=BASE['f1'], kappa=BASE['kappa'],
            **{f'recall_{c}_frac': BASE['recall'][i] for i, c in enumerate(CLASS_NAMES)},
            margin_trial_mean_logit=BASE['margin'].mean(), margin_subject_mean_logit=BASE['subj_margin'].mean(),
            n_correct=int((BASE['pred'] == Y).sum()), checkpoint=CKPT.name, batch_size=BATCH_SIZE)]))
    assert path.is_file(), 'baseline/clean_logits.npz is missing: run notebook 01 first'
    with np.load(path) as f:
        saved_ok = np.array_equal(f['logits'], CLEAN) and f['trial_ids'].tolist() == EVAL.trial_id.tolist()
    record_check('clean_logits_bit_identical_to_saved_baseline', saved_ok, file=rel(path))
    assert saved_ok, 'the recomputed clean logits differ from baseline/clean_logits.npz'
    print(f'clean: pooled BA {100 * BASE["ba"]:.3f}% | subject-mean BA {100 * np.nanmean(BASE["subj_ba"]):.3f}% | weighted F1 '
          f'{BASE["f1"]:.5f} | kappa {BASE["kappa"]:.5f} | {int((BASE["pred"] == Y).sum())}/{N} correct')

def build_targets(create):
    """The one fixed list of 161 targets: the same IDs, order and exact head / FFN membership for every method. Notebook
    01 writes targets.csv before any intervention is run; notebooks 02 and 03 rebuild it and require the identical file."""
    global TARGET_TABLE, TARGET_BY_ID, TARGETS, TARGET_IDS, TARGETS_SHA256
    rows = []
    def add(tid, family, test_family, scope, layer='', branch='', head='', heads=(), ffn=()):
        heads, ffn = list(heads), list(ffn)
        rows.append(dict(target_order=len(rows), target_id=tid, family=family, test_family=test_family, scope=scope, layer=layer,
                         branch=branch, head=head, n_heads=len(heads), n_ffn=len(ffn), head_ids=';'.join(heads),
                         ffn_layers=';'.join(str(l + 1) for l in ffn),
                         n_replaced_values_per_trial=len(heads) * N_CHANNELS * N_PATCHES * HEAD_DIM + len(ffn) * math.prod(SHAPE)))
    for b in 'ST':
        for l in range(N_LAYERS):
            for h in range(N_HEADS):
                add(head_id(l, b, h), f'single_{BRANCH_NAME[b]}_head', 'single_heads', 'single', l + 1, BRANCH_NAME[b], h + 1, heads=[head_id(l, b, h)])
    for g, family in (('S-ALL', 'layer_spatial_heads'), ('T-ALL', 'layer_temporal_heads'), ('ST-ALL', 'layer_all_heads')):
        for l in range(N_LAYERS):
            add(f'L{l + 1:02d}-{g}', family, 'layer_head_groups', 'layer', l + 1, '+'.join(BRANCH_NAME[b] for b in GROUP_TYPES[g]),
                heads=group_heads(l, g))
    for l in range(N_LAYERS):
        add(f'L{l + 1:02d}-FFN', 'layer_ffn', 'layer_ffn', 'layer', l + 1, ffn=[l])
    for l in range(N_LAYERS):
        add(f'L{l + 1:02d}-ST-ALL+FFN', 'layer_heads_and_ffn', 'layer_heads_and_ffn', 'layer', l + 1, 'spatial+temporal',
            heads=group_heads(l, 'ST-ALL'), ffn=[l])
    spatial = [h for h, (_, b, _) in HEAD_LOOKUP.items() if b == 'S']
    temporal = [h for h, (_, b, _) in HEAD_LOOKUP.items() if b == 'T']
    add('ALL-S-HEADS', 'network_spatial_heads', 'network', 'network', branch='spatial', heads=spatial)
    add('ALL-T-HEADS', 'network_temporal_heads', 'network', 'network', branch='temporal', heads=temporal)
    add('ALL-HEADS', 'network_all_heads', 'network', 'network', branch='spatial+temporal', heads=list(HEAD_LOOKUP))
    add('ALL-FFN', 'network_ffn', 'network', 'network', ffn=range(N_LAYERS))
    add('ALL-HEADS+ALL-FFN', 'network_heads_and_ffn', 'network', 'network', branch='spatial+temporal', heads=list(HEAD_LOOKUP),
        ffn=range(N_LAYERS))
    TARGET_TABLE = pd.DataFrame(rows)
    TARGET_BY_ID = {r['target_id']: r for r in rows}
    TARGETS = {r['target_id']: dict(heads=r['head_ids'].split(';') if r['head_ids'] else [],
                                    ffn_layers=[int(x) - 1 for x in r['ffn_layers'].split(';')] if r['ffn_layers'] else []) for r in rows}
    TARGET_IDS = TARGET_TABLE.target_id.tolist()
    sizes = TARGET_TABLE.groupby('family', sort=False).size().to_dict()
    expected_sizes = dict(single_spatial_head=48, single_temporal_head=48, layer_spatial_heads=12, layer_temporal_heads=12, layer_all_heads=12,
                          layer_ffn=12, layer_heads_and_ffn=12, network_spatial_heads=1, network_temporal_heads=1, network_all_heads=1,
                          network_ffn=1, network_heads_and_ffn=1)
    shape_ok = all(len(TARGETS[t]['heads']) == n_h and len(TARGETS[t]['ffn_layers']) == n_f for t, n_h, n_f in (
        ('L07-T-H02', 1, 0), ('L07-S-ALL', 4, 0), ('L07-ST-ALL', 8, 0), ('L07-FFN', 0, 1), ('L07-ST-ALL+FFN', 8, 1),
        ('ALL-S-HEADS', 48, 0), ('ALL-T-HEADS', 48, 0), ('ALL-HEADS', 96, 0), ('ALL-FFN', 0, 12), ('ALL-HEADS+ALL-FFN', 96, 12)))
    membership_ok = (all(HEAD_LOOKUP[h][0] == TARGET_BY_ID[t]['layer'] - 1 for t in TARGET_IDS if TARGET_BY_ID[t]['scope'] != 'network'
                         for h in TARGETS[t]['heads'])
                     and all(TARGETS[t]['ffn_layers'] == [TARGET_BY_ID[t]['layer'] - 1] for t in TARGET_IDS if TARGET_BY_ID[t]['family'] in
                             ('layer_ffn', 'layer_heads_and_ffn'))
                     and sorted(TARGETS['L07-ST-ALL+FFN']['heads']) == sorted(TARGETS['L07-S-ALL']['heads'] + TARGETS['L07-T-ALL']['heads'])
                     and set(spatial) | set(temporal) == set(HEAD_LOOKUP) and not set(spatial) & set(temporal))
    record_check('target_manifest_161_unique_ids_exact_membership',
                 len(TARGET_IDS) == 161 == len(set(TARGET_IDS)) and sizes == expected_sizes and shape_ok and membership_ok,
                 n_targets=len(TARGET_IDS), families=sizes)
    text = TARGET_TABLE.to_csv(index=False)
    TARGETS_SHA256 = sha256_text(text)
    path = OUT / 'targets.csv'
    if create and not path.is_file():
        write_atomic(path, lambda p: p.write_text(text))
    assert path.is_file(), 'targets.csv is missing: run notebook 01 first'
    record_check('targets_csv_identical_to_rebuilt_manifest', path.read_text() == text, file=rel(path), sha256=TARGETS_SHA256)
    assert path.read_text() == text

def shared_config():
    return json.loads(json.dumps(dict(
        pipeline=PIPELINE, seed=SEED, split='val', checkpoint=rel(CKPT), checkpoint_sha256=CKPT_SHA256, weights_sha256=WEIGHTS_SHA256,
        upstream_commit=UPSTREAM_COMMIT, official_source_sha256=SOURCE_SHA256, n_train_trials=len(TRAIN_KEYS), n_val_trials=N,
        n_val_subjects=len(SUBJECTS), **DATA_HASHES, targets='targets.csv', targets_sha256=TARGETS_SHA256, n_targets=len(TARGET_IDS),
        clean_logits='baseline/clean_logits.npz', clean_logits_sha256=hashlib.sha256(CLEAN.tobytes()).hexdigest(), batch_size=BATCH_SIZE,
        test_split='never read')))

def read_run_config():
    path = OUT / 'run_config.json'
    return json.loads(path.read_text()) if path.is_file() else {}

def update_run_config(section, record):
    """run_config.json has one section per notebook ('shared', 'zero', 'mean', 'tracing') and the final status."""
    config = read_run_config()
    config[section] = json.loads(json.dumps(record, default=str))
    write_json(OUT / 'run_config.json', config)

def register_shared(create):
    if create and 'shared' not in read_run_config():
        update_run_config('shared', shared_config())
    record_check('shared_configuration_matches_run_config', read_run_config().get('shared') == shared_config(),
                 checkpoint_sha256=CKPT_SHA256, targets_sha256=TARGETS_SHA256)
    assert read_run_config().get('shared') == shared_config(), 'checkpoint, data, targets or clean baseline differ from notebook 01'

def start_method(method, run_key):
    """Fingerprint of this method's run. A section with another fingerprint is never overwritten or mixed (move it away)."""
    fingerprint_id = sha256_text(json.dumps(run_key, sort_keys=True))[:16]
    previous = read_run_config().get(method)
    if previous is not None and previous['fingerprint_id'] != fingerprint_id:
        raise RuntimeError(f'{rel(OUT)} holds a {method} run of another configuration ({previous["fingerprint_id"]}); '
                           f'differs: {[k for k, v in run_key.items() if previous["run_key"].get(k) != v]}. Outputs are never mixed.')
    if previous is None:
        update_run_config(method, dict(fingerprint_id=fingerprint_id, run_key=run_key, status='running', started_utc=STARTED_UTC))
    print(f'{method}: fingerprint {fingerprint_id}' + (' (same configuration found: resuming)' if previous else ' (new run)'))
    return fingerprint_id

# ==== verbatim from notebooks 04 / 05 / 07: the intervention hooks ====================================================
BRANCH_MODULE = {'S': 'self_attn_s', 'T': 'self_attn_t'}
BRANCH_NAME = {'S': 'spatial', 'T': 'temporal'}
GROUP_TYPES = {'S-ALL': 'S', 'T-ALL': 'T', 'ST-ALL': 'ST'}     # notebook 05's groups

def head_id(layer, branch, head):
    """Zero-based (layer, branch, head) -> human-facing ID, e.g. (0, 'S', 0) -> 'L01-S-H01'."""
    return f'L{layer + 1:02d}-{branch}-H{head + 1:02d}'

def attention_heads(mha, x):
    """Z_h = softmax(Q_h K_h^T / sqrt(d_h)) V_h for all heads of one batch-first self-attention block.
    x: [N, L, 100] -> Z: [N, heads, L, 25]. Same math as nn.MultiheadAttention (packed in_proj, no masks)."""
    N, L, E = x.shape
    d = E // mha.num_heads
    q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).split(E, dim=-1)
    q, k, v = (t.reshape(N, L, mha.num_heads, d).transpose(1, 2) for t in (q, k, v))
    return torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d), dim=-1) @ v

def merge_heads(mha, z):
    """Concatenate the heads (head h -> features 25h..25h+24) and apply the block's own out_proj (+ bias)."""
    N, H, L, d = z.shape
    return F.linear(z.transpose(1, 2).reshape(N, L, H * d), mha.out_proj.weight, mha.out_proj.bias)

def canonical(z, branch):
    """View internal [N, H, L, d] as [B, other, H, L, d]: spatial [B, P, H, C, d]; temporal [B, C, H, P, d]."""
    other = N_PATCHES if branch == 'S' else N_CHANNELS
    N, H, L, d = z.shape
    assert N % other == 0
    return z.view(N // other, other, H, L, d)

def intervene(z, branch, head, mode, value=None):
    """THE intervention. Returns Z with one head replaced: 'none' = unchanged, 'zero' = 0, 'mean' = `value`
    broadcast over trials ([P, C, 25] for spatial, [C, P, 25] for temporal, optionally with a leading trial axis)."""
    if mode == 'none':
        return z
    z = z.clone()
    zc = canonical(z, branch)
    if mode == 'zero':
        zc[:, :, head] = 0.0
    elif mode == 'mean':
        zc[:, :, head] = value
    else:
        raise ValueError(mode)
    return z

@contextmanager
def capture_heads(store):
    """Store every block's per-head Z (canonical view) during an otherwise unmodified forward pass."""
    handles = []
    for l, layer in enumerate(LAYERS):
        for b, name in BRANCH_MODULE.items():
            def hook(module, args, kwargs, output, key=(l, b)):
                store[key] = canonical(attention_heads(module, args[0]), key[1])
            handles.append(getattr(layer, name).register_forward_hook(hook, with_kwargs=True))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
def group_heads(layer, group_type):
    """Head IDs replaced by a group, e.g. group_heads(0, 'S-ALL') -> ['L01-S-H01', 'L01-S-H02', 'L01-S-H03', 'L01-S-H04']."""
    return [head_id(layer, b, h) for b in GROUP_TYPES[group_type] for h in range(N_HEADS)]

@contextmanager
def group_intervention(head_ids, mode, means=None, values=None, records=None):
    """Notebook 04's head_intervention generalised to several heads in ONE forward pass.
    Heads are grouped by (layer, branch); every affected block gets one hook that rebuilds Z from the block's own
    input, replaces the selected heads one by one with notebook 04's intervene(), and applies the block's original
    out_proj (bias included). mode: 'none' | 'zero' | 'mean' (each head's own positional training mean from `means`,
    or values[head_id], used only by the no-op check). All hooks are removed in `finally`."""
    blocks = {}
    for hid in head_ids:
        l, b, h = HEAD_LOOKUP[hid]
        blocks.setdefault((l, b), []).append(h)
    handles = []
    try:
        for (l, b), heads in blocks.items():
            source = values if values is not None else means
            vals = [source[head_id(l, b, h)] for h in heads] if mode == 'mean' else [None] * len(heads)
            def hook(module, args, kwargs, output, key=(l, b), heads=heads, vals=vals):
                x = args[0]
                assert len(args) == 3 and args[1] is x and args[2] is x, 'expected self-attention (query is key is value)'
                assert kwargs.get('attn_mask') is None and kwargs.get('key_padding_mask') is None
                z = attention_heads(module, x)
                z_new = z
                for h, v in zip(heads, vals):
                    z_new = intervene(z_new, key[1], h, mode, v)
                out = merge_heads(module, z_new)
                if records is not None:
                    calls = records.get(key, {}).get('calls', 0) + 1
                    records[key] = dict(z=z, z_new=z_new, official=output[0], out=out, calls=calls)
                return out, None
            handles.append(getattr(LAYERS[l], BRANCH_MODULE[b]).register_forward_hook(hook, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
@contextmanager
def ffn_replacement(layers, mode, records=None):
    """FFN contribution F_l = output of layers[l].linear2 (before dropout2 = identity in eval, and before the residual addition)
    -> zeros ('zero', its bias removed too) or the clean training mean ('mean', [64, 4, 200] broadcast over trials);
    'none' returns it unchanged. All hooks are removed on exit."""
    handles = []
    try:
        for l in layers:
            def hook(module, args, output, l=l):
                assert tuple(output.shape[1:]) == SHAPE and output.dtype == torch.float32
                if mode == 'none':
                    new = output
                elif mode == 'zero':
                    new = torch.zeros_like(output)
                elif mode == 'mean':
                    new = FFN_MEANS[l].expand_as(output).contiguous()
                else:
                    raise ValueError(mode)
                if records is not None:
                    records[('FFN', l)] = dict(calls=records.get(('FFN', l), {}).get('calls', 0) + 1, own=output, new=new)
                return new
            handles.append(LAYERS[l].linear2.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()

@contextmanager
def layer_io(store):
    """Checks only: record each layer's input, its post-attention state h (the input of norm2) and its output."""
    handles = []
    try:
        for l, layer in enumerate(LAYERS):
            handles.append(layer.register_forward_pre_hook(lambda module, args, l=l: store.__setitem__(('in', l), args[0])))
            handles.append(layer.norm2.register_forward_pre_hook(lambda module, args, l=l: store.__setitem__(('h', l), args[0])))
            handles.append(layer.register_forward_hook(lambda module, args, output, l=l: store.__setitem__(('out', l), output)))
        yield
    finally:
        for handle in handles:
            handle.remove()

# ==== ablation of one target (new wrapper around the hooks above) ====================================================
@contextmanager
def ablation(tid, method, records=None):
    """Target `tid` with method 'zero' | 'mean': all its heads (notebook 05's group_intervention, any number of layers) and
    all its FFN contributions (notebook 07's ffn_replacement) are replaced together in ONE forward pass of the intact
    model. Hooks are removed on exit, so targets never accumulate."""
    t = TARGETS[tid]
    with ExitStack() as stack:
        if t['heads']:
            stack.enter_context(group_intervention(t['heads'], method, means=HEAD_MEANS_T if method == 'mean' else None, records=records))
        if t['ffn_layers']:
            stack.enter_context(ffn_replacement(t['ffn_layers'], method, records))
        yield

def ablation_ok(tid, method, records):
    """One ablated forward pass did exactly what target `tid` defines: each hook fired once; each selected head slice and
    FFN output holds exactly zero / its own training mean; unselected heads are unchanged; a fully zeroed branch outputs
    exactly its out_proj bias."""
    t = TARGETS[tid]
    blocks = sorted({HEAD_LOOKUP[h][:2] for h in t['heads']})
    if set(records) != set(blocks) | {('FFN', l) for l in t['ffn_layers']} or any(r['calls'] != 1 for r in records.values()):
        return False
    ok = True
    for (l, b) in blocks:
        r, mha = records[(l, b)], getattr(LAYERS[l], BRANCH_MODULE[b])
        z, z_new = canonical(r['z'], b), canonical(r['z_new'], b)
        selected = [HEAD_LOOKUP[h][2] for h in t['heads'] if HEAD_LOOKUP[h][:2] == (l, b)]
        others = [h for h in range(N_HEADS) if h not in selected]
        for h in selected:
            value = torch.zeros_like(z_new[:, :, h]) if method == 'zero' else HEAD_MEANS_T[head_id(l, b, h)].expand_as(z_new[:, :, h])
            ok &= torch.equal(z_new[:, :, h], value)
        ok &= torch.equal(z_new[:, :, others], z[:, :, others])
        if method == 'zero' and not others:
            ok &= torch.equal(r['out'], mha.out_proj.bias.expand_as(r['out']))
    for l in t['ffn_layers']:
        r = records[('FFN', l)]
        ok &= torch.equal(r['new'], torch.zeros_like(r['own']) if method == 'zero' else FFN_MEANS[l].expand_as(r['own']))
    return bool(ok)

@torch.inference_mode()
def run_target(tid, method, X):
    """Logits [N, 4] of one target over X in batches of BATCH_SIZE; ablation_ok is asserted after every batch."""
    logits, calls = [], Counter()
    for start in range(0, len(X), BATCH_SIZE):
        records = {}
        with ablation(tid, method, records):
            logits.append(model(X[start:start + BATCH_SIZE].to(DEVICE)).float().cpu())
        if not ablation_ok(tid, method, records):
            raise RuntimeError(f'ablation check failed: {method}/{tid}, rows {start}-{start + BATCH_SIZE - 1}')
        calls.update({str(k): r['calls'] for k, r in records.items()})
    return torch.cat(logits).numpy(), dict(calls)

def branch_change(mha, z, z_new):
    """Change of a branch output implied by a change of its heads: out_proj weight only (the bias cancels, i.e. is kept)."""
    n, h, length, d = z.shape
    return F.linear((z_new - z).transpose(1, 2).reshape(n, length, h * d), mha.out_proj.weight)

ABLATION_ENGINE = ['attention_heads', 'merge_heads', 'canonical', 'intervene', 'group_heads', 'group_intervention', 'ffn_replacement',
                   'ablation', 'ablation_ok', 'run_target', 'predict']

def code_sha256(names):
    return sha256_text('\n'.join(inspect.getsource(globals()[n]) for n in names))

# ==== verbatim from notebooks 04 / 05: metrics and statistics =========================================================
def true_class_margin(logits):
    """m = z[y] - max over k != y of z[k] (logit units)."""
    rows = np.arange(len(Y))
    rest = logits.copy()
    rest[rows, Y] = -np.inf
    return logits[rows, Y] - rest.max(axis=1)

def evaluate(logits):
    pred = logits.argmax(axis=1)
    cm = confusion_matrix(Y, pred, labels=range(N_CLASSES))
    recall = cm.diagonal() / cm.sum(axis=1)
    margin = true_class_margin(logits)
    subj_recall = np.full((len(SUBJECTS), N_CLASSES), np.nan)        # NaN: subject has no trial of that class
    subj_n = np.zeros((len(SUBJECTS), N_CLASSES), dtype=int)
    subj_margin = np.empty(len(SUBJECTS))
    for i, s in enumerate(SUBJECTS):
        in_s = SUBJ == s
        subj_margin[i] = margin[in_s].mean()
        for c in range(N_CLASSES):
            mask = in_s & (Y == c)
            subj_n[i, c] = mask.sum()
            if mask.any():
                subj_recall[i, c] = (pred[mask] == c).mean()
    ba = balanced_accuracy_score(Y, pred)
    assert np.isclose(ba, recall.mean())
    return dict(pred=pred, cm=cm, recall=recall, ba=ba, kappa=cohen_kappa_score(Y, pred), f1=f1_score(Y, pred, average='weighted'),
                margin=margin, subj_recall=subj_recall, subj_n=subj_n, subj_margin=subj_margin,
                subj_ba=np.where(ELIGIBLE_MASK, subj_recall.mean(axis=1), np.nan))   # four-class BA, eligible subjects only

def bootstrap_ci(values):
    """95% percentile CI of the subject mean of paired effects. values: [subjects, conditions]; NaN rows (subject not
    applicable) are dropped. The same 10,000 subject resamples (seed SEED) are used for every condition."""
    v = values[~np.isnan(values).any(axis=1)]
    n = len(v)
    draws = np.random.default_rng(SEED).integers(0, n, size=(N_BOOTSTRAP, n))
    counts = np.zeros((N_BOOTSTRAP, n))
    np.add.at(counts, (np.repeat(np.arange(N_BOOTSTRAP), n), draws.ravel()), 1)
    boot = counts @ v / n
    return np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)

def sign_flip_test(d):
    """Two-sided paired sign-flip test of H0: mean subject effect = 0 (effects symmetric under H0), per column of d."""
    n, k = d.shape
    observed = np.abs(d.mean(axis=0)) - 1e-12           # small tolerance so floating-point ties count as ties
    exceed = np.zeros(k)
    if n <= SIGN_FLIP_EXACT_MAX_N:
        total = 2 ** n
        for start in range(0, total, 1 << 16):
            codes = np.arange(start, min(start + (1 << 16), total))
            signs = 1.0 - 2.0 * ((codes[:, None] >> np.arange(n)) & 1)
            exceed += (np.abs(signs @ d) / n >= observed).sum(axis=0)
        return exceed / total, f'exact: all {total} sign patterns over {n} subjects'
    rng = np.random.default_rng(SEED)
    for start in range(0, SIGN_FLIP_MC_DRAWS, 1 << 16):
        signs = rng.choice([-1.0, 1.0], size=(min(1 << 16, SIGN_FLIP_MC_DRAWS - start), n))
        exceed += (np.abs(signs @ d) / n >= observed).sum(axis=0)
    return (exceed + 1) / (SIGN_FLIP_MC_DRAWS + 1), f'Monte Carlo: {SIGN_FLIP_MC_DRAWS} draws, seed {SEED}, +1 correction'

def bh_qvalues(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return q
def change_metrics(r):
    """Per-trial change from the intact baseline: signed / absolute margin change and prediction transitions."""
    signed = BASE['margin'] - r['margin']
    ok_before, ok_after, changed = BASE['pred'] == Y, r['pred'] == Y, r['pred'] != BASE['pred']
    return dict(signed=signed, absolute=np.abs(signed), changed=changed, c2i=ok_before & ~ok_after,
                i2c=~ok_before & ok_after, i2i=~ok_before & ~ok_after & changed)

def subject_means(values):
    return np.array([values[mask].mean() for mask in SUBJ_MASKS])

def read_logits(path, rows=None):
    """Logits of one saved condition for the evaluated trials (same checks as notebook 04's load_logits)."""
    df = pd.read_csv(path)
    if rows is not None:
        df = df.iloc[rows].reset_index(drop=True)
    assert df.trial_id.tolist() == EVAL.trial_id.tolist() and np.array_equal(df.label_id.to_numpy(), Y)
    logits = df[LOGIT_COLS].to_numpy(np.float64)
    assert np.array_equal(df.pred_id.to_numpy(), logits.argmax(1))
    return logits

# ==== reuse check (verbatim from notebook 07) =========================================================================
def function_asts(notebook):
    defs = {}
    for cell in json.loads(Path(notebook).read_text())['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.FunctionDef):
                    defs[node.name] = ast.dump(node)
    return defs

def differing(functions, notebook):
    defs = function_asts(notebook)
    return [f.__name__ for f in functions if ast.dump(ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]) != defs.get(f.__name__)]

REUSED = {'04': ['find_repo_root', 'record_check', 'rel', 'sha256_file', 'sha256_text', 'write_atomic', 'write_json', 'write_csv',
                 'git_src', 'lmdb_txn', 'load_trials', 'weights_sha256', 'predict', 'close', 'max_err', 'summarize', 'head_id',
                 'attention_heads', 'merge_heads', 'canonical', 'intervene', 'capture_heads', 'true_class_margin', 'evaluate',
                 'bootstrap_ci', 'sign_flip_test', 'bh_qvalues'],
          '05': ['group_heads', 'group_intervention', 'change_metrics', 'subject_means', 'read_logits'],
          '07': ['ffn_replacement', 'layer_io', 'function_asts', 'differing']}

def check_reuse(extra=None):
    """Reused functions must be the archived notebooks' code, unchanged (syntax-tree comparison, formatting-independent)."""
    reused = {nb: list(names) for nb, names in REUSED.items()}
    for nb, names in (extra or {}).items():
        reused.setdefault(nb, []).extend(names)
    mismatch = [name for nb, names in reused.items() for name in differing([globals()[n] for n in names], OLD_NOTEBOOKS[nb])]
    record_check('reused_functions_identical_to_archived_notebooks', not mismatch, n_functions=sum(map(len, reused.values())),
                 by_notebook={nb: len(v) for nb, v in reused.items()}, differing=mismatch,
                 notebook_sha256={nb: sha256_file(OLD_NOTEBOOKS[nb]) for nb in reused})

# ==== ablation pipeline shared by notebooks 01 (zero) and 02 (mean) ===================================================
REPRESENTATIVE = ['L05-S-H03', 'L01-T-ALL', 'L05-ST-ALL', 'L06-FFN', 'L01-ST-ALL+FFN', 'ALL-HEADS', 'ALL-HEADS+ALL-FFN']

def check_batches():
    return {'val_first_16': np.arange(16), 'val_S088_last_7': np.flatnonzero(SUBJ == 'S088')[-7:]}

def ablation_run_key(method, **extra):
    return dict(pipeline=PIPELINE, method=method, split='val', **{k: v for k, v in shared_config().items() if k not in ('pipeline', 'split')},
                engine_code_sha256=code_sha256(ABLATION_ENGINE), precision='float32 (TF32 off), cudnn.deterministic, eval, inference_mode', **extra)

def write_conditions(method):
    cond = TARGET_TABLE.assign(method=method, alpha='', is_control=False, logits_row=TARGET_TABLE.target_order)
    write_csv(OUT / method / 'conditions.csv', cond[['logits_row', 'method', 'alpha', 'target_id', 'is_control'] +
                                                    [c for c in TARGET_TABLE.columns if c != 'target_id']])

def ablation_checks(method):
    """Before the sweep, on two small validation batches: no-op reconstruction of all 24 branches and the 12 FFN sites;
    the FFN hook changes only the FFN contribution; for EVERY target the expected hooks fire once, the selected values are
    exact, the other heads are untouched and the out_proj bias is kept; batch-order invariance; archived references;
    hook cleanup; unchanged weights."""
    noop_rows, attn_rows, ffn_rows, target_rows, order_rows, ref_rows = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        intact = {}
        for bname, pos in check_batches().items():
            xb = X_VAL[pos].to(DEVICE)
            clean_io = {}
            with layer_io(clean_io):
                official = model(xb)
            intact[bname] = official.clone()
            rec = {}
            with ffn_replacement(range(N_LAYERS), 'none', rec):
                lg = model(xb)
            noop_rows.append(dict(batch=bname, ok=torch.equal(lg, official) and len(rec) == N_LAYERS
                                  and all(r['calls'] == 1 and torch.equal(r['new'], r['own']) for r in rec.values())))
            rec = {}
            with group_intervention(list(HEAD_LOOKUP), 'none', records=rec):
                lg = model(xb)
            attn_rows.append(dict(batch=bname, n_branches=len(rec), logit_max_abs_err=max_err(lg, official),
                                  max_abs_err=max(max_err(r['out'], r['official']) for r in rec.values()),
                                  ok=len(rec) == 2 * N_LAYERS and all(r['calls'] == 1 and close(r['out'], r['official']) for r in rec.values())
                                     and close(lg, official) and bool((lg.argmax(1) == official.argmax(1)).all())))
            for l in range(N_LAYERS):
                rec, io_ = {}, {}
                with ffn_replacement([l], method, rec), layer_io(io_):
                    lg = model(xb)
                new = rec[('FFN', l)]['new']
                value = torch.zeros_like(new) if method == 'zero' else FFN_MEANS[l].expand_as(new)
                ffn_rows.append(dict(batch=bname, layer=l + 1, ok=list(rec) == [('FFN', l)] and rec[('FFN', l)]['calls'] == 1
                                     and torch.equal(new, value) and torch.equal(io_[('out', l)], io_[('h', l)] + new)
                                     and torch.equal(io_[('h', l)], clean_io[('h', l)]) and torch.equal(io_[('in', l)], clean_io[('in', l)])
                                     and all(torch.equal(io_[('out', k)], clean_io[('out', k)]) for k in range(l))
                                     and bool(torch.isfinite(lg).all())))
            for tid in TARGET_IDS:
                rec = {}
                with ablation(tid, method, rec):
                    lg = model(xb)
                t = TARGETS[tid]
                hooked = (sum(isinstance(k[0], int) for k in rec), sum(k[0] == 'FFN' for k in rec))
                expected = (len({HEAD_LOOKUP[h][:2] for h in t['heads']}), len(t['ffn_layers']))
                bias_kept = all(close(r['out'] - r['official'], branch_change(getattr(LAYERS[k[0]], BRANCH_MODULE[k[1]]), r['z'], r['z_new']))
                                for k, r in rec.items() if isinstance(k[0], int))
                target_rows.append(dict(batch=bname, target_id=tid, hooked_branches=hooked[0], hooked_ffn=hooked[1],
                                        ok=ablation_ok(tid, method, rec) and hooked == expected and bias_kept
                                           and bool(torch.isfinite(lg).all()) and hooks_left() == 0))
        pos = check_batches()['val_first_16']
        for tid in REPRESENTATIVE:
            outs = []
            for order in (pos, pos[::-1].copy()):
                with ablation(tid, method):
                    outs.append(model(X_VAL[order].to(DEVICE)))
            order_rows.append(dict(target_id=tid, max_abs_err=max_err(outs[1].flip(0), outs[0]), ok=close(outs[1].flip(0), outs[0])))
    with np.load(OLD['nb07'] / 'logits.npz') as f:
        old07 = dict(zip(f['condition_ids'].tolist(), f['logits']))
    references = [('L01-T-H03', 'notebook 04 (batch 64)', read_logits(OLD['nb04'] / 'trial_logits' / method / 'L01-T-H03.csv.gz')),
                  ('L05-ST-ALL', 'notebook 05 (batch 64)', read_logits(OLD['nb05'] / 'trial_logits' / method / 'L05-ST-ALL.csv.gz')),
                  ('L06-FFN', 'notebook 07 (batch 32)', old07[f'A-{method}-L06-FFN'].astype(np.float64))]
    for tid, source, reference in references:
        reference = reference.astype(np.float32)
        with ablation(tid, method):
            ours = predict(X_VAL)
        ref_rows.append(dict(target_id=tid, source=source, max_abs_err=float(np.abs(ours - reference).max()),
                             bitwise=bool(np.array_equal(ours, reference)),
                             ok=close(torch.from_numpy(ours), torch.from_numpy(reference)) and np.array_equal(ours.argmax(1), reference.argmax(1))))
    tol = dict(atol=ATOL, rtol=RTOL)
    summarize(noop_rows, 'noop_ffn_hooks_bit_identical_each_once', batches=list(check_batches()))
    summarize(attn_rows, 'noop_attention_reconstruction_all_24_branches', tolerance=tol)
    summarize(ffn_rows, f'ffn_{method}_replaces_only_the_ffn_contribution_no_layer_bypass', layers=N_LAYERS)
    summarize(target_rows, f'every_target_{method}_hooks_once_exact_values_others_untouched_bias_kept', n_targets=len(TARGET_IDS))
    summarize(order_rows, 'batch_order_invariance_representative_targets', tolerance=tol, targets=REPRESENTATIVE)
    summarize(ref_rows, f'archived_reference_conditions_reproduce_{method}', tolerance=tol)
    leftover = hooks_left()
    with torch.inference_mode():
        again = all(torch.equal(model(X_VAL[p].to(DEVICE)), intact[name]) for name, p in check_batches().items())
    record_check('hooks_removed_intact_logits_bit_identical', leftover == 0 and again, leftover_hooks=leftover)
    record_check('weights_unchanged', weights_sha256() == WEIGHTS_SHA256, weights_sha256=WEIGHTS_SHA256)
    PER_CASE.update(noop_ffn=noop_rows, noop_attention=attn_rows, ffn_site=ffn_rows, targets=target_rows, batch_order=order_rows, references=ref_rows)
    stop_if_failed(method, 'Nothing was run.')
    print(f'all {len(CHECKS)} checks passed ({time.perf_counter() - t0:.0f} s); worst: attention no-op logits '
          f'{max(r["logit_max_abs_err"] for r in attn_rows):.1e}, references {max(r["max_abs_err"] for r in ref_rows):.1e}, '
          f'reversed batch {max(r["max_abs_err"] for r in order_rows):.1e}')

def run_pilot(method):
    """One target of every family on the pilot trials (first 3 validation subjects), with the sweep's per-batch checks."""
    first = TARGET_TABLE.drop_duplicates('family')
    xp, yp = X_VAL[PILOT_POS], Y[PILOT_POS]
    rows, logits = [], {}
    for tid, family in zip(first.target_id, first.family):
        t0 = time.perf_counter()
        logits[tid], calls = run_target(tid, method, xp)
        rows.append(dict(method=method, target_id=tid, family=family, n_trials=len(PILOT_POS), subjects=';'.join(PILOT_SUBJECTS),
                         hooked_modules=len(calls), hook_calls=sum(calls.values()), finite=bool(np.isfinite(logits[tid]).all()),
                         clean_ba_pooled_frac=balanced_accuracy_score(yp, CLEAN[PILOT_POS].argmax(1)),
                         ablated_ba_pooled_frac=balanced_accuracy_score(yp, logits[tid].argmax(1)), seconds=time.perf_counter() - t0))
    pilot = pd.DataFrame(rows)
    write_csv(OUT / method / 'pilot.csv', pilot)
    expected_modules = [len({HEAD_LOOKUP[h][:2] for h in TARGETS[t]['heads']}) + len(TARGETS[t]['ffn_layers']) for t in pilot.target_id]
    record_check(f'pilot_every_family_{method}_ran_checked_per_batch', len(pilot) == TARGET_TABLE.family.nunique() and pilot.finite.all()
                 and pilot.hooked_modules.tolist() == expected_modules and hooks_left() == 0, targets=pilot.target_id.tolist())
    stop_if_failed(method, 'Stopped after the pilot.')
    return pilot, logits

def run_sweep(method, fingerprint_id):
    """All 161 targets, one at a time, each on the intact model; one chunk per target. A resume accepts only chunks with
    the same fingerprint."""
    chunk_dir = OUT / method / 'chunks'
    if DEVICE.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    t_start, ran, skipped = time.perf_counter(), 0, 0
    for k, tid in enumerate(TARGET_IDS):
        npz_path, meta_path = chunk_dir / f'{tid}.npz', chunk_dir / f'{tid}.json'
        if meta_path.is_file():
            if json.loads(meta_path.read_text())['fingerprint_id'] != fingerprint_id or not npz_path.is_file():
                raise RuntimeError(f'{rel(meta_path)} comes from another configuration; refusing to mix outputs.')
            skipped += 1
            continue
        t0 = time.perf_counter()
        logits, calls = run_target(tid, method, X_VAL)
        seconds = time.perf_counter() - t0
        assert hooks_left() == 0 and np.isfinite(logits).all(), f'{tid}: hooks left or non-finite logits'
        save_npz(npz_path, trial_ids=EVAL.trial_id.to_numpy().astype(str), logits=logits)
        write_json(meta_path, dict(fingerprint_id=fingerprint_id, method=method, target_id=tid, n_trials=N, seconds=seconds, hook_calls=calls,
                                   batch_size=BATCH_SIZE, device=DEVICE_NAME,
                                   peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if DEVICE.startswith('cuda') else None,
                                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, finished_utc=now_utc()))
        ran += 1
        if ran <= 3 or k % 20 == 0 or k == len(TARGET_IDS) - 1:
            print(f'[{k + 1:3d}/{len(TARGET_IDS)}] {tid:18s} {seconds:4.1f} s  BA {100 * balanced_accuracy_score(Y, logits.argmax(1)):.2f}%  '
                  f'hook calls {sum(calls.values())}')
    print(f'{ran} targets run, {skipped} already done (resumed); {time.perf_counter() - t_start:.0f} s')

def merge_sweep(method, fingerprint_id, pilot_logits):
    """Merge the chunks into <method>/logits.npz ([161, N, 4]) and check the complete run."""
    chunk_dir = OUT / method / 'chunks'
    parts, meta = [], {}
    for tid in TARGET_IDS:
        meta[tid] = json.loads((chunk_dir / f'{tid}.json').read_text())
        assert meta[tid]['fingerprint_id'] == fingerprint_id, f'{tid}: chunk from another configuration'
        with np.load(chunk_dir / f'{tid}.npz') as f:
            assert f['trial_ids'].tolist() == EVAL.trial_id.tolist()
            parts.append(f['logits'])
    logits = np.stack(parts)
    save_npz(OUT / method / 'logits.npz', compressed=True, clean=CLEAN, logits=logits, target_ids=np.array(TARGET_IDS),
             trial_ids=EVAL.trial_id.to_numpy().astype(str), subject_ids=SUBJ.astype(str), label_ids=Y, class_names=np.array(CLASS_NAMES),
             axes=np.array('logits: target (logits_row of conditions.csv), trial (row of baseline/trial_manifest.csv), class'))
    again = predict(X_VAL)
    record_check(f'{method}_161_of_161_targets_complete_shapes_finite', logits.shape == (len(TARGET_IDS), N, N_CLASSES)
                 and bool(np.isfinite(logits).all()), shape=list(logits.shape))
    record_check('intact_after_sweep_bit_identical_to_clean_baseline', np.array_equal(again, CLEAN))
    idx = {t: k for k, t in enumerate(TARGET_IDS)}
    a = np.stack([pilot_logits[t] for t in pilot_logits])
    b = logits[[idx[t] for t in pilot_logits]][:, PILOT_POS]
    record_check('pilot_and_sweep_agree_on_pilot_trials', close(torch.from_numpy(a), torch.from_numpy(np.ascontiguousarray(b))),
                 n_targets=len(pilot_logits), max_abs_err=float(np.abs(a - b).max()), bitwise_fraction=float(np.mean(np.all(a == b, axis=(0, 2)))),
                 note='the last pilot batch has a different composition from the sweep batch holding the same trials')
    record_check('weights_unchanged_no_hooks_after_sweep', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    stop_if_failed(method, 'The merged run is not complete.')
    print(f'merged: logits {logits.shape} (target x trial x class) -> {rel(OUT / method / "logits.npz")}; '
          f'compute {sum(m["seconds"] for m in meta.values()):.0f} s summed over targets')
    return logits, meta

SUBJECT_METRICS = ([('ba', 'ba_loss', 'pp'), ('margin', 'margin_drop', 'logit'), ('abs_margin', 'abs_margin_change', 'logit')]
                   + [(f'recall_{c}', f'recall_loss_{c}', 'pp') for c in CLASS_NAMES])

def subject_vectors(r):
    """Per-subject paired effects of one condition vs clean (NaN where a subject is not applicable); positive = it hurts."""
    ch = change_metrics(r)
    v = dict(ba=100 * (BASE['subj_ba'] - r['subj_ba']), margin=BASE['subj_margin'] - r['subj_margin'], abs_margin=subject_means(ch['absolute']))
    for k, c in enumerate(CLASS_NAMES):
        v[f'recall_{c}'] = 100 * (BASE['subj_recall'][:, k] - r['subj_recall'][:, k])
    return v

def family_tests(values, ids, families, mask=None):
    """Exact sign-flip p per target and BH q within each predeclared test family (in target order)."""
    p, q, text = {}, {}, None
    for family in dict.fromkeys(families):
        members = [t for t, f in zip(ids, families) if f == family]
        d = np.column_stack([values[t] for t in members])
        pf, text = sign_flip_test(d if mask is None else d[mask])
        p.update(zip(members, pf))
        q.update(zip(members, bh_qvalues(pf)))
    return p, q, text

def confusion_rows(key, cm, **extra):
    return [dict(**extra, target_id=key, true_label=CLASS_NAMES[i], pred_label=CLASS_NAMES[j], count=int(cm[i, j]))
            for i in range(N_CLASSES) for j in range(N_CLASSES)]

def ablation_metrics(method, logits, meta):
    """summary.csv (one row per target), subject_effects.csv, confusion_matrices.csv. Float64 metrics from the saved float32
    logits; loss = clean minus ablated; 95% CIs from the paired subject bootstrap; sign-flip p and BH q on the subject BA
    loss within each test family (single_heads 96, layer_head_groups 36, layer_ffn 12, layer_heads_and_ffn 12, network 5)."""
    results = {t: evaluate(logits[k].astype(np.float64)) for k, t in enumerate(TARGET_IDS)}
    vec = {t: subject_vectors(results[t]) for t in TARGET_IDS}
    ci = {}
    for key, _, _ in SUBJECT_METRICS:
        values = np.column_stack([vec[t][key] for t in TARGET_IDS])
        lo, hi = bootstrap_ci(values)
        keep = ~np.isnan(values).any(axis=1)
        ci[key] = {t: (values[keep, j].mean(), lo[j], hi[j]) for j, t in enumerate(TARGET_IDS)}
    p, q, test_text = family_tests({t: vec[t]['ba'] for t in TARGET_IDS}, TARGET_IDS, TARGET_TABLE.test_family.tolist(), ELIGIBLE_MASK)
    family_size = TARGET_TABLE.test_family.value_counts().to_dict()
    rows, subject_rows, cm_rows = [], [], confusion_rows('clean', BASE['cm'], method=method)
    for k, t in enumerate(TARGET_IDS):
        r, ch, info = results[t], change_metrics(results[t]), TARGET_BY_ID[t]
        row = dict(logits_row=k, method=method, **info, n_trials=N, n_subjects=len(SUBJECTS), n_subjects_eligible=int(ELIGIBLE_MASK.sum()),
                   clean_ba_pooled_frac=BASE['ba'], ablated_ba_pooled_frac=r['ba'], ba_loss_pooled_pp=100 * (BASE['ba'] - r['ba']),
                   clean_ba_subject_mean_frac=np.nanmean(BASE['subj_ba']), ablated_ba_subject_mean_frac=np.nanmean(r['subj_ba']))
        for key, stem, unit in SUBJECT_METRICS[:1]:
            mean, lo, hi = ci[key][t]
            row.update({f'{stem}_subject_mean_{unit}': mean, f'{stem}_ci_low_{unit}': lo, f'{stem}_ci_high_{unit}': hi})
        row.update(p_sign_flip=p[t], q_bh=q[t], test_family_size=family_size[info['test_family']], p_note=P_NOTE)
        for key, stem, unit in SUBJECT_METRICS[1:3]:
            mean, lo, hi = ci[key][t]
            row.update({f'{stem}_subject_mean_{unit}': mean, f'{stem}_ci_low_{unit}': lo, f'{stem}_ci_high_{unit}': hi})
        row.update(clean_margin_trial_mean_logit=BASE['margin'].mean(), ablated_margin_trial_mean_logit=r['margin'].mean(),
                   margin_drop_trial_mean_logit=ch['signed'].mean(), abs_margin_change_trial_mean_logit=ch['absolute'].mean())
        for i, c in enumerate(CLASS_NAMES):
            mean, lo, hi = ci[f'recall_{c}'][t]
            row.update({f'clean_recall_{c}_frac': BASE['recall'][i], f'ablated_recall_{c}_frac': r['recall'][i],
                        f'recall_loss_{c}_pooled_pp': 100 * (BASE['recall'][i] - r['recall'][i]),
                        f'recall_loss_{c}_subject_mean_pp': mean, f'recall_loss_{c}_ci_low_pp': lo, f'recall_loss_{c}_ci_high_pp': hi})
        row.update(clean_f1_weighted=BASE['f1'], ablated_f1_weighted=r['f1'], f1_weighted_loss_pp=100 * (BASE['f1'] - r['f1']),
                   clean_kappa=BASE['kappa'], ablated_kappa=r['kappa'], kappa_loss=BASE['kappa'] - r['kappa'],
                   n_pred_changed=int(ch['changed'].sum()), n_correct_to_wrong=int(ch['c2i'].sum()), n_wrong_to_correct=int(ch['i2c'].sum()),
                   n_wrong_to_other_wrong=int(ch['i2i'].sum()), runtime_s=meta[t]['seconds'], hook_calls=int(sum(meta[t]['hook_calls'].values())))
        rows.append(row)
        for i, s in enumerate(SUBJECTS):
            m = SUBJ_MASKS[i]
            subject_rows.append(dict(method=method, target_id=t, subject_id=s, n_trials=int(m.sum()), eligible=bool(ELIGIBLE_MASK[i]),
                                     clean_ba_frac=BASE['subj_ba'][i], ablated_ba_frac=r['subj_ba'][i], ba_loss_pp=vec[t]['ba'][i],
                                     margin_drop_logit=vec[t]['margin'][i], abs_margin_change_logit=vec[t]['abs_margin'][i],
                                     **{f'recall_loss_{c}_pp': vec[t][f'recall_{c}'][i] for c in CLASS_NAMES},
                                     n_pred_changed=int(ch['changed'][m].sum()), n_correct_to_wrong=int(ch['c2i'][m].sum()),
                                     n_wrong_to_correct=int(ch['i2c'][m].sum())))
        cm_rows += confusion_rows(t, r['cm'], method=method)
    summary = pd.DataFrame(rows)
    write_csv(OUT / method / 'summary.csv', summary)
    write_csv(OUT / method / 'subject_effects.csv', pd.DataFrame(subject_rows))
    write_csv(OUT / method / 'confusion_matrices.csv', pd.DataFrame(cm_rows))
    record_check(f'{method}_summary_one_row_per_target_in_order', summary.target_id.tolist() == TARGET_IDS and summary.logits_row.tolist() == list(range(len(TARGET_IDS))),
                 n_rows=len(summary), sign_flip=test_text)
    print(f'{method}: summary {summary.shape}, subject_effects {len(subject_rows)} rows, confusion {len(cm_rows)} rows; sign-flip: {test_text}')
    return summary, results, vec

def nonadditivity_definitions():
    """(contrast_id, type, observed target, component targets). Notebook 05's group-minus-sum-of-heads analysis plus the
    joint attention/FFN and network-wide counterparts. Descriptive only."""
    defs = []
    for l in range(N_LAYERS):
        L = f'L{l + 1:02d}'
        for g in GROUP_TYPES:
            defs.append((f'{L}-{g} - sum of its heads', 'group_minus_sum_of_heads', f'{L}-{g}', group_heads(l, g)))
        defs.append((f'{L}-ST-ALL - (S-ALL + T-ALL)', 'all_heads_minus_branches', f'{L}-ST-ALL', [f'{L}-S-ALL', f'{L}-T-ALL']))
        defs.append((f'{L}-ST-ALL+FFN - (ST-ALL + FFN)', 'joint_minus_heads_and_ffn', f'{L}-ST-ALL+FFN', [f'{L}-ST-ALL', f'{L}-FFN']))
    for tid in ('ALL-S-HEADS', 'ALL-T-HEADS', 'ALL-HEADS'):
        defs.append((f'{tid} - sum of its heads', 'network_minus_sum_of_heads', tid, TARGETS[tid]['heads']))
    defs.append(('ALL-HEADS - (ALL-S-HEADS + ALL-T-HEADS)', 'network_heads_minus_branches', 'ALL-HEADS', ['ALL-S-HEADS', 'ALL-T-HEADS']))
    defs.append(('ALL-FFN - sum of layer FFNs', 'network_ffn_minus_sum_of_ffns', 'ALL-FFN', [f'L{l + 1:02d}-FFN' for l in range(N_LAYERS)]))
    defs.append(('ALL-HEADS+ALL-FFN - (ALL-HEADS + ALL-FFN)', 'network_joint_minus_heads_and_ffn', 'ALL-HEADS+ALL-FFN', ['ALL-HEADS', 'ALL-FFN']))
    return defs

def nonadditivity(method, results, vec):
    """Observed loss minus the sum of the separate losses (pp for BA, logits for the signed margin): pooled, and as a
    subject-mean of within-subject contrasts with a bootstrap CI. Descriptive nonadditivity, not evidence of a circuit."""
    rows, j_ba, j_margin = [], [], []
    for cid, kind, obs, parts in nonadditivity_definitions():
        o_ba = 100 * (BASE['ba'] - results[obs]['ba'])
        r_ba = sum(100 * (BASE['ba'] - results[p]['ba']) for p in parts)
        o_m = (BASE['margin'] - results[obs]['margin']).mean()
        r_m = sum((BASE['margin'] - results[p]['margin']).mean() for p in parts)
        ref_ba, ref_m = sum(vec[p]['ba'] for p in parts), sum(vec[p]['margin'] for p in parts)
        j_ba.append(vec[obs]['ba'] - ref_ba)
        j_margin.append(vec[obs]['margin'] - ref_m)
        rows.append(dict(method=method, contrast_id=cid, contrast_type=kind, observed_target=obs, n_components=len(parts), components=';'.join(parts),
                         observed_ba_loss_pooled_pp=o_ba, sum_of_parts_ba_loss_pooled_pp=r_ba, nonadditivity_ba_pooled_pp=o_ba - r_ba,
                         observed_ba_loss_subject_mean_pp=np.nanmean(vec[obs]['ba']), sum_of_parts_ba_loss_subject_mean_pp=np.nanmean(ref_ba),
                         nonadditivity_ba_subject_mean_pp=np.nanmean(j_ba[-1]),
                         observed_margin_drop_trial_mean_logit=o_m, sum_of_parts_margin_drop_trial_mean_logit=r_m,
                         nonadditivity_margin_trial_mean_logit=o_m - r_m, observed_margin_drop_subject_mean_logit=vec[obs]['margin'].mean(),
                         sum_of_parts_margin_drop_subject_mean_logit=ref_m.mean(), nonadditivity_margin_subject_mean_logit=j_margin[-1].mean()))
    table = pd.DataFrame(rows)
    for name, vals, unit in (('ba', j_ba, 'pp'), ('margin', j_margin, 'logit')):
        lo, hi = bootstrap_ci(np.column_stack(vals))
        col = table.columns.get_loc(f'nonadditivity_{name}_subject_mean_{unit}') + 1
        table.insert(col, f'nonadditivity_{name}_ci_low_{unit}', lo)
        table.insert(col + 1, f'nonadditivity_{name}_ci_high_{unit}', hi)
    table['note'] = 'descriptive: observed loss minus the sum of the separate losses; not evidence of a unique circuit'
    write_csv(OUT / method / 'nonadditivity.csv', table)
    return table

def contrast_row(contrast_id, role, metric, unit, left, right, d_left, d_right, **extra):
    """Paired subject contrast left - right: subject mean and bootstrap CI (subjects where both are defined)."""
    d = d_left - d_right
    keep = ~np.isnan(d)
    lo, hi = bootstrap_ci(d[:, None])
    return dict(contrast_id=contrast_id, role=role, metric=metric, unit=unit, left=left, right=right, n_subjects=int(keep.sum()),
                left_subject_mean=d_left[keep].mean(), right_subject_mean=d_right[keep].mean(), difference_subject_mean=d[keep].mean(),
                ci_low=lo[0], ci_high=hi[0], **extra)

def paired_contrasts(vec, metrics, test_key, mask=None, **extra):
    """The two predefined comparisons (all FFNs vs all heads; L01 FFN vs L01's 8 heads) with exact sign-flip p and BH
    across the two (on `test_key`); descriptive CIs for the other metrics and for every layer's FFN vs its 8 heads.
    Equal numbers of replaced values do not imply equal magnitude or function."""
    rows = []
    d = np.column_stack([vec[a][test_key] - vec[b][test_key] for a, b in PRIMARY_CONTRASTS])
    p, text = sign_flip_test(d if mask is None else d[mask])
    q = bh_qvalues(p)
    for j, (a, b) in enumerate(PRIMARY_CONTRASTS):
        for key, (metric, unit) in metrics.items():
            tested = key == test_key
            rows.append(contrast_row(f'{a} - {b}', 'primary' if tested else 'descriptive', metric, unit, a, b, vec[a][key], vec[b][key], **extra,
                                     p_sign_flip=p[j] if tested else np.nan, q_bh_two_primary=q[j] if tested else np.nan,
                                     p_note=f'{P_NOTE}; {text}' if tested else 'descriptive (CI only)'))
    for l in range(N_LAYERS):
        a, b = f'L{l + 1:02d}-FFN', f'L{l + 1:02d}-ST-ALL'
        if (a, b) in PRIMARY_CONTRASTS:
            continue
        for key, (metric, unit) in metrics.items():
            rows.append(contrast_row(f'{a} - {b}', 'descriptive', metric, unit, a, b, vec[a][key], vec[b][key], **extra,
                                     p_sign_flip=np.nan, q_bh_two_primary=np.nan, p_note='descriptive (CI only)'))
    table = pd.DataFrame(rows)
    table['note'] = 'equal numbers of replaced values (51,200 per trial per layer) do not imply equal magnitude or function'
    return table

def compare_archived(method, logits, summary):
    """Overlapping conditions of notebooks 04 (96 heads), 05 (36 groups) and 07 (12 FFNs + 4 network targets): logits and
    statistics side by side. Differences are reported and explained, never forced to agree."""
    s = summary.set_index('target_id')
    idx = {t: k for k, t in enumerate(TARGET_IDS)}
    old04 = pd.read_csv(OLD['nb04'] / 'head_ablation_summary.csv')
    old05 = pd.read_csv(OLD['nb05'] / 'group_ablation_summary.csv')
    old07 = pd.read_csv(OLD['nb07'] / 'ffn_network_ablation_summary.csv').set_index('condition_id')
    with np.load(OLD['nb07'] / 'logits.npz') as f:
        logits07 = dict(zip(f['condition_ids'].tolist(), f['logits']))
    common = [('ba_loss_pooled_pp', 'ba_drop_pooled_pp'), ('ba_loss_subject_mean_pp', 'ba_drop_subject_mean_pp'),
              ('ba_loss_ci_low_pp', 'ba_drop_subject_mean_ci95_low_pp'), ('ba_loss_ci_high_pp', 'ba_drop_subject_mean_ci95_high_pp'),
              ('margin_drop_subject_mean_logit', 'margin_drop_subject_mean_logit'), ('p_sign_flip', 'sign_flip_p_two_sided')]
    sources = []
    for _, r in old04[old04.method == method].iterrows():
        sources.append((r['head_id'], 'notebook 04', 64, OLD['nb04'] / 'trial_logits' / method / f'{r["head_id"]}.csv.gz', r, 'bh_q_zero96'))
    for _, r in old05[old05.method == method].iterrows():
        sources.append((r['group_id'], 'notebook 05', 64, OLD['nb05'] / 'trial_logits' / method / f'{r["group_id"]}.csv.gz', r, 'bh_q_zero36'))
    for cid in logits07:
        if cid.startswith(f'A-{method}-'):
            sources.append((cid[len(f'A-{method}-'):], 'notebook 07', 32, cid, old07.loc[cid], 'bh_q_within_family'))
    rows = []
    for tid, source, batch, where, old, q_col in sources:
        old_logits = (logits07[where] if source == 'notebook 07' else read_logits(where).astype(np.float32))
        new_logits = logits[idx[tid]]
        row = dict(method=method, target_id=tid, source=source, source_batch_size=batch,
                   logits_max_abs_diff=float(np.abs(new_logits.astype(np.float64) - old_logits).max()),
                   logits_bitwise_equal=bool(np.array_equal(new_logits, old_logits)),
                   logits_within_fp32_tolerance=close(torch.from_numpy(new_logits), torch.from_numpy(old_logits)),
                   n_prediction_differences=int((new_logits.argmax(1) != old_logits.argmax(1)).sum()))
        for new_col, old_col in common + [('q_bh', q_col)]:
            row.update({f'{new_col}_new': s.loc[tid, new_col], f'{new_col}_old': old[old_col], f'{new_col}_diff': s.loc[tid, new_col] - old[old_col]})
        notes = []
        if not row['logits_bitwise_equal']:
            notes.append(f'batch size {batch} in {source} vs {BATCH_SIZE} here: FP32 summation order differs')
        if source != 'notebook 07' and method == 'mean':
            notes.append(f'{source} treated mean ablation as descriptive (no p or q); p and q are new here')
        if source == 'notebook 07' and abs(row['q_bh_diff']) > 1e-12:
            notes.append('BH family differs: notebook 07 tested its 16 FFN/network conditions together; here layer_ffn (12) and network (5)')
        if row['n_prediction_differences']:
            notes.append(f'{row["n_prediction_differences"]} near-tie predictions differ')
        row['explanation'] = '; '.join(notes) or 'identical'
        rows.append(row)
    table = pd.DataFrame(rows)
    write_csv(OUT / method / 'archived_comparison.csv', table)
    stat_diff = table[[c for c in table.columns if c.endswith('_diff') and not c.startswith('logits') and not c.startswith('q_bh')]].abs().max()
    record_check(f'{method}_archived_overlap_within_fp32_tolerance', bool(table.logits_within_fp32_tolerance.all()), n_conditions=len(table),
                 by_source=table.groupby('source').size().to_dict(), n_bitwise=int(table.logits_bitwise_equal.sum()),
                 n_prediction_differences=int(table.n_prediction_differences.sum()), max_logit_diff=float(table.logits_max_abs_diff.max()),
                 max_statistic_diff={k: float(v) for k, v in stat_diff.items()})
    return table

# ==== figures ========================================================================================================
INK, INK_2, HAIRLINE, MUTED = '#191919', '#666666', '#c2c2c2', '#9c9c9c'
FAMILY_SERIES = [('S-ALL', '4 spatial heads', '#257de0', 'o'), ('T-ALL', '4 temporal heads', '#f47230', '^'),
                 ('ST-ALL', 'all 8 heads', '#00b894', 's'), ('FFN', 'FFN', '#f2a600', 'D'), ('ST-ALL+FFN', '8 heads + FFN', '#ee7fac', 'v')]
NETWORK_IDS = ['ALL-S-HEADS', 'ALL-T-HEADS', 'ALL-HEADS', 'ALL-FFN', 'ALL-HEADS+ALL-FFN']
NETWORK_LABELS = ['48 spatial\nheads', '48 temporal\nheads', 'all 96\nheads', 'all 12\nFFNs', '96 heads\n+ 12 FFNs']
NETWORK_COLORS = [c for _, _, c, _ in FAMILY_SERIES]
HEAD_COLUMNS = [f'S-H{h + 1}' for h in range(4)] + [f'T-H{h + 1}' for h in range(4)]
plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 150, 'font.size': 9, 'axes.titlesize': 10, 'axes.edgecolor': HAIRLINE,
                     'axes.labelcolor': INK, 'text.color': INK, 'axes.titlecolor': INK, 'xtick.color': INK_2, 'ytick.color': INK_2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

def save_figure(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)

def sym_limit(*arrays):
    m = max(float(np.nanmax(np.abs(a))) for a in arrays)
    return m if m > 0 else 1.0

def head_grid(table, column):
    """12 x 8 (layers x [S-H1..S-H4, T-H1..T-H4]) values of one column of a table indexed by target_id."""
    return np.array([[table.loc[head_id(l, b, h), column] for b in 'ST' for h in range(N_HEADS)] for l in range(N_LAYERS)], dtype=float)

def family_grid(table, column):
    """13 x 5: layers L01-L12 x (4 S, 4 T, 8 heads, FFN, 8 heads + FFN), then the network row in the same column order."""
    rows = [[table.loc[f'L{l + 1:02d}-{s}', column] for s, *_ in FAMILY_SERIES] for l in range(N_LAYERS)]
    return np.array(rows + [[table.loc[t, column] for t in NETWORK_IDS]], dtype=float)

def draw_grid(ax, grid, vmax, title, unit, xlabels, ylabels, fmt, split=None, hsplit=None):
    im = ax.imshow(grid, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    for (i, j), v in np.ndenumerate(grid):
        if np.isfinite(v):
            ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=6.3, color='white' if abs(v) > 0.6 * vmax else INK)
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=7.5)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=7.5)
    ax.tick_params(length=0)
    if split is not None:
        ax.axvline(split, color='white', lw=3)
    if hsplit is not None:
        ax.axhline(hsplit, color='white', lw=3)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label(unit)

def draw_head_grid(ax, grid, vmax, title, unit, fmt='{:+.1f}'):
    draw_grid(ax, grid, vmax, title, unit, HEAD_COLUMNS, [f'L{l + 1:02d}' for l in range(N_LAYERS)], fmt, split=3.5)

def draw_family_grid(ax, grid, vmax, title, unit, fmt='{:+.1f}'):
    draw_grid(ax, grid, vmax, title, unit, ['4 S', '4 T', '8 heads', 'FFN', '8 h+FFN'],
              [f'L{l + 1:02d}' for l in range(N_LAYERS)] + ['network'], fmt, hsplit=N_LAYERS - 0.5)

def draw_layers(ax, table, col, lo=None, hi=None, ylabel='', title='', legend=True):
    x = np.arange(1, N_LAYERS + 1)
    for k, (suffix, label, color, marker) in enumerate(FAMILY_SERIES):
        ids = [f'L{l:02d}-{suffix}' for l in x]
        v = table.loc[ids, col].to_numpy(float)
        err = None if lo is None else [v - table.loc[ids, lo].to_numpy(float), table.loc[ids, hi].to_numpy(float) - v]
        ax.errorbar(x + (k - 2) * 0.13, v, yerr=err, color=color, marker=marker, ms=4, lw=1.2, elinewidth=0.9, capsize=0, label=label)
    ax.axhline(0, color=HAIRLINE, lw=1, zorder=0)
    ax.set_xticks(x, [f'L{l:02d}' for l in x])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend:
        ax.legend(fontsize=7.5, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12))

def draw_network(ax, groups, col, lo, hi, ylabel, title, fmt='{:.1f}'):
    """Bars for the 5 network-wide targets; `groups` = {label: table indexed by target_id}; groups are told apart by
    position and hatching (colour follows the target)."""
    width = 0.8 / len(groups)
    x = np.arange(len(NETWORK_IDS))
    for g, (label, table) in enumerate(groups.items()):
        v = table.loc[NETWORK_IDS, col].to_numpy(float)
        a, b = table.loc[NETWORK_IDS, lo].to_numpy(float), table.loc[NETWORK_IDS, hi].to_numpy(float)
        pos = x + (g - (len(groups) - 1) / 2) * width
        ax.bar(pos, v, width=width * 0.92, color=NETWORK_COLORS, edgecolor='white', hatch='////' if g else None, label=label)
        ax.errorbar(pos, v, yerr=[v - a, b - v], fmt='none', ecolor=INK, elinewidth=1, capsize=0)
        for xi, vi, ai, bi in zip(pos, v, a, b):
            ax.text(xi, bi if vi >= 0 else ai, fmt.format(vi), ha='center', va='bottom' if vi >= 0 else 'top', fontsize=7)
    ax.axhline(0, color=HAIRLINE, lw=1)
    ax.set_xticks(x, NETWORK_LABELS, fontsize=7.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(groups) > 1:
        ax.legend(fontsize=7.5, loc='upper left')

def draw_confusion(ax, counts, title):
    counts = np.asarray(counts, dtype=float)
    pct = 100 * counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(pct):
        ax.text(j, i, f'{v:.0f}%', ha='center', va='center', fontsize=7, color='white' if v > 55 else INK)
    short = ['L fist', 'R fist', 'fists', 'feet']
    ax.set_xticks(range(4), short, fontsize=7)
    ax.set_yticks(range(4), short, fontsize=7)
    ax.set_xlabel('predicted', fontsize=7.5)
    ax.set_ylabel('true', fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.tick_params(length=0)

def ablation_figures(method, summary, results):
    """All 96 heads (12 x 8), the 12-layer families, the 5 network-wide targets, class recall and confusion views."""
    s, fig_dir = summary.set_index('target_id'), OUT / method / 'figures'
    clean_ba = 100 * BASE['ba']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    g = head_grid(s, 'ba_loss_subject_mean_pp')
    draw_head_grid(axes[0], g, sym_limit(g), f'{method}: BA loss per head (subject mean, pp)', 'pp (clean minus ablated)')
    g = head_grid(s, 'margin_drop_subject_mean_logit')
    draw_head_grid(axes[1], g, sym_limit(g), f'{method}: true-class margin drop per head (subject mean)', 'logits', fmt='{:+.3f}')
    save_figure(fig, fig_dir / 'heads_12x8.png')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    draw_layers(axes[0], s, 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp',
                f'BA loss, subject mean (pp; clean {clean_ba:.2f}%)', f'{method}: layer groups, FFN and joint targets (95% CI)')
    draw_layers(axes[1], s, 'margin_drop_subject_mean_logit', 'margin_drop_ci_low_logit', 'margin_drop_ci_high_logit',
                'true-class margin drop (logits)', f'{method}: margin drop (95% CI)', legend=False)
    save_figure(fig, fig_dir / 'layers.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    draw_network(axes[0], {method: s}, 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp',
                 f'BA loss, subject mean (pp; clean {clean_ba:.2f}%)', f'{method}: network-wide targets (95% CI)')
    draw_network(axes[1], {method: s}, 'margin_drop_subject_mean_logit', 'margin_drop_ci_low_logit', 'margin_drop_ci_high_logit',
                 'true-class margin drop (logits)', f'{method}: network-wide margin drop', fmt='{:.2f}')
    save_figure(fig, fig_dir / 'network.png')

    cols = [f'recall_loss_{c}_pooled_pp' for c in CLASS_NAMES]
    grids = [head_grid(s, c) for c in cols]
    vmax = sym_limit(*grids)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), constrained_layout=True)
    for ax, gr, c in zip(axes.ravel(), grids, CLASS_NAMES):
        draw_head_grid(ax, gr, vmax, f'{method}: {c} recall loss per head (pooled, pp)', 'pp')
    save_figure(fig, fig_dir / 'class_recall_heads.png')
    grids = [family_grid(s, c) for c in cols]
    vmax = sym_limit(*grids)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2), constrained_layout=True)
    for ax, gr, c in zip(axes, grids, CLASS_NAMES):
        draw_family_grid(ax, gr, vmax, f'{c} recall loss (pooled, pp)', 'pp')
    fig.suptitle(f'{method}: class recall loss for layer families and network-wide targets (common scale)')
    save_figure(fig, fig_dir / 'class_recall_layers_network.png')

    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4), constrained_layout=True)
    draw_confusion(axes[0], BASE['cm'], f'clean (BA {clean_ba:.1f}%)')
    for ax, t, label in zip(axes[1:], NETWORK_IDS, NETWORK_LABELS):
        name = label.replace('\n', ' ')
        draw_confusion(ax, results[t]['cm'], f'{method}: {name} (BA {100 * results[t]["ba"]:.1f}%)')
    fig.suptitle(f'{method}: confusion matrices, row-normalised (% of true-class trials)')
    save_figure(fig, fig_dir / 'confusion_network.png')

def ablation_readme(method, how):
    lines = [f'# {method.capitalize()} ablation (CBraMod PhysioNet-MI, seed 3407, validation: {N} trials, {len(SUBJECTS)} subjects)', '',
             f'Targets: the 161 of `../targets.csv`, each run alone on the intact model ({how}). Heads: `Z_h` before concatenation and '
             'out_proj (out_proj bias kept). FFN: the `linear2` output, bias included, before the residual addition. Joint targets '
             'replace all selected contributions in one pass; residual paths and later layers run normally.', '',
             '| family | targets |', '|---|---:|'] + [f'| {f} | {n} |' for f, n in TARGET_TABLE.groupby('family', sort=False).size().items()] + [
             f'| **total** | **{len(TARGET_IDS)}** |', '',
             '**Files.** `conditions.csv` (definitions, logits row), `summary.csv` (one row per target), `subject_effects.csv`, '
             '`confusion_matrices.csv`, `logits.npz` (`clean` [N, 4], `logits` [161, N, 4]), `nonadditivity.csv`, `paired_contrasts.csv`, '
             '`archived_comparison.csv` (notebooks 04/05/07), `pilot.csv`, `checks.json`, `figures/`.', '',
             '**Metrics.** loss = clean minus ablated. `*_pooled_*`: all trials; `*_subject_mean_*`: per subject, then the mean over '
             'subjects; `*_ci_low/high_*`: 95% paired subject bootstrap (10,000, seed 3407); units `_frac` (0-1), `_pp` (percentage '
             'points), `_logit`. `margin` = z[y] - max other logit. `p_sign_flip`: exact two-sided sign-flip over subjects on the subject '
             'BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Exploratory validation results.', '']
    write_atomic(OUT / method / 'README.md', lambda p: p.write_text('\n'.join(lines)))

def finish_method(method, fingerprint_id, run_key, **extra):
    stop_if_failed(method, 'Run not marked complete.')
    record = read_run_config()[method]
    record.update(fingerprint_id=fingerprint_id, run_key=run_key, status='complete',
                  environment=dict(conda_env=Path(sys.prefix).name, versions=VERSIONS, device=DEVICE_NAME, batch_size=BATCH_SIZE),
                  n_checks=len(CHECKS), all_checks_passed=all(c['passed'] for c in CHECKS), finished_utc=now_utc(),
                  notebook_runtime_s=time.perf_counter() - NOTEBOOK_T0, **extra)
    update_run_config(method, record)
    print(f'{method}: complete; {len(CHECKS)} checks passed; notebook {record["notebook_runtime_s"]:.0f} s')
