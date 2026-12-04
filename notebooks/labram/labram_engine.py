"""Shared code of the LaBraM-Base notebooks 02 (zero ablation), 03 (mean ablation) and 04 (causal tracing) in notebooks/labram:
the CBraMod study of notebooks/final_reproduction, run the same way on the fine-tuned LaBraM-Base checkpoint (notebook 01).

Each notebook runs this file with `%run -i labram_engine.py`, so everything is defined in the notebook's namespace. Functions
in the "verbatim" blocks are the CBraMod study's code (final_engine.py and 03_causal_tracing.ipynb), unchanged; every notebook
re-checks this (syntax-tree comparison, docstrings ignored). The rest is adapted to LaBraM: 12 blocks of 10 attention heads
(one attention per block, no spatial / temporal branches), a class token, layer scale (gamma_1, gamma_2) and an `mlp` FFN.
Validation split only: the test split is never read.
"""
import ast, copy, hashlib, inspect, json, math, os, pickle, platform, resource, subprocess, sys, textwrap, time, types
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
EXPECTED_CHECKPOINT = 'epoch49_val_acc_0.59347_kappa_0.45792_f1_0.59458.pth'
EXPECTED_CHECKPOINT_SHA256 = 'f876507ff8ef2e9e8a6d9ad0b3d0e15a6da203d737170102d13e9e821585f5cf'
EXPECTED_CLEAN_VALIDATION = dict(ba='0.59347', f1='0.59458', kappa='0.45792')      # notebook 01 (fine-tuning run)
EXPECTED_COUNTS = dict(train_trials=6300, val_trials=1734, val_subjects=19)
EXPECTED_DATA_HASHES = dict(                                                       # the data of the CBraMod study
    val_trial_ids_sha256='95a56a968557f11549075a43e2dba16124881b866755c13c7be4d285c2414f59',
    val_data_sha256='3b958f75fd795c943b88950a5a18052d2755276a9844aef4a69fdda760138318',
    train_trial_ids_sha256='7e2d7c1bd10e8e574d0232f934f9be67d5bbf2fffff071ed5420a3350c35b4a4')
EXPECTED_N_TARGETS = 159        # 120 heads, 12 layer head groups, 12 FFNs, 12 layer heads + FFN, 3 network-wide
PINNED_COMMIT = 'b9e961003214326972c567eff390e75b0287e32a'          # official CBraMod: loader, preprocessing, classifier
CLASS_NAMES = ['left_fist', 'right_fist', 'both_fists', 'both_feet']       # label_id 0, 1, 2, 3
N_CLASSES = len(CLASS_NAMES)
LOGIT_COLS = [f'logit_{c}' for c in CLASS_NAMES]
PILOT_N_SUBJECTS = 3            # pilot trials: the first 3 validation subjects (sorted IDs), as in the CBraMod study
N_BOOTSTRAP = 10_000            # paired subject bootstrap, RNG seed = SEED
SIGN_FLIP_EXACT_MAX_N = 20      # exact two-sided sign-flip test (all 2**n sign patterns) up to n = 20 subjects
SIGN_FLIP_MC_DRAWS = 100_000
ATOL, RTOL = 1e-5, 1e-4         # FP32 tolerances of the CBraMod study
BATCH_SIZE = 32                 # evaluation batch size of the CBraMod study
MEANS_BATCH_SIZE = 64           # training-mean and sigma passes
DEVICE = os.environ.get('LABRAM_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
PIPELINE = 'labram-three-methods/v1'
P_NOTE = ('exploratory (validation): exact two-sided paired sign-flip test over subjects (assumes subject effects are '
          'symmetric about 0 under H0); BH within the test family; non-significance is not evidence of no effect')
PRIMARY_CONTRASTS = [('ALL-FFN', 'ALL-HEADS'), ('L01-FFN', 'L01-HEADS')]     # predefined paired comparisons (as the CBraMod study)

# ==== verbatim from the CBraMod study: utilities =======================================================================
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

def git_in(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()

# ==== paths (inputs read only; outputs only under OUT) ===============================================================
REPO_ROOT = Path(os.environ.get('CBRAMOD_REPO_ROOT') or find_repo_root(Path.cwd().resolve())).resolve()
PROJECT = Path(os.environ.get('CBRAMOD_PROJECT_DIR', REPO_ROOT / 'CBraMod-MI')).resolve()        # the EEG data (shared)
LABRAM_PROJECT = Path(os.environ.get('LABRAM_PROJECT_DIR', PROJECT.parent / 'LaBraM-MI')).resolve()
CBRAMOD_SRC = Path(os.environ.get('CBRAMOD_SRC', REPO_ROOT.parent / 'CBraMod')).resolve()
LABRAM_SRC = Path(os.environ.get('LABRAM_SRC', REPO_ROOT.parent / 'LaBraM')).resolve()
LMDB_DIR = PROJECT / 'data' / 'physionet_mi' / 'processed_average'
SEED_DIR = LABRAM_PROJECT / 'results' / 'physionet_mi_4class' / f'seed_{SEED}'                    # notebook 01's run
CBRAMOD_STUDY = PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / 'validation'          # read only: trial manifest
CBRAMOD_NOISE = PROJECT / 'results' / 'causal_tracing' / f'seed_{SEED}' / 'calibration' / 'noise_config.json'  # read only
STUDY_CODE = {'final_engine': REPO_ROOT / 'notebooks' / 'final_reproduction' / 'final_engine.py',
              '03_causal_tracing': REPO_ROOT / 'notebooks' / 'final_reproduction' / '03_causal_tracing.ipynb'}
OUT = Path(os.environ.get('LABRAM_RESULTS_DIR') or LABRAM_PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / 'validation').resolve()
for p in (LMDB_DIR / 'data.mdb', SEED_DIR / 'config.json', SEED_DIR / 'val_logits.csv', CBRAMOD_STUDY / 'baseline' / 'trial_manifest.csv',
          CBRAMOD_NOISE, *STUDY_CODE.values()):
    assert p.is_file(), f'missing input: {p}'

# Deterministic FP32 inference, exactly as the CBraMod study: eval mode, no autocast, TF32 off.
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
    """Package versions, the FP32 device check, the pinned official code (CBraMod: loader and classifier; LaBraM: encoder) and
    the source statements the interventions rely on."""
    global VERSIONS, DEVICE_NAME, UPSTREAM_COMMIT, LABRAM_COMMIT, SOURCE_SHA256, LM, LABRAM
    VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda_build': torch.version.cuda,
                'cudnn': torch.backends.cudnn.version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'lmdb': lmdb.__version__}
    print('conda env:', Path(sys.prefix).name, '|', ', '.join(f'{k} {v}' for k, v in VERSIONS.items()))
    A = torch.randn(512, 512, generator=torch.Generator().manual_seed(0))
    fp32_err = ((A.to(DEVICE) @ A.to(DEVICE)).cpu().double() - A.double() @ A.double()).abs().max().item()
    DEVICE_NAME = torch.cuda.get_device_name(torch.device(DEVICE)) if DEVICE.startswith('cuda') else (platform.processor() or 'cpu')
    assert fp32_err < 1e-3, f'FP32 matmul on {DEVICE} is off by {fp32_err:.1e} (TF32 still on?)'
    print(f'device {DEVICE} = {DEVICE_NAME}; FP32 matmul vs float64, max |error| = {fp32_err:.1e}')

    sys.dont_write_bytecode = True               # keep the official checkouts (and this repo) free of __pycache__
    if str(REPO_ROOT / 'notebooks' / 'labram') not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / 'notebooks' / 'labram'))
    import labram_model as LM
    UPSTREAM_COMMIT, LABRAM_COMMIT = git_src('rev-parse', 'HEAD'), git_in(LABRAM_SRC, 'rev-parse', 'HEAD')
    clean = {name: git_in(repo, 'status', '--porcelain', '--untracked-files=no') == '' for name, repo in (('cbramod', CBRAMOD_SRC), ('labram', LABRAM_SRC))}
    record_check('official_code_cbramod_and_labram_at_pinned_commits_unmodified',
                 UPSTREAM_COMMIT == PINNED_COMMIT and LABRAM_COMMIT == LM.LABRAM_COMMIT and all(clean.values()),
                 cbramod=UPSTREAM_COMMIT, labram=LABRAM_COMMIT, unmodified=clean)
    assert UPSTREAM_COMMIT == PINNED_COMMIT and LABRAM_COMMIT == LM.LABRAM_COMMIT and all(clean.values())
    LABRAM = LM.load_official_labram(LABRAM_SRC)
    facts = {
        'LaBraMMI.forward: LaBraM patch tokens, reshaped to [B, 64, 4, 200], then CBraMod\'s classifier': (LM.LaBraMMI.forward, [
            'tokens = self.backbone.forward_features(x, input_chans=self.input_chans, return_patch_tokens=True)',
            'return self.classifier(tokens.reshape(b, c, s, -1))']),
        'NeuralTransformer.forward_features: E = patch_embed(x); class token, electrode and time embeddings; 12 blocks; final norm; patch tokens': (
            LABRAM.NeuralTransformer.forward_features, ['x = self.patch_embed(x)', 'x = torch.cat((cls_tokens, x), dim=1)', 'x = x + pos_embed',
                                                        'x[:, 1:, :] += time_embed', 'x = self.pos_drop(x)', 'x = blk(x, rel_pos_bias=None)',
                                                        'x = self.norm(x)', 'return x[:, 1:]']),
        'TemporalConv.forward: patch tokens are channel-major (token 4c + s = channel c, patch s)': (LABRAM.TemporalConv.forward, [
            "x = rearrange(x, 'B N A T -> B (N A) T')", "x = rearrange(x, 'B C NA T -> B NA (T C)')"]),
        'Block.forward: h = x + gamma_1 * attn(norm1(x)); y = h + gamma_2 * mlp(norm2(h)); drop_path is the identity in eval': (LABRAM.Block.forward, [
            'x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), rel_pos_bias=rel_pos_bias))',
            'x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))']),
        'Attention.forward: Z_h = softmax(q_norm(Q_h) k_norm(K_h)^T * scale) V_h, heads concatenated (head h -> features 20h..20h+19), then proj': (
            LABRAM.Attention.forward, ['qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)', 'q = self.q_norm(q).type_as(v)',
                                       'k = self.k_norm(k).type_as(v)', 'q = q * self.scale', 'attn = attn.softmax(dim=-1)',
                                       'x = (attn @ v).transpose(1, 2).reshape(B, N, -1)', 'x = self.proj(x)']),
        'Mlp.forward: FFN output = drop(fc2(act(fc1(x)))), fc2 bias included; drop is the identity': (LABRAM.Mlp.forward, [
            'x = self.fc1(x)', 'x = self.act(x)', 'x = self.fc2(x)', 'x = self.drop(x)']),
        'DropPath: timm 0.4.12 drop_path returns x unchanged when not training': (LABRAM.drop_path, ['if drop_prob == 0. or not training:', 'return x']),
    }
    missing = {fact: [s for s in statements if s not in inspect.getsource(function)] for fact, (function, statements) in facts.items()}
    loader_ok = 'return data/100, label' in (CBRAMOD_SRC / 'datasets' / 'physio_dataset.py').read_text()
    for fact, (_, statements) in facts.items():
        print(fact + '\n' + '\n'.join(f'    {s}' for s in statements))
    record_check('architecture_statements_in_pinned_source', not any(missing.values()) and loader_ok,
                 missing={k: v for k, v in missing.items() if v}, loader_divides_by_100=loader_ok)
    assert not any(missing.values()) and loader_ok
    SOURCE_SHA256 = {**{f'LaBraM/{f}': sha256_file(LABRAM_SRC / f) for f in ('modeling_finetune.py', 'utils.py')},
                     'notebooks/labram/labram_model.py': sha256_file(REPO_ROOT / 'notebooks' / 'labram' / 'labram_model.py'),
                     **{f'CBraMod/{f}': sha256_file(CBRAMOD_SRC / f) for f in ('models/model_for_physio.py', 'datasets/physio_dataset.py',
                                                                                 'preprocessing/preprocessing_physio.py')}}

def check_provenance():
    """The checkpoint is notebook 01's selected epoch-49 file, from a complete fine-tuning run whose checks all passed."""
    global CKPT, CKPT_SHA256, FT_CONFIG
    ckpts = sorted(SEED_DIR.glob('epoch*_val_acc_*_kappa_*_f1_*.pth'))
    assert len(ckpts) == 1, f'expected exactly one fine-tuned checkpoint in {rel(SEED_DIR)}'
    CKPT, CKPT_SHA256 = ckpts[0], sha256_file(ckpts[0])
    FT_CONFIG = json.loads((SEED_DIR / 'config.json').read_text())
    ft_checks = json.loads((SEED_DIR / 'checks.json').read_text())
    record_check('checkpoint_is_notebook01_selected_epoch49_file', CKPT.name == EXPECTED_CHECKPOINT and CKPT_SHA256 == EXPECTED_CHECKPOINT_SHA256
                 == FT_CONFIG['validation']['checkpoint_sha256'], checkpoint=rel(CKPT), sha256=CKPT_SHA256)
    record_check('finetuning_run_complete_full_mode_all_checks_passed', FT_CONFIG['status'] == 'complete' and FT_CONFIG['mode'] == 'full'
                 and FT_CONFIG['validation']['selected_epoch'] == 49 and all(c['passed'] for c in ft_checks),
                 n_checks=len(ft_checks), labram_commit=FT_CONFIG['official_code']['labram']['commit'])
    assert CKPT_SHA256 == EXPECTED_CHECKPOINT_SHA256

def load_data():
    """All 1734 validation trials in the official order and the 6300 training keys; the trial manifest is built from the LMDB
    keys and must equal the CBraMod study's. Only the training and validation keys are used; no test trial is ever read."""
    global EVAL, X_VAL, TRAIN_KEYS, N, Y, SUBJ, SUBJECTS, SUBJ_MASKS, ELIGIBLE_MASK, PILOT_SUBJECTS, PILOT_POS, DATA_HASHES
    with lmdb_txn() as txn:
        keys = pickle.loads(txn.get(b'__keys__'))
        val_keys, train_keys = keys['val'], keys['train']
        X_VAL, y_val = load_trials(val_keys, txn)
    del keys
    TRAIN_KEYS = train_keys
    EVAL = pd.DataFrame(dict(trial_id=val_keys, subject_id=[k[:4] for k in val_keys], run=[int(k[5:7]) for k in val_keys],
                             trial_index=[int(k.split('-')[1]) for k in val_keys], split='val', label_id=y_val.numpy(),
                             label_name=[CLASS_NAMES[c] for c in y_val.numpy()]))
    N, Y, SUBJ = len(EVAL), EVAL.label_id.to_numpy(), EVAL.subject_id.to_numpy()
    SUBJECTS = sorted(set(SUBJ))
    SUBJ_MASKS = [SUBJ == s for s in SUBJECTS]
    ELIGIBLE_MASK = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(N_CLASSES)) for s in SUBJECTS])   # the CBraMod study's rule
    PILOT_SUBJECTS = SUBJECTS[:PILOT_N_SUBJECTS]
    PILOT_POS = np.flatnonzero(np.isin(SUBJ, PILOT_SUBJECTS))
    DATA_HASHES = dict(val_trial_ids_sha256=sha256_text('\n'.join(val_keys)), val_data_sha256=hashlib.sha256(X_VAL.numpy().tobytes()).hexdigest(),
                       train_trial_ids_sha256=sha256_text('\n'.join(TRAIN_KEYS)))
    cbramod = pd.read_csv(CBRAMOD_STUDY / 'baseline' / 'trial_manifest.csv').drop(columns='row')
    same_manifest = list(cbramod.columns) == list(EVAL.columns) and cbramod.astype(str).values.tolist() == EVAL.astype(str).values.tolist()
    record_check('validation_ids_labels_data_and_manifest_identical_to_the_cbramod_study', DATA_HASHES == EXPECTED_DATA_HASHES and same_manifest,
                 manifest_identical=same_manifest, **DATA_HASHES)
    counts = dict(train_trials=len(TRAIN_KEYS), val_trials=N, val_subjects=len(SUBJECTS))
    record_check('split_sizes_6300_1734_19_no_overlap', counts == EXPECTED_COUNTS and not set(TRAIN_KEYS) & set(val_keys) and ELIGIBLE_MASK.all(),
                 **counts, eligible_subjects=int(ELIGIBLE_MASK.sum()))
    assert tuple(X_VAL.shape) == (N, 64, 4, 200) and X_VAL.dtype == torch.float32
    print(f'validation: {N} trials (all, including ones the model gets wrong), {len(SUBJECTS)} subjects {SUBJECTS[0]}-{SUBJECTS[-1]}; '
          f'input [B, 64, 4, 200]; class counts {dict(zip(CLASS_NAMES, np.bincount(Y).tolist()))}; training keys {len(TRAIN_KEYS)}; '
          f'pilot subjects {PILOT_SUBJECTS} ({len(PILOT_POS)} trials)')

def load_model():
    """The fine-tuned LaBraM-MI model (labram_model.load_finetuned: strict, weights_only), eval mode, frozen; architecture asserted."""
    global model, LAYERS, EMB_MODULE, N_LAYERS, N_HEADS, HEAD_DIM, N_TOKENS, N_CHANNELS, N_PATCHES, PATCH_SIZE, D_MODEL, D_FFN
    global SHAPE, EMB_SHAPE, HEAD_SHAPE, WEIGHTS_SHA256, ALL_HEADS, HEAD_LOOKUP
    model = LM.load_finetuned(CKPT, LABRAM_SRC, CBRAMOD_SRC, DEVICE)
    model.requires_grad_(False)
    LAYERS, EMB_MODULE = model.backbone.blocks, model.backbone.patch_embed
    N_LAYERS, N_HEADS = len(LAYERS), LAYERS[0].attn.num_heads
    D_MODEL, D_FFN = LAYERS[0].attn.proj.out_features, LAYERS[0].mlp.fc1.out_features
    HEAD_DIM = LAYERS[0].attn.proj.in_features // N_HEADS
    N_CHANNELS, N_PATCHES, PATCH_SIZE = X_VAL.shape[1:]
    seen = {}
    handles = [EMB_MODULE.register_forward_hook(lambda module, args, output: seen.__setitem__('E', output)),
               LAYERS[0].register_forward_pre_hook(lambda module, args: seen.__setitem__('x0', args[0])),
               model.classifier.register_forward_pre_hook(lambda module, args: seen.__setitem__('features', args[0]))]
    try:
        with torch.inference_mode():
            out = model(X_VAL[:2].to(DEVICE))
    finally:
        for handle in handles:
            handle.remove()
    N_TOKENS = seen['x0'].shape[1]
    SHAPE = (N_TOKENS, D_MODEL)                 # one trial's FFN output and layer state: [257, 200] (class token + 64 x 4 patches)
    EMB_SHAPE = tuple(seen['E'].shape[1:])      # one trial's patch embedding E (noise site): [256, 200]
    HEAD_SHAPE = (N_TOKENS, HEAD_DIM)           # one trial's head output Z_h: [257, 20]
    ALL_HEADS = [(l, h) for l in range(N_LAYERS) for h in range(N_HEADS)]
    HEAD_LOOKUP = {head_id(l, h): (l, h) for l, h in ALL_HEADS}
    bb = model.backbone
    arch = dict(input=list(X_VAL.shape[1:]), patch_embedding=list(EMB_SHAPE), tokens=N_TOKENS, features=D_MODEL, layers=N_LAYERS,
                heads=sorted({b.attn.num_heads for b in LAYERS}), head_dim=HEAD_DIM, ffn_hidden=D_FFN,
                classifier_input=list(seen['features'].shape[1:]), logits=list(out.shape[1:]))
    ok = (arch == dict(input=[64, 4, 200], patch_embedding=[256, 200], tokens=257, features=200, layers=12, heads=[10], head_dim=20,
                       ffn_hidden=800, classifier_input=[64, 4, 200], logits=[4])
          and all(b.gamma_1 is not None and b.gamma_2 is not None and b.attn.q_bias is None and b.attn.q_norm is not None for b in LAYERS)
          and bb.fc_norm is None and isinstance(bb.head, torch.nn.Identity) and not model.training)
    record_check('architecture_64x4x200_257_tokens_200_features_12_layers_10_heads_dim20_ffn800_4_logits', ok, **arch)
    assert ok
    WEIGHTS_SHA256 = weights_sha256()
    saved, state = torch.load(CKPT, map_location='cpu', weights_only=True), model.state_dict()
    record_check('strict_load_weights_equal_the_checkpoint', sorted(saved) == sorted(state)
                 and all(torch.equal(state[k].cpu(), v) for k, v in saved.items()), weights_sha256=WEIGHTS_SHA256, tensors=len(saved))
    print(f'{CKPT.name}: {N_LAYERS} blocks x {N_HEADS} heads of dim {HEAD_DIM} over {N_TOKENS} tokens; FFN 200 -> {D_FFN} -> 200; '
          f'{sum(p.numel() for p in model.parameters()):,} parameters, frozen, eval mode')

def clean_baseline(create):
    """Clean logits of all validation trials. Notebook 02 saves them once in baseline/; notebooks 03 and 04 recompute them and
    require bit-identical values. Must reproduce notebook 01's validation logits (Explorer V100) and its metrics."""
    global CLEAN, BASE
    CLEAN = predict(X_VAL)
    ft = pd.read_csv(SEED_DIR / 'val_logits.csv')
    ft_logits = ft[LOGIT_COLS].to_numpy(np.float64).astype(np.float32)       # exact float32 round trip of the CSV
    pred = CLEAN.argmax(1)
    scores = dict(ba=balanced_accuracy_score(Y, pred), f1=f1_score(Y, pred, average='weighted'), kappa=cohen_kappa_score(Y, pred))
    record_check('clean_baseline_matches_notebook01_validation_logits',
                 ft.trial_id.tolist() == EVAL.trial_id.tolist() and np.array_equal(pred, ft.pred_id.to_numpy())
                 and close(torch.from_numpy(CLEAN), torch.from_numpy(ft_logits)),
                 max_abs_err=float(np.abs(CLEAN - ft_logits).max()), bitwise=bool(np.array_equal(CLEAN, ft_logits)),
                 note='notebook 01 ran on the Explorer V100 (batch 64); here the local GPU (batch 32)')
    record_check('clean_validation_ba_f1_kappa_reproduce', all(f'{scores[k]:.5f}' == v for k, v in EXPECTED_CLEAN_VALIDATION.items()),
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, expected=EXPECTED_CLEAN_VALIDATION)
    BASE = evaluate(CLEAN.astype(np.float64))               # metrics in float64 from the float32 logits, as the CBraMod study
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
    assert path.is_file(), 'baseline/clean_logits.npz is missing: run notebook 02 first'
    with np.load(path) as f:
        saved_ok = np.array_equal(f['logits'], CLEAN) and f['trial_ids'].tolist() == EVAL.trial_id.tolist()
    record_check('clean_logits_bit_identical_to_saved_baseline', saved_ok, file=rel(path))
    assert saved_ok, 'the recomputed clean logits differ from baseline/clean_logits.npz'
    print(f'clean: pooled BA {100 * BASE["ba"]:.3f}% | subject-mean BA {100 * np.nanmean(BASE["subj_ba"]):.3f}% | weighted F1 '
          f'{BASE["f1"]:.5f} | kappa {BASE["kappa"]:.5f} | {int((BASE["pred"] == Y).sum())}/{N} correct')

def build_targets(create):
    """The one fixed list of 159 targets: the same IDs, order and exact head / FFN membership for every method. Notebook 02
    writes targets.csv before any intervention is run; notebooks 03 and 04 rebuild it and require the identical file."""
    global TARGET_TABLE, TARGET_BY_ID, TARGETS, TARGET_IDS, TARGETS_SHA256
    rows = []
    def add(tid, family, test_family, scope, layer='', head='', heads=(), ffn=()):
        heads, ffn = list(heads), list(ffn)
        rows.append(dict(target_order=len(rows), target_id=tid, family=family, test_family=test_family, scope=scope, layer=layer, head=head,
                         n_heads=len(heads), n_ffn=len(ffn), head_ids=';'.join(heads), ffn_layers=';'.join(str(l + 1) for l in ffn),
                         n_replaced_values_per_trial=len(heads) * math.prod(HEAD_SHAPE) + len(ffn) * math.prod(SHAPE)))
    for l in range(N_LAYERS):
        for h in range(N_HEADS):
            add(head_id(l, h), 'single_head', 'single_heads', 'single', l + 1, h + 1, heads=[head_id(l, h)])
    for l in range(N_LAYERS):
        add(f'L{l + 1:02d}-HEADS', 'layer_all_heads', 'layer_head_groups', 'layer', l + 1, heads=group_heads(l))
    for l in range(N_LAYERS):
        add(f'L{l + 1:02d}-FFN', 'layer_ffn', 'layer_ffn', 'layer', l + 1, ffn=[l])
    for l in range(N_LAYERS):
        add(f'L{l + 1:02d}-HEADS+FFN', 'layer_heads_and_ffn', 'layer_heads_and_ffn', 'layer', l + 1, heads=group_heads(l), ffn=[l])
    add('ALL-HEADS', 'network_all_heads', 'network', 'network', heads=list(HEAD_LOOKUP))
    add('ALL-FFN', 'network_ffn', 'network', 'network', ffn=range(N_LAYERS))
    add('ALL-HEADS+ALL-FFN', 'network_heads_and_ffn', 'network', 'network', heads=list(HEAD_LOOKUP), ffn=range(N_LAYERS))
    TARGET_TABLE = pd.DataFrame(rows)
    TARGET_BY_ID = {r['target_id']: r for r in rows}
    TARGETS = {r['target_id']: dict(heads=r['head_ids'].split(';') if r['head_ids'] else [],
                                    ffn_layers=[int(x) - 1 for x in r['ffn_layers'].split(';')] if r['ffn_layers'] else []) for r in rows}
    TARGET_IDS = TARGET_TABLE.target_id.tolist()
    sizes = TARGET_TABLE.groupby('family', sort=False).size().to_dict()
    expected_sizes = dict(single_head=120, layer_all_heads=12, layer_ffn=12, layer_heads_and_ffn=12, network_all_heads=1, network_ffn=1,
                          network_heads_and_ffn=1)
    shape_ok = all(len(TARGETS[t]['heads']) == n_h and len(TARGETS[t]['ffn_layers']) == n_f for t, n_h, n_f in (
        ('L07-H02', 1, 0), ('L07-HEADS', 10, 0), ('L07-FFN', 0, 1), ('L07-HEADS+FFN', 10, 1), ('ALL-HEADS', 120, 0), ('ALL-FFN', 0, 12),
        ('ALL-HEADS+ALL-FFN', 120, 12)))
    membership_ok = (all(HEAD_LOOKUP[h][0] == TARGET_BY_ID[t]['layer'] - 1 for t in TARGET_IDS if TARGET_BY_ID[t]['scope'] != 'network'
                         for h in TARGETS[t]['heads'])
                     and all(TARGETS[t]['ffn_layers'] == [TARGET_BY_ID[t]['layer'] - 1] for t in TARGET_IDS if TARGET_BY_ID[t]['family'] in
                             ('layer_ffn', 'layer_heads_and_ffn'))
                     and TARGETS['L07-HEADS+FFN']['heads'] == TARGETS['L07-HEADS']['heads'] == [f'L07-H{h:02d}' for h in range(1, 11)]
                     and sorted(TARGETS['ALL-HEADS']['heads']) == sorted(HEAD_LOOKUP)
                     and TARGET_BY_ID['L07-FFN']['n_replaced_values_per_trial'] == TARGET_BY_ID['L07-HEADS']['n_replaced_values_per_trial'] == 51400)
    record_check('target_manifest_159_unique_ids_exact_membership',
                 len(TARGET_IDS) == EXPECTED_N_TARGETS == len(set(TARGET_IDS)) and sizes == expected_sizes and shape_ok and membership_ok,
                 n_targets=len(TARGET_IDS), families=sizes)
    text = TARGET_TABLE.to_csv(index=False)
    TARGETS_SHA256 = sha256_text(text)
    path = OUT / 'targets.csv'
    if create and not path.is_file():
        write_atomic(path, lambda p: p.write_text(text))
    assert path.is_file(), 'targets.csv is missing: run notebook 02 first'
    record_check('targets_csv_identical_to_rebuilt_manifest', path.read_text() == text, file=rel(path), sha256=TARGETS_SHA256)
    assert path.read_text() == text

def shared_config():
    return json.loads(json.dumps(dict(
        pipeline=PIPELINE, seed=SEED, split='val', model='LaBraM-Base encoder + CBraMod all_patch_reps classifier (notebook 01)',
        checkpoint=rel(CKPT), checkpoint_sha256=CKPT_SHA256, weights_sha256=WEIGHTS_SHA256, upstream_commit=UPSTREAM_COMMIT,
        labram_commit=LABRAM_COMMIT, official_source_sha256=SOURCE_SHA256, n_train_trials=len(TRAIN_KEYS), n_val_trials=N,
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

# ==== the intervention hooks (LaBraM) ================================================================================
def head_id(layer, head):
    """Zero-based (layer, head) -> human-facing ID, e.g. (0, 0) -> 'L01-H01'."""
    return f'L{layer + 1:02d}-H{head + 1:02d}'

def heads_view(z):
    """The input of attn.proj [B, N, H * d] (heads concatenated: head h -> features d*h .. d*h + d - 1) as [B, N, H, d]."""
    B, L, _ = z.shape
    return z.view(B, L, N_HEADS, HEAD_DIM)

def attention_heads(attn, x):
    """Checks only: Z_h = softmax(q_norm(Q_h) k_norm(K_h)^T * scale) V_h of one Attention block, recomputed from its input x
    (= norm1 output, [B, N, 200]) -> [B, N, H, d]; LaBraM-Base has no q / v bias and no relative position bias."""
    B, L, C = x.shape
    qkv = F.linear(x, attn.qkv.weight).reshape(B, L, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = attn.q_norm(qkv[0]), attn.k_norm(qkv[1]), qkv[2]
    return (torch.softmax((q * attn.scale) @ k.transpose(-2, -1), dim=-1) @ v).transpose(1, 2)

def intervene(z, head, mode, value=None):
    """THE intervention. Returns the concatenated heads z [B, N, H * d] with one head replaced: 'none' = unchanged, 'zero' = 0,
    'mean' = `value` ([N, d], broadcast over trials, or [B, N, d] with one row per trial)."""
    if mode == 'none':
        return z
    z = z.clone()
    zv = heads_view(z)
    if mode == 'zero':
        zv[:, :, head] = 0.0
    elif mode == 'mean':
        zv[:, :, head] = value
    else:
        raise ValueError(mode)
    return z

@contextmanager
def capture_heads(store):
    """Store every block's per-head Z ([B, N, H, d] view of the attn.proj input) during an otherwise unmodified forward pass."""
    handles = []
    for l, layer in enumerate(LAYERS):
        def hook(module, args, l=l):
            store[l] = heads_view(args[0])
        handles.append(layer.attn.proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()

def group_heads(layer):
    """Head IDs of one block's attention, e.g. group_heads(0) -> ['L01-H01', ..., 'L01-H10']."""
    return [head_id(layer, h) for h in range(N_HEADS)]

@contextmanager
def group_intervention(head_ids, mode, means=None, values=None, records=None):
    """Several heads in ONE forward pass. Every affected block gets a forward pre-hook on attn.proj that replaces the selected
    heads' slices of its input (the concatenated Z_h, before the output projection) one by one with intervene(); proj then
    applies its own weight and bias (bias kept). mode: 'none' | 'zero' | 'mean' (each head's own positional training mean from
    `means`, or values[head_id], e.g. the same trial's clean Z_h for restoration). All hooks are removed in `finally`."""
    blocks = {}
    for hid in head_ids:
        l, h = HEAD_LOOKUP[hid]
        blocks.setdefault(l, []).append(h)
    handles = []
    try:
        for l, heads in blocks.items():
            source = values if values is not None else means
            vals = [source[head_id(l, h)] for h in heads] if mode == 'mean' else [None] * len(heads)
            def pre_hook(module, args, l=l, heads=heads, vals=vals):
                z = args[0]
                z_new = z
                for h, v in zip(heads, vals):
                    z_new = intervene(z_new, h, mode, v)
                if records is not None:
                    records[l] = dict(z=z, z_new=z_new, calls=records.get(l, {}).get('calls', 0) + 1)
                return (z_new,)
            proj = LAYERS[l].attn.proj
            handles.append(proj.register_forward_pre_hook(pre_hook))
            if records is not None:
                handles.append(proj.register_forward_hook(lambda module, args, output, l=l: records[l].__setitem__('out', output)))
        yield
    finally:
        for handle in handles:
            handle.remove()

@contextmanager
def ffn_replacement(layers, mode, records=None):
    """FFN output F_l = blocks[l].mlp(norm2(h)) (fc2 bias included; its dropout is the identity in eval), before the layer scale
    gamma_2 and the residual addition -> zeros ('zero', its bias removed too) or the clean training mean ('mean', [257, 200]
    broadcast over trials); 'none' returns it unchanged. The block then adds gamma_2 * (new F_l) to h. Hooks removed on exit."""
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
            handles.append(LAYERS[l].mlp.register_forward_hook(hook))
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

@contextmanager
def ablation(tid, method, records=None):
    """Target `tid` with method 'zero' | 'mean': all its heads (group_intervention, any number of blocks) and all its FFN
    outputs (ffn_replacement) are replaced together in ONE forward pass of the intact model. Hooks are removed on exit, so
    targets never accumulate."""
    t = TARGETS[tid]
    with ExitStack() as stack:
        if t['heads']:
            stack.enter_context(group_intervention(t['heads'], method, means=HEAD_MEANS_T if method == 'mean' else None, records=records))
        if t['ffn_layers']:
            stack.enter_context(ffn_replacement(t['ffn_layers'], method, records))
        yield

def ablation_ok(tid, method, records):
    """One ablated forward pass did exactly what target `tid` defines: each hook fired once; each selected head slice and FFN
    output holds exactly zero / its own training mean; unselected heads are unchanged; a fully zeroed attention outputs exactly
    its proj bias."""
    t = TARGETS[tid]
    blocks = sorted({HEAD_LOOKUP[h][0] for h in t['heads']})
    if set(records) != set(blocks) | {('FFN', l) for l in t['ffn_layers']} or any(r['calls'] != 1 for r in records.values()):
        return False
    ok = True
    for l in blocks:
        r, proj = records[l], LAYERS[l].attn.proj
        z, z_new = heads_view(r['z']), heads_view(r['z_new'])
        selected = [HEAD_LOOKUP[h][1] for h in t['heads'] if HEAD_LOOKUP[h][0] == l]
        others = [h for h in range(N_HEADS) if h not in selected]
        for h in selected:
            value = torch.zeros_like(z_new[:, :, h]) if method == 'zero' else HEAD_MEANS_T[head_id(l, h)].expand_as(z_new[:, :, h])
            ok &= torch.equal(z_new[:, :, h], value)
        ok &= torch.equal(z_new[:, :, others], z[:, :, others])
        if method == 'zero' and not others:
            ok &= torch.equal(r['out'], proj.bias.expand_as(r['out']))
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

def branch_change(proj, z, z_new):
    """Change of an attention output implied by a change of its heads: proj weight only (the bias cancels, i.e. is kept)."""
    return F.linear(z_new - z, proj.weight)

ABLATION_ENGINE = ['heads_view', 'intervene', 'group_heads', 'group_intervention', 'ffn_replacement', 'ablation', 'ablation_ok', 'run_target', 'predict']

def code_sha256(names):
    return sha256_text('\n'.join(inspect.getsource(globals()[n]) for n in names))

# ==== verbatim from the CBraMod study: metrics and statistics =========================================================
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

# ==== reuse check =====================================================================================================
REUSED = {
    'final_engine': ['find_repo_root', 'record_check', 'rel', 'sha256_file', 'sha256_text', 'write_atomic', 'write_json', 'write_csv', 'git_src',
                     'lmdb_txn', 'load_trials', 'weights_sha256', 'predict', 'close', 'max_err', 'summarize', 'now_utc', 'save_npz', 'save_checks',
                     'stop_if_failed', 'hooks_left', 'read_run_config', 'update_run_config', 'register_shared', 'start_method', 'layer_io',
                     'ablation', 'run_target', 'code_sha256', 'true_class_margin', 'evaluate', 'bootstrap_ci', 'sign_flip_test', 'bh_qvalues',
                     'change_metrics', 'subject_means', 'check_batches', 'ablation_run_key', 'write_conditions', 'run_sweep', 'subject_vectors',
                     'family_tests', 'confusion_rows', 'ablation_metrics', 'nonadditivity', 'contrast_row', 'save_figure', 'sym_limit', 'draw_grid',
                     'draw_network', 'draw_confusion', 'finish_method'],
    '03_causal_tracing': ['noise_seed', 'make_noise', 'perturbation', 'corrupt_embedding', 'capture_activations', 'replace_output', 'trace_batch',
                          'embedding_moments', 'corruption_pass', 'fixed_competitor', 'margins', 'log_true_prob', 'subject_mean', 'set_metrics',
                          'calibration_table', 'choose_alpha', 'noise_sha256', 'weights_by_subject', 'write_xlsx', 'read_xlsx_rows']}

def without_docstring(node):
    """ast.dump of a function definition without its docstring (formatting- and docstring-independent comparison)."""
    node = copy.deepcopy(node)
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:]
    return ast.dump(node)

def code_functions(path):
    """name -> comparable syntax tree of every top-level function of a .py file or of a notebook's code cells (IPython magics skipped)."""
    path = Path(path)
    text = (path.read_text() if path.suffix == '.py' else
            '\n'.join(''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code'))
    text = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith(('%', '!')))
    return {n.name: without_docstring(n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}

def check_reuse():
    """The functions taken from the CBraMod study must be its code, unchanged (docstrings may differ); every other function of
    this engine is a LaBraM adaptation or new, and is listed in the record."""
    differing, reused = [], set()
    for source, names in REUSED.items():
        theirs = code_functions(STUDY_CODE[source])
        for name in names:
            reused.add(name)
            mine = without_docstring(ast.parse(textwrap.dedent(inspect.getsource(globals()[name]))).body[0])
            if mine != theirs.get(name):
                differing.append(f'{source}:{name}')
    engine = Path(inspect.getsourcefile(check_reuse))
    adapted = [n for n in code_functions(engine) if n not in reused]
    record_check('reused_functions_identical_to_the_cbramod_study', not differing, n_functions=len(reused),
                 by_source={s: len(v) for s, v in REUSED.items()}, differing=differing, adapted_or_new=adapted,
                 source_sha256={s: sha256_file(p) for s, p in STUDY_CODE.items()})

# ==== ablation pipeline shared by notebooks 02 (zero) and 03 (mean) ===================================================
REPRESENTATIVE = ['L05-H03', 'L01-HEADS', 'L05-HEADS', 'L06-FFN', 'L01-HEADS+FFN', 'ALL-HEADS', 'ALL-HEADS+ALL-FFN']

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
    """Before the sweep, on two small validation batches: at all 12 blocks the heads at the proj input equal an independent
    recomputation, and no-op hooks at all 12 attention and 12 FFN sites leave the logits bit-identical; the FFN hook changes only
    the FFN output; for EVERY target the expected hooks fire once, the selected values are exact, the other heads are untouched
    and the proj bias is kept; every block's 10-head group equals an independent replacement of that block's attention output;
    batch-order invariance; hook cleanup; unchanged weights."""
    noop_rows, attn_rows, ffn_rows, target_rows, order_rows, group_rows = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        intact = {}
        for bname, pos in check_batches().items():
            xb = X_VAL[pos].to(DEVICE)
            clean_io, norm1 = {}, {}
            handles = [LAYERS[l].norm1.register_forward_hook(lambda module, args, output, l=l: norm1.__setitem__(l, output)) for l in range(N_LAYERS)]
            try:
                with layer_io(clean_io):
                    official = model(xb)
            finally:
                for handle in handles:
                    handle.remove()
            intact[bname] = official.clone()
            rec = {}
            with ffn_replacement(range(N_LAYERS), 'none', rec):
                lg = model(xb)
            noop_rows.append(dict(batch=bname, site='FFN', ok=torch.equal(lg, official) and len(rec) == N_LAYERS
                                  and all(r['calls'] == 1 and torch.equal(r['new'], r['own']) for r in rec.values())))
            rec = {}
            with group_intervention(list(HEAD_LOOKUP), 'none', records=rec):
                lg = model(xb)
            noop_rows.append(dict(batch=bname, site='attention', ok=torch.equal(lg, official) and len(rec) == N_LAYERS
                                  and all(r['calls'] == 1 and r['z_new'] is r['z'] for r in rec.values())))
            recomputed = {l: attention_heads(LAYERS[l].attn, norm1[l]) for l in range(N_LAYERS)}
            attn_rows.append(dict(batch=bname, n_blocks=len(rec), max_abs_err=max(max_err(heads_view(r['z']), recomputed[l]) for l, r in rec.items()),
                                  ok=len(rec) == N_LAYERS and all(close(heads_view(r['z']), recomputed[l]) for l, r in rec.items())))
            for l in range(N_LAYERS):
                rec, io_ = {}, {}
                with ffn_replacement([l], method, rec), layer_io(io_):
                    lg = model(xb)
                new = rec[('FFN', l)]['new']
                value = torch.zeros_like(new) if method == 'zero' else FFN_MEANS[l].expand_as(new)
                ffn_rows.append(dict(batch=bname, layer=l + 1, ok=list(rec) == [('FFN', l)] and rec[('FFN', l)]['calls'] == 1
                                     and torch.equal(new, value) and torch.equal(io_[('out', l)], io_[('h', l)] + LAYERS[l].gamma_2 * new)
                                     and torch.equal(io_[('h', l)], clean_io[('h', l)]) and torch.equal(io_[('in', l)], clean_io[('in', l)])
                                     and all(torch.equal(io_[('out', k)], clean_io[('out', k)]) for k in range(l))
                                     and bool(torch.isfinite(lg).all())))
            for tid in TARGET_IDS:
                rec = {}
                with ablation(tid, method, rec):
                    lg = model(xb)
                t = TARGETS[tid]
                hooked = (sum(isinstance(k, int) for k in rec), sum(isinstance(k, tuple) and k[0] == 'FFN' for k in rec))
                expected = (len({HEAD_LOOKUP[h][0] for h in t['heads']}), len(t['ffn_layers']))
                projected = {l: F.linear(r['z'], LAYERS[l].attn.proj.weight, LAYERS[l].attn.proj.bias) for l, r in rec.items() if isinstance(l, int)}
                bias_kept = all(close(r['out'] - projected[l], branch_change(LAYERS[l].attn.proj, r['z'], r['z_new']))
                                for l, r in rec.items() if isinstance(l, int))
                target_rows.append(dict(batch=bname, target_id=tid, hooked_blocks=hooked[0], hooked_ffn=hooked[1],
                                        ok=ablation_ok(tid, method, rec) and hooked == expected and bias_kept
                                           and bool(torch.isfinite(lg).all()) and hooks_left() == 0))
            for l in range(N_LAYERS):
                with ablation(f'L{l + 1:02d}-HEADS', method):
                    lg = model(xb)
                proj = LAYERS[l].attn.proj
                if method == 'zero':
                    replacement = proj.bias                                          # proj(0) = its bias
                else:
                    replacement = F.linear(torch.cat([HEAD_MEANS_T[head_id(l, h)] for h in range(N_HEADS)], dim=-1), proj.weight, proj.bias)
                handle = LAYERS[l].attn.register_forward_hook(lambda module, args, output, v=replacement: v.expand_as(output).contiguous())
                try:
                    lg2 = model(xb)
                finally:
                    handle.remove()
                group_rows.append(dict(batch=bname, layer=l + 1, max_abs_err=max_err(lg, lg2),
                                       ok=close(lg, lg2) and bool((lg.argmax(1) == lg2.argmax(1)).all())))
        pos = check_batches()['val_first_16']
        for tid in REPRESENTATIVE:
            outs = []
            for order in (pos, pos[::-1].copy()):
                with ablation(tid, method):
                    outs.append(model(X_VAL[order].to(DEVICE)))
            order_rows.append(dict(target_id=tid, max_abs_err=max_err(outs[1].flip(0), outs[0]), ok=close(outs[1].flip(0), outs[0])))
    tol = dict(atol=ATOL, rtol=RTOL)
    summarize(noop_rows, 'noop_attention_and_ffn_hooks_bit_identical_each_once', batches=list(check_batches()))
    summarize(attn_rows, 'heads_at_proj_input_equal_independent_recomputation_all_12_blocks', tolerance=tol)
    summarize(ffn_rows, f'ffn_{method}_replaces_only_the_ffn_output_no_layer_bypass', layers=N_LAYERS)
    summarize(target_rows, f'every_target_{method}_hooks_once_exact_values_others_untouched_bias_kept', n_targets=len(TARGET_IDS))
    summarize(group_rows, f'layer_head_groups_{method}_equal_independent_attention_output_replacement', tolerance=tol)
    summarize(order_rows, 'batch_order_invariance_representative_targets', tolerance=tol, targets=REPRESENTATIVE)
    leftover = hooks_left()
    with torch.inference_mode():
        again = all(torch.equal(model(X_VAL[p].to(DEVICE)), intact[name]) for name, p in check_batches().items())
    record_check('hooks_removed_intact_logits_bit_identical', leftover == 0 and again, leftover_hooks=leftover)
    record_check('weights_unchanged', weights_sha256() == WEIGHTS_SHA256, weights_sha256=WEIGHTS_SHA256)
    PER_CASE.update(noop=noop_rows, attention_recomputation=attn_rows, ffn_site=ffn_rows, targets=target_rows, layer_groups=group_rows,
                    batch_order=order_rows)
    stop_if_failed(method, 'Nothing was run.')
    print(f'all {len(CHECKS)} checks passed ({time.perf_counter() - t0:.0f} s); worst: head recomputation '
          f'{max(r["max_abs_err"] for r in attn_rows):.1e}, layer groups vs attention replacement {max(r["max_abs_err"] for r in group_rows):.1e}, '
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
    expected_modules = [len({HEAD_LOOKUP[h][0] for h in TARGETS[t]['heads']}) + len(TARGETS[t]['ffn_layers']) for t in pilot.target_id]
    record_check(f'pilot_every_family_{method}_ran_checked_per_batch', len(pilot) == TARGET_TABLE.family.nunique() and pilot.finite.all()
                 and pilot.hooked_modules.tolist() == expected_modules and hooks_left() == 0, targets=pilot.target_id.tolist())
    stop_if_failed(method, 'Stopped after the pilot.')
    return pilot, logits

def run_sweep(method, fingerprint_id):
    """All 159 targets, one at a time, each on the intact model; one chunk per target. A resume accepts only chunks with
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
    """Merge the chunks into <method>/logits.npz ([159, N, 4]) and check the complete run."""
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
    record_check(f'{method}_159_of_159_targets_complete_shapes_finite', logits.shape == (EXPECTED_N_TARGETS, N, N_CLASSES)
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
    loss within each test family (single_heads 120, layer_head_groups 12, layer_ffn 12, layer_heads_and_ffn 12, network 3)."""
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
    """(contrast_id, type, observed target, component targets): each block's 10-head group minus the sum of its heads and the
    joint heads + FFN target minus its two parts, plus the network-wide counterparts. Descriptive only."""
    defs = []
    for l in range(N_LAYERS):
        L = f'L{l + 1:02d}'
        defs.append((f'{L}-HEADS - sum of its heads', 'group_minus_sum_of_heads', f'{L}-HEADS', group_heads(l)))
        defs.append((f'{L}-HEADS+FFN - (HEADS + FFN)', 'joint_minus_heads_and_ffn', f'{L}-HEADS+FFN', [f'{L}-HEADS', f'{L}-FFN']))
    defs.append(('ALL-HEADS - sum of its heads', 'network_minus_sum_of_heads', 'ALL-HEADS', TARGETS['ALL-HEADS']['heads']))
    defs.append(('ALL-HEADS - sum of layer head groups', 'network_heads_minus_layer_groups', 'ALL-HEADS', [f'L{l + 1:02d}-HEADS' for l in range(N_LAYERS)]))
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
    """The two predefined comparisons (all FFNs vs all heads; L01 FFN vs L01's 10 heads) with exact sign-flip p and BH across
    the two (on `test_key`); descriptive CIs for the other metrics and for every block's FFN vs its 10 heads. Equal numbers of
    replaced values do not imply equal magnitude or function."""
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
        a, b = f'L{l + 1:02d}-FFN', f'L{l + 1:02d}-HEADS'
        if (a, b) in PRIMARY_CONTRASTS:
            continue
        for key, (metric, unit) in metrics.items():
            rows.append(contrast_row(f'{a} - {b}', 'descriptive', metric, unit, a, b, vec[a][key], vec[b][key], **extra,
                                     p_sign_flip=np.nan, q_bh_two_primary=np.nan, p_note='descriptive (CI only)'))
    table = pd.DataFrame(rows)
    table['note'] = 'equal numbers of replaced values (51,400 per trial per layer) do not imply equal magnitude or function'
    return table

# ==== causal tracing (notebook 04): verbatim from the CBraMod study's notebook 03 unless marked =========================
def noise_seed(stream, trial_id, draw):
    """Stable 64-bit seed of one (stream, trial, draw): SHA-256 of a text key (Python's hash() changes per process)."""
    return int.from_bytes(hashlib.sha256(f'{NOISE_SEED}|{stream}|{trial_id}|{draw}'.encode()).digest()[:8], 'little')

def make_noise(trial_ids, draw, stream):
    """epsilon for a batch, [B, 256, 200] float32 on the CPU: independent N(0, 1) elements -- for every trial and draw the same
    numbers, in the same order, as the CBraMod study's [64, 4, 200] tensor. A trial's tensor depends only on (stream, trial ID,
    draw) -- numpy PCG64 seeded per trial -- never on the batch, the order or the condition."""
    return torch.from_numpy(np.stack([np.random.Generator(np.random.PCG64(noise_seed(stream, t, draw)))
                                      .standard_normal(EMB_SHAPE, dtype=np.float32) for t in trial_ids]))

def perturbation(eps, alpha):
    """delta = alpha * sigma * epsilon (float32): the only place where the noise is scaled."""
    return (alpha * SIGMA) * eps

@contextmanager
def corrupt_embedding(delta, records=None):
    """Corrupted run: E -> E + delta at the output of model.backbone.patch_embed (the 256 patch tokens, before the class token
    and the electrode / time embeddings are added)."""
    def hook(module, args, output):
        assert isinstance(output, torch.Tensor) and output.shape == delta.shape and output.dtype == delta.dtype
        corrupted = output + delta
        if records is not None:
            calls = records.get('corrupt', {}).get('calls', 0) + 1
            records['corrupt'] = dict(calls=calls, clean=output, corrupted=corrupted)
        return corrupted
    handle = EMB_MODULE.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def site_module(site):
    """('EMB',): patch_embed; ('FFN', l): block l's mlp (its FFN output before gamma_2 and the residual addition; dropout is the
    identity in eval mode); ('STATE', l): block l itself (its whole output after both residual additions)."""
    return EMB_MODULE if site[0] == 'EMB' else LAYERS[site[1]].mlp if site[0] == 'FFN' else LAYERS[site[1]]

def site_name(site):
    return 'patch_embed' if site[0] == 'EMB' else f'L{site[1] + 1:02d}.mlp' if site[0] == 'FFN' else f'L{site[1] + 1:02d}.output'

@contextmanager
def capture_activations(cache):
    """Cache this batch's activations at every restoration site in one forward pass: the per-head Z of all 12 attention blocks
    (capture_heads, [B, 257, 10, 20]), E, every FFN output, every block output."""
    cache['Z'] = {}
    handles = []
    try:
        for site in [('EMB',)] + [(kind, l) for l in range(N_LAYERS) for kind in ('FFN', 'STATE')]:
            def hook(module, args, output, site=site):
                cache[site] = output
            handles.append(site_module(site).register_forward_hook(hook))
        with capture_heads(cache['Z']):
            yield
    finally:
        for handle in handles:
            handle.remove()

@contextmanager
def replace_output(site, value, records=None):
    """The module at `site` returns `value` (this batch's cached tensor) instead of its own output."""
    def hook(module, args, output):
        assert isinstance(output, torch.Tensor) and output.shape == value.shape and output.dtype == value.dtype
        if records is not None:
            records[site] = dict(calls=records.get(site, {}).get('calls', 0) + 1, own=output, new=value)
        return value
    handle = site_module(site).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

@contextmanager
def restoration(cid, cache, records=None):
    """Restored run: put target `cid`'s activations from `cache` (the same trials' clean run) into the current run. Heads:
    group_intervention writes each trial's own cached Z_h slice into the selected heads (the run's other heads and the proj
    bias kept); other sites return their cached tensor. All hooks are removed on exit."""
    with ExitStack() as stack:
        heads = TARGET_HEADS[cid]
        if heads:
            values = {hid: cache['Z'][HEAD_LOOKUP[hid][0]][:, :, HEAD_LOOKUP[hid][1]] for hid in heads}
            stack.enter_context(group_intervention(heads, 'mean', values=values, records=records))
        for site in TARGET_SITES[cid]:
            stack.enter_context(replace_output(site, cache[site], records))
        yield

def restoration_ok(cid, records, source, corrupt_calls=1):
    """One restored forward pass did exactly what it should: every hook fired once; each selected head slice equals the
    source's slice of the SAME trial; every non-selected slice is the run's own; each site returned the cached tensor."""
    ok = records.get('corrupt', {}).get('calls', 0) == corrupt_calls
    blocks = sorted({HEAD_LOOKUP[hid][0] for hid in TARGET_HEADS[cid]})
    ok &= sorted(k for k in records if isinstance(k, int)) == blocks
    for l in blocks:
        r = records[l]
        selected = [HEAD_LOOKUP[hid][1] for hid in TARGET_HEADS[cid] if HEAD_LOOKUP[hid][0] == l]
        others = [h for h in range(N_HEADS) if h not in selected]
        z, z_new = heads_view(r['z']), heads_view(r['z_new'])
        ok &= (r['calls'] == 1 and torch.equal(z_new[:, :, selected], source['Z'][l][:, :, selected])
               and torch.equal(z_new[:, :, others], z[:, :, others]))
    sites = sorted(k for k in records if isinstance(k, tuple))
    ok &= sites == sorted(TARGET_SITES[cid])
    for site in sites:
        ok &= records[site]['calls'] == 1 and records[site]['new'] is source[site]
    return bool(ok)

def trace_batch(xb, trial_ids):
    """One batch: the clean run (cache), then per severity and draw the corrupted run and one restored run per target.
    Returns CPU float32 logits, seconds per restoration and the SHA-256 of every noise tensor used."""
    cache = {}
    with capture_activations(cache):
        clean = model(xb).float().cpu()
    eps_cpu = [make_noise(trial_ids, j, MAIN_STREAM) for j in range(N_DRAWS)]
    noise_sha = np.array([[hashlib.sha256(eps_cpu[j][i].numpy().tobytes()).hexdigest() for j in range(N_DRAWS)]
                          for i in range(len(trial_ids))])
    eps = [e.to(DEVICE) for e in eps_cpu]
    corrupted = torch.empty(len(SEVERITIES), N_DRAWS, len(xb), N_CLASSES)
    restored = torch.empty(len(RESTORE_LIST), N_DRAWS, len(xb), N_CLASSES)
    seconds = np.zeros(len(RESTORE_LIST))
    for s, (severity, alpha) in enumerate(SEVERITIES.items()):
        for j in range(N_DRAWS):
            delta = perturbation(eps[j], alpha)              # identical for every restoration of this trial and draw
            with corrupt_embedding(delta):
                corrupted[s, j] = model(xb).float().cpu()
            for k, (sev_k, cid) in enumerate(RESTORE_LIST):
                if sev_k != severity:
                    continue
                t0, rec = time.perf_counter(), {}
                with corrupt_embedding(delta, rec), restoration(cid, cache, rec):
                    restored[k, j] = model(xb).float().cpu()
                if not restoration_ok(cid, rec, cache):
                    raise RuntimeError(f'restoration check failed: {severity}/{cid}, draw {j}, trials {trial_ids[0]}..{trial_ids[-1]}')
                seconds[k] += time.perf_counter() - t0
    return clean, corrupted, restored, seconds, noise_sha

def embedding_moments(keys, batch_size):
    """(count, mean, M2) of every element of the clean patch embedding over `keys`, streamed in float64."""
    count, mean, m2 = 0, 0.0, 0.0
    with lmdb_txn() as txn, torch.inference_mode():
        for start in range(0, len(keys), batch_size):
            xb, _ = load_trials(keys[start:start + batch_size], txn)
            e = EMB_MODULE(xb.to(DEVICE)).double()
            n_b, mean_b = e.numel(), e.mean().item()
            m2_b = ((e - mean_b) ** 2).sum().item()
            delta = mean_b - mean
            mean += delta * n_b / (count + n_b)
            m2 += m2_b + delta ** 2 * count * n_b / (count + n_b)
            count += n_b
    return count, mean, m2

@torch.inference_mode()
def corruption_pass(X, trial_ids, alphas, stream, batch_size):
    """Corruption baselines only (no restoration): clean logits [N, 4] and corrupted logits [len(alphas), N_DRAWS, N, 4].
    The same epsilon is used for every alpha of a trial and draw (only its scale changes)."""
    clean, corrupted = [], []
    for start in range(0, len(X), batch_size):
        xb, ids = X[start:start + batch_size].to(DEVICE), trial_ids[start:start + batch_size]
        clean.append(model(xb).float().cpu())
        out = torch.empty(len(alphas), N_DRAWS, len(xb), N_CLASSES)
        for j in range(N_DRAWS):
            eps = make_noise(ids, j, stream).to(DEVICE)
            for a, alpha in enumerate(alphas):
                with corrupt_embedding(perturbation(eps, alpha)):
                    out[a, j] = model(xb).float().cpu()
        corrupted.append(out)
    return torch.cat(clean).numpy(), torch.cat(corrupted, dim=2).numpy()

def fixed_competitor(clean_logits, y):
    """k_i = argmax over k != y_i of the CLEAN logits (ties -> smallest class index), frozen for every run of trial i."""
    return np.where(np.eye(N_CLASSES, dtype=bool)[y], -np.inf, clean_logits).argmax(axis=1)

def margins(z, y, k):
    """Fixed-competitor margin z[y] - z[k] and dynamic margin z[y] - max_{k != y} z (logits, float64); any leading axes."""
    z = np.asarray(z, dtype=np.float64)
    rows = np.arange(len(y))
    dynamic = z[..., rows, y] - np.where(np.eye(N_CLASSES, dtype=bool)[y], -np.inf, z).max(axis=-1)
    return z[..., rows, y] - z[..., rows, k], dynamic

def log_true_prob(z, y):
    """log softmax(z)[y] in float64; any leading axes."""
    z = np.asarray(z, dtype=np.float64)
    top = z.max(axis=-1, keepdims=True)
    return z[..., np.arange(len(y)), y] - (top[..., 0] + np.log(np.exp(z - top).sum(axis=-1)))

def subject_mean(values, subj):
    """Mean within each subject, then across subjects (every subject weighs the same)."""
    return float(np.mean([values[subj == s].mean() for s in sorted(set(subj))]))

def set_metrics(z, y, subj, k, clean=None):
    """Classification and logit metrics of ONE logits array [N, 4] (one noise draw) on the trials (y, subj).
    `clean` = (clean fixed margins, clean cross-entropy) adds the fixed-contrast degradation TE and the loss increase."""
    pred = z.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=range(N_CLASSES))
    recall = cm.diagonal() / cm.sum(axis=1)
    subj_ba = [np.mean([(pred[(subj == s) & (y == c)] == c).mean() for c in range(N_CLASSES)])
               for s in sorted(set(subj)) if all(((subj == s) & (y == c)).any() for c in range(N_CLASSES))]
    fixed, dynamic = margins(z, y, k)
    log_p = log_true_prob(z, y)
    row = dict(n_trials=len(y), n_subjects=len(set(subj)), n_subjects_eligible_4class=len(subj_ba), finite=bool(np.isfinite(z).all()),
               ba_pooled_fraction=balanced_accuracy_score(y, pred), ba_subject_mean_fraction=float(np.mean(subj_ba)),
               **{f'recall_{c}_fraction': recall[i] for i, c in enumerate(CLASS_NAMES)},
               **{f'predicted_{c}_fraction': float((pred == i).mean()) for i, c in enumerate(CLASS_NAMES)},
               p_true_mean=float(np.exp(log_p).mean()), cross_entropy_mean=float(-log_p.mean()),
               fixed_margin_subject_mean_logit=subject_mean(fixed, subj), dynamic_margin_subject_mean_logit=subject_mean(dynamic, subj))
    if clean is not None:
        row.update(te_subject_mean_logit=subject_mean(clean[0] - fixed, subj), te_trial_mean_logit=float((clean[0] - fixed).mean()),
                   cross_entropy_increase=row['cross_entropy_mean'] - clean[1])
    return row

def calibration_table(alphas):
    """One row per alpha x draw plus one 'mean' row per alpha (mean of the draw-specific metrics)."""
    clean, corrupted = corruption_pass(X_CAL, CAL_SET.trial_id.tolist(), alphas, CAL_STREAM, CAL_BATCH_SIZE)
    y, subj = CAL_SET.label_id.to_numpy(), CAL_SET.subject_id.to_numpy()
    k = fixed_competitor(clean, y)
    base = set_metrics(clean, y, subj, k)
    clean_ref = (margins(clean, y, k)[0], base['cross_entropy_mean'])
    rows = []
    for a, alpha in enumerate(alphas):
        draws = [dict(alpha=float(alpha), noise_std=float(alpha * SIGMA), draw=str(j), **set_metrics(corrupted[a, j], y, subj, k, clean_ref))
                 for j in range(N_DRAWS)]
        mean = pd.DataFrame(draws).drop(columns=['draw', 'finite']).mean().to_dict()
        rows += draws + [dict(mean, draw='mean', finite=all(d['finite'] for d in draws))]
    table = pd.DataFrame(rows)
    table.insert(3, 'clean_ba_pooled_fraction', base['ba_pooled_fraction'])
    table.insert(4, 'ba_drop_pp', 100 * (base['ba_pooled_fraction'] - table.ba_pooled_fraction))
    return table, clean, corrupted, base

def choose_alpha(table, rule, exclude=()):
    """The predeclared rule, applied to the 'mean' rows (corruption baselines only)."""
    m = table[(table.draw == 'mean') & (table.alpha > 0) & ~table.alpha.isin(list(exclude))]
    lo, hi = rule['ba_drop_window_pp']
    ok = m[m.ba_drop_pp.between(lo, hi) & (m.ba_pooled_fraction > rule['min_corrupted_ba']) & (m.te_subject_mean_logit > 0)]
    if ok.empty:
        return None
    return float(ok.assign(dist=(ok.ba_drop_pp - rule['target_ba_drop_pp']).abs()).sort_values(['dist', 'alpha']).alpha.iloc[0])

def noise_sha256(stream, trial_id, draw):
    return hashlib.sha256(make_noise([trial_id], draw, stream).numpy().tobytes()).hexdigest()

def weights_by_subject(mask=None):
    """[subjects, trials]: row s averages the selected trials of subject s (NaN row if it has none)."""
    W = np.zeros((len(SUBJECTS), N))
    for i, m in enumerate(SUBJ_MASKS):
        sel = m if mask is None else m & mask
        W[i] = sel / sel.sum() if sel.any() else np.nan
    return W

def encoder_input(E):
    """Checks only: the input of block 1 for patch embeddings E [B, 256, 200], built as forward_features builds it (class token
    first, electrode embeddings, then time embeddings, added in the same order)."""
    bb = model.backbone
    pos = bb.pos_embed[0, model.input_chans]                                   # [65, 200]: class token + the 64 electrodes
    x = torch.cat((bb.cls_token.expand(len(E), -1, -1), E), dim=1)
    x = x + torch.cat((pos[:1], pos[1:].repeat_interleave(N_PATCHES, dim=0)), dim=0)
    x[:, 1:] += bb.time_embed[0, :N_PATCHES].repeat(N_CHANNELS, 1)
    return x

@torch.inference_mode()
def site_magnitudes(X, trial_ids, alpha, batch_size):
    """RMS of E, of each block's attention and FFN contributions as added to the residual stream (gamma_1 * attn = x_l -
    x_(l-1) - gamma_2 * F_l and gamma_2 * F_l) and of the block outputs x_l, in the clean run and of their change under
    corruption (noise draw 0), per block; every token (class token included) and feature."""
    sq, count = {}, {}
    for start in range(0, len(X), batch_size):
        xb, ids = X[start:start + batch_size].to(DEVICE), trial_ids[start:start + batch_size]
        delta = perturbation(make_noise(ids, 0, MAIN_STREAM).to(DEVICE), alpha)
        runs = {}
        for name in ('clean', 'corrupted'):
            cache, first = {}, {}
            ctx = corrupt_embedding(delta) if name == 'corrupted' else nullcontext()
            handle = LAYERS[0].register_forward_pre_hook(lambda module, args: first.__setitem__('x0', args[0]))
            try:
                with ctx, capture_activations(cache):
                    model(xb)
            finally:
                handle.remove()
            parts, previous = {('E', 0): cache[('EMB',)]}, first['x0']
            for l in range(N_LAYERS):
                ffn = LAYERS[l].gamma_2 * cache[('FFN', l)]
                parts[('attention', l + 1)] = cache[('STATE', l)] - previous - ffn
                parts[('FFN', l + 1)] = ffn
                parts[('state', l + 1)] = cache[('STATE', l)]
                previous = cache[('STATE', l)]
            runs[name] = parts
        for key, clean in runs['clean'].items():
            change = runs['corrupted'][key] - clean
            sq[key] = sq.get(key, np.zeros(2)) + [clean.double().pow(2).sum().item(), change.double().pow(2).sum().item()]
            count[key] = count.get(key, 0) + clean.numel()
    return pd.DataFrame([dict(site=site, layer=layer, clean_rms=math.sqrt(a / count[(site, layer)]),
                              corruption_change_rms=math.sqrt(c / count[(site, layer)]), values_per_trial=count[(site, layer)] // len(X))
                         for (site, layer), (a, c) in sq.items()])

def write_xlsx(path, sheets):
    """Minimal Office Open XML workbook written with the standard library (no spreadsheet package is installed in `ml`):
    one sheet per DataFrame, numbers as numbers, text as inline strings, NaN as empty cells, header row frozen."""
    import zipfile
    from xml.sax.saxutils import escape
    def column(i):
        s = ''
        i += 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        return s
    def cell(ref, v):
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)) or (isinstance(v, str) and v == ''):
            return ''
        if isinstance(v, (bool, np.bool_)):
            return f'<c r="{ref}" t="b"><v>{int(v)}</v></c>'
        if isinstance(v, (int, np.integer)):
            return f'<c r="{ref}"><v>{int(v)}</v></c>'
        if isinstance(v, (float, np.floating)):
            return f'<c r="{ref}"><v>{float(v)!r}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'
    main = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rels = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    package = 'http://schemas.openxmlformats.org/package/2006/relationships'
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    names = list(sheets)
    def sheet_xml(df):
        values = [list(df.columns)] + df.astype(object).values.tolist()
        body = ''.join(f'<row r="{i + 1}">' + ''.join(cell(f'{column(j)}{i + 1}', v) for j, v in enumerate(row)) + '</row>' for i, row in enumerate(values))
        return (f'{head}<worksheet xmlns="{main}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
                f'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><sheetData>{body}</sheetData></worksheet>')
    parts = {
        '[Content_Types].xml': (f'{head}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                                '<Default Extension="xml" ContentType="application/xml"/>'
                                '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                                + ''.join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" '
                                          'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(len(names)))
                                + '</Types>'),
        '_rels/.rels': f'{head}<Relationships xmlns="{package}"><Relationship Id="rId1" Type="{rels}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        'xl/workbook.xml': (f'{head}<workbook xmlns="{main}" xmlns:r="{rels}"><sheets>'
                            + ''.join(f'<sheet name="{escape(n)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, n in enumerate(names)) + '</sheets></workbook>'),
        'xl/_rels/workbook.xml.rels': (f'{head}<Relationships xmlns="{package}">'
                                       + ''.join(f'<Relationship Id="rId{i + 1}" Type="{rels}/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                                                 for i in range(len(names))) + '</Relationships>'),
        **{f'xl/worksheets/sheet{i + 1}.xml': sheet_xml(sheets[n]) for i, n in enumerate(names)}}
    def write(tmp):
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, text in parts.items():
                z.writestr(name, text)
    write_atomic(path, write)

def read_xlsx_rows(path):
    """Row count per sheet, read back with the standard library (checks the workbook)."""
    import zipfile
    from xml.etree import ElementTree
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        names = [s.get('name') for s in ElementTree.fromstring(z.read('xl/workbook.xml')).find('m:sheets', ns)]
        return {n: len(ElementTree.fromstring(z.read(f'xl/worksheets/sheet{i + 1}.xml')).find('m:sheetData', ns)) for i, n in enumerate(names)}

# ==== figures ========================================================================================================
INK, INK_2, HAIRLINE, MUTED = '#191919', '#666666', '#c2c2c2', '#9c9c9c'
FAMILY_SERIES = [('HEADS', 'all 10 heads', '#00b894', 's'), ('FFN', 'FFN', '#f2a600', 'D'), ('HEADS+FFN', '10 heads + FFN', '#ee7fac', 'v')]
NETWORK_IDS = ['ALL-HEADS', 'ALL-FFN', 'ALL-HEADS+ALL-FFN']
NETWORK_LABELS = ['all 120\nheads', 'all 12\nFFNs', '120 heads\n+ 12 FFNs']
NETWORK_COLORS = [c for _, _, c, _ in FAMILY_SERIES]       # the CBraMod study's colours for these three families
HEAD_COLUMNS = [f'H{h + 1}' for h in range(10)]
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
    """12 x 10 (blocks x heads H1..H10) values of one column of a table indexed by target_id."""
    return np.array([[table.loc[head_id(l, h), column] for h in range(N_HEADS)] for l in range(N_LAYERS)], dtype=float)

def family_grid(table, column):
    """13 x 3: blocks L01-L12 x (10 heads, FFN, 10 heads + FFN), then the network row in the same column order."""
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
    draw_grid(ax, grid, vmax, title, unit, HEAD_COLUMNS, [f'L{l + 1:02d}' for l in range(N_LAYERS)], fmt)

def draw_family_grid(ax, grid, vmax, title, unit, fmt='{:+.1f}'):
    draw_grid(ax, grid, vmax, title, unit, ['10 heads', 'FFN', '10 h+FFN'], [f'L{l + 1:02d}' for l in range(N_LAYERS)] + ['network'], fmt,
              hsplit=N_LAYERS - 0.5)

def draw_layers(ax, table, col, lo=None, hi=None, ylabel='', title='', legend=True):
    x = np.arange(1, N_LAYERS + 1)
    for k, (suffix, label, color, marker) in enumerate(FAMILY_SERIES):
        ids = [f'L{l:02d}-{suffix}' for l in x]
        v = table.loc[ids, col].to_numpy(float)
        err = None if lo is None else [v - table.loc[ids, lo].to_numpy(float), table.loc[ids, hi].to_numpy(float) - v]
        ax.errorbar(x + (k - (len(FAMILY_SERIES) - 1) / 2) * 0.16, v, yerr=err, color=color, marker=marker, ms=4, lw=1.2, elinewidth=0.9,
                    capsize=0, label=label)
    ax.axhline(0, color=HAIRLINE, lw=1, zorder=0)
    ax.set_xticks(x, [f'L{l:02d}' for l in x])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend:
        ax.legend(fontsize=7.5, ncol=len(FAMILY_SERIES), loc='upper center', bbox_to_anchor=(0.5, -0.12))

def draw_network(ax, groups, col, lo, hi, ylabel, title, fmt='{:.1f}'):
    """Bars for the 3 network-wide targets; `groups` = {label: table indexed by target_id}; groups are told apart by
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
    """All 120 heads (12 x 10), the 12-block families, the 3 network-wide targets, class recall and confusion views."""
    s, fig_dir = summary.set_index('target_id'), OUT / method / 'figures'
    clean_ba = 100 * BASE['ba']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    g = head_grid(s, 'ba_loss_subject_mean_pp')
    draw_head_grid(axes[0], g, sym_limit(g), f'{method}: BA loss per head (subject mean, pp)', 'pp (clean minus ablated)')
    g = head_grid(s, 'margin_drop_subject_mean_logit')
    draw_head_grid(axes[1], g, sym_limit(g), f'{method}: true-class margin drop per head (subject mean)', 'logits', fmt='{:+.3f}')
    save_figure(fig, fig_dir / 'heads_12x10.png')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    draw_layers(axes[0], s, 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp',
                f'BA loss, subject mean (pp; clean {clean_ba:.2f}%)', f'{method}: block head groups, FFN and joint targets (95% CI)')
    draw_layers(axes[1], s, 'margin_drop_subject_mean_logit', 'margin_drop_ci_low_logit', 'margin_drop_ci_high_logit',
                'true-class margin drop (logits)', f'{method}: margin drop (95% CI)', legend=False)
    save_figure(fig, fig_dir / 'layers.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    draw_network(axes[0], {method: s}, 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp',
                 f'BA loss, subject mean (pp; clean {clean_ba:.2f}%)', f'{method}: network-wide targets (95% CI)')
    draw_network(axes[1], {method: s}, 'margin_drop_subject_mean_logit', 'margin_drop_ci_low_logit', 'margin_drop_ci_high_logit',
                 'true-class margin drop (logits)', f'{method}: network-wide margin drop', fmt='{:.2f}')
    save_figure(fig, fig_dir / 'network.png')

    cols = [f'recall_loss_{c}_pooled_pp' for c in CLASS_NAMES]
    grids = [head_grid(s, c) for c in cols]
    vmax = sym_limit(*grids)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    for ax, gr, c in zip(axes.ravel(), grids, CLASS_NAMES):
        draw_head_grid(ax, gr, vmax, f'{method}: {c} recall loss per head (pooled, pp)', 'pp')
    save_figure(fig, fig_dir / 'class_recall_heads.png')
    grids = [family_grid(s, c) for c in cols]
    vmax = sym_limit(*grids)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), constrained_layout=True)
    for ax, gr, c in zip(axes, grids, CLASS_NAMES):
        draw_family_grid(ax, gr, vmax, f'{c} recall loss (pooled, pp)', 'pp')
    fig.suptitle(f'{method}: class recall loss for block families and network-wide targets (common scale)')
    save_figure(fig, fig_dir / 'class_recall_layers_network.png')

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    draw_confusion(axes[0], BASE['cm'], f'clean (BA {clean_ba:.1f}%)')
    for ax, t, label in zip(axes[1:], NETWORK_IDS, NETWORK_LABELS):
        name = label.replace('\n', ' ')
        draw_confusion(ax, results[t]['cm'], f'{method}: {name} (BA {100 * results[t]["ba"]:.1f}%)')
    fig.suptitle(f'{method}: confusion matrices, row-normalised (% of true-class trials)')
    save_figure(fig, fig_dir / 'confusion_network.png')

def ablation_readme(method, how):
    lines = [f'# {method.capitalize()} ablation (LaBraM-Base PhysioNet-MI, seed 3407, validation: {N} trials, {len(SUBJECTS)} subjects)', '',
             f'Targets: the {len(TARGET_IDS)} of `../targets.csv`, each run alone on the intact model ({how}). Heads: `Z_h` at the input of '
             '`attn.proj` (before the output projection; proj bias kept), every token including the class token. FFN: the `mlp` output, '
             'fc2 bias included, before the layer scale `gamma_2` and the residual addition. Joint targets replace all selected '
             'contributions in one pass; residual paths and later blocks run normally.', '',
             '| family | targets |', '|---|---:|'] + [f'| {f} | {n} |' for f, n in TARGET_TABLE.groupby('family', sort=False).size().items()] + [
             f'| **total** | **{len(TARGET_IDS)}** |', '',
             '**Files.** `conditions.csv` (definitions, logits row), `summary.csv` (one row per target), `subject_effects.csv`, '
             f'`confusion_matrices.csv`, `logits.npz` (`clean` [N, 4], `logits` [{len(TARGET_IDS)}, N, 4]), `nonadditivity.csv`, '
             '`paired_contrasts.csv`, `pilot.csv`, `checks.json`, `figures/`.', '',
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
