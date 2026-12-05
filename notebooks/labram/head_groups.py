"""LaBraM-Base head-group supplement (notebook 06): fixed head groups A (heads 1-5) and B (heads 6-10) of every block, and of all
12 blocks at once, run with the four completed methods: zero and mean ablation, causal tracing (alpha 3 and 5) and activation
patching (the 12 directed class contrasts). 26 targets, 416 target conditions.

Run with `%run -i head_groups.py` after labram_engine.py and its setup functions (create=False). The completed LaBraM-Base studies
are only read: final_three_methods (targets, clean baseline, training means, sigma and noise draws) and activation_patching (pair
manifest and control donors). Their code is reused unchanged: the engine's ablation, restoration and statistics functions;
notebook 04's settings, restoration-list, fingerprint, sweep and metrics cells and notebook 05's model-adapter cell (run_cell
executes them from their unchanged source; SHA-256 in run_config.json); patching_common.py's sweeps and statistics. This file adds
the 26 targets, their checks, the merges and the bookkeeping; every output goes to SUP_OUT. Validation split only: the test split
is never read.
"""
import linecache

SUP_PIPELINE = 'labram-head-group-supplement/v1'
SUP_TEST_FAMILY = 'supplement_head_groups'       # one separate exploratory test family (BH within it; original q values untouched)
GROUPS = {'A': [0, 1, 2, 3, 4], 'B': [5, 6, 7, 8, 9]}           # zero-based heads of a block: A = heads 1-5, B = heads 6-10
WHOLE_IDS = [f'L{l + 1:02d}-HEADS' for l in range(N_LAYERS)] + ['ALL-HEADS']    # completed-study targets that A + B partition
REPRODUCED = ['L01-HEADS', 'ALL-HEADS']        # completed-study conditions re-run as checks only (compared with their saved logits)
PATCH_FAMILIES = ['main_primary', 'main_exploratory']           # the 4 primary and the 8 exploratory directed class contrasts
EXPECTED = dict(zero=26, mean=26, tracing=52, activation_patching=312)                   # target conditions: 416
STUDY_OUT = OUT                                                 # the completed three-method study: read only
PATCH_STUDY = LABRAM_PROJECT / 'results' / 'activation_patching' / f'seed_{SEED}' / 'validation'          # read only
SUP_OUT = Path(os.environ.get('LABRAM_SUPPLEMENT_DIR')
               or LABRAM_PROJECT / 'results' / 'head_group_supplement' / f'seed_{SEED}' / 'validation').resolve()
READ_ONLY = [STUDY_OUT, PATCH_STUDY, SEED_DIR] + [PROJECT / 'results' / s / f'seed_{SEED}' / 'validation'
                                                  for s in ('final_three_methods', 'activation_patching')]
NB04, NB05 = (REPO_ROOT / 'notebooks' / 'labram' / n for n in ('04_causal_tracing.ipynb', '05_activation_patching.ipynb'))
VERIFIER = REPO_ROOT / 'notebooks' / 'labram' / 'verify_head_groups.py'
CELLS = {}                                      # notebook cells executed here: name -> notebook, first line, SHA-256 of the source
assert all(not SUP_OUT.is_relative_to(p) and not p.is_relative_to(SUP_OUT) for p in READ_ONLY)


# ==== bookkeeping =======================================================================================================
def files_sha256(folders=None):
    """{path relative to the repository: SHA-256} of every file in the read-only folders (the completed studies stay unchanged)."""
    return {rel(p): sha256_file(p) for folder in (folders or READ_ONLY) for p in sorted(folder.rglob('*')) if p.is_file()}


def combined_sha256(hashes):
    return sha256_text('\n'.join(f'{k}  {v}' for k, v in sorted(hashes.items())))


def run_cell(name, notebook, first_line):
    """Execute, here, the one code cell of a completed notebook that starts with `first_line`, from its unchanged source (IPython
    magic lines skipped, as check_reuse does); the source's SHA-256 is recorded in CELLS."""
    cells = [''.join(c['source']) for c in json.loads(Path(notebook).read_text())['cells'] if c['cell_type'] == 'code']
    found = [c for c in cells if c.startswith(first_line)]
    assert len(found) == 1, f'{Path(notebook).name}: {len(found)} code cells start with {first_line!r}'
    code = '\n'.join(line for line in found[0].splitlines() if not line.lstrip().startswith(('%', '!'))) + '\n'
    fname = f'<{Path(notebook).name}:{name}>'
    linecache.cache[fname] = (len(code), None, code.splitlines(True), fname)          # inspect.getsource works on its functions
    CELLS[name] = dict(notebook=rel(notebook), first_line=first_line, source_sha256=sha256_text(found[0]))
    exec(compile(code, fname, 'exec'), globals())


def save_supplement_checks():
    write_json(SUP_OUT / 'checks.json', dict(section='head_group_supplement', split='val', device=DEVICE_NAME, tolerances=dict(atol=ATOL, rtol=RTOL),
                                              n_checks=len(CHECKS), all_passed=all(c['passed'] for c in CHECKS), checks=CHECKS, updated_utc=now_utc()))


# ==== the 26 targets ====================================================================================================
def group_slices(heads):
    """{block: slice of its attn.proj input features} of a list of head IDs, from the IDs alone: head h (1-based) of a block is
    features HEAD_DIM * (h - 1) ... HEAD_DIM * h - 1 of the concatenated heads, so a group of consecutive heads is one slice."""
    by_block = {}
    for hid in heads:
        by_block.setdefault(int(hid[1:3]) - 1, []).append(int(hid[-2:]) - 1)
    slices = {}
    for l, hs in by_block.items():
        assert hs == list(range(hs[0], hs[-1] + 1)), f'block {l + 1}: heads {hs} are not consecutive'
        slices[l] = slice(HEAD_DIM * hs[0], HEAD_DIM * (hs[-1] + 1))
    return slices


def build_group_targets():
    """The 26 targets in the columns of targets.csv (family = scope and group): group A of blocks 1-12, group B of blocks 1-12,
    then all 60 A heads and all 60 B heads at once. Written to SUP_OUT/targets.csv before any intervention (a re-run must rebuild
    the identical file); index checks against the completed study's targets and the attn.proj input layout."""
    global SUP_ROWS, SUP_TABLE, SUP_IDS, SUP_TARGETS, SUP_TARGETS_SHA256
    rows = []
    def add(tid, family, scope, layer, heads):
        rows.append(dict(target_order=len(rows), target_id=tid, family=family, test_family=SUP_TEST_FAMILY, scope=scope, layer=layer, head='',
                         n_heads=len(heads), n_ffn=0, head_ids=';'.join(heads), ffn_layers='',
                         n_replaced_values_per_trial=len(heads) * math.prod(HEAD_SHAPE)))
    for g, heads in GROUPS.items():
        for l in range(N_LAYERS):
            add(f'L{l + 1:02d}-HEADS-{g}', f'layer_head_group_{g}', 'layer', l + 1, [head_id(l, h) for h in heads])
    for g, heads in GROUPS.items():
        add(f'ALL-HEADS-{g}', f'network_head_group_{g}', 'network', '', [head_id(l, h) for l in range(N_LAYERS) for h in heads])
    SUP_ROWS, SUP_TABLE = rows, pd.DataFrame(rows)
    SUP_IDS = SUP_TABLE.target_id.tolist()
    SUP_TARGETS = {r['target_id']: dict(heads=r['head_ids'].split(';'), ffn_layers=[]) for r in rows}
    sizes = SUP_TABLE.groupby('family', sort=False).size().to_dict()
    record_check('supplement_26_new_target_ids_completed_study_columns_one_separate_test_family', len(SUP_IDS) == 26 == len(set(SUP_IDS))
                 and not set(SUP_IDS) & set(TARGET_IDS) and list(SUP_TABLE.columns) == list(TARGET_TABLE.columns)
                 and sizes == {'layer_head_group_A': 12, 'layer_head_group_B': 12, 'network_head_group_A': 1, 'network_head_group_B': 1},
                 families=sizes, test_family=SUP_TEST_FAMILY)
    parts = {w: (SUP_TARGETS[f'{w}-A']['heads'], SUP_TARGETS[f'{w}-B']['heads']) for w in WHOLE_IDS}
    numbers = {g: sorted({int(h[-2:]) for t in SUP_IDS if t.endswith(g) for h in SUP_TARGETS[t]['heads']}) for g in ('-A', '-B')}
    record_check('group_A_heads_1_5_and_group_B_heads_6_10_disjoint_together_the_completed_studys_10_and_120_head_targets',
                 all(not set(a) & set(b) and sorted(a + b) == sorted(TARGETS[w]['heads']) for w, (a, b) in parts.items())
                 and numbers == {'-A': [1, 2, 3, 4, 5], '-B': [6, 7, 8, 9, 10]}
                 and all(len(SUP_TARGETS[t]['heads']) == 5 and all(h[:3] == t[:3] for h in SUP_TARGETS[t]['heads']) for t in SUP_IDS if t[0] == 'L')
                 and all(SUP_TARGETS[f'ALL-HEADS-{g}']['heads'] == [h for l in range(N_LAYERS) for h in SUP_TARGETS[f'L{l + 1:02d}-HEADS-{g}']['heads']]
                         for g in GROUPS), head_numbers=numbers, partitioned=WHOLE_IDS)
    layout = heads_view(torch.arange(N_HEADS * HEAD_DIM).view(1, 1, -1))[0, 0]          # the engine's map: head -> its 20 features
    features = {g: layout[heads].flatten().tolist() for g, heads in GROUPS.items()}
    expected = lambda t: {l: slice(0, 100) if t.endswith('-A') else slice(100, 200) for l in (range(N_LAYERS) if t[0] == 'A' else [int(t[1:3]) - 1])}
    record_check('group_A_is_features_0_99_and_group_B_features_100_199_of_each_attn_proj_input_all_257_tokens',
                 features == {'A': list(range(100)), 'B': list(range(100, 200))} and all(group_slices(SUP_TARGETS[t]['heads']) == expected(t) for t in SUP_IDS)
                 and bool((SUP_TABLE.n_replaced_values_per_trial == 100 * N_TOKENS * np.where(SUP_TABLE.scope == 'network', N_LAYERS, 1)).all()),
                 features_per_token=100, tokens=N_TOKENS, values_per_trial=dict(layer=100 * N_TOKENS, network=100 * N_TOKENS * N_LAYERS))
    text = SUP_TABLE.to_csv(index=False)
    SUP_TARGETS_SHA256 = sha256_text(text)
    path = SUP_OUT / 'targets.csv'
    if not path.is_file():
        write_atomic(path, lambda p: p.write_text(text))
    record_check('supplement_targets_csv_identical_to_rebuilt_manifest', path.read_text() == text, file=rel(path), sha256=SUP_TARGETS_SHA256)
    assert all(c['passed'] for c in CHECKS), 'target checks failed: nothing was run'


def enter_supplement():
    """From here on the engine works on the supplement: OUT = SUP_OUT, TARGET_TABLE / TARGET_IDS = the 26 targets (TARGETS and
    TARGET_BY_ID keep the completed study's 159 as well, for the checks); the completed study is read only via STUDY_OUT."""
    global OUT, PIPELINE, TARGET_TABLE, TARGET_IDS, TARGETS_SHA256
    OUT, PIPELINE = SUP_OUT, SUP_PIPELINE
    TARGET_TABLE, TARGET_IDS, TARGETS_SHA256 = SUP_TABLE, SUP_IDS, SUP_TARGETS_SHA256
    TARGETS.update(SUP_TARGETS)
    TARGET_BY_ID.update({r['target_id']: r for r in SUP_ROWS})
    print(f'supplement: {len(TARGET_IDS)} targets -> {rel(OUT)}; completed studies read only: {rel(STUDY_OUT)}, {rel(PATCH_STUDY)}')


def register_supplement(original_files):
    """The 'supplement' section of run_config.json (written once; a re-run must match it): group definition, statistical family,
    what is reused, and the combined SHA-256 of every file of the completed studies (they must stay unchanged)."""
    record = json.loads(json.dumps(dict(
        pipeline=SUP_PIPELINE, split='val', test_split='never read', model='LaBraM-Base encoder + CBraMod all_patch_reps classifier (notebook 01)',
        checkpoint=rel(CKPT), checkpoint_sha256=CKPT_SHA256, weights_sha256=WEIGHTS_SHA256, **DATA_HASHES,
        targets='targets.csv', targets_sha256=SUP_TARGETS_SHA256, n_targets=len(SUP_IDS), expected_target_conditions=EXPECTED,
        groups=dict(A='heads 1-5 of a block = features 0-99 of its attn.proj input (the concatenated Z_h)', B='heads 6-10 = features 100-199',
                    definition='fixed, arbitrary partitions of the 10 heads (not spatial / temporal groups); 100 features per token, as each of '
                               "CBraMod's spatial / temporal groups (4 heads x 25)", tokens='all 257 tokens, class token included, as the completed studies',
                    joint='every group intervened on in one forward pass, never a sum of single-head effects'),
        test_family=SUP_TEST_FAMILY, statistics='the completed studies\' metrics, subject bootstrap, exact sign-flip test and BH; BH within the 26 '
                                                'supplement targets per method, per alpha (tracing) and per direction (patching); original q values unchanged',
        completed_studies=dict(three_methods=rel(STUDY_OUT), three_methods_run_config_sha256=sha256_file(STUDY_OUT / 'run_config.json'),
                               activation_patching=rel(PATCH_STUDY), activation_patching_run_config_sha256=sha256_file(PATCH_STUDY / 'run_config.json')),
        clean_logits=rel(STUDY_OUT / 'baseline' / 'clean_logits.npz'), clean_logits_sha256=hashlib.sha256(CLEAN.tobytes()).hexdigest(),
        read_only_files=dict(folders=[rel(p) for p in READ_ONLY], n_files=len(original_files), combined_sha256=combined_sha256(original_files)),
        batch_size=BATCH_SIZE, seeds=dict(bootstrap=SEED, noise=7150, pairs_and_patching_bootstrap=7150))))
    if 'supplement' not in read_run_config():
        update_run_config('supplement', record)
    same = read_run_config()['supplement'] == record
    record_check('supplement_configuration_matches_run_config_and_completed_studies_unchanged_since_its_first_run', same,
                 read_only_files=record['read_only_files'])
    assert same, 'run_config.json holds another supplement configuration, or a completed study changed: nothing was run'


# ==== zero and mean ablation =============================================================================================
def load_means():
    """The completed study's training means (means/, 6300 training trials), read, not recomputed: the files' SHA-256 equal its run
    record; converted to float32 on the device exactly as notebook 03 did."""
    global HEAD_MEANS_T, FFN_MEANS, MEANS_SHA256
    folder = STUDY_OUT / 'means'
    MEANS_SHA256 = {n: sha256_file(folder / n) for n in ('head_means.npz', 'ffn_means.npz')}
    recorded = json.loads((STUDY_OUT / 'run_config.json').read_text())['mean']['means']
    provenance = json.loads((folder / 'means_provenance.json').read_text())
    with np.load(folder / 'head_means.npz') as f, np.load(folder / 'ffn_means.npz') as g:
        heads, ffn, keys = {h: f[h] for h in HEAD_LOOKUP}, g['ffn'], sorted(f.files)
    record_check('training_means_are_the_completed_studys_files', MEANS_SHA256 == recorded['files_sha256'] == provenance['files_sha256']
                 and recorded['n_training_trials'] == provenance['n_trials'] == len(TRAIN_KEYS) and keys == sorted(HEAD_LOOKUP)
                 and all(v.shape == HEAD_SHAPE and v.dtype == np.float64 for v in heads.values()) and ffn.shape == (N_LAYERS, *SHAPE),
                 files_sha256=MEANS_SHA256, folder=rel(folder))
    HEAD_MEANS_T = {h: torch.as_tensor(heads[h], dtype=torch.float32, device=DEVICE) for h in HEAD_LOOKUP}
    FFN_MEANS = torch.as_tensor(ffn, dtype=torch.float32, device=DEVICE)


@contextmanager
def plain_group_hooks(heads, value):
    """Checks only, independent of heads_view / intervene / group_intervention: a forward pre-hook on attn.proj of every block of
    `heads` overwrites the group's input features (all tokens, class token included) with value(block, slice, z)."""
    handles = []
    try:
        for l, sl in group_slices(heads).items():
            def pre_hook(module, args, l=l, sl=sl):
                z = args[0].clone()
                z[:, :, sl] = value(l, sl, z)
                return (z,)
            handles.append(LAYERS[l].attn.proj.register_forward_pre_hook(pre_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def plain_value(method):
    """Zero, or block l's 10 head means concatenated in head order (the attn.proj input layout), sliced to the group."""
    if method == 'zero':
        return lambda l, sl, z: 0.0
    return lambda l, sl, z: torch.cat([HEAD_MEANS_T[head_id(l, h)] for h in range(N_HEADS)], dim=-1)[:, sl]


def group_ablation_checks(method):
    """Before the sweep: groups A + B of each block and of all blocks, ablated together, equal the completed study's 10- and
    120-head targets bit for bit (both check batches); the completed study's REPRODUCED targets, re-run on the first two sweep
    batches (64 trials), equal its saved logits."""
    rows, rep = [], []
    with torch.inference_mode():
        for bname, pos in check_batches().items():
            xb = X_VAL[pos].to(DEVICE)
            for whole in WHOLE_IDS:
                both = TARGETS[f'{whole}-A']['heads'] + TARGETS[f'{whole}-B']['heads']
                with group_intervention(both, method, means=HEAD_MEANS_T if method == 'mean' else None):
                    lg = model(xb)
                with ablation(whole, method):
                    ref = model(xb)
                rows.append(dict(batch=bname, target_id=whole, ok=torch.equal(lg, ref)))
    with np.load(STUDY_OUT / method / 'logits.npz') as f:
        saved = dict(zip(f['target_ids'].tolist(), f['logits']))
    for t in REPRODUCED:
        lg, _ = run_target(t, method, X_VAL[:2 * BATCH_SIZE])
        ref = saved[t][:2 * BATCH_SIZE]
        rep.append(dict(target_id=t, max_abs_err=float(np.abs(lg - ref).max()), bitwise=bool(np.array_equal(lg, ref)),
                        ok=close(torch.from_numpy(lg), torch.from_numpy(ref))))
    summarize(rows, f'{method}_groups_A_plus_B_equal_the_completed_studys_10_and_120_head_targets_bitwise', n_targets=len(WHOLE_IDS))
    summarize(rep, f'{method}_completed_study_targets_reproduced_on_the_first_64_trials', targets=REPRODUCED, bitwise=all(r['bitwise'] for r in rep))
    PER_CASE.update({f'{method}_group_union': rows, f'{method}_reproduced': rep})
    stop_if_failed(method, 'Nothing was run.')


def merge_group_sweep(method, fingerprint_id, pilot_logits):
    """The engine's merge_sweep for the 26 targets: chunks -> <method>/logits.npz [26, N, 4] with the same completion checks, and
    the first sweep batch (32 trials) of every target recomputed with independent plain hooks, bit for bit."""
    chunk_dir, parts, meta = OUT / method / 'chunks', [], {}
    for tid in TARGET_IDS:
        meta[tid] = json.loads((chunk_dir / f'{tid}.json').read_text())
        assert meta[tid]['fingerprint_id'] == fingerprint_id, f'{tid}: chunk from another configuration'
        with np.load(chunk_dir / f'{tid}.npz') as f:
            assert f['trial_ids'].tolist() == EVAL.trial_id.tolist()
            parts.append(f['logits'])
    logits = np.stack(parts)
    save_npz(OUT / method / 'logits.npz', compressed=True, clean=CLEAN, logits=logits, target_ids=np.array(TARGET_IDS),
             trial_ids=EVAL.trial_id.to_numpy().astype(str), subject_ids=SUBJ.astype(str), label_ids=Y, class_names=np.array(CLASS_NAMES),
             axes=np.array("logits: target (logits_row of conditions.csv), trial (row of the completed study's baseline/trial_manifest.csv), class"))
    record_check(f'{method}_26_of_26_group_targets_complete_shapes_finite', logits.shape == (len(SUP_IDS), N, N_CLASSES)
                 and bool(np.isfinite(logits).all()), shape=list(logits.shape))
    record_check(f'{method}_intact_after_sweep_bit_identical_to_clean_baseline', np.array_equal(predict(X_VAL), CLEAN))
    idx = {t: k for k, t in enumerate(TARGET_IDS)}
    a, b = np.stack([pilot_logits[t] for t in pilot_logits]), logits[[idx[t] for t in pilot_logits]][:, PILOT_POS]
    record_check(f'{method}_pilot_and_sweep_agree_on_pilot_trials', close(torch.from_numpy(a), torch.from_numpy(np.ascontiguousarray(b))),
                 n_targets=len(pilot_logits), max_abs_err=float(np.abs(a - b).max()), bitwise_fraction=float(np.mean(np.all(a == b, axis=(0, 2)))))
    rows, xb = [], X_VAL[:BATCH_SIZE].to(DEVICE)
    with torch.inference_mode():
        for k, t in enumerate(TARGET_IDS):
            with plain_group_hooks(TARGETS[t]['heads'], plain_value(method)):
                lg = model(xb).float().cpu().numpy()
            rows.append(dict(target_id=t, max_abs_err=float(np.abs(lg - logits[k, :BATCH_SIZE]).max()), ok=bool(np.array_equal(lg, logits[k, :BATCH_SIZE]))))
    summarize(rows, f'{method}_saved_logits_equal_independent_plain_hook_recomputation_first_batch_bitwise', n_targets=len(rows))
    record_check(f'{method}_weights_unchanged_no_hooks_after_sweep', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    stop_if_failed(method, 'The merged run is not complete.')
    return logits, meta


def finish_ablation(method, fingerprint_id, run_key, pilot_logits):
    """Merge and check, the engine's metrics (summary.csv, subject_effects.csv, confusion_matrices.csv; p and BH q within the 26
    supplement targets), README and the run record. Returns the summary."""
    logits, meta = merge_group_sweep(method, fingerprint_id, pilot_logits)
    summary, _, _ = ablation_metrics(method, logits, meta)
    write_method_readme(method)
    extra = dict(means=dict(files_sha256=MEANS_SHA256, folder=rel(STUDY_OUT / 'means'))) if method == 'mean' else {}
    finish_method(method, fingerprint_id, run_key, n_conditions=len(summary), runtime_s=sum(m['seconds'] for m in meta.values()),
                  outputs=sorted(p.name for p in (OUT / method).iterdir() if p.name != 'chunks'), **extra)
    return summary


# ==== causal tracing ====================================================================================================
def tracing_noise():
    """sigma and the noise of the completed tracing run, read (not re-estimated): embedding_stats.json, noise_config.json and its run
    record, which must agree with the settings just executed from notebook 04."""
    global SIGMA, CBRAMOD_FROZEN
    folder = STUDY_OUT / 'tracing' / 'noise'
    stats, config = (json.loads((folder / n).read_text()) for n in ('embedding_stats.json', 'noise_config.json'))
    record = json.loads((STUDY_OUT / 'run_config.json').read_text())['tracing']
    SIGMA, CBRAMOD_FROZEN = stats['std'], json.loads(CBRAMOD_NOISE.read_text())
    noise = dict(seed=NOISE_SEED, stream=MAIN_STREAM, n_draws=N_DRAWS, generator=CBRAMOD_FROZEN['noise']['generator'], numpy=np.__version__)
    ok = (SIGMA == config['sigma'] == record['sigma'] == record['run_key']['sigma'] and SEVERITIES == config['alphas'] == record['alphas']
          == record['run_key']['severities'] and N_DRAWS == config['n_draws'] and NOISE_SEED == config['noise_seed'] and record['status'] == 'complete'
          and config['streams'] == dict(calibration=CAL_STREAM, main=MAIN_STREAM) and record['run_key']['noise'] == noise)
    record_check('tracing_sigma_noise_seed_streams_draws_and_alphas_are_the_completed_runs', ok, sigma=SIGMA, alphas=SEVERITIES, noise=noise,
                 files_sha256={n: sha256_file(folder / n) for n in ('embedding_stats.json', 'noise_config.json')})
    assert ok, 'tracing settings differ from the completed run: nothing was run'


def add_check_targets():
    """The completed study's 10- and 120-head targets as restorations for the checks (not in RESTORE_LIST)."""
    TARGET_HEADS.update({t: TARGETS[t]['heads'] for t in WHOLE_IDS})
    TARGET_SITES.update({t: [] for t in WHOLE_IDS})


def group_tracing_checks():
    """Before the sweep (first 16 validation trials, noise draw 0, both alphas): every target's restoration passes the engine's
    restoration_ok and restoring a clean run's own group gives the clean logits; A + B of each block and of all blocks equal the
    completed study's 10- / 120-head restorations bit for bit; the completed study's REPRODUCED restorations and corrupted runs,
    re-run on the first sweep batch (all 3 draws), equal its saved logits."""
    global RESTORE_LIST
    pos = check_batches()['val_first_16']
    xb, ids = X_VAL[pos].to(DEVICE), EVAL.trial_id.iloc[pos].tolist()
    rows, union = [], []
    with torch.inference_mode():
        cache = {}
        with capture_activations(cache):
            lg_clean = model(xb)
        for t in SUP_IDS:
            rec = {}
            with restoration(t, cache, rec):
                lg = model(xb)
            rows.append(dict(alpha=0.0, target_id=t, bitwise_clean=bool(torch.equal(lg, lg_clean)),
                             ok=restoration_ok(t, rec, cache, corrupt_calls=0) and close(lg, lg_clean)))
        eps = make_noise(ids, 0, MAIN_STREAM).to(DEVICE)
        for alpha in SEVERITIES.values():
            delta = perturbation(eps, alpha)
            for t in SUP_IDS:
                rec = {}
                with corrupt_embedding(delta, rec), restoration(t, cache, rec):
                    lg = model(xb)
                rows.append(dict(alpha=alpha, target_id=t, ok=restoration_ok(t, rec, cache) and bool(torch.isfinite(lg).all()) and hooks_left() == 0))
            for whole in WHOLE_IDS:
                both = TARGETS[f'{whole}-A']['heads'] + TARGETS[f'{whole}-B']['heads']
                values = {h: cache['Z'][HEAD_LOOKUP[h][0]][:, :, HEAD_LOOKUP[h][1]] for h in both}
                with corrupt_embedding(delta), group_intervention(both, 'mean', values=values):
                    lg = model(xb)
                with corrupt_embedding(delta), restoration(whole, cache):
                    ref = model(xb)
                union.append(dict(alpha=alpha, target_id=whole, ok=torch.equal(lg, ref)))
    sweep_list = RESTORE_LIST
    try:
        RESTORE_LIST = [(sev, t) for sev in SEVERITIES for t in REPRODUCED]           # trace_batch (unchanged) reads this global
        with torch.inference_mode():
            _, corrupted, restored, _, _ = trace_batch(X_VAL[:BATCH_SIZE].to(DEVICE), EVAL.trial_id.iloc[:BATCH_SIZE].tolist())
        reproduced = RESTORE_LIST
    finally:
        RESTORE_LIST = sweep_list
    with np.load(STUDY_OUT / 'tracing' / 'restored_logits.npz') as f:
        row_of = {(a, t): k for k, (a, t) in enumerate(zip(f['alphas'].tolist(), f['target_ids'].tolist()))}
        saved = f['logits'][[row_of[(SEVERITIES[s], t)] for s, t in reproduced]][:, :, :BATCH_SIZE]
    with np.load(STUDY_OUT / 'tracing' / 'corrupted_logits.npz') as f:
        saved_corrupted = f['logits'][:, :, :BATCH_SIZE]
    tol = dict(atol=ATOL, rtol=RTOL)
    summarize(rows, 'tracing_every_group_restoration_hooks_once_same_trial_clean_slice_others_untouched_clean_self_restoration', tolerance=tol,
              n_targets=len(SUP_IDS), bitwise_self_restoration=f'{sum(r.get("bitwise_clean", False) for r in rows)}/{len(SUP_IDS)}')
    summarize(union, 'tracing_groups_A_plus_B_equal_the_completed_studys_10_and_120_head_restorations_bitwise', n_targets=len(WHOLE_IDS))
    record_check('tracing_completed_study_restorations_and_corrupted_runs_reproduced_first_sweep_batch_all_draws',
                 close(restored, torch.from_numpy(saved)) and close(corrupted, torch.from_numpy(saved_corrupted)), targets=REPRODUCED,
                 bitwise=bool(np.array_equal(restored.numpy(), saved) and np.array_equal(corrupted.numpy(), saved_corrupted)),
                 max_abs_err=float(max(np.abs(restored.numpy() - saved).max(), np.abs(corrupted.numpy() - saved_corrupted).max())))
    record_check('tracing_checks_hooks_removed_weights_unchanged', hooks_left() == 0 and weights_sha256() == WEIGHTS_SHA256)
    PER_CASE.update(tracing_group_restoration=rows, tracing_group_union=union)
    stop_if_failed('tracing', 'Tracing is stopped.')


def merge_tracing():
    """Merge the sweep chunks (notebook 04's format) into tracing/restored_logits.npz [78, 3, N, 4] and corrupted_logits.npz and check
    the run: complete, in order, finite; clean = baseline; corrupted runs, fixed competitor, noise and the 26 control restorations
    identical to the completed run's (bit for bit); the first sweep batch of every target, both alphas and all draws, recomputed with
    independent plain hooks, bit for bit."""
    global TRIAL_IDS, CLEAN_SWEEP, CORRUPT, RESTORED, NOISE_SHA, CHUNK_META, RUNTIME, K_FIX
    parts = []
    for b in range(len(BATCHES)):
        assert chunk_done(b), f'batch {b} is missing; re-run the sweep'
        with np.load(chunk_files(b)[0]) as f:
            parts.append({k: f[k] for k in f.files})
    TRIAL_IDS = np.concatenate([p['trial_ids'] for p in parts])
    CLEAN_SWEEP = np.concatenate([p['clean'] for p in parts])                   # [trial, class]
    CORRUPT = np.concatenate([p['corrupted'] for p in parts], axis=2)           # [alpha, draw, trial, class]
    RESTORED = np.concatenate([p['restored'] for p in parts], axis=2)           # [restoration, draw, trial, class]
    NOISE_SHA = np.concatenate([p['noise_sha256'] for p in parts])              # [trial, draw]
    CHUNK_META = [json.loads(chunk_files(b)[1].read_text()) for b in range(len(BATCHES))]
    RUNTIME = {key: sum(m['restore_seconds'][key] for m in CHUNK_META) for key in RESTORE_KEYS}
    K_FIX = fixed_competitor(CLEAN, Y)                                          # notebook 04: from the clean severity pass (= CLEAN)
    common = dict(trial_ids=TRIAL_IDS, subject_ids=SUBJ.astype(str), label_ids=Y, class_names=np.array(CLASS_NAMES))
    save_npz(TRACE_DIR / 'corrupted_logits.npz', compressed=True, logits=CORRUPT, alphas=np.array(list(SEVERITIES.values())),
             noise_std=np.array([a * SIGMA for a in SEVERITIES.values()]), draw_ids=np.arange(N_DRAWS), fixed_competitor=K_FIX,
             axes=np.array('alpha (3, 5), draw, trial (row of baseline/trial_manifest.csv), class'), **common)
    save_npz(TRACE_DIR / 'restored_logits.npz', compressed=True, logits=RESTORED, target_ids=np.array([t for _, t in RESTORE_LIST]),
             alphas=np.array([SEVERITIES[s] for s, _ in RESTORE_LIST]), draw_ids=np.arange(N_DRAWS),
             axes=np.array('restoration (restored_row of conditions.csv), draw, trial (row of baseline/trial_manifest.csv), class'), **common)
    record_check('tracing_78_of_78_restorations_complete_order_shapes_finite', TRIAL_IDS.tolist() == EVAL.trial_id.tolist()
                 and CORRUPT.shape == (len(SEVERITIES), N_DRAWS, N, N_CLASSES) and RESTORED.shape == (len(RESTORE_LIST), N_DRAWS, N, N_CLASSES) == (78, 3, N, 4)
                 and bool(np.isfinite(CORRUPT).all() and np.isfinite(RESTORED).all()), restored_shape=list(RESTORED.shape))
    with np.load(STUDY_OUT / 'tracing' / 'corrupted_logits.npz') as f:
        same_corrupted, same_k = np.array_equal(CORRUPT, f['logits']), np.array_equal(K_FIX, f['fixed_competitor'])
    record_check('sweep_clean_equals_baseline_corrupted_runs_and_fixed_competitor_bit_identical_to_the_completed_run',
                 np.array_equal(CLEAN_SWEEP, CLEAN) and same_corrupted and same_k)
    manifest = pd.read_csv(STUDY_OUT / 'tracing' / 'noise_manifest.csv')
    record_check('noise_identical_to_the_completed_run_every_trial_and_draw', manifest.sha256.tolist() == NOISE_SHA.ravel().tolist()
                 and manifest.trial_id.tolist() == np.repeat(TRIAL_IDS, N_DRAWS).tolist(), n_tensors=int(NOISE_SHA.size))
    ctrl = [k for k, (_, t) in enumerate(RESTORE_LIST) if t in CONTROL_IDS]
    with np.load(STUDY_OUT / 'tracing' / 'restored_logits.npz') as f:
        row_of = {(a, t): k for k, (a, t) in enumerate(zip(f['alphas'].tolist(), f['target_ids'].tolist()))}
        saved = f['logits'][[row_of[(SEVERITIES[RESTORE_LIST[k][0]], RESTORE_LIST[k][1])] for k in ctrl]]
    record_check('all_26_control_restorations_bit_identical_to_the_completed_run_all_trials_and_draws', np.array_equal(RESTORED[ctrl], saved),
                 n_restorations=len(ctrl), max_abs_err=float(np.abs(RESTORED[ctrl] - saved).max()))
    rows, xb, ids = [], X_VAL[:BATCH_SIZE].to(DEVICE), EVAL.trial_id.iloc[:BATCH_SIZE].tolist()
    clean_z = {}
    handles = [LAYERS[l].attn.proj.register_forward_pre_hook(lambda module, args, l=l: clean_z.__setitem__(l, args[0])) for l in range(N_LAYERS)]
    try:
        with torch.inference_mode():
            model(xb)
    finally:
        for handle in handles:
            handle.remove()
    with torch.inference_mode():
        for j in range(N_DRAWS):
            eps = make_noise(ids, j, MAIN_STREAM).to(DEVICE)
            for k, (sev, t) in enumerate(RESTORE_LIST):
                if t in CONTROL_IDS:
                    continue
                with corrupt_embedding(perturbation(eps, SEVERITIES[sev])), plain_group_hooks(TARGETS[t]['heads'], lambda l, sl, z: clean_z[l][:, :, sl]):
                    lg = model(xb).float().cpu().numpy()
                rows.append(dict(alpha=SEVERITIES[sev], draw=j, target_id=t, max_abs_err=float(np.abs(lg - RESTORED[k, j, :BATCH_SIZE]).max()),
                                 ok=bool(np.array_equal(lg, RESTORED[k, j, :BATCH_SIZE]))))
    summarize(rows, 'tracing_saved_logits_equal_independent_plain_hook_recomputation_first_batch_both_alphas_all_draws_bitwise')
    record_check('tracing_weights_unchanged_no_hooks_after_sweep', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    stop_if_failed('tracing', 'The merged run is not complete.')
    print(f'merged {len(BATCHES)} chunks: restored {RESTORED.shape}, corrupted {CORRUPT.shape}; compute {sum(m["batch_seconds"] for m in CHUNK_META):.0f} s')


def finish_tracing():
    write_method_readme('tracing')
    finish_method('tracing', FINGERPRINT_ID, RUN_KEY, n_conditions=len(RESTORE_LIST), n_target_conditions=EXPECTED['tracing'],
                  n_control_restorations=len(RESTORE_LIST) - EXPECTED['tracing'], sigma=SIGMA, alphas=SEVERITIES,
                  runtime_s=sum(m['batch_seconds'] for m in CHUNK_META), notebook_04_cells={k: v for k, v in CELLS.items() if k.startswith('04')},
                  outputs=sorted(p.name for p in TRACE_DIR.iterdir() if p.name != 'chunks'))


# ==== activation patching ===============================================================================================
def enter_patching():
    """patching_common.py on the supplement: PATCH_OUT -> SUP_OUT/activation_patching; notebook 05's model adapter (its cell, unchanged);
    the completed study's pair manifest and control donors (rebuilt with build_pairs, required byte-identical to the saved file); the
    26 targets as 'main' targets (the source trial's Z_h of the group, via restoration())."""
    global PATCH_OUT, PAIRS, PAIRS_SHA256, TARGET_INFO, TARGET_HEADS, TARGET_SITES
    PATCH_OUT = SUP_OUT / 'activation_patching'
    run_cell('05_model_adapter', NB05, '# LaBraM-Base: residual state')
    saved = PATCH_STUDY / 'pairs' / 'pair_manifest.csv'
    rebuilt = build_pairs()[0].to_csv(index=False)
    PAIRS = pd.read_csv(saved, keep_default_na=False, na_values=[''])
    PAIRS_SHA256 = sha256_file(saved)
    final = json.loads((PATCH_STUDY / 'run_config.json').read_text())['final']
    cbramod = PATCH_DIRS['cbramod'] / 'pairs' / 'pair_manifest.csv'
    record_check('pairs_and_control_donors_are_the_completed_studys_manifest_rebuilt_byte_identical', rebuilt == saved.read_text()
                 and PAIRS_SHA256 == final['pairs_sha256'] == sha256_file(cbramod) and final['status'] == 'complete',
                 n_pairs=len(PAIRS), matched=int(PAIRS.matched_control.sum()), sha256=PAIRS_SHA256, file=rel(saved))
    TARGET_INFO = {}
    register_targets(SUP_TABLE[['target_id', 'target_order', 'test_family']], 'main')
    register_targets(pd.DataFrame(dict(target_id=REPRODUCED, target_order=-1, test_family='check only')), 'main')
    TARGET_HEADS = {t: TARGETS[t]['heads'] for t in SUP_IDS + REPRODUCED}            # read by restoration(), as in notebook 05
    TARGET_SITES = {t: [] for t in SUP_IDS + REPRODUCED}
    stop_if_patch_failed('Fix before any patched run.')


def patching_group_checks():
    """Before the sweeps: patching_common's pilot_batch on the completed study's pilot pairs (4 per primary direction, pilot
    subjects) for every target, in two target orders (each patched run checked; base -> base identity; order independence;
    clean caches unchanged); the completed study's REPRODUCED targets on its first batch of primary pairs (real and control)."""
    pairs = family_pairs('residual')
    pairs = pairs[pairs.subject_id.isin(PILOT_SUBJECTS)].groupby('direction', sort=False).head(4).reset_index(drop=True)
    n = len(SUP_IDS)
    c, out, seconds, ok, isolated = pilot_batch(pairs, SUP_IDS, ())
    _, out_rev, _, ok_rev, _ = pilot_batch(pairs, SUP_IDS[::-1], ())
    table = pd.DataFrame([dict(target_id=t, checks_ok=bool(ok[k] and ok_rev[n - 1 - k]), seconds_per_pass=seconds[k] / 2,
                               identity_max_abs_err=max_err(out['base'][k], c['base']), identity_bitwise=bool(torch.equal(out['base'][k], c['base'])),
                               order_independent_bitwise=bool(all(torch.equal(out[d][k], out_rev[d][n - 1 - k]) for d in out)))
                          for k, t in enumerate(SUP_IDS)])
    write_csv(PATCH_OUT / 'pilot.csv', table)
    record_check('patching_pilot_every_patched_run_checked_and_hooks_removed', bool(table.checks_ok.all()), n_targets=n, n_pairs=len(pairs))
    record_check('patching_pilot_base_to_base_identity', all(close(out['base'][k], c['base']) for k in range(n)),
                 bitwise=bool(table.identity_bitwise.all()), max_abs_err=float(table.identity_max_abs_err.max()))
    record_check('patching_pilot_conditions_independent_of_target_order_bitwise', bool(table.order_independent_bitwise.all()))
    record_check('patching_pilot_clean_caches_unchanged_by_patched_runs', isolated)
    first = family_pairs('main_primary').iloc[:BATCH_SIZE]
    mine, saved = patch_batch(first, REPRODUCED), load_logits('main_primary', PATCH_STUDY)
    pos = {t: i for i, t in enumerate(saved['target_ids'].tolist())}
    a = np.stack([mine[key][k] for key in ('real', 'control') for k in range(len(REPRODUCED))])
    b = np.stack([saved[key][pos[t]][:BATCH_SIZE] for key in ('real', 'control') for t in REPRODUCED])
    record_check('patching_completed_study_targets_reproduced_first_batch_of_primary_pairs_real_and_control',
                 np.array_equal(np.isnan(a), np.isnan(b)) and close(torch.from_numpy(np.nan_to_num(a)), torch.from_numpy(np.nan_to_num(b))),
                 targets=REPRODUCED, bitwise=bool(np.array_equal(a, b, equal_nan=True)), max_abs_err=float(np.nanmax(np.abs(a - b))))
    stop_if_patch_failed('Fix before the sweeps.')
    return table


def finish_patching(logits):
    """The first batch of each family recomputed with independent plain hooks (real and control patches); patching_common's
    summaries (one row per direction x target, the equal-weight aggregate of the 4 primary directions, subject sums; p and BH q per
    direction within the 26 targets); conditions, README and the run record."""
    rows = []
    with torch.inference_mode():
        for f in PATCH_FAMILIES:
            pairs = family_pairs(f).iloc[:BATCH_SIZE]
            matched = pairs.matched_control.to_numpy()
            xb = X_VAL[pairs.base_row.to_numpy().copy()].to(DEVICE)
            for kind, donor_rows in (('real', pairs.source_row.to_numpy().copy()), ('control', np.where(matched, pairs.control_row, pairs.base_row))):
                donor = {}
                handles = [LAYERS[l].attn.proj.register_forward_pre_hook(lambda module, args, l=l: donor.__setitem__(l, args[0])) for l in range(N_LAYERS)]
                try:
                    model(X_VAL[donor_rows].to(DEVICE))
                finally:
                    for handle in handles:
                        handle.remove()
                keep = matched if kind == 'control' else np.ones(len(pairs), dtype=bool)
                for k, t in enumerate(SUP_IDS):
                    with plain_group_hooks(TARGETS[t]['heads'], lambda l, sl, z: donor[l][:, :, sl]):
                        lg = model(xb).float().cpu().numpy()
                    rows.append(dict(family=f, kind=kind, target_id=t, ok=bool(np.array_equal(lg[keep], logits[f][kind][k][:BATCH_SIZE][keep]))))
    summarize(rows, 'patching_saved_logits_equal_independent_plain_hook_recomputation_first_batch_real_and_control_bitwise')
    table, summaries = SUP_TABLE[['target_id', 'target_order', 'test_family']], {}
    for f in PATCH_FAMILIES:
        pairs = family_pairs(f)
        summaries[f] = summarize_family(f, pair_metrics(logits[f], pairs), pairs, table, aggregate=f != 'main_exploratory')
        write_family(f, *summaries[f])
    conditions = conditions_table({f: table for f in PATCH_FAMILIES})
    write_csv(PATCH_OUT / 'conditions.csv', conditions)
    complete = conditions.groupby('family', sort=False).status.agg(lambda s: int((s == 'complete').sum())).to_dict()
    record_check('activation_patching_312_target_direction_rows_complete_each_with_matched_controls', len(conditions) == EXPECTED['activation_patching']
                 and bool((conditions.status == 'complete').all() and (conditions.n_matched > 0).all()), complete=complete)
    record_check('weights_unchanged_and_no_hooks_left_after_the_patching_sweeps', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    stop_if_patch_failed('Run not marked complete.')
    metas = {f: [json.loads(p.read_text()) for p in sorted((PATCH_OUT / 'chunks' / f).glob('*.json'))] for f in PATCH_FAMILIES}
    write_method_readme('activation_patching')
    update_patch_config('final', dict(status='complete', all_checks_passed=all(c['passed'] for c in CHECKS), n_checks=len(CHECKS), complete_rows=complete,
                                      pairs=rel(PATCH_STUDY / 'pairs' / 'pair_manifest.csv'), pairs_sha256=PAIRS_SHA256, targets='../targets.csv',
                                      targets_sha256=SUP_TARGETS_SHA256, code_sha256=code_sha256(INTERVENTION_CODE), helper_sha256=sha256_file(Path(inspect.getsourcefile(finish_patching))),
                                      notebook_05_cell=CELLS['05_model_adapter'], gpu_minutes={f: round(sum(m['seconds'] for m in v) / 60, 2) for f, v in metas.items()},
                                      peak_vram_mib=max(m['peak_vram_mib'] or 0 for v in metas.values() for m in v), finished_utc=now_utc(), test_split='never read'))
    save_patch_checks()
    return summaries


# ==== consolidated outputs ==============================================================================================
METHOD_NOTES = {
    'zero': ('Zero ablation', 'zero_ablation', "the group's head outputs Z_h (input of `attn.proj`, all 257 tokens) set to 0, the proj bias kept; "
             'one forward pass per target', '', '`conditions.csv`, `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, `pilot.csv`, '
             '`checks.json`; local only: `logits.npz` [26, N, 4], `chunks/`'),
    'mean': ('Mean ablation', 'mean_ablation', "the group's head outputs Z_h replaced by each head's own position-specific training mean "
             "(the completed study's `means/head_means.npz`, 6300 training trials, read, not recomputed); one forward pass per target", '',
             '`conditions.csv`, `summary.csv`, `subject_effects.csv`, `confusion_matrices.csv`, `pilot.csv`, `checks.json`; local only: '
             '`logits.npz` [26, N, 4], `chunks/`'),
    'tracing': ('Causal tracing', 'causal_tracing', "noise E + α·σ·ε on the patch embedding (α = 3 and 5; the completed run's σ, noise seed and 3 "
                "draws: its corrupted logits are reproduced bit for bit); the group's clean Z_h of the same trial restored in the corrupted run. "
                'The 13 positive controls per α (clean embedding, each block output) are re-run as control restorations, not targets', ' and α',
                '`conditions.csv`, `summary.csv`, `subject_effects.csv`, `class_recovery.csv`, `sensitivity_correct_only.csv`, `controls.csv`, '
                '`confusion_matrices.csv`, `checks.json`; local only: `restored_logits.npz` [78, 3, N, 4], `corrupted_logits.npz`, `chunks/`'),
    'activation_patching': ('Activation patching', 'activation_patching', "the group's Z_h of a clean source trial (another class, same subject) "
                            "written into the base trial, and from the pair's matched same-class control donor (the completed study's pair "
                            'manifest and donors, seed 7150); the 4 primary and 8 exploratory directed class contrasts', ' and direction',
                            '`main_primary/` (4 directions: `summary.csv`, `aggregate_primary.csv`, `subject_effects.csv`, `subject_pairs.csv`), '
                            '`main_exploratory/` (8 directions), `conditions.csv`, `pilot.csv`, `run_config.json`, `checks.json`; local only: '
                            '`logits/`, `chunks/`')}


def write_method_readme(method):
    title, exported, how, per, files = METHOD_NOTES[method]
    folder = SUP_OUT / method
    text = (f'# {title}: LaBraM-Base head groups A / B (validation, seed 3407)\n\n{how}. Targets: `../targets.csv` (26). Columns and '
            f"definitions are those of the completed study's `{exported}/README.md` (exported: `results/labram/{exported}/`). `p_sign_flip` / "
            f'`q_bh`: exact sign-flip test, BH within the 26 supplement targets (`test_family = {SUP_TEST_FAMILY}`){per}; the completed '
            f"study's q values are unchanged. Exploratory validation results.\n\nFiles: {files}.\n")
    write_atomic(folder / 'README.md', lambda p: p.write_text(text))


def write_all_conditions():
    """all_conditions.csv: one row per zero, mean and tracing condition (tracing controls included) with the columns of the completed
    study's all_conditions.csv (notebook 04's consolidation); activation patching keeps its own tables."""
    global ALL_CONDITIONS
    ZS, MS, T = pd.read_csv(OUT / 'zero' / 'summary.csv'), pd.read_csv(OUT / 'mean' / 'summary.csv'), TRACE_SUMMARY
    ID_COLS = ['target_order', 'target_id', 'family', 'test_family', 'scope', 'layer', 'head', 'n_heads', 'n_ffn']
    frames = []
    for m, S in (('zero', ZS), ('mean', MS)):
        frames.append(pd.DataFrame(dict(key=m + '/' + S.target_id, method=m, alpha=np.nan, **{c: S[c] for c in ID_COLS}, is_control=False,
            n_values_per_trial=S.n_replaced_values_per_trial, logits_file=f'{m}/logits.npz', logits_row=S.logits_row, clean_ba_pooled_frac=S.clean_ba_pooled_frac,
            intervened_ba_pooled_frac=S.ablated_ba_pooled_frac, ba_loss_pooled_pp=S.ba_loss_pooled_pp, ba_loss_subject_mean_pp=S.ba_loss_subject_mean_pp,
            ba_loss_ci_low_pp=S.ba_loss_ci_low_pp, ba_loss_ci_high_pp=S.ba_loss_ci_high_pp, margin_drop_subject_mean_logit=S.margin_drop_subject_mean_logit,
            margin_drop_ci_low_logit=S.margin_drop_ci_low_logit, margin_drop_ci_high_logit=S.margin_drop_ci_high_logit, p_sign_flip=S.p_sign_flip, q_bh=S.q_bh,
            test_family_size=S.test_family_size, n_pred_changed=S.n_pred_changed, n_correct_to_wrong=S.n_correct_to_wrong, n_wrong_to_correct=S.n_wrong_to_correct)))
    frames.append(pd.DataFrame(dict(key='tracing/alpha' + T.alpha.map('{:g}'.format) + '/' + T.target_id, method='tracing', alpha=T.alpha, **{c: T[c] for c in ID_COLS},
        is_control=T.is_control, n_values_per_trial=T.n_restored_values_per_trial, logits_file='tracing/restored_logits.npz', logits_row=T.restored_row,
        clean_ba_pooled_frac=T.clean_ba_pooled_frac, corrupted_ba_pooled_frac=T.corrupted_ba_pooled_frac, intervened_ba_pooled_frac=T.restored_ba_pooled_frac,
        ba_recovery_pooled_pp=T.ba_recovery_pooled_pp, ba_recovery_subject_mean_pp=T.ba_recovery_subject_mean_pp, ba_recovery_ci_low_pp=T.ba_recovery_ci_low_pp,
        ba_recovery_ci_high_pp=T.ba_recovery_ci_high_pp, te_fixed_subject_mean_logit=T.te_fixed_subject_mean_logit, ie_fixed_subject_mean_logit=T.ie_fixed_subject_mean_logit,
        ie_fixed_ci_low_logit=T.ie_fixed_ci_low_logit, ie_fixed_ci_high_logit=T.ie_fixed_ci_high_logit, recovery_fixed_pct=T.recovery_fixed_pct,
        recovery_fixed_flag=T.recovery_fixed_flag, ie_dynamic_subject_mean_logit=T.ie_dynamic_subject_mean_logit, p_sign_flip=T.p_sign_flip, q_bh=T.q_bh,
        test_family_size=T.test_family_size, n_pred_changed=T.n_pred_changed, n_correct_to_wrong=T.n_correct_to_wrong, n_wrong_to_correct=T.n_wrong_to_correct)))
    ALL_CONDITIONS = pd.concat(frames, ignore_index=True)
    ALL_CONDITIONS.insert(ALL_CONDITIONS.columns.get_loc('intervened_ba_pooled_frac') + 1, 'intervened_kind',
                          ALL_CONDITIONS.method.map({'zero': 'ablated', 'mean': 'ablated', 'tracing': 'restored'}))
    write_csv(OUT / 'all_conditions.csv', ALL_CONDITIONS)
    original = pd.read_csv(STUDY_OUT / 'all_conditions.csv', nrows=0).columns.tolist()
    record_check('all_conditions_130_unique_keys_columns_of_the_completed_study', len(ALL_CONDITIONS) == 26 + 26 + 78 and ALL_CONDITIONS.key.is_unique
                 and ALL_CONDITIONS.columns.tolist() == original, n_rows=len(ALL_CONDITIONS))


def write_coverage():
    """coverage.csv: expected / completed / failed / missing per method, alpha and family, from the saved logits and tables. kind
    'target' rows count the 416 target conditions ('total' per method and alpha); the 13 tracing controls per alpha are 'control'."""
    global COVERAGE
    rows, fam = [], dict(zip(SUP_TABLE.target_id, SUP_TABLE.family))
    def add(method, alpha, family, kind, members, present, failed):
        rows.append(dict(method=method, alpha=alpha, family=family, kind=kind, expected=len(members), completed=len(present) - len(failed),
                         failed=len(failed), missing=len(members) - len(present), missing_or_failed_ids=';'.join(sorted(set(members) - set(present)) + failed)))
    def block(method, alpha, saved, listed, controls=()):
        present = lambda ids: [t for t in ids if t in saved and t in listed]
        failed = lambda ids: [t for t in present(ids) if not np.isfinite(saved[t]).all()]
        for family in dict.fromkeys(SUP_TABLE.family):
            members = [t for t in SUP_IDS if fam[t] == family]
            add(method, alpha, family, 'target', members, present(members), failed(members))
        add(method, alpha, 'total', 'target', SUP_IDS, present(SUP_IDS), failed(SUP_IDS))
        for family, members in controls:
            add(method, alpha, family, 'control', members, present(members), failed(members))
    for m in ('zero', 'mean'):
        with np.load(OUT / m / 'logits.npz') as f:
            block(m, '', dict(zip(f['target_ids'].tolist(), f['logits'])), set(pd.read_csv(OUT / m / 'summary.csv').target_id))
    summary = pd.read_csv(TRACE_DIR / 'summary.csv')
    with np.load(TRACE_DIR / 'restored_logits.npz') as f:
        restored, ids, alphas = f['logits'], f['target_ids'].tolist(), f['alphas'].tolist()
    for alpha in SEVERITIES.values():
        block('tracing', alpha, {t: restored[k] for k, (a, t) in enumerate(zip(alphas, ids)) if a == alpha}, set(summary[summary.alpha == alpha].target_id),
              [('control_embedding', ['EMB']), ('control_layer_state', [c for c in CONTROL_IDS if c != 'EMB'])])
    conditions = pd.read_csv(PATCH_OUT / 'conditions.csv')
    every, every_present, every_failed = [], [], []
    for f in PATCH_FAMILIES:
        L, pairs = load_logits(f), family_pairs(f)
        done = {f'{r.direction}/{r.target_id}' for r in conditions[conditions.family == f].itertuples() if r.status == 'complete'}
        col = {t: k for k, t in enumerate(L['target_ids'].tolist())}
        keys = [f'{d}/{t}' for d in family_directions(f) for t in SUP_IDS]
        real = {f'{d}/{t}': L['real'][col[t]][(pairs.direction == d).to_numpy()] for d in family_directions(f) for t in SUP_IDS if t in col}
        present = [k for k in keys if k in done and k in real]
        failed = [k for k in present if not np.isfinite(real[k]).all()]
        add('activation_patching', '', f, 'target', keys, present, failed)
        every, every_present, every_failed = every + keys, every_present + present, every_failed + failed
    add('activation_patching', '', 'total', 'target', every, every_present, every_failed)
    totals = pd.DataFrame(rows).query("family == 'total'")
    rows.append(dict(method='all', alpha='', family='total', kind='target', expected=int(totals.expected.sum()), completed=int(totals.completed.sum()),
                     failed=int(totals.failed.sum()), missing=int(totals.missing.sum()), missing_or_failed_ids=''))
    COVERAGE = pd.DataFrame(rows)
    write_csv(OUT / 'coverage.csv', COVERAGE)
    counts = {f'{r.method} {r.alpha}'.strip(): int(r.completed) for r in COVERAGE[COVERAGE.family == 'total'].itertuples()}
    ok = (COVERAGE.iloc[-1].completed == COVERAGE.iloc[-1].expected == sum(EXPECTED.values()) == 416 and (COVERAGE.failed == 0).all()
          and (COVERAGE.missing == 0).all())
    record_check('coverage_416_of_416_target_conditions_and_26_control_restorations_none_failed_or_missing', bool(ok), completed=counts)
    return COVERAGE


def write_supplement_readme():
    c = COVERAGE.set_index(['method', 'family'])
    done = lambda m, f='total': int(c.loc[(m, f), 'completed'].sum())
    lines = [
        '# LaBraM-Base head groups A / B: supplement to the four intervention methods (validation, seed 3407)', '',
        'Notebook `notebooks/labram/06_head_group_supplement.ipynb` (code: `head_groups.py`; independent check: `verify_head_groups.py`). A separate '
        'supplement to the completed LaBraM-Base studies (`final_three_methods/`, `activation_patching/`), whose files and q values are unchanged '
        '(SHA-256 of every file checked before and after).', '',
        "**Groups.** Fixed, arbitrary partitions of each block's 10 attention heads: group A = heads 1-5, group B = heads 6-10. They are not "
        "spatial or temporal heads and not functional counterparts of CBraMod's spatial and temporal head groups; they only match their size, "
        '100 attention features per token (LaBraM 5 heads × 20 dimensions, CBraMod 4 × 25). In the input of `attn.proj` (the concatenated head '
        'outputs Z_h) group A is features 0-99 and group B features 100-199. As in the completed studies, every intervention covers all 257 '
        'tokens, the class token included. All heads of a group are intervened on together in one forward pass; no group effect is a sum of '
        'single-head effects.', '',
        '| targets | heads | values per trial |', '|---|---:|---:|',
        '| `L01-HEADS-A` … `L12-HEADS-A`, `L01-HEADS-B` … `L12-HEADS-B` | 5 of one block | 25,700 |',
        '| `ALL-HEADS-A`, `ALL-HEADS-B` | 60: the group in all 12 blocks at once | 308,400 |', '',
        '| method | folder | target conditions | completed |', '|---|---|---:|---:|',
        f'| zero ablation | `zero/` | 26 | {done("zero")} |',
        f"| mean ablation (the completed study's training means) | `mean/` | 26 | {done('mean')} |",
        f"| causal tracing, α = 3 and 5 (the completed run's σ and noise draws) | `tracing/` | 52 + 26 control restorations | {done('tracing')} + "
        f"{int(c.loc[('tracing', 'control_embedding'), 'completed'].sum() + c.loc[('tracing', 'control_layer_state'), 'completed'].sum())} |",
        f"| activation patching, 12 directed class contrasts (the completed study's pairs and matched controls) | `activation_patching/` | "
        f"312 target-direction rows | {done('activation_patching')} |",
        f'| **total** | | **416** | **{done("all")}** |', '',
        "**Statistics.** The completed studies' metrics, subject bootstrap (10,000 resamples), exact sign-flip test and Benjamini-Hochberg "
        f'procedure, unchanged. The 26 targets form one separate exploratory test family (`test_family = {SUP_TEST_FAMILY}`): q values are '
        "computed within it, per method, per α (tracing) and per direction (patching). The completed studies' q values were not recomputed and "
        'are not adjusted for these additional tests. Exploratory validation results.', '',
        "**Files.** `targets.csv`, `coverage.csv`, `all_conditions.csv` (zero, mean and tracing conditions, with the completed study's columns), "
        '`run_config.json` (definitions, reused files and code with SHA-256, fingerprints, runtime), `checks.json`, `verification.txt`, and one '
        "folder per method with the completed study's tables and columns (see each folder's README). Local only, not in Git: raw logits "
        '(`*.npz`, `activation_patching/logits/`) and `chunks/`.', '']
    write_atomic(OUT / 'README.md', lambda p: p.write_text('\n'.join(lines)))


def finish_supplement():
    """Coverage, all_conditions.csv, README; the completed studies' files unchanged; the independent recomputation in a fresh process
    (verify_head_groups.py, writes verification.txt); the final run record."""
    write_all_conditions()
    write_coverage()
    after = files_sha256()
    changed = sorted(k for k in set(ORIGINAL_FILES) | set(after) if ORIGINAL_FILES.get(k) != after.get(k))
    record_check('completed_studies_every_file_unchanged_sha256', not changed and combined_sha256(after) == read_run_config()['supplement']['read_only_files']['combined_sha256'],
                 n_files=len(after), changed=changed[:20])
    record_check('weights_unchanged_and_no_hooks_left_at_the_end', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    write_supplement_readme()
    save_supplement_checks()
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, '-I', str(VERIFIER)], capture_output=True, text=True, timeout=3600, cwd=REPO_ROOT)
    verified = proc.returncode == 0
    record_check('independent_recomputation_fresh_process_agrees', verified, returncode=proc.returncode, seconds=time.perf_counter() - t0,
                 verdict=proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr[-800:])
    print('\n'.join(proc.stdout.strip().splitlines()[-40:]) or proc.stderr[-3000:])
    config, patch_config = read_run_config(), read_patch_config()
    sections = [config.get(m, {}) for m in ('zero', 'mean', 'tracing')]
    gpu = {m: round(config[m]['runtime_s'] / 60, 2) for m in ('zero', 'mean', 'tracing')} | {f'activation_patching_{k}': v for k, v in patch_config['final']['gpu_minutes'].items()}
    status = 'complete' if verified and all(c['passed'] for c in CHECKS) and all(s.get('status') == 'complete' for s in sections) \
        and patch_config['final']['status'] == 'complete' else 'incomplete'
    update_run_config('final', dict(status=status, target_conditions={f'{r.method} {r.alpha}'.strip(): int(r.completed) for r in COVERAGE[COVERAGE.family == 'total'].itertuples()},
                                    n_target_conditions=int(COVERAGE.iloc[-1].completed), control_restorations=int(COVERAGE[COVERAGE.kind == 'control'].completed.sum()),
                                    all_checks_passed=all(c['passed'] for c in CHECKS), n_checks=len(CHECKS), verification='verification.txt',
                                    verification_passed=verified, cells=CELLS, helper_sha256=sha256_file(Path(inspect.getsourcefile(finish_supplement))),
                                    gpu_minutes=gpu, gpu_minutes_total=round(sum(gpu.values()), 2), peak_vram_mib_this_run=round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                    if DEVICE.startswith('cuda') else None, peak_ram_mib_this_run=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                                    notebook_seconds_this_run=round(time.perf_counter() - NOTEBOOK_T0, 1), finished_utc=now_utc(), test_split='never read'))
    save_supplement_checks()
    print(f'supplement {status}: {int(COVERAGE.iloc[-1].completed)} of 416 target conditions; {len(CHECKS)} checks, all passed: '
          f'{all(c["passed"] for c in CHECKS)}; independent recomputation: {"passed" if verified else "FAILED"}; GPU {round(sum(gpu.values()), 1)} min')
