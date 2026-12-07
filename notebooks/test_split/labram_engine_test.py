"""Test-split adapter of labram_engine.py (LaBraM-Base; test notebooks 02-06). Run with `%run -i` right after the engine and
test_split.py. Data: the 1803 trials of the 20 held-out test subjects, the same trials, order and manifest as the CBraMod test
study (which runs first). The checkpoint, training means, sigma, targets, interventions and statistics are those of the
validation study. LaBraM-Base was never evaluated on the test split before this run."""

VALIDATION_OUT = OUT                                     # the completed validation study: only read, never written
OUT = (LABRAM_PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / TEST_SPLIT).resolve()
VALIDATION_CBRAMOD_STUDY = CBRAMOD_STUDY
CBRAMOD_STUDY = PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / TEST_SPLIT                 # read only: test manifest
assert OUT != VALIDATION_OUT and not OUT.is_relative_to(VALIDATION_OUT) and OUT.name == 'test'
EXPECTED_TEST_COUNTS = dict(train_trials=6300, test_trials=1803, test_subjects=20)
P_NOTE = ('held-out test (the validation study repeated with the same tests; nothing chosen on test data): exact two-sided paired '
          'sign-flip test over subjects (assumes subject effects are symmetric about 0 under H0); BH within the test family; '
          'non-significance is not evidence of no effect')
noted('paths', f'outputs in {rel(OUT)}; the validation study {rel(VALIDATION_OUT)} is only read; trial manifest from the CBraMod test study')


def load_data():
    """All 1803 test trials in the official order (LMDB keys['test']) and the 6300 training keys; the trial manifest is built
    from the LMDB keys and must equal the CBraMod test study's, with the same data hashes."""
    global EVAL, X_VAL, TRAIN_KEYS, N, Y, SUBJ, SUBJECTS, SUBJ_MASKS, ELIGIBLE_MASK, PILOT_SUBJECTS, PILOT_POS, DATA_HASHES
    with lmdb_txn() as txn:
        keys = pickle.loads(txn.get(b'__keys__'))
        test_keys, train_keys, val_keys = keys['test'], keys['train'], keys['val']
        X_VAL, y_test = load_trials(test_keys, txn)          # the engine's name for the evaluated trials; here: the test trials
    del keys
    TRAIN_KEYS = train_keys
    EVAL = pd.DataFrame(dict(trial_id=test_keys, subject_id=[k[:4] for k in test_keys], run=[int(k[5:7]) for k in test_keys],
                             trial_index=[int(k.split('-')[1]) for k in test_keys], split='test', label_id=y_test.numpy(),
                             label_name=[CLASS_NAMES[c] for c in y_test.numpy()]))
    N, Y, SUBJ = len(EVAL), EVAL.label_id.to_numpy(), EVAL.subject_id.to_numpy()
    SUBJECTS = sorted(set(SUBJ))
    SUBJ_MASKS = [SUBJ == s for s in SUBJECTS]
    ELIGIBLE_MASK = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(N_CLASSES)) for s in SUBJECTS])   # the CBraMod study's rule
    PILOT_SUBJECTS = SUBJECTS[:PILOT_N_SUBJECTS]
    PILOT_POS = np.flatnonzero(np.isin(SUBJ, PILOT_SUBJECTS))
    DATA_HASHES = dict(test_trial_ids_sha256=sha256_text('\n'.join(test_keys)), test_data_sha256=hashlib.sha256(X_VAL.numpy().tobytes()).hexdigest(),
                       train_trial_ids_sha256=sha256_text('\n'.join(TRAIN_KEYS)))
    cbramod = pd.read_csv(CBRAMOD_STUDY / 'baseline' / 'trial_manifest.csv').drop(columns='row')
    recorded = json.loads((CBRAMOD_STUDY / 'run_config.json').read_text())['shared']
    same_manifest = list(cbramod.columns) == list(EVAL.columns) and cbramod.astype(str).values.tolist() == EVAL.astype(str).values.tolist()
    same_hashes = all(recorded[k] == v for k, v in DATA_HASHES.items()) and DATA_HASHES['train_trial_ids_sha256'] == EXPECTED_DATA_HASHES['train_trial_ids_sha256']
    record_check('test_ids_labels_data_and_manifest_identical_to_the_cbramod_test_study', same_manifest and same_hashes,
                 manifest_identical=same_manifest, hashes_identical=same_hashes, **DATA_HASHES)
    counts = dict(train_trials=len(TRAIN_KEYS), test_trials=N, test_subjects=len(SUBJECTS))
    record_check('split_sizes_6300_1803_20_no_overlap_with_training_or_validation',
                 counts == EXPECTED_TEST_COUNTS and not set(TRAIN_KEYS) & set(test_keys) and not set(val_keys) & set(test_keys) and ELIGIBLE_MASK.all(),
                 **counts, eligible_subjects=int(ELIGIBLE_MASK.sum()))
    assert tuple(X_VAL.shape) == (N, 64, 4, 200) and X_VAL.dtype == torch.float32
    print(f'test: {N} trials (all, including ones the model gets wrong), {len(SUBJECTS)} subjects {SUBJECTS[0]}-{SUBJECTS[-1]}; '
          f'input [B, 64, 4, 200]; class counts {dict(zip(CLASS_NAMES, np.bincount(Y).tolist()))}; training keys {len(TRAIN_KEYS)}; '
          f'pilot subjects {PILOT_SUBJECTS} ({len(PILOT_POS)} trials)')


replaced('load_data', 'reads the test keys; the manifest and data hashes must equal the CBraMod test study\'s (validation: the CBraMod '
                      'validation study and its recorded hashes)')

retarget('clean_baseline', [
    ("""    ft = pd.read_csv(SEED_DIR / 'val_logits.csv')
    ft_logits = ft[LOGIT_COLS].to_numpy(np.float64).astype(np.float32)       # exact float32 round trip of the CSV
""", ''),
    ("""    record_check('clean_baseline_matches_notebook01_validation_logits',
                 ft.trial_id.tolist() == EVAL.trial_id.tolist() and np.array_equal(pred, ft.pred_id.to_numpy())
                 and close(torch.from_numpy(CLEAN), torch.from_numpy(ft_logits)),
                 max_abs_err=float(np.abs(CLEAN - ft_logits).max()), bitwise=bool(np.array_equal(CLEAN, ft_logits)),
                 note='notebook 01 ran on the Explorer V100 (batch 64); here the local GPU (batch 32)')
    record_check('clean_validation_ba_f1_kappa_reproduce', all(f'{scores[k]:.5f}' == v for k, v in EXPECTED_CLEAN_VALIDATION.items()),
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, expected=EXPECTED_CLEAN_VALIDATION)
""", """    record_check('clean_test_logits_finite_first_evaluation_of_labram_on_test', bool(np.isfinite(CLEAN).all()) and CLEAN.shape == (N, N_CLASSES),
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, note='LaBraM-Base was never evaluated on the test split before (no reference)')
"""),
    ("            split='val', n_trials=N,", "            split='test', n_trials=N,")],
    'the fine-tuning notebook evaluated validation only, so the clean test logits have no external reference; saving and the '
    'bit-identity check of the saved baseline are unchanged')

retarget('check_batches', [("""    return {'val_first_16': np.arange(16), 'val_S088_last_7': np.flatnonzero(SUBJ == 'S088')[-7:]}""",
                            """    return {'test_first_16': np.arange(16), 'test_S108_last_7': np.flatnonzero(SUBJ == 'S108')[-7:]}""")],
         'same rule on the test split: the first 16 trials and the last 7 trials of the second-to-last subject (validation: S088)')
retarget('ablation_checks', [("""        pos = check_batches()['val_first_16']""", """        pos = check_batches()['test_first_16']""")],
         'name of the test check batch')
retarget('shared_config', [
    ("split='val',", "split='test',"),
    ("n_val_trials=N,\n        n_val_subjects=len(SUBJECTS),", "n_test_trials=N,\n        n_test_subjects=len(SUBJECTS),"),
    ("test_split='never read'", "validation_split='not read (the completed validation study is compared afterwards)'")],
    'split label and counts of the test run')
retarget('ablation_run_key', [("split='val'", "split='test'")], 'split label of the run fingerprint')
retarget('save_checks', [("split='val'", "split='test'")], 'split label of checks.json')
retarget('ablation_readme', [
    ("seed 3407, validation: {N} trials", "seed 3407, held-out test: {N} trials"),
    ("'BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Exploratory validation results.'",
     "'BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Held-out test run of the validation study (same targets, '\n"
     "             'settings and tests; validation results in the validation folder).'")],
    'README text of the test run')


def check_reuse():
    """The engine's check, with one addition: functions taken from the CBraMod study that this adapter edits (split labels, the
    test check batches) receive the identical recorded edits on the CBraMod side too (as the CBraMod test adapter applies them)
    before the comparison. Every other function must equal the CBraMod study's code exactly, as before."""
    edits = {a['function']: [(e['old'], e['new']) for e in a['edits']] for a in ADAPTATIONS if a['kind'] == 'edited'}
    differing, reused, edited = [], set(), []
    for source, names in REUSED.items():
        path = STUDY_CODE[source]
        text = (path.read_text() if path.suffix == '.py' else
                '\n'.join(''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code'))
        text = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith(('%', '!')))
        lines, nodes = text.splitlines(), {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
        for name in names:
            reused.add(name)
            theirs = None
            if name in nodes:
                node = nodes[name]
                src = '\n'.join(lines[min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1:node.end_lineno]) + '\n'
                for old, new in edits.get(name, []):
                    assert src.count(old) == 1, f'{name}: the recorded test edit does not apply to the CBraMod source'
                    src = src.replace(old, new)
                edited += [name] if name in edits else []
                theirs = without_docstring(ast.parse(textwrap.dedent(src)).body[0])
            mine = without_docstring(ast.parse(textwrap.dedent(inspect.getsource(globals()[name]))).body[0])
            if mine != theirs:
                differing.append(f'{source}:{name}')
    engine = REPO_ROOT / 'notebooks' / 'labram' / 'labram_engine.py'
    adapted = [n for n in code_functions(engine) if n not in reused]
    record_check('reused_functions_identical_to_the_cbramod_study', not differing, n_functions=len(reused),
                 by_source={s: len(v) for s, v in REUSED.items()}, differing=differing, adapted_or_new=adapted,
                 identical_after_the_same_recorded_test_edits=sorted(edited), source_sha256={s: sha256_file(p) for s, p in STUDY_CODE.items()})


replaced('check_reuse', 'functions shared with the CBraMod engine that both test adapters edit identically are compared after applying the '
                        'same recorded edits to the CBraMod source; every other function must still be identical')
CODE_FILES = [REPO_ROOT / 'notebooks' / 'labram' / 'labram_engine.py', REPO_ROOT / 'notebooks' / 'labram' / 'labram_model.py']
print(f'TEST SPLIT: outputs -> {rel(OUT)}; validation study (read only) {rel(VALIDATION_OUT)}; '
      f'{sum(a["kind"] != "note" for a in ADAPTATIONS)} engine steps adapted, interventions and statistics unchanged')
