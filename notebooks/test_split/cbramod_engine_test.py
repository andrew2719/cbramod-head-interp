"""Test-split adapter of final_engine.py (CBraMod; test notebooks 01-04). Run with `%run -i` right after the engine and
test_split.py. Data: the 1803 trials of the 20 held-out test subjects (LMDB keys['test'], official order). The checkpoint,
training means, sigma, targets, interventions and statistics are those of the validation study."""

VALIDATION_OUT = OUT                                     # the completed validation study: only read, never written
OUT = (PROJECT / 'results' / 'final_three_methods' / f'seed_{SEED}' / TEST_SPLIT).resolve()
assert OUT != VALIDATION_OUT and not OUT.is_relative_to(VALIDATION_OUT) and OUT.name == 'test'
EXPECTED_TEST_COUNTS = dict(train_trials=6300, test_trials=1803, test_subjects=20)
# The fine-tuning run's own test evaluation of this checkpoint (train.log: 'Test Evaluation' and its confusion matrix)
EXPECTED_CLEAN_TEST = dict(ba='0.63069', f1='0.63085', kappa='0.50751')
EXPECTED_TEST_CONFUSION = [[310, 25, 72, 44], [33, 305, 63, 48], [52, 75, 258, 65], [43, 67, 79, 264]]
P_NOTE = ('held-out test (the validation study repeated with the same tests; nothing chosen on test data): exact two-sided paired '
          'sign-flip test over subjects (assumes subject effects are symmetric about 0 under H0); BH within the test family; '
          'non-significance is not evidence of no effect')
noted('paths', f'outputs in {rel(OUT)}; the validation study {rel(VALIDATION_OUT)} is only read')


def load_data():
    """All 1803 test trials in the official order (LMDB keys['test'], identical to the test rows of notebook 04's
    manifest_all_splits.csv) and the 6300 training keys (training means and sigma only)."""
    global EVAL, X_VAL, TRAIN_KEYS, N, Y, SUBJ, SUBJECTS, SUBJ_MASKS, ELIGIBLE_MASK, PILOT_SUBJECTS, PILOT_POS, DATA_HASHES
    everything = pd.read_csv(ARCHIVE / 'head_ablation' / f'seed_{SEED}' / 'manifest_all_splits.csv')
    EVAL = everything[everything.split == 'test'].reset_index(drop=True)
    with lmdb_txn() as txn:
        keys = pickle.loads(txn.get(b'__keys__'))
        test_keys, train_keys, val_keys = keys['test'], keys['train'], keys['val']
        X_VAL, y_test = load_trials(test_keys, txn)          # the engine's name for the evaluated trials; here: the test trials
    del keys
    TRAIN_KEYS = train_keys
    N, Y, SUBJ = len(EVAL), EVAL.label_id.to_numpy(), EVAL.subject_id.to_numpy()
    SUBJECTS = sorted(set(SUBJ))
    SUBJ_MASKS = [SUBJ == s for s in SUBJECTS]
    ELIGIBLE_MASK = np.array([all(((SUBJ == s) & (Y == c)).any() for c in range(N_CLASSES)) for s in SUBJECTS])   # notebook 04 rule
    PILOT_SUBJECTS = SUBJECTS[:PILOT_N_SUBJECTS]
    PILOT_POS = np.flatnonzero(np.isin(SUBJ, PILOT_SUBJECTS))
    DATA_HASHES = dict(test_trial_ids_sha256=sha256_text('\n'.join(test_keys)), test_data_sha256=hashlib.sha256(X_VAL.numpy().tobytes()).hexdigest(),
                       train_trial_ids_sha256=sha256_text('\n'.join(TRAIN_KEYS)))
    means04 = json.loads((OLD['nb04_means'] / 'head_means.json').read_text())
    record_check('test_ids_and_labels_match_notebook04_manifest_all_splits_training_keys_as_the_means',
                 test_keys == EVAL.trial_id.tolist() and np.array_equal(y_test.numpy(), Y) and (EVAL.split == 'test').all()
                 and DATA_HASHES['train_trial_ids_sha256'] == means04['trial_ids_sha256'], **DATA_HASHES)
    counts = dict(train_trials=len(TRAIN_KEYS), test_trials=N, test_subjects=len(SUBJECTS))
    record_check('split_sizes_6300_1803_20_no_overlap_with_training_or_validation',
                 counts == EXPECTED_TEST_COUNTS and not set(TRAIN_KEYS) & set(test_keys) and not set(val_keys) & set(test_keys) and ELIGIBLE_MASK.all(),
                 **counts, eligible_subjects=int(ELIGIBLE_MASK.sum()))
    assert tuple(X_VAL.shape) == (N, 64, 4, 200) and X_VAL.dtype == torch.float32
    print(f'test: {N} trials (all, including ones the model gets wrong), {len(SUBJECTS)} subjects {SUBJECTS[0]}-{SUBJECTS[-1]}; '
          f'input [B, 64, 4, 200]; class counts {dict(zip(CLASS_NAMES, np.bincount(Y).tolist()))}; training keys {len(TRAIN_KEYS)}; '
          f'pilot subjects {PILOT_SUBJECTS} ({len(PILOT_POS)} trials)')


replaced('load_data', 'reads the test keys and the test rows of notebook 04 manifest_all_splits.csv (validation: notebook 04 validation manifest)')

retarget('clean_baseline', [
    ("""    old04 = pd.read_csv(OLD['nb04'] / 'trial_logits' / 'intact.csv.gz')
    old04_logits = old04[LOGIT_COLS].to_numpy(np.float64).astype(np.float32)       # exact float32 round trip of the CSV
    with np.load(OLD['nb07'] / 'logits.npz') as f:
        old07_logits = f['intact']
""", ''),
    ("""    record_check('clean_baseline_matches_archived_runs',
                 old04.trial_id.tolist() == EVAL.trial_id.tolist() and np.array_equal(pred, old04.pred_id.to_numpy())
                 and close(torch.from_numpy(CLEAN), torch.from_numpy(old04_logits)) and close(torch.from_numpy(CLEAN), torch.from_numpy(old07_logits)),
                 max_abs_err_vs_04=float(np.abs(CLEAN - old04_logits).max()), bitwise_vs_04_batch64=bool(np.array_equal(CLEAN, old04_logits)),
                 bitwise_vs_07_batch32=bool(np.array_equal(CLEAN, old07_logits)))
    record_check('clean_validation_ba_f1_kappa_reproduce', all(f'{scores[k]:.5f}' == v for k, v in EXPECTED_CLEAN_VALIDATION.items()),
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, expected=EXPECTED_CLEAN_VALIDATION)
""", """    cm = confusion_matrix(Y, pred, labels=range(N_CLASSES)).tolist()
    record_check('clean_test_ba_f1_kappa_and_confusion_reproduce_the_finetuning_runs_test_evaluation',
                 all(f'{scores[k]:.5f}' == v for k, v in EXPECTED_CLEAN_TEST.items()) and cm == EXPECTED_TEST_CONFUSION,
                 ours={k: f'{v:.5f}' for k, v in scores.items()}, expected=EXPECTED_CLEAN_TEST, confusion=cm,
                 source='train.log of the fine-tuning run (Test Evaluation, epoch-32 checkpoint)')
"""),
    ("            split='val', n_trials=N,", "            split='test', n_trials=N,")],
    'no archived test run exists: the clean test logits must instead reproduce the fine-tuning run\'s own test evaluation '
    '(BA, F1, kappa and confusion matrix in train.log); saving and the bit-identity check of the saved baseline are unchanged')

retarget('check_batches', [("""    return {'val_first_16': np.arange(16), 'val_S088_last_7': np.flatnonzero(SUBJ == 'S088')[-7:]}""",
                            """    return {'test_first_16': np.arange(16), 'test_S108_last_7': np.flatnonzero(SUBJ == 'S108')[-7:]}""")],
         'same rule on the test split: the first 16 trials and the last 7 trials of the second-to-last subject (validation: S088)')

retarget('ablation_checks', [
    ("""        pos = check_batches()['val_first_16']""", """        pos = check_batches()['test_first_16']"""),
    ("""    with np.load(OLD['nb07'] / 'logits.npz') as f:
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
""", ''),
    ("""    summarize(ref_rows, f'archived_reference_conditions_reproduce_{method}', tolerance=tol)
""", ''),
    ("""f'{max(r["logit_max_abs_err"] for r in attn_rows):.1e}, references {max(r["max_abs_err"] for r in ref_rows):.1e}, '""",
     """f'{max(r["logit_max_abs_err"] for r in attn_rows):.1e}, '""")],
    'archived reference logits exist for validation trials only (notebooks 04, 05, 07); every other pre-sweep check is unchanged')

retarget('shared_config', [
    ("split='val',", "split='test',"),
    ("n_val_trials=N,\n        n_val_subjects=len(SUBJECTS),", "n_test_trials=N,\n        n_test_subjects=len(SUBJECTS),"),
    ("test_split='never read'", "validation_split='not read (the completed validation study is compared afterwards)'")],
    'split label and counts of the test run')
retarget('ablation_run_key', [("split='val'", "split='test'")], 'split label of the run fingerprint')
retarget('save_checks', [("split='val'", "split='test'")], 'split label of checks.json')
retarget('ablation_readme', [
    ("seed 3407, validation: {N} trials", "seed 3407, held-out test: {N} trials"),
    ("""'`archived_comparison.csv` (notebooks 04/05/07), `pilot.csv`""", """'`pilot.csv`"""),
    ("'BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Exploratory validation results.'",
     "'BA loss; `q_bh`: Benjamini-Hochberg within `test_family`. Held-out test run of the validation study (same targets, '\n"
     "             'settings and tests; validation results in the validation folder).'")],
    'README text of the test run')
noted('compare_archived', 'not run: notebooks 04, 05 and 07 were run on validation only (no archived test run)')
CODE_FILES = [REPO_ROOT / 'notebooks' / 'final_reproduction' / 'final_engine.py']     # + the validation notebook (derivation record)
print(f'TEST SPLIT: outputs -> {rel(OUT)}; validation study (read only) {rel(VALIDATION_OUT)}; '
      f'{sum(a["kind"] != "note" for a in ADAPTATIONS)} engine steps adapted, interventions and statistics unchanged')
