"""Test-split adapter of patching_common.py (activation patching; test notebooks cbramod/04 and labram/05). Run with `%run -i`
right after patching_common.py. Reads both models' completed test baselines (zero-ablation test notebooks) and writes to
activation_patching/seed_3407/test. The pair rules, targets, sweeps and statistics are unchanged; the pairs are rebuilt on the
test trials with those rules; the detailed head experiments use the heads selected on validation."""

VALIDATION_PATCH_DIRS = PATCH_DIRS                       # the completed validation studies: only read
STUDY_DIRS = {k: v / 'results' / 'final_three_methods' / f'seed_{SEED}' / TEST_SPLIT for k, v in MODEL_ROOTS.items()}   # read only
PATCH_DIRS = {k: v / 'results' / 'activation_patching' / f'seed_{SEED}' / TEST_SPLIT for k, v in MODEL_ROOTS.items()}
PATCH_OUT = PATCH_DIRS[MODEL_KEY]
COMPARISON_DIR = PATCH_DIRS['labram'] / 'comparison'
assert PATCH_OUT.name == 'test' and STUDY_DIRS[MODEL_KEY].name == 'test' and OUT != PATCH_OUT and not PATCH_OUT.is_relative_to(OUT)
assert OUT == STUDY_DIRS[MODEL_KEY] or OUT.parent.parent.name == 'head_group_supplement'      # patching notebooks / the supplement
VALIDATION_SELECTED_HEADS = {'cbramod': ['L01-T-H03', 'L04-T-H04', 'L10-T-H03'], 'labram': ['L05-H10', 'L05-H03', 'L06-H06']}
TEST_NOTES = {'exploratory: heads selected on this validation data': 'held-out test: heads selected on validation, before the test run',
              'exploratory (validation), exact sign-flip over subjects, BH per model x direction x family':
              'held-out test (validation study repeated), exact sign-flip over subjects, BH per model x direction x family'}
LIMITATIONS = [x.replace('not the whole validation set.', 'not the whole test set.') for x in LIMITATIONS[:-1]] + [
    'Held-out test run of the validation study: same pair rules, targets and statistics; the selected heads were chosen on '
    'validation. Each subject contributes to one split only; the test subjects were never used for any choice.']
noted('paths', f'pairs and outputs in {rel(PATCH_OUT)}; validation patching study {rel(VALIDATION_PATCH_DIRS[MODEL_KEY])} only read')


def check_plan_hashes():
    """The test trial IDs and data are those recorded by both completed test studies (the plan prints validation hashes)."""
    recorded = {k: json.loads((STUDY_DIRS[k] / 'run_config.json').read_text())['shared'] for k in STUDY_DIRS}
    ok = all(r['split'] == 'test' and r['test_trial_ids_sha256'] == DATA_HASHES['test_trial_ids_sha256']
             and r['test_data_sha256'] == DATA_HASHES['test_data_sha256'] for r in recorded.values())
    record_check('test_ids_and_data_identical_in_both_completed_test_studies', ok, **DATA_HASHES)


replaced('check_plan_hashes', 'the plan prints the validation hashes; on test, both completed test studies must record the same test IDs and data')


def validation_selected_heads():
    """The three heads selected on validation (rank order of the validation ranking), read from the validation study."""
    folder = VALIDATION_PATCH_DIRS[MODEL_KEY]
    ranking = pd.read_csv(folder / 'selected_heads' / 'ranking.csv')
    heads = ranking[ranking.selected].sort_values('rank').target_id.tolist()
    recorded = json.loads((folder / 'run_config.json').read_text())['final']['selected_heads']
    record_check('selected_heads_are_the_validation_selection', heads == recorded == VALIDATION_SELECTED_HEADS[MODEL_KEY],
                 heads=heads, source=rel(folder / 'selected_heads' / 'ranking.csv'))
    return heads


noted('validation_selected_heads', 'the detailed head experiments use the validation-selected heads; the ranking on test is saved for information only')

retarget('load_both_clean', [("for k in ('val_trial_ids_sha256', 'val_data_sha256')", "for k in ('test_trial_ids_sha256', 'test_data_sha256')")],
         'names of the test data hashes')
retarget('save_patch_checks', [("split='val'", "split='test'")], 'split label of checks.json')
retarget('write_family', [("    folder = PATCH_OUT / family\n",
                           "    folder = PATCH_OUT / family\n    summary = summary.assign(test_note=summary.test_note.replace(TEST_NOTES))\n")],
         'the test_note text of the saved summaries (the statistics are unchanged; summarize_family is not edited)')
retarget('write_readme', [
    ("{MODEL_NAMES[MODEL_KEY]} (validation, seed 3407)", "{MODEL_NAMES[MODEL_KEY]} (held-out test, seed 3407)"),
    ("Notebook: `{'notebooks/final_reproduction/04_activation_patching.ipynb' if MODEL_KEY == 'cbramod' else 'notebooks/labram/05_activation_patching.ipynb'}`;",
     "Notebook: `notebooks/test_split/{'cbramod/04_activation_patching_test.ipynb' if MODEL_KEY == 'cbramod' else 'labram/05_activation_patching_test.ipynb'}`;"),
    ("controls (not tested); selected-head p / q are exploratory (heads chosen on the same data).",
     "controls (not tested); the selected heads were chosen on validation (`selected_heads/ranking.csv`: `selected` = the heads used,\n"
     "`test_top3` = the top 3 of the test ranking, information only).")],
    'README text of the test run')
retarget('finish', [("test_split='never read')", "validation_split='not read (compared afterwards)')"),
                    ("helper_sha256=sha256_file(Path(inspect.getsourcefile(finish)))",
                     "helper_sha256=sha256_file(REPO_ROOT / 'notebooks' / 'final_reproduction' / 'patching_common.py')")],
         'split label of the run record; the helper hash names patching_common.py directly (the edited function has no source file)')
CODE_FILES = CODE_FILES + [REPO_ROOT / 'notebooks' / 'final_reproduction' / 'patching_common.py']
print(f'TEST SPLIT (patching): outputs -> {rel(PATCH_OUT)}; baselines from {", ".join(rel(p) for p in STUDY_DIRS.values())}')
