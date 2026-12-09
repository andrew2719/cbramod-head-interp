"""Test-split adapter of head_groups.py (LaBraM-Base head-group supplement; test notebook labram/06). Run with `%run -i` right after
head_groups.py. The completed TEST studies are read (three methods: targets, baseline, training means, sigma and noise draws;
activation patching: the test pair manifest and control donors) and checked unchanged; outputs go to head_group_supplement/
seed_3407/test. The cells of notebooks 04 and 05 that the supplement executes (run_cell) are taken from their TEST versions
(notebooks/test_split/labram/), so the run fingerprints carry the test split; groups, targets, methods and statistics are unchanged."""

VALIDATION_SUP_OUT = SUP_OUT
PATCH_STUDY = LABRAM_PROJECT / 'results' / 'activation_patching' / f'seed_{SEED}' / TEST_SPLIT                           # read only
SUP_OUT = (LABRAM_PROJECT / 'results' / 'head_group_supplement' / f'seed_{SEED}' / TEST_SPLIT).resolve()
READ_ONLY = [STUDY_OUT, PATCH_STUDY, SEED_DIR] + [PROJECT / 'results' / s / f'seed_{SEED}' / TEST_SPLIT for s in ('final_three_methods', 'activation_patching')]
NB04, NB05 = (REPO_ROOT / 'notebooks' / 'test_split' / 'labram' / n for n in ('04_causal_tracing_test.ipynb', '05_activation_patching_test.ipynb'))
assert STUDY_OUT == OUT and STUDY_OUT.name == 'test' and SUP_OUT.name == 'test' and NB04.is_file() and NB05.is_file()
assert all(not SUP_OUT.is_relative_to(p) and not p.is_relative_to(SUP_OUT) for p in READ_ONLY)
noted('paths', f'outputs in {rel(SUP_OUT)}; the completed test studies are read only: {", ".join(rel(p) for p in READ_ONLY)}; '
               f'notebook cells from {rel(NB04)} and {rel(NB05)}')

retarget('save_supplement_checks', [("split='val'", "split='test'")], 'split label of checks.json')
retarget('register_supplement', [("split='val', test_split='never read'", "split='test', validation_split='not read (compared afterwards)'")],
         'split label of the supplement record')
retarget('group_tracing_checks', [("    pos = check_batches()['val_first_16']", "    pos = check_batches()['test_first_16']")], 'name of the test check batch')
retarget('write_method_readme', [
    ("LaBraM-Base head groups A / B (validation, seed 3407)", "LaBraM-Base head groups A / B (held-out test, seed 3407)"),
    ("study's q values are unchanged. Exploratory validation results.", "study's q values are unchanged. Held-out test run of the validation supplement.")],
    'README text of the test run')
retarget('write_supplement_readme', [
    ('supplement to the four intervention methods (validation, seed 3407)', 'supplement to the four intervention methods (held-out test, seed 3407)'),
    ("'Notebook `notebooks/labram/06_head_group_supplement.ipynb` (code: `head_groups.py`;",
     "'Notebook `notebooks/test_split/labram/06_head_group_supplement_test.ipynb` (code: `head_groups.py` + `test_split/head_groups_test.py`;"),
    ("'are not adjusted for these additional tests. Exploratory validation results.', '',",
     "'are not adjusted for these additional tests. Held-out test run of the validation supplement (same groups, targets and settings).', '',")],
    'README text of the test run')
retarget('finish_supplement', [
    ("proc = subprocess.run([sys.executable, '-I', str(VERIFIER)],", "proc = subprocess.run([sys.executable, '-I', str(VERIFIER), '--split', 'test'],"),
    ("helper_sha256=sha256_file(Path(inspect.getsourcefile(finish_supplement)))", "helper_sha256=sha256_file(REPO_ROOT / 'notebooks' / 'labram' / 'head_groups.py')"),
    ("finished_utc=now_utc(), test_split='never read'))", "finished_utc=now_utc(), validation_split='not read (compared afterwards)'))")],
    'the independent check runs on the test folders (--split test); split label; the helper hash names head_groups.py directly')
retarget('finish_patching', [
    ("helper_sha256=sha256_file(Path(inspect.getsourcefile(finish_patching)))", "helper_sha256=sha256_file(REPO_ROOT / 'notebooks' / 'labram' / 'head_groups.py')"),
    ("finished_utc=now_utc(), test_split='never read'))", "finished_utc=now_utc(), validation_split='not read (compared afterwards)'))")],
    'split label of the patching record; the helper hash names head_groups.py directly')
CODE_FILES = CODE_FILES + [REPO_ROOT / 'notebooks' / 'labram' / 'head_groups.py']
print(f'TEST SPLIT (supplement): outputs -> {rel(SUP_OUT)}; completed test studies read only; notebook cells from the test notebooks 04 and 05')
