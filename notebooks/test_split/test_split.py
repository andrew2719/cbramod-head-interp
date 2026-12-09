"""Held-out test run of the final experimental suite: helpers shared by the test adapters (run with `%run -i`).

The validation notebooks, engines and helper modules are reused unchanged. Each test notebook is derived from its validation
notebook by derive_test_notebooks.py. After the engine is loaded, the notebook runs one adapter:
  cbramod_engine_test.py  for final_engine.py      (CBraMod 01-04)
  labram_engine_test.py   for labram_engine.py     (LaBraM 02-06)
  patching_test.py        for patching_common.py   (activation patching, both models)
  head_groups_test.py     for head_groups.py       (LaBraM head-group supplement)
An adapter only
  * points inputs and outputs at the test folders (.../seed_3407/test), and
  * replaces the steps tied to the validation split: data loading, archived-run comparisons and the validation-only
    calibration. Wherever possible this is an exact source edit of the engine's own function (`retarget`: every edit must
    match exactly once and is recorded in test_adaptations.json).
Intervention, metric and statistics functions are never edited (PROTECTED). Every run fingerprint therefore records the
same intervention-code hash as the validation run.
"""
import inspect
import linecache
import subprocess
import textwrap

assert os.environ.get('STUDY_CONFIRM_TEST') == '1', (
    'Held-out test run: set STUDY_CONFIRM_TEST=1 (notebooks/test_split/README.md). The validation notebooks are unchanged.')
TEST_SPLIT = 'test'                   # folder name of every test output: .../seed_3407/test
VALIDATION_REFERENCE = 'main'         # branch holding the completed validation study's code, notebooks and results

# Functions that compute interventions, metrics or statistics. They are never edited here; a retarget() of one of them fails.
PROTECTED = {
    # interventions and forward passes (ABLATION_ENGINE, TRACE_ENGINE, INTERVENTION_CODE of the engines and patching_common.py)
    'attention_heads', 'merge_heads', 'canonical', 'heads_view', 'intervene', 'capture_heads', 'group_heads', 'group_intervention',
    'ffn_replacement', 'layer_io', 'ablation', 'ablation_ok', 'run_target', 'predict', 'branch_change', 'noise_seed', 'make_noise',
    'perturbation', 'corrupt_embedding', 'site_module', 'capture_activations', 'replace_output', 'restoration', 'restoration_ok',
    'trace_batch', 'capture_all', 'state_index', 'head_value', 'head_patch_ok', 'state_patch', 'state_patch_ok', 'patch_context',
    'patch_ok', 'patch_batch', 'encoder_input', 'plain_group_hooks', 'plain_value',
    # metrics and statistics
    'true_class_margin', 'evaluate', 'bootstrap_ci', 'sign_flip_test', 'bh_qvalues', 'change_metrics', 'subject_means',
    'subject_vectors', 'family_tests', 'ablation_metrics', 'nonadditivity', 'paired_contrasts', 'contrast_row', 'margins',
    'fixed_competitor', 'log_true_prob', 'subject_mean', 'set_metrics', 'weights_by_subject', 'boot_weights', 'pair_metrics',
    'subject_parts', 'stat_parts', 'ratio', 'direction_block', 'flip_columns', 'ci_columns', 'summarize_family', 'model_point_boot',
    'compare_family', 'comparison_rows', 'embedding_moments', 'corruption_pass', 'site_magnitudes'}
ADAPTATIONS = []                      # every replaced or added step of this notebook -> test_adaptations.json


def retarget(name, edits, why):
    """Redefine the function `name` of this namespace from its own source with exact text edits [(old, new), ...]. Each `old`
    must occur exactly once. The edited source is compiled under a recognisable file name and recorded."""
    assert name not in PROTECTED, f'{name} computes interventions, metrics or statistics: it is never edited for the test run'
    fn = globals()[name]
    src = textwrap.dedent(inspect.getsource(fn))
    new = src
    for old, rep in edits:
        n = new.count(old)
        assert n == 1, f'{name}: edit anchor found {n} times (expected exactly 1): {old[:100]!r}'
        new = new.replace(old, rep)
    fname = f'<test_split:{name}>'
    linecache.cache[fname] = (len(new), None, new.splitlines(True), fname)          # inspect.getsource keeps working
    exec(compile(new, fname, 'exec'), globals())
    origin = inspect.getsourcefile(fn) or ''
    ADAPTATIONS.append(dict(kind='edited', function=name, origin=rel(origin) if Path(origin).is_file() else origin, why=why,
                            edits=[dict(old=o, new=r) for o, r in edits], source_sha256=sha256_text(src), edited_sha256=sha256_text(new)))


def replaced(name, why):
    """Record a function that the adapter defines anew (its validation version compares with validation-only files)."""
    assert name not in PROTECTED, name
    ADAPTATIONS.append(dict(kind='replaced', function=name, why=why, source_sha256=sha256_text(textwrap.dedent(inspect.getsource(globals()[name])))))


def noted(step, why):
    ADAPTATIONS.append(dict(kind='note', step=step, why=why))


def code_identity(paths):
    """SHA-256 of each reused code file, and whether it is byte-identical to the validation reference (git branch main) and free
    of uncommitted changes. The test run must reuse the validation code exactly."""
    rows = []
    for path in paths:
        path = Path(path).resolve()
        r = rel(path)
        at_ref = subprocess.run(['git', '-C', str(REPO_ROOT), 'show', f'{VALIDATION_REFERENCE}:{r}'], capture_output=True)
        dirty = subprocess.run(['git', '-C', str(REPO_ROOT), 'status', '--porcelain', '--', r], capture_output=True, text=True).stdout.strip()
        rows.append(dict(file=r, sha256=sha256_file(path), identical_to_validation_reference=at_ref.returncode == 0 and at_ref.stdout == path.read_bytes(),
                         uncommitted_changes=bool(dirty)))
    return rows


def save_adaptations(folder, notebook, code_files):
    """test_adaptations.json in an output folder: what differs from the validation run, and the identity of the reused code."""
    identity = code_identity(code_files)
    record_check('reused_validation_code_byte_identical_and_committed',
                 all(r['identical_to_validation_reference'] and not r['uncommitted_changes'] for r in identity),
                 files={r['file']: r['sha256'][:16] for r in identity}, reference=VALIDATION_REFERENCE)
    path = Path(folder) / 'test_adaptations.json'
    record = json.loads(path.read_text()) if path.is_file() else {}
    record[notebook] = dict(split=TEST_SPLIT, validation_reference=VALIDATION_REFERENCE,
                            validation_reference_commit=subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', VALIDATION_REFERENCE],
                                                                       capture_output=True, text=True).stdout.strip(),
                            reused_code=identity, adaptations=ADAPTATIONS, protected_functions=sorted(PROTECTED), recorded_utc=now_utc())
    write_json(path, record)
