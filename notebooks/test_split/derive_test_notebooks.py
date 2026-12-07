"""Derive the held-out test notebooks from the completed validation notebooks.

Each test notebook is its validation notebook with
  * one inserted first cell (test opt-in, TEST_NOTEBOOK, working directory = the validation notebook's folder, so every
    relative path of the validation code is unchanged),
  * the test adapters loaded right after the engine / helper (`%run -i ../test_split/...`), and
  * a short list of exact text edits (each must match exactly once in its cell): split labels, the steps that compare with
    validation-only archives, and the README texts.
Everything is recorded in derivation.json (source SHA-256, every edit and why). Outputs are cleared. An existing test
notebook is never overwritten once executed: its code must equal the derivation (`--check` verifies all of them).

    python notebooks/test_split/derive_test_notebooks.py           # write missing / unexecuted test notebooks
    python notebooks/test_split/derive_test_notebooks.py --check   # verify every test notebook against its derivation
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTE_ARCHIVE = ("print('Not applicable to the held-out test run: the archived notebooks 04-07 ran on validation trials only, so there is '\n"
                "      'no archived test run to compare with. The validation-vs-test comparison is made afterwards (results_test/).')")


def setup_cell(test_name, folder):
    return (f"# Held-out TEST run of the validation notebook notebooks/{folder}/{SOURCE_OF[test_name].split('/')[-1]}, derived by\n"
            "# notebooks/test_split/derive_test_notebooks.py (every edit: notebooks/test_split/derivation.json). Run the suite with\n"
            "#   STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py\n"
            "import os\n"
            "from pathlib import Path\n"
            f"TEST_NOTEBOOK = '{test_name}'\n"
            "assert os.environ.get('STUDY_CONFIRM_TEST') == '1', 'held-out test run: set STUDY_CONFIRM_TEST=1 (notebooks/test_split/README.md)'\n"
            "_repo = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'notebooks' / 'test_split').is_dir())\n"
            f"os.chdir(_repo / 'notebooks' / '{folder}')       # the validation notebook's folder: its relative paths are unchanged\n"
            "print('held-out test run:', TEST_NOTEBOOK, '| working directory', Path.cwd().relative_to(_repo))")


ENGINE_RUN = '%run -i {ENGINE}\n'
CB_ADAPT = '%run -i {ENGINE}\n%run -i ../test_split/test_split.py\n%run -i ../test_split/cbramod_engine_test.py\n'
LB_ADAPT = '%run -i {ENGINE}\n%run -i ../test_split/test_split.py\n%run -i ../test_split/labram_engine_test.py\n'
SAVE = '\nsave_adaptations(OUT, TEST_NOTEBOOK, CODE_FILES + [Path(ENGINE).parent / SOURCE_NOTEBOOK])'


def title(old, new):
    return (0, old, new, 'title: held-out test run')


SEL_OLD = """RANKING = head_ranking(SUMMARY['main_primary'][1], list(HEAD_LOOKUP))
SELECTED_HEADS = RANKING[RANKING.selected].target_id.tolist()
direction_gaps = SUMMARY['main_primary'][0].query('target_id in @SELECTED_HEADS').gap_sum_matched_logit
record_check('selected_heads_ranked_on_4_primary_directions_with_positive_denominators', len(SELECTED_HEADS) == N_TOP_HEADS
             and bool((direction_gaps > 0).all()) and int(RANKING.n_directions.min()) == 4, selected=SELECTED_HEADS)
"""
SEL_NEW = """SELECTED_HEADS = validation_selected_heads()          # held-out test: the heads selected on validation (patching_test.py)
RANKING = head_ranking(SUMMARY['main_primary'][1], list(HEAD_LOOKUP)).rename(columns={'selected': 'test_top3'})   # information only
RANKING['selected'] = RANKING.target_id.isin(SELECTED_HEADS)
direction_gaps = SUMMARY['main_primary'][0].query('target_id in @SELECTED_HEADS').gap_sum_matched_logit
record_check('selected_heads_validation_selection_positive_denominators_on_test', len(SELECTED_HEADS) == N_TOP_HEADS
             and bool((direction_gaps > 0).all()) and int(RANKING.n_directions.min()) == 4, selected=SELECTED_HEADS,
             test_rank=RANKING.set_index('target_id').loc[SELECTED_HEADS, 'rank'].tolist(), test_top3=RANKING[RANKING.test_top3].target_id.tolist())
"""
SEL_WHY = 'the detailed head experiments use the validation-selected heads; the test ranking is saved for information (test_top3)'
PATCH_INTRO_OLD = 'One pair manifest for both models (seed 7150), validation split only.'
PATCH_INTRO_NEW = ('One pair manifest for both models (seed 7150), rebuilt on the held-out test trials with the same rules; the selected '
                   'heads are the validation selection.')


MEANS_OLD = "record_check('saved_means_identical_to_recomputed', same, files=[rel(HEAD_FILE), rel(FFN_FILE)])\n"
MEANS_NEW = MEANS_OLD + (
    "with np.load(VALIDATION_OUT / 'means' / 'head_means.npz') as f, np.load(VALIDATION_OUT / 'means' / 'ffn_means.npz') as g:\n"
    "    same_as_validation = (sorted(f.files) == sorted(HEAD_LOOKUP) and all(np.array_equal(f[h], HEAD_MEANS[h]) for h in HEAD_LOOKUP)\n"
    "                          and np.array_equal(g['ffn'], FFN_MEANS_NP))\n"
    "record_check('training_means_bit_identical_to_the_validation_studys_means', same_as_validation, validation=rel(VALIDATION_OUT / 'means'))\n")
MEANS_WHY = 'the training means must equal the validation study\'s (same training trials, same code): checked bit for bit'
CB_FROZEN = """# Held-out test: the calibration audit of the validation run is NOT repeated (it used validation pilot subjects; alpha was frozen on
# validation by notebook 06). The frozen configuration is loaded and checked; sigma was recomputed above from the training embeddings.
FROZEN = json.loads((OLD['nb06_calibration'] / 'noise_config.json').read_text())
VALIDATION_NOISE = json.loads((VALIDATION_OUT / 'tracing' / 'noise' / 'noise_config.json').read_text())
ALPHA_PRIMARY, ALPHA_SECONDARY = FROZEN['primary_alpha'], FROZEN['secondary_alpha']
record_check('frozen_alphas_5_and_3_and_sigma_as_the_validation_run_no_recalibration',
             ALPHA_PRIMARY == 5.0 and ALPHA_SECONDARY == 3.0 and sorted(SEVERITIES.values()) == [3.0, 5.0] and FROZEN['status'] == 'frozen'
             and VALIDATION_NOISE['alphas'] == SEVERITIES and VALIDATION_NOISE['sigma'] == SIGMA and abs(FROZEN['sigma'] / SIGMA - 1) < 1e-9,
             sigma=SIGMA, validation_sigma=VALIDATION_NOISE['sigma'], primary=ALPHA_PRIMARY, secondary=ALPHA_SECONDARY)
record_check('noise_generator_reproduces_archived_sample_hashes',
             all(noise_sha256(k.split('|')[0], k.split('|')[1], int(k.split('|')[2])) == v for k, v in FROZEN['noise']['sample_sha256'].items()),
             n_samples=len(FROZEN['noise']['sample_sha256']))
write_json(TRACE_DIR / 'noise' / 'noise_config.json', dict(
    alphas=SEVERITIES, noise_std={k: a * SIGMA for k, a in SEVERITIES.items()}, sigma=SIGMA, n_draws=N_DRAWS, noise_seed=NOISE_SEED,
    streams=dict(calibration=CAL_STREAM, main=MAIN_STREAM), generator=FROZEN['noise']['generator'], seed_rule=FROZEN['noise']['seed_rule'],
    corruption=FROZEN['noise']['corruption'], same_epsilon='the same epsilon per trial and draw for every target and both alphas (scaled by alpha)',
    origin=dict(validation_config=rel(VALIDATION_OUT / 'tracing' / 'noise' / 'noise_config.json'), archived_config=rel(OLD['nb06_calibration'] / 'noise_config.json'),
                frozen_utc=FROZEN['frozen_utc'], rule=FROZEN['rule'], secondary_rule=FROZEN['secondary_rule'], amendment=FROZEN['amendment']),
    audit=dict(test_split='calibration not repeated on the test split: alpha frozen on validation (notebook 06)', retuned=False)))
stop_if_failed(METHOD, 'The frozen noise configuration does not match the validation run: stopped for review (strengths are never re-chosen).')
print(f'alphas {SEVERITIES} frozen on validation; sigma {SIGMA:.10f} (validation {VALIDATION_NOISE["sigma"]:.10f}); calibration not repeated on test')"""
LB_FROZEN = """# Held-out test: the calibration audit of the validation run is NOT repeated (it used validation pilot subjects; alpha 3 and 5 were fixed
# in advance). The validation run's noise configuration is checked; sigma was recomputed above from the training embeddings.
CBRAMOD_FROZEN = json.loads(CBRAMOD_NOISE.read_text())
VALIDATION_NOISE = json.loads((VALIDATION_OUT / 'tracing' / 'noise' / 'noise_config.json').read_text())
record_check('alphas_3_and_5_and_sigma_as_the_validation_run_no_recalibration',
             sorted(SEVERITIES.values()) == [3.0, 5.0] and VALIDATION_NOISE['alphas'] == SEVERITIES and VALIDATION_NOISE['sigma'] == SIGMA,
             sigma=SIGMA, validation_sigma=VALIDATION_NOISE['sigma'])
record_check('noise_generator_as_the_cbramod_study',
             all(noise_sha256(k.split('|')[0], k.split('|')[1], int(k.split('|')[2])) == v for k, v in CBRAMOD_FROZEN['noise']['sample_sha256'].items()),
             n_noise_samples=len(CBRAMOD_FROZEN['noise']['sample_sha256']))
write_json(TRACE_DIR / 'noise' / 'noise_config.json', dict(
    alphas=SEVERITIES, noise_std={k: a * SIGMA for k, a in SEVERITIES.items()}, sigma=SIGMA, n_draws=N_DRAWS, noise_seed=NOISE_SEED,
    streams=dict(calibration=CAL_STREAM, main=MAIN_STREAM), generator=CBRAMOD_FROZEN['noise']['generator'], seed_rule=CBRAMOD_FROZEN['noise']['seed_rule'],
    corruption='E_noisy = E + alpha * sigma * epsilon at the output of model.backbone.patch_embed; epsilon [256, 200] standard normal float32',
    same_epsilon='the same epsilon per trial and draw for every target and both alphas (scaled by alpha), identical to the CBraMod study',
    choice=dict(alphas="fixed in advance: the CBraMod study's alpha 3 and 5 (in units of this model's sigma); not tuned on LaBraM",
                validation_config=rel(VALIDATION_OUT / 'tracing' / 'noise' / 'noise_config.json'), cbramod_config=rel(CBRAMOD_NOISE)),
    audit=dict(test_split='the validation calibration audit is not repeated on the test split', retuned=False)))
stop_if_failed(METHOD, 'The noise configuration differs from the validation run: stopped for review (strengths are never re-chosen).')
print(f'alphas {SEVERITIES} and sigma {SIGMA:.10f} as the validation run ({VALIDATION_NOISE["sigma"]:.10f}); calibration not repeated on test')"""
SEV_OLD = """old_sev = pd.read_csv(OLD['nb06'] / 'baseline_metrics.csv')
old_sev = old_sev[old_sev.draw == 'mean'].set_index('alpha')
record_check('corruption_baseline_reproduces_notebook06', all(abs(severity.loc[a, c] - old_sev.loc[a, c]) < 1e-12 for a in SEVERITIES.values()
             for c in ('ba_pooled_fraction', 'te_subject_mean_logit', 'cross_entropy_mean')),
             ours={a: severity.loc[a, 'ba_pooled_fraction'] for a in SEVERITIES.values()}, archived={a: old_sev.loc[a, 'ba_pooled_fraction'] for a in SEVERITIES.values()})
stop_if_failed(METHOD, 'Corruption outside the predeclared rule or different from notebook 06: stopped for review (alpha is not re-tuned).')"""
SEV_NEW = "stop_if_failed(METHOD, 'A check before the restoration sweep failed: stopped for review (alpha is never re-tuned).')"
# Amendment (user decision 2026-12-06, before any tracing test run): on the held-out test run the corruption pause rule is
# evaluated and reported (noise/pause_rule.json), not enforced; integrity checks still stop the run.
PAUSE_OLD = """for alpha in SEVERITIES.values():
    r = severity.loc[alpha]
    record_check(f'alpha{alpha:g}_corruption_within_pause_rule', r.ba_drop_pp >= PAUSE_RULE['min_ba_drop_pp'] and r.ba_pooled_fraction > PAUSE_RULE['min_corrupted_ba']
                 and r.te_subject_mean_logit >= PAUSE_RULE['min_mean_te_logit'], rule=PAUSE_RULE, ba_drop_pp=r.ba_drop_pp,
                 corrupted_ba=r.ba_pooled_fraction, te_subject_mean_logit=r.te_subject_mean_logit)
"""
PAUSE_NEW = """# Held-out test run (decision of 2026-12-06, before any tracing test run): the pause rule is evaluated and reported, not enforced.
PAUSE_RULE_RESULT = {}
for alpha in SEVERITIES.values():
    r = severity.loc[alpha]
    PAUSE_RULE_RESULT[f'alpha{alpha:g}'] = dict(
        within_rule=bool(r.ba_drop_pp >= PAUSE_RULE['min_ba_drop_pp'] and r.ba_pooled_fraction > PAUSE_RULE['min_corrupted_ba']
                         and r.te_subject_mean_logit >= PAUSE_RULE['min_mean_te_logit']),
        ba_drop_pp=float(r.ba_drop_pp), corrupted_ba=float(r.ba_pooled_fraction), te_subject_mean_logit=float(r.te_subject_mean_logit))
write_json(TRACE_DIR / 'noise' / 'pause_rule.json', dict(rule=PAUSE_RULE, result=PAUSE_RULE_RESULT, enforced=False,
           decision='held-out test run: results-dependent stop rules are reported, not enforced (user decision of 2026-12-06, before any tracing test run)'))
print('pause rule (reported, not enforced on the test run):', PAUSE_RULE_RESULT)
"""
PAUSE_WHY = ('amendment (user, 2026-12-06, before any tracing test run): on the test run the pause rule is reported in noise/pause_rule.json, '
             'not enforced; integrity checks still stop the run')
BATCH_OLD = "pos, ids = check_batches()['val_first_16'], EVAL.trial_id.iloc[check_batches()['val_first_16']].tolist()"
BATCH_NEW = "pos, ids = check_batches()['test_first_16'], EVAL.trial_id.iloc[check_batches()['test_first_16']].tolist()"
RUN_OLD = ("      '**Run order** (conda env `ml`, from the repository root; each notebook resumes from matching chunks only):', '', '```bash',\n"
           "      *[f'jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/{FOLDER}/{n}'\n"
           "        for n in ({NAMES})], '```', '',")
RUN_NEW = ("      '**Run** (conda env `ml`, from the repository root; each notebook resumes from matching chunks only):', '', '```bash',\n"
           "      'STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py   # the test notebooks in notebooks/test_split/', '```', '',")
HELD_OUT = "f'Held-out test: {N} trials, {len(SUBJECTS)} subjects (the validation study repeated; nothing chosen on test data). Status: **"
ARCH_SECTION = (22, '## 11 · Comparison with archived notebooks 04, 05 and 07', '## 11 · Comparison with archived notebooks 04, 05 and 07 (validation only: not applicable)',
                'the archived runs are validation runs')


def ablation_title(model, epoch, old_tail, new_tail):
    return [title(f'(seed 3407, epoch {epoch}), validation', f'(seed 3407, epoch {epoch}), held-out TEST'),
            (0, old_tail, new_tail, 'held-out test run')]


def patch_save(folder):
    return (f"\nSOURCE_NOTEBOOK = REPO_ROOT / 'notebooks' / '{folder}'\n"
            "save_adaptations(PATCH_OUT, TEST_NOTEBOOK, CODE_FILES + [SOURCE_NOTEBOOK])")


# test notebook -> (validation notebook, folder, edits). Edits: (cell index, old, new, why); cell indices of the validation notebook.
NOTEBOOKS = {
    'cbramod/01_zero_ablation_test.ipynb': ('final_reproduction/01_zero_ablation.ipynb', [
        title('(seed 3407, epoch 32), validation\nThe 161 targets of `targets.csv`, each set to zero alone on the intact model. Validation only; the test split is never read.',
              '(seed 3407, epoch 32), held-out TEST\nThe 161 targets of `targets.csv`, each set to zero alone on the intact model, on the 1803 trials of the 20 held-out '
              'test subjects. Same checkpoint, targets, settings and statistics as the validation run; nothing is chosen on test data.'),
        (1, ENGINE_RUN, CB_ADAPT, 'load the test adapter after the engine'),
        (3, 'check_reuse()', "check_reuse()\nSOURCE_NOTEBOOK = '01_zero_ablation.ipynb'" + SAVE, 'record the adaptations and the identity of the reused code'),
        (22, '## 11 · Comparison with archived notebooks 04, 05 and 07', '## 11 · Comparison with archived notebooks 04, 05 and 07 (validation only: not applicable)',
         'the archived runs are validation runs'),
        (23, None, NOTE_ARCHIVE, 'the archived runs are validation runs')]),
    'labram/02_zero_ablation_test.ipynb': ('labram/02_zero_ablation.ipynb', [
        title('(seed 3407, epoch 49), validation', '(seed 3407, epoch 49), held-out TEST'),
        (0, 'Validation only; the\ntest split is never read.', 'Held-out test run: the 1803 trials of the 20 test subjects, with the same\n'
            'checkpoint, targets, settings and statistics as the validation run; nothing is chosen on test data.', 'held-out test run'),
        (1, ENGINE_RUN, LB_ADAPT, 'load the test adapter after the engine'),
        (3, 'check_reuse()', "check_reuse()\nSOURCE_NOTEBOOK = '02_zero_ablation.ipynb'" + SAVE, 'record the adaptations and the identity of the reused code')]),
    'cbramod/04_activation_patching_test.ipynb': ('final_reproduction/04_activation_patching.ipynb', [
        title('# 04 Activation patching: CBraMod (validation)', '# 04 Activation patching: CBraMod (held-out TEST)'),
        (0, PATCH_INTRO_OLD, PATCH_INTRO_NEW, 'held-out test run'),
        (0, 'seed_3407/validation/`.', 'seed_3407/test/`.', 'test output folder'),
        (1, '%run -i final_engine.py\n', '%run -i final_engine.py\n%run -i ../test_split/test_split.py\n%run -i ../test_split/cbramod_engine_test.py\n',
         'load the test adapter after the engine'),
        (1, '%run -i patching_common.py\n', '%run -i patching_common.py\n%run -i ../test_split/patching_test.py\n', 'load the patching test adapter'),
        (1, 'check_plan_hashes()', 'check_plan_hashes()' + patch_save('final_reproduction/04_activation_patching.ipynb'),
         'record the adaptations and the identity of the reused code'),
        (10, SEL_OLD, SEL_NEW, SEL_WHY)]),
    'labram/05_activation_patching_test.ipynb': ('labram/05_activation_patching.ipynb', [
        title('# 05 Activation patching: LaBraM-Base (validation)', '# 05 Activation patching: LaBraM-Base (held-out TEST)'),
        (0, PATCH_INTRO_OLD, PATCH_INTRO_NEW, 'held-out test run'),
        (0, 'seed_3407/validation/`.', 'seed_3407/test/`.', 'test output folder'),
        (1, '%run -i labram_engine.py\n', '%run -i labram_engine.py\n%run -i ../test_split/test_split.py\n%run -i ../test_split/labram_engine_test.py\n',
         'load the test adapter after the engine'),
        (1, '%run -i ../final_reproduction/patching_common.py\n', '%run -i ../final_reproduction/patching_common.py\n%run -i ../test_split/patching_test.py\n',
         'load the patching test adapter'),
        (1, 'check_plan_hashes()', 'check_plan_hashes()' + patch_save('labram/05_activation_patching.ipynb'),
         'record the adaptations and the identity of the reused code'),
        (10, SEL_OLD, SEL_NEW, SEL_WHY)]),
    'cbramod/02_mean_ablation_test.ipynb': ('final_reproduction/02_mean_ablation.ipynb', [
        *ablation_title('cbramod', 32, 'Validation only; the test split is never read.',
                        'Held-out test run: the 1803 trials of the 20 test subjects; same means, targets, settings and statistics as the validation run.'),
        (1, ENGINE_RUN, CB_ADAPT, 'load the test adapter after the engine'),
        (3, 'check_reuse()', "check_reuse()\nSOURCE_NOTEBOOK = '02_mean_ablation.ipynb'" + SAVE, 'record the adaptations and the identity of the reused code'),
        (7, MEANS_OLD, MEANS_NEW, MEANS_WHY),
        ARCH_SECTION,
        (23, None, NOTE_ARCHIVE, 'the archived runs are validation runs')]),
    'labram/03_mean_ablation_test.ipynb': ('labram/03_mean_ablation.ipynb', [
        *ablation_title('labram', 49, 'Validation\nonly; the test split is never read.',
                        'Held-out test run: the 1803 trials of the 20 test\nsubjects; same means, targets, settings and statistics as the validation run.'),
        (1, ENGINE_RUN, LB_ADAPT, 'load the test adapter after the engine'),
        (3, 'check_reuse()', "check_reuse()\nSOURCE_NOTEBOOK = '03_mean_ablation.ipynb'" + SAVE, 'record the adaptations and the identity of the reused code'),
        (7, MEANS_OLD, MEANS_NEW, MEANS_WHY)]),
    'cbramod/03_causal_tracing_test.ipynb': ('final_reproduction/03_causal_tracing.ipynb', [
        *ablation_title('cbramod', 32, 'Validation only; the test split is never read.',
                        'Held-out test run: the 1803 trials of the 20 test subjects; α, σ, noise draws, targets and statistics as in the validation run.'),
        (1, ENGINE_RUN, CB_ADAPT, 'load the test adapter after the engine'),
        (3, 'register_shared(create=False)', "register_shared(create=False)\nSOURCE_NOTEBOOK = '03_causal_tracing.ipynb'" + SAVE,
         'record the adaptations and the identity of the reused code'),
        (9, "## 4 · Calibration audit: notebook 06's corruption-only calibration, recomputed (no retuning)",
         '## 4 · Frozen noise configuration (the validation calibration is not repeated on the test split)', 'no recalibration on test'),
        (10, None, CB_FROZEN, 'alpha was frozen on validation: the calibration (validation pilot subjects) is not repeated on test; the frozen '
                              'configuration and sigma are checked against the validation run'),
        (12, "split='val'", "split='test'", 'split label of the run fingerprint'),
        (14, BATCH_OLD, BATCH_NEW, 'name of the test check batch'),
        (15, 'on all validation trials', 'on all test trials', 'held-out test run'),
        (16, PAUSE_OLD, PAUSE_NEW, PAUSE_WHY),
        (16, SEV_OLD, SEV_NEW, 'notebook 06 ran on validation trials only'),
        (22, '(348, 3, 1734, 4)', '(348, 3, 1803, 4)', 'number of test trials in the shape check'),
        (29, '## 14 · Comparison with archived notebook 06', '## 14 · Comparison with archived notebook 06 (validation only: not applicable)',
         'the archived run is a validation run'),
        (30, None, NOTE_ARCHIVE + "\nrow_of = {(SEVERITIES[s], t): k for k, (s, t) in enumerate(RESTORE_LIST)}   # kept from the validation cell: "
                                  "the figures below use it",
         'the archived run is a validation run; the row index defined in this cell and used by the figures is kept'),
        (34, 'seed 3407, validation: {N} trials', 'seed 3407, held-out test: {N} trials', 'README text'),
        (34, '`noise/` (σ, calibration audit, noise configuration)', '`noise/` (σ and the frozen noise configuration)', 'README text'),
        (34, '`paired_contrasts.csv`, `archived_comparison.csv` (notebook 06), `pilot.csv`', '`paired_contrasts.csv`, `pilot.csv`', 'README text'),
        (38, 'str(OUT), str(ARCHIVE)]', 'str(OUT)]', 'no archived runs to compare with on the test split'),
        (40, "f'Validation only: {N} trials, {len(SUBJECTS)} subjects; test split never read. Status: **", HELD_OUT, 'results text'),
        (40, "(`verification.txt`). Exploratory validation results.', '',", "(`verification.txt`). Held-out test run.', '',", 'results text'),
        (40, "f'(`tracing/controls.csv`). Archived overlap: notebook 06 restorations reproduced bit for bit '\n"
             "      f'({int(TRACE_ARCHIVED.logits_bitwise_equal.sum())}/{len(TRACE_ARCHIVED)}).', '',", "f'(`tracing/controls.csv`).', '',",
         'no archived comparison on test'),
        (40, "'`); validation split only (1734 trials, 19 subjects); the test split was never read. '",
         "'`); held-out test split (1803 trials, 20 subjects): the validation study repeated with the same settings. '", 'index text'),
        (40, RUN_OLD.replace('{FOLDER}', 'final_reproduction').replace('{NAMES}', "'01_zero_ablation.ipynb', '02_mean_ablation.ipynb', '03_causal_tracing.ipynb'"),
         RUN_NEW, 'how the test notebooks are run'),
        (40, "'Independent check: `python verify_results.py <this folder> [CBraMod-MI/results]` (fresh process; writes nothing).'",
         "'Independent check: `python verify_results.py <this folder>` (fresh process; writes nothing; the split is read from run_config.json).'", 'index text'),
        (40, '| fresh-process recomputation of every summary from the saved logits; archived-overlap check |',
         '| fresh-process recomputation of every summary from the saved logits |', 'index text'),
        (40, '`checks.json`, `archived_comparison.csv`, `paired_contrasts.csv`, `pilot.csv` |', '`checks.json`, `paired_contrasts.csv`, `pilot.csv` |', 'index text'),
        (40, 'per method, `checks.json`, `pilot.csv`, `archived_comparison.csv`, `paired_contrasts.csv`,', 'per method, `checks.json`, `pilot.csv`, `paired_contrasts.csv`,',
         'index text'),
        (40, "The calibration was recomputed for audit only.',", "On the test split the calibration is not repeated (α frozen on validation).',", 'index text'),
        (40, "'- Batch size 32 everywhere (notebooks 06/07); notebooks 04/05 used 64, so their overlapping logits agree within FP32 tolerance rather than bit for bit (`*/archived_comparison.csv`).',",
         "'- Batch size 32 everywhere, as in the validation run.',\n"
         "      '- Held-out test run: derived from the validation notebooks (`notebooks/test_split/derivation.json`); the comparisons with the archived notebooks 04-07 (validation runs) do not apply.',",
         'index text')]),
    'labram/04_causal_tracing_test.ipynb': ('labram/04_causal_tracing.ipynb', [
        *ablation_title('labram', 49, 'Validation only; the test split is never read.',
                        'Held-out test run: the 1803 trials of the 20 test subjects; α, σ, noise draws, targets and statistics as in the validation run.'),
        (1, ENGINE_RUN, LB_ADAPT, 'load the test adapter after the engine'),
        (3, 'register_shared(create=False)', "register_shared(create=False)\nSOURCE_NOTEBOOK = '04_causal_tracing.ipynb'" + SAVE,
         'record the adaptations and the identity of the reused code'),
        (8, "## 4 · Calibration audit: the CBraMod study's corruption-only calibration, recomputed for LaBraM (α is not re-chosen)",
         '## 4 · Fixed noise configuration (the validation calibration audit is not repeated on the test split)', 'no recalibration on test'),
        (9, None, LB_FROZEN, 'the calibration audit used validation pilot subjects and is not repeated on test; alpha and sigma are checked against the validation run'),
        (11, "split='val'", "split='test'", 'split label of the run fingerprint'),
        (13, BATCH_OLD, BATCH_NEW, 'name of the test check batch'),
        (14, 'on all validation trials', 'on all test trials', 'held-out test run'),
        (15, PAUSE_OLD, PAUSE_NEW, PAUSE_WHY),
        (15, "stop_if_failed(METHOD, 'Corruption outside the predeclared rule: stopped for review (alpha is not re-tuned).')", SEV_NEW,
         'the pause rule no longer stops the test run; the other checks still do'),
        (21, '(344, 3, 1734, 4)', '(344, 3, 1803, 4)', 'number of test trials in the shape check'),
        (31, 'seed 3407, validation: {N} trials', 'seed 3407, held-out test: {N} trials', 'README text'),
        (31, '`noise/` (σ, calibration audit, noise configuration)', '`noise/` (σ and the fixed noise configuration)', 'README text'),
        (35, 'str(OUT), str(SEED_DIR)]', 'str(OUT)]', 'the fine-tuning run has validation logits only'),
        (37, "f'Validation only: {N} trials, {len(SUBJECTS)} subjects; test split never read. Status: **", HELD_OUT, 'results text'),
        (37, "(`verification.txt`). Exploratory validation results.', '',", "(`verification.txt`). Held-out test run.', '',", 'results text'),
        (37, "'`); validation split only '\n      f'(1734 trials, 19 subjects); the test split was never read. Status:",
         "'`); held-out test split '\n      f'(1803 trials, 20 subjects): the validation study repeated with the same settings. Status:", 'index text'),
        (37, "'The CBraMod study (`CBraMod-MI/results/final_three_methods/seed_3407/validation`) run the same way",
         "'The CBraMod test study (`CBraMod-MI/results/final_three_methods/seed_3407/test`) run the same way", 'index text'),
        (37, RUN_OLD.replace('{FOLDER}', 'labram').replace('{NAMES}', "'02_zero_ablation.ipynb', '03_mean_ablation.ipynb', '04_causal_tracing.ipynb'"),
         RUN_NEW, 'how the test notebooks are run'),
        (37, 'Independent check: `python verify_results.py <this folder> [LaBraM-MI/results/physionet_mi_4class/seed_3407]` ',
         'Independent check: `python verify_results.py <this folder>` ', 'index text'),
        (37, '| fresh-process recomputation of every summary from the saved logits; clean logits vs notebook 01 |',
         '| fresh-process recomputation of every summary from the saved logits |', 'index text'),
        (37, "the CBraMod '\n      'calibration was recomputed for LaBraM as an audit only (`tracing/noise/calibration.csv`).",
         "on the test split '\n      'the calibration audit is not repeated.", 'index text'),
        (37, "'logits vs notebook 01 (Explorer V100; agreement within FP32 tolerance, same predictions and metrics).',",
         "'logits vs notebook 01 (validation only; LaBraM-Base was never evaluated on the test split before this run).',\n"
         "      '- Held-out test run: derived from the validation notebooks (`notebooks/test_split/derivation.json`).',", 'index text')]),
    'labram/06_head_group_supplement_test.ipynb': ('labram/06_head_group_supplement.ipynb', [
        title('# 06 Head groups A / B: LaBraM-Base supplement to the four methods (validation)',
              '# 06 Head groups A / B: LaBraM-Base supplement to the four methods (held-out TEST)'),
        (0, 'Outputs (local): `LaBraM-MI/results/head_group_supplement/seed_3407/validation/`. Validation only.',
         'Outputs (local): `LaBraM-MI/results/head_group_supplement/seed_3407/test/`. Held-out test run: the completed TEST studies are\n'
         'reused exactly as the validation supplement reused the validation studies; groups, targets and statistics unchanged.', 'held-out test run'),
        (1, '%run -i labram_engine.py\n', '%run -i labram_engine.py\n%run -i ../test_split/test_split.py\n%run -i ../test_split/labram_engine_test.py\n',
         'load the test adapter after the engine'),
        (1, '%run -i head_groups.py\n', '%run -i head_groups.py\n%run -i ../test_split/head_groups_test.py\n', 'load the supplement test adapter'),
        (1, 'register_supplement(ORIGINAL_FILES)\n', 'register_supplement(ORIGINAL_FILES)\n'
            "save_adaptations(SUP_OUT, TEST_NOTEBOOK, CODE_FILES + [REPO_ROOT / 'notebooks' / 'labram' / '06_head_group_supplement.ipynb'])\n",
         'record the adaptations and the identity of the reused code'),
        (9, '%run -i ../final_reproduction/patching_common.py\n', '%run -i ../final_reproduction/patching_common.py\n%run -i ../test_split/patching_test.py\n'
            "save_adaptations(SUP_OUT, TEST_NOTEBOOK, CODE_FILES + [REPO_ROOT / 'notebooks' / 'labram' / '06_head_group_supplement.ipynb'])\n",
         'the patching test adapter (test studies and pairs), then the record of all adaptations')]),
}
SOURCE_OF = {k: v[0] for k, v in NOTEBOOKS.items()}


def code_sha256(nb):
    return hashlib.sha256('\n\x00\n'.join(''.join(c['source']) for c in nb['cells']).encode()).hexdigest()


def derive(test_name):
    source_rel, edits = NOTEBOOKS[test_name]
    source = REPO / 'notebooks' / source_rel
    nb = json.loads(source.read_text())
    out = copy.deepcopy(nb)
    record = []
    for cell, old, new, why in edits:
        src = ''.join(out['cells'][cell]['source'])
        if old is None:                                   # replace the whole cell
            text = new
        else:
            n = src.count(old)
            assert n == 1, f'{test_name}: cell {cell}: anchor found {n} times: {old[:90]!r}'
            text = src.replace(old, new)
        out['cells'][cell]['source'] = text.splitlines(True)
        record.append(dict(cell=cell, cell_type=out['cells'][cell]['cell_type'], replace_whole_cell=old is None, old=old, new=new, why=why))
    for c in out['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
        c.get('metadata', {}).pop('execution', None)
    folder = source_rel.split('/')[0]
    first = dict(cell_type='code', execution_count=None, id=f'test-split-setup', metadata={}, outputs=[],
                 source=setup_cell(test_name, folder).splitlines(True))
    out['cells'].insert(0, first)
    out['metadata']['test_split'] = dict(derived_from=f'notebooks/{source_rel}', source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                         derivation='notebooks/test_split/derivation.json', n_edits=len(record))
    return out, dict(test_notebook=f'notebooks/test_split/{test_name}', derived_from=f'notebooks/{source_rel}',
                     source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), inserted_first_cell=''.join(first['source']), edits=record)


def main():
    check = '--check' in sys.argv
    records, problems = {}, []
    for test_name, (_, edits) in NOTEBOOKS.items():
        if not edits:
            continue
        nb, rec = derive(test_name)
        rec['code_sha256'] = code_sha256(nb)
        records[test_name] = rec
        path = HERE / test_name
        if path.is_file():
            have = json.loads(path.read_text())
            same = code_sha256(have) == rec['code_sha256']
            executed = any(c.get('outputs') for c in have['cells'] if c['cell_type'] == 'code')
            if same:
                print(f'ok        {test_name} (code identical to the derivation{", executed" if executed else ""})')
                continue
            if check or executed:
                problems.append(test_name)
                print(f'MISMATCH  {test_name}: code differs from the derivation' + (' (executed: not overwritten)' if executed else ''))
                continue
        if check:
            problems.append(test_name)
            print(f'MISSING   {test_name}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
        print(f'written   {test_name} ({len(rec["edits"])} edits)')
    if not check:
        (HERE / 'derivation.json').write_text(json.dumps(records, indent=1, ensure_ascii=False) + '\n')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
