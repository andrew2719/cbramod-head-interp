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
