"""Execute the held-out test notebooks, major findings first, each in a fresh kernel; executed notebooks are saved in place.

    STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py            # every notebook not yet executed, in ORDER
    STUDY_CONFIRM_TEST=1 python notebooks/test_split/run_test_suite.py NAME ...   # only these (e.g. cbramod/01_zero_ablation_test.ipynb)

ORDER: zero ablation of both models (also writes each test baseline and targets), activation patching of both (needs both
baselines; LaBraM's notebook also builds the cross-model comparison), mean ablation, causal tracing (its last cells consolidate
zero, mean and tracing), then the LaBraM head-group supplement (reads all LaBraM test studies). A notebook stops at the first
failed check; its interrupted sweep resumes from the saved chunks when it is run again. A failed run is saved next to the
notebook as *.failed.ipynb (not tracked) and the notebook itself stays unexecuted.
"""
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve().parent
ORDER = ['cbramod/01_zero_ablation_test.ipynb', 'labram/02_zero_ablation_test.ipynb',
         'cbramod/04_activation_patching_test.ipynb', 'labram/05_activation_patching_test.ipynb',
         'cbramod/02_mean_ablation_test.ipynb', 'labram/03_mean_ablation_test.ipynb',
         'cbramod/03_causal_tracing_test.ipynb', 'labram/04_causal_tracing_test.ipynb',
         'labram/06_head_group_supplement_test.ipynb']


def executed_ok(nb):
    code = [c for c in nb.cells if c.cell_type == 'code']
    return all(c.execution_count for c in code) and not any(o.get('output_type') == 'error' for c in code for o in c.outputs)


def run(name):
    path = HERE / name
    nb = nbformat.read(path, as_version=4)
    t0, n = time.time(), sum(c.cell_type == 'code' for c in nb.cells)
    print(f'\n=== {name}: {n} code cells, started {time.strftime("%H:%M:%S")}', flush=True)

    def done(cell, cell_index, **_):              # on_cell_executed: after the cell has finished (on_cell_complete fires on sending)
        if cell.cell_type == 'code':
            print(f'  cell {cell_index:2d} finished at {(time.time() - t0) / 60:6.1f} min', flush=True)

    client = NotebookClient(nb, timeout=None, kernel_name='ml', resources={'metadata': {'path': str(path.parent)}},
                            on_cell_executed=done, record_timing=True)
    try:
        client.execute()
    except CellExecutionError as e:
        failed = path.with_suffix('.failed.ipynb')
        nbformat.write(nb, failed)
        print(f'FAILED {name} after {(time.time() - t0) / 60:.1f} min; partial run saved as {failed.name}\n{str(e)[-3000:]}', flush=True)
        return False
    nbformat.write(nb, path)
    path.with_suffix('.failed.ipynb').unlink(missing_ok=True)
    print(f'=== {name}: complete in {(time.time() - t0) / 60:.1f} min', flush=True)
    return True


def main():
    assert os.environ.get('STUDY_CONFIRM_TEST') == '1', 'held-out test run: set STUDY_CONFIRM_TEST=1'
    names = [a for a in sys.argv[1:] if not a.startswith('-')] or ORDER
    for name in names:
        assert name in ORDER, f'unknown test notebook {name}'
        nb = nbformat.read(HERE / name, as_version=4)
        if executed_ok(nb) and '--force' not in sys.argv:
            print(f'skip {name}: already executed without errors')
            continue
        if not run(name):
            sys.exit(1)
    print('\nall requested test notebooks executed')


if __name__ == '__main__':
    main()
