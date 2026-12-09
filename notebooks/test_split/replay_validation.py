"""Before the test run: does this machine still reproduce the completed validation study bit for bit? (read only)

For each model, in a fresh namespace: the validation engine's own setup (environment, pinned code, checkpoint, validation data,
model), its clean validation logits against the saved baseline, the shared run configuration, and the zero ablation of a few
saved conditions recomputed and compared with the saved logits. Nothing in the validation folders is written; the result goes to
replay_validation.json next to this file.

    python notebooks/test_split/replay_validation.py
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES = {'cbramod': ('final_reproduction', 'final_engine.py', ['L01-FFN', 'L05-ST-ALL', 'L01-T-H03', 'ALL-HEADS', 'ALL-FFN']),
         'labram': ('labram', 'labram_engine.py', ['L01-FFN', 'L05-HEADS', 'L05-H10', 'ALL-HEADS', 'ALL-FFN'])}


def replay(model_key):
    folder, engine, targets = CASES[model_key]
    os.chdir(REPO / 'notebooks' / folder)
    ns = {'__name__': '__replay__'}
    exec(compile((REPO / 'notebooks' / folder / engine).read_text(), str(REPO / 'notebooks' / folder / engine), 'exec'), ns)
    assert ns['OUT'].name == 'validation'
    t0 = time.perf_counter()
    for step in ('check_environment', 'check_provenance', 'load_data', 'load_model'):
        ns[step]()
    ns['clean_baseline'](create=False)            # asserts the clean logits equal the saved validation baseline bit for bit
    ns['build_targets'](create=False)
    ns['register_shared'](create=False)           # asserts the shared configuration equals the saved one
    with np.load(ns['OUT'] / 'zero' / 'logits.npz') as f:
        saved, ids = f['logits'], f['target_ids'].tolist()
    rows = []
    for tid in targets:
        logits, _ = ns['run_target'](tid, 'zero', ns['X_VAL'])
        rows.append(dict(target_id=tid, bitwise=bool(np.array_equal(logits, saved[ids.index(tid)])),
                         max_abs_diff=float(np.abs(logits.astype(np.float64) - saved[ids.index(tid)]).max())))
        print(f'  {model_key} zero {tid}: bitwise {rows[-1]["bitwise"]}')
    checks = [dict(name=c['name'], passed=c['passed']) for c in ns['CHECKS']]
    return dict(model=model_key, device=ns['DEVICE_NAME'], versions=ns['VERSIONS'], validation_folder=os.path.relpath(ns['OUT'], REPO),
                engine_checks=checks, engine_checks_passed=all(c['passed'] for c in checks), zero_ablation_replay=rows,
                all_bitwise=all(r['bitwise'] for r in rows), seconds=time.perf_counter() - t0)


def main():
    results = {k: replay(k) for k in CASES}
    ok = all(r['engine_checks_passed'] and r['all_bitwise'] for r in results.values())
    (HERE / 'replay_validation.json').write_text(json.dumps(dict(
        purpose='before the test run: the current environment reproduces the completed validation study bit for bit (read only)',
        checked_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), all_reproduced=ok, models=results), indent=1, default=str) + '\n')
    for k, r in results.items():
        print(f'{k}: {len(r["engine_checks"])} engine checks {"passed" if r["engine_checks_passed"] else "FAILED"}; '
              f'zero-ablation replay bit for bit: {sum(x["bitwise"] for x in r["zero_ablation_replay"])}/{len(r["zero_ablation_replay"])}')
    print('REPRODUCED' if ok else 'NOT REPRODUCED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
