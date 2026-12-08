"""Export the earlier CBraMod input diagnostics (notebook 07, validation split) into the Git-tracked results/ folder.

    python results/export_diagnostics.py          # from the repository root, conda env `ml`

Source: CBraMod-MI/results/final_diagnostics/seed_3407/epoch32/validation/ (never in Git), written by
notebooks/07_CBraMod_MI_ffn_and_cue_ablation.ipynb on the same epoch-32 checkpoint as the final studies. Its experiment B replaces
fixed [electrode, second] positions of the raw model input x and of the patch-embedding output E by their training means
(seconds 0-1 ... 3-4 of all 64 electrodes, frontal F7/FT7/F8/FT8, central C3/CP3/C4/CP4, 8 random 4-electrode sets).
Experiment A of the same notebook (FFN and network-wide zero / mean ablation) is superseded by the final studies.

Every file is copied byte for byte into results/cbramod/input_diagnostics/; raw logits (.npz) and resume chunks stay local. The
folder gets its own export_manifest.csv (source, bytes, SHA-256; the copied manifest.csv is the notebook's trial manifest) and export_verification.txt. results/manifest.csv, written by
export_results.py, is not touched, and no other results file changes. Nothing is recomputed or rerun.
"""
import filecmp
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'CBraMod-MI' / 'results' / 'final_diagnostics' / 'seed_3407' / 'epoch32' / 'validation'
OUT = ROOT / 'results' / 'cbramod' / 'input_diagnostics'
EXPECTED_B = 28                                         # 14 masks x 2 sites (raw input x, patch embedding E)
CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), detail))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def local_only(rel):
    return 'chunks' in rel.parts or rel.suffix in ('.npz', '.npy', '.tmp')


def main():
    import pandas as pd
    if not SRC.is_dir():
        print(f'source folder not found: {SRC.relative_to(ROOT)}')
        return 1
    others = {p: sha256(p) for p in (ROOT / 'results').rglob('*') if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts}
    config = json.loads((SRC / 'run_config.json').read_text())
    check('source run complete, every notebook check passed, validation split', config['status'] == 'complete' and config['all_checks_passed']
          and config['run_mode'] == 'validation' and config['eval_split'] == 'val', f"{config['n_checks']} checks, fingerprint {config['fingerprint_id']}")
    final = json.loads((ROOT / 'results' / 'cbramod' / 'run_config.json').read_text())['shared']
    check('same checkpoint as the final CBraMod studies (SHA-256)', config['run_key']['checkpoint_sha256'] == final['checkpoint_sha256'],
          config['run_key']['checkpoint_sha256'][:16])
    check('same validation trials and data as the final CBraMod studies (SHA-256 of the trial IDs and of the data)',
          config['run_key']['eval_trial_ids_sha256'] == final['val_trial_ids_sha256'] and config['run_key']['eval_data_sha256'] == final['val_data_sha256'],
          f"{config['run_key']['n_eval_trials']} trials")
    if OUT.exists():
        shutil.rmtree(OUT)
    rows = []
    for path in sorted(p for p in SRC.rglob('*') if p.is_file()):
        rel = path.relative_to(SRC)
        if local_only(rel):
            continue
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        rows.append(dict(file=dest.relative_to(ROOT / 'results').as_posix(), source=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                         sha256=sha256(path)))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUT / 'export_manifest.csv', index=False)
    same = [filecmp.cmp(ROOT / r.source, ROOT / 'results' / r.file, shallow=False) and sha256(ROOT / 'results' / r.file) == r.sha256
            for r in manifest.itertuples()]
    check('every exported file is byte-identical to its source (SHA-256 and full comparison)', all(same), f'{len(manifest)} files')
    expected = {p.relative_to(SRC).as_posix() for p in SRC.rglob('*') if p.is_file() and not local_only(p.relative_to(SRC))}
    check('every diagnostics file except raw logits and chunks exported', expected == set(manifest.source.str.replace(
        SRC.relative_to(ROOT).as_posix() + '/', '', regex=False)), f'{len(expected)} files')
    cue = pd.read_csv(OUT / 'cue_ablation_summary.csv')
    check(f'experiment B: {EXPECTED_B} conditions = 14 masks x {{raw input, patch embedding}}, training-mean replacement, 1734 trials, 19 subjects',
          len(cue) == EXPECTED_B and set(cue.site) == {'input', 'emb'} and (cue.replacement == 'mean').all() and (cue.n_trials == 1734).all()
          and (cue.n_subjects == 19).all() and cue.groupby('site').size().to_dict() == {'emb': 14, 'input': 14}, f'{len(cue)} rows')
    man = pd.read_csv(OUT / 'condition_manifest.csv')
    b = man[man.experiment == 'B'].set_index('condition_id')
    check('every B condition is defined in condition_manifest.csv with its electrode / second mask',
          set(cue.condition_id) == set(b.index) and b.loc[cue.condition_id, 'mask_kind'].notna().all(), f'{len(b)} definitions')
    check('no raw logits, arrays or chunks exported', not any(local_only(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file()))
    after = {p: sha256(p) for p in (ROOT / 'results').rglob('*') if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts}
    check('no other results/ file changed', after == others, f'{len(others)} files outside input_diagnostics/')
    report = '\n'.join(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else '') for name, ok, detail in CHECKS)
    (OUT / 'export_verification.txt').write_text(f'results/cbramod/input_diagnostics/ export check ({len(CHECKS)} checks)\n\n{report}\n')
    print(f'exported {len(manifest)} files to {OUT.relative_to(ROOT)}')
    return 0 if all(ok for _, ok, _ in CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
