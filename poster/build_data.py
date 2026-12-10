"""Numbers for the animated summary poster, the website's front page (index.html at the repository root), read from the exported results.

Writes poster/data.js (window.POSTER_DATA). Every number the poster draws or prints comes from this file, and this file comes
only from results/ (validation, GPT-2) and results_test/ (held-out test); nothing is computed beyond rounding and grouping.

    python poster/build_data.py           # rewrite poster/data.js
    python poster/build_data.py --check   # exit 1 if poster/data.js is not what the result files give

Standard library only (no pandas), deterministic output.
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'data.js'

SRC = {
    'cbramod_patching': 'results/cbramod/activation_patching/main_primary/aggregate_primary.csv',
    'labram_patching': 'results/labram/activation_patching/main_primary/aggregate_primary.csv',
    'gpt2_heads': 'results/gpt2/heads.csv',
    'gpt2_blocks': 'results/gpt2/blocks.csv',
    'gpt2_zero': 'results/gpt2/subsystems.csv',
    'gpt2_readme': 'results/gpt2/README.md',
    'eeg_zero': 'results/comparison/ablation_components.csv',
    'single_heads': 'results/comparison/single_heads.csv',
    'residual_time': 'results/comparison/activation_patching/residual_primary_mean.csv',
    'baseline_validation': 'results/comparison/baseline.csv',
    'baseline_test': 'results_test/validation_vs_test/baseline.csv',
    'findings': 'results_test/validation_vs_test/findings.csv',
}
MEAN4 = 'mean of 4 primary directions (equal weight)'
STAT = 'normalized_transfer_pooled'      # share of the clean logit gap moved (before the same-class control; GPT-2 has none)


def rows(key):
    with open(ROOT / SRC[key], newline='') as f:
        return list(csv.DictReader(f))


def r4(x):
    return round(float(x), 6)       # enough digits that the page's own rounding (to 0.1 points) is never a double rounding


def eeg_patching(model):
    """Single heads and per-layer FFNs, activation patching, mean of the 4 primary directions (validation)."""
    table = {r['target_id']: r for r in rows(f'{model}_patching')}
    assert all(r['direction'] == MEAN4 for r in table.values())
    if model == 'cbramod':      # 4 spatial + 4 temporal heads per layer, in that order
        names = [[f'L{l:02d}-{b}-H{k:02d}' for b in 'ST' for k in range(1, 5)] for l in range(1, 13)]
    else:                       # 10 heads per layer
        names = [[f'L{l:02d}-H{k:02d}' for k in range(1, 11)] for l in range(1, 13)]
    heads = [[r4(table[n][STAT]) for n in layer] for layer in names]
    ffn = [r4(table[f'L{l:02d}-FFN'][STAT]) for l in range(1, 13)]
    n_pairs = {int(table[n]['n_pairs']) for layer in names for n in layer} | {int(table[f'L{l:02d}-FFN']['n_pairs']) for l in range(1, 13)}
    assert len(n_pairs) == 1, n_pairs
    return dict(heads=heads, head_ids=names, ffn=ffn, n_pairs=n_pairs.pop())


def gpt2_patching():
    """GPT-2 small on IOI: 144 single heads (z) and 12 MLP blocks; heads are 0-indexed (L5H5)."""
    heads = {r['name']: r for r in rows('gpt2_heads')}
    blocks = {r['name']: r for r in rows('gpt2_blocks')}
    names = [[f'L{l}H{h}' for h in range(12)] for l in range(12)]
    pairs = re.search(r'(\d+) IOI pairs', (ROOT / SRC['gpt2_readme']).read_text())
    return dict(heads=[[r4(heads[n]['effect']) for n in layer] for layer in names], head_ids=names,
                ffn=[r4(blocks[f'ffn{l}']['effect']) for l in range(12)], n_pairs=int(pairs.group(1)))


def knockout():
    """Zero ablation of every head / every FFN at once: pooled balanced accuracy (EEG, validation) or IOI accuracy (GPT-2)."""
    out = {}
    eeg = [r for r in rows('eeg_zero') if r['method'] == 'zero' and r['scope'] == 'network']
    for model, name in (('cbramod', 'CBraMod'), ('labram', 'LaBraM-Base')):
        by = {r['target_id']: r for r in eeg if r['model'] == name}
        single = next(r for r in rows('single_heads') if r['model'] == name and r['method'] == 'zero')
        assert single['metric'] == 'ba_loss_subject_mean_pp'
        out[model] = dict(clean=r4(by['ALL-HEADS']['clean_ba_pooled_frac']), heads=r4(by['ALL-HEADS']['ablated_ba_pooled_frac']),
                          ffn=r4(by['ALL-FFN']['ablated_ba_pooled_frac']), chance=0.25, metric='balanced accuracy, validation',
                          # points of balanced accuracy lost (subject mean): all heads at once, and the worst single head
                          heads_loss_subject_pp=r4(by['ALL-HEADS']['ba_loss_subject_mean_pp']),
                          single_head_max_loss_subject_pp=r4(single['max']), single_head_max_id=single['max_target_id'])
        assert by['ALL-HEADS']['clean_ba_pooled_frac'] == by['ALL-FFN']['clean_ba_pooled_frac']
    g = {r['condition']: r for r in rows('gpt2_zero')}
    out['gpt2'] = dict(clean=r4(g['Baseline (untouched)']['ioi_acc']), heads=r4(g['Zero ALL 144 attention heads']['ioi_acc']),
                       ffn=r4(g['Zero ALL 12 FFNs']['ioi_acc']), chance=0.5, metric='IOI accuracy')
    return out


def time_positions():
    """Residual-stream patching of one second (all 64 electrodes) at each depth 0..12, mean of the 4 primary directions."""
    rs = [r for r in rows('residual_time') if r['statistic'] == STAT and r['state_kind'] == 'time']
    labels = ['0-1 s', '1-2 s', '2-3 s', '3-4 s']
    out = {'labels': labels}
    for model in ('cbramod', 'labram'):
        out[model] = [[r4(next(r for r in rs if int(r['depth']) == d and r['label'] == lab)[model]) for lab in labels] for d in range(13)]
    return out


def baselines():
    out = {}
    for split, key in (('validation', 'baseline_validation'), ('test', 'baseline_test')):
        for r in rows(key):
            model = {'CBraMod': 'cbramod', 'LaBraM-Base': 'labram'}[r['model']]
            out.setdefault(model, {})[split] = dict(ba=r4(r['ba_pooled_frac']), n_subjects=int(r['n_subjects']), n_trials=int(r['n_trials']))
    return out


def findings():
    """The 8 predeclared findings: number of criteria (parts) and how many reproduce on the test split."""
    out = {}                    # the file lists some findings once per model, not contiguously
    for r in rows('findings'):
        f = out.setdefault(r['finding'], dict(id=r['finding'], statement=r['statement'], parts=0, reproduces=0))
        assert f['statement'] == r['statement']
        f['parts'] += 1
        f['reproduces'] += r['verdict_test'] == 'reproduces'
    return sorted(out.values(), key=lambda f: int(f['id'][1:]))


def build():
    data = dict(
        note='Generated by poster/build_data.py from the result files listed in sources. Do not edit by hand.',
        sources=SRC,
        xray=dict(cbramod=eeg_patching('cbramod'), labram=eeg_patching('labram'), gpt2=gpt2_patching()),
        knockout=knockout(),
        time=time_positions(),
        baseline=baselines(),
        findings=findings(),
    )
    return '/* Generated by poster/build_data.py from results/ and results_test/. Do not edit by hand. */\nwindow.POSTER_DATA = ' + \
        json.dumps(data, indent=1, ensure_ascii=False) + ';\n'


def main():
    text = build()
    if '--check' in sys.argv:
        same = OUT.exists() and OUT.read_text() == text
        print('poster/data.js matches the result files' if same else 'poster/data.js is out of date: run python poster/build_data.py')
        sys.exit(0 if same else 1)
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)} ({len(text) / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
