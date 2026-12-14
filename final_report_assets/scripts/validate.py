"""Independent validation of the final-report tables and figure data against the original result files.

    python final_report_assets/scripts/validate.py      # writes final_report_assets/VALIDATION.md; exit 1 on any mismatch

Written separately from the builders: it reads every source with the csv module and re-derives each value from the row
named in the `sources` column. Checks:
  1. every copied value equals its source cell (exactly, as text or as the same float);
  2. every derived value (electrode summaries, GPT-2 accuracy losses, pass flags, figure scales) is recomputed;
  3. cross-file consistency: the same quantity in the per-model files, the comparison tables and validation_vs_test/;
  4. internal arithmetic of the exports (pooled BA loss, BA recovery, recovery %, adjusted = matched - control, sums);
  5. the 27 recorded findings values against the component tables they summarise;
  6. confidence-interval plausibility (estimate inside its CI; extreme asymmetry), reported as warnings, never changed.
Inconsistencies are reported, not resolved: nothing in results/ or results_test/ is modified.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'final_report_assets'
_files = {}
ERRORS, WARNINGS, NOTES = [], [], []
REL_RECOMPUTE = 1e-8
COUNT = {'copied': 0, 'derived': 0, 'consistency': 0, 'arithmetic': 0, 'findings': 0, 'ci_triples': 0, 'figure': 0}


def rows(path):
    path = str(path)
    if path not in _files:
        with open(ROOT / path, newline='') as f:
            _files[path] = list(csv.DictReader(f))
    return _files[path]


def find(path, key):
    """The single source row whose columns equal the key (strings); key 'target_id_prefix' selects every row with that prefix."""
    if 'target_id_prefix' in key:
        return [r for r in rows(path) if r['target_id'].startswith(key['target_id_prefix'])]
    hits = [r for r in rows(path) if all(r[k] == v for k, v in key.items())]
    if len(hits) != 1:
        raise KeyError(f'{path}: {len(hits)} rows for {key}')
    return hits[0]


def fl(x):
    return float(x) if str(x).strip() != '' else math.nan


def same(a, b, rel=0.0, abs_=0.0):
    """Equal as text, or as floats within the tolerance (0: exact)."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return abs(x - y) <= max(abs_, rel * max(abs(x), abs(y)))


def decimals(s):
    s = str(s).strip().lower()
    if 'e' in s:
        mant, exp = s.split('e')
        return (len(mant.split('.')[1]) if '.' in mant else 0) - int(exp)
    return len(s.split('.')[1]) if '.' in s else 0


def same_rounded(a, b):
    """Equal up to the rounding of the less precise of the two written values (exports keep different numbers of digits)."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    # rounding of the less precise written value, or 1e-8 relative (the same quantity summed in a different order elsewhere)
    return abs(x - y) <= max(0.5 * 10 ** (-min(decimals(a), decimals(b))) + 1e-15, REL_RECOMPUTE * max(abs(x), abs(y)))


def check(cond, kind, msg):
    COUNT[kind] += 1
    if not cond:
        ERRORS.append(f'[{kind}] {msg}')


# ---- 1. copied values: output column <- source column, per table and source part ------------------------------------
def same_name(cols):
    return {c: c for c in cols}


ABL = ['p_note', 'n_heads', 'n_ffn', 'n_replaced_values_per_trial', 'n_trials', 'n_subjects', 'clean_ba_pooled_frac', 'ablated_ba_pooled_frac', 'ba_loss_pooled_pp',
       'clean_ba_subject_mean_frac', 'ablated_ba_subject_mean_frac', 'ba_loss_subject_mean_pp', 'p_sign_flip', 'q_bh', 'test_family', 'test_family_size']
TRC = ['p_note', 'noise_std', 'n_trials', 'n_subjects', 'n_draws', 'clean_ba_pooled_frac', 'corrupted_ba_pooled_frac', 'restored_ba_pooled_frac', 'ba_corruption_loss_pooled_pp',
       'ba_recovery_pooled_pp', 'clean_ba_subject_mean_frac', 'corrupted_ba_subject_mean_frac', 'restored_ba_subject_mean_frac', 'ba_recovery_subject_mean_pp',
       'ba_recovery_ci_low_pp', 'ba_recovery_ci_high_pp', 'te_fixed_subject_mean_logit', 'te_fixed_ci_low_logit', 'te_fixed_ci_high_logit',
       'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', 'recovery_fixed_pct', 'recovery_fixed_flag', 'p_sign_flip', 'q_bh',
       'test_family', 'test_family_size', 'target_id', 'alpha']
AGG = ['n_directions', 'n_pairs', 'n_matched', 'gap_sum_logit'] + [f'{s}{x}' for s in (
    'normalized_transfer_pooled', 'normalized_transfer_subject_balanced', 'normalized_transfer_matched_pooled', 'normalized_control_matched_pooled',
    'normalized_adjusted_pooled', 'normalized_adjusted_subject_balanced') for x in ('', '_ci_low', '_ci_high')] + ['source_flip_rate', 'control_source_flip_rate']
DIRS = ['base_class', 'source_class', 'n_pairs', 'n_subjects', 'n_matched', 'n_subjects_matched', 'gap_sum_logit', 'gap_sum_matched_logit', 'gap_mean_logit',
        'transfer_mean_logit', 'control_transfer_mean_logit'] + [f'{s}{x}' for s in (
    'normalized_transfer_pooled', 'normalized_transfer_matched_pooled', 'normalized_control_matched_pooled', 'normalized_adjusted_pooled',
    'transfer_subject_mean_logit', 'control_subject_mean_logit', 'adjusted_subject_mean_logit') for x in ('', '_ci_low', '_ci_high')] + [
    'p_sign_flip', 'q_bh', 'test_family', 'test_note', 'source_flip_rate', 'control_source_flip_rate', 'base_retention_rate', 'control_base_retention_rate',
    'direction', 'target_id']
RES = ['normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', 'normalized_adjusted_pooled',
       'normalized_adjusted_pooled_ci_low', 'normalized_adjusted_pooled_ci_high', 'n_pairs', 'n_matched', 'target_id']
SELC = RES[:6] + ['source_flip_rate', 'n_pairs', 'n_matched', 'target_id']
GROUP_COLS = {'zero': ('ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', 'p_sign_flip', 'q_bh', 'test_family'),
              'mean': ('ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp', 'ba_loss_ci_high_pp', 'p_sign_flip', 'q_bh', 'test_family'),
              'causal tracing': ('ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit', 'p_sign_flip', 'q_bh', 'test_family'),
              'activation_patching': ('normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', None, None, None)}


def spec(table, row):
    """{part: {output column: source column}} for one table row."""
    if table == 'table_01_baseline.csv':
        return {'main': same_name(['n_subjects', 'n_trials', 'ba_pooled_frac', 'ba_subject_mean_frac', 'f1_weighted_pooled', 'kappa_pooled', 'checkpoint'])}
    if table == 'table_02_ablation.csv':
        m = {**same_name([c for c in ABL if c not in ('p_sign_flip', 'q_bh')] + ['target_id']), 'ba_loss_subject_mean_ci_low_pp': 'ba_loss_ci_low_pp',
             'ba_loss_subject_mean_ci_high_pp': 'ba_loss_ci_high_pp', 'p_sign_flip_ba_loss_subject_mean': 'p_sign_flip', 'q_bh_ba_loss_subject_mean': 'q_bh'}
        return {'main': m}
    if table == 'table_03_attention_groups.csv':
        v, lo, hi, p, q, fam = GROUP_COLS[row['method']]
        out = {'collective': {'halves': 'halves', 'halves_kind': 'halves_kind', 'measure': 'measure', 'unit': 'unit', 'estimator_contrast': 'estimator',
                              'sum_of_separate': 'sum_of_halves', 'joint_minus_sum': 'collective_minus_sum', 'joint_minus_sum_ci_low': 'ci_low',
                              'joint_minus_sum_ci_high': 'ci_high', 'joint_minus_sum_pooled': 'collective_minus_sum_pooled', 'n_subjects': 'n_subjects',
                              'joint_target': 'collective_target'}}
        for part in ('joint', 'separate_1', 'separate_2'):
            m = {f'{part}_target': 'target_id', f'{part}_value': v, f'{part}_ci_low': lo, f'{part}_ci_high': hi}
            if p:
                m.update({f'{part}_p_sign_flip': p, f'{part}_q_bh': q, f'{part}_test_family': fam, f'{part}_p_note': 'p_note'})
            out[part] = m
        return out
    if table == 'table_04_causal_tracing.csv':
        return {'main': {**same_name([c for c in TRC if c not in ('p_sign_flip', 'q_bh')]), 'p_sign_flip_ie': 'p_sign_flip', 'q_bh_ie': 'q_bh'}}
    if table == 'table_05_activation_patching.csv':
        if row['row_type'] == 'model':
            return {'main': same_name(AGG + ['target_id'])}
        return {st: {st: 'difference_labram_minus_cbramod', f'{st}_ci_low': 'difference_ci_low', f'{st}_ci_high': 'difference_ci_high', 'n_pairs': 'n_pairs'}
                for st in json.loads(row['sources'])}
    if table == 'table_06_patching_directions.csv':
        return {'main': {**same_name([c for c in DIRS if c not in ('p_sign_flip', 'q_bh')]), 'p_sign_flip_adjusted_subject_mean': 'p_sign_flip',
                         'q_bh_adjusted_subject_mean': 'q_bh'}}
    if table == 'table_07_residual_patching.csv':
        return {'main': same_name(RES), 'target': {'position': 'position', 'label': 'label', 'target_id': 'target_id', 'depth': 'depth'}, 'electrodes': {}}
    if table == 'table_08_selected_heads.csv':
        out = {'main': same_name(SELC), 'ranking': {'head': 'target_id', 'validation_rank': 'rank',
                                                    'ranking_statistic_validation': 'normalized_transfer_matched_subject_balanced'}}
        if row['row_type'] != 'mechanism':
            out['target'] = {'variant': 'label', 'target_id': 'target_id'}
        out['electrodes'] = {}
        return out
    if table == 'table_09_gpt2_ablation.csv':
        return {'main': {'condition': 'condition', 'ioi_accuracy': 'ioi_acc', 'mean_logit_gap': 'mean_gap'}, 'clean': {}}
    if table in ('table_10_gpt2_patching.csv', 'table_11_gpt2_selected_heads.csv'):
        m = {'normalized_transfer': 'effect', 'ci_low': 'lo', 'ci_high': 'hi', 'p_bootstrap': 'p', 'bh_significant_q05': 'real', 'source_flip_rate': 'flip'}
        if table.startswith('table_10'):
            m['name'] = 'name'
        return {'main': m, 'rank': {}}
    if table == 'table_12_replication.csv':
        return {'main': {'finding': 'finding', 'statement': 'statement', 'criterion': 'part', **same_name([
            'value_validation', 'ci_low_validation', 'ci_high_validation', 'verdict_validation', 'value_test', 'ci_low_test', 'ci_high_test', 'verdict_test',
            'overall_test_verdict', 'detail_validation', 'detail_test'])}}
    raise KeyError(table)


def electrode_check(table, row, elec):
    """Recompute the 64-electrode summary of tables 07 / 08."""
    v = [fl(e['normalized_transfer_pooled']) for e in elec]
    lo = [fl(e['normalized_transfer_pooled_ci_low']) for e in elec]
    best = sorted(elec, key=lambda e: (-fl(e['normalized_transfer_pooled']), e['target_id']))
    check(len(elec) == 64 and row['electrode_n'] == '64', 'derived', f'{table}: {row["target_id"]} electrode count')
    srt = sorted(v)
    med = (srt[31] + srt[32]) / 2
    for col, val in (('electrode_mean', sum(v) / 64), ('electrode_median', med), ('electrode_min', min(v)), ('electrode_sum', sum(v))):
        check(same(row[col], val, rel=1e-12, abs_=1e-15), 'derived', f'{table}: {row["target_id"]} {col} {row[col]} != {val!r}')
    check(row['electrode_n_ci_low_above_zero'] == str(sum(x > 0 for x in lo)), 'derived', f'{table}: {row["target_id"]} n CI > 0')
    check(row['target_id'] == best[0]['target_id'], 'derived', f'{table}: strongest electrode {row["target_id"]} != {best[0]["target_id"]}')
    labels = {r['target_id']: r['label'] for r in rows(json.loads(row['sources'])['target']['file'])}
    top3 = ';'.join(f"{labels[e['target_id']]}={e['normalized_transfer_pooled']}" for e in best[:3])
    check(row['electrode_top3'] == top3, 'derived', f'{table}: top-3 electrodes {row["electrode_top3"]} != {top3}')


def validate_table(name):
    out = list(csv.DictReader(open(ASSETS / 'tables' / name, newline='')))
    if name == 'table_13_experimental_settings.csv':
        return validate_settings(out)
    for row in out:
        src = json.loads(row['sources'])
        for part, mapping in spec(name, row).items():
            if part not in src:                             # optional parts (electrode summaries, target labels, rank)
                continue
            s = find(src[part]['file'], src[part]['key'])
            if part == 'electrodes':
                electrode_check(name, row, s)
                continue
            for oc, sc in mapping.items():
                check(same(row[oc], s[sc]), 'copied', f'{name}: {oc}={row[oc]!r} but {src[part]["file"]}[{sc}]={s[sc]!r} ({src[part]["key"]})')
        derived_checks(name, row, src)
    return len(out)


def derived_checks(name, row, src):
    if name == 'table_09_gpt2_ablation.csv':
        clean = find(src['clean']['file'], src['clean']['key'])
        check(same(row['accuracy_loss_pp'], 100 * (fl(clean['ioi_acc']) - fl(row['ioi_accuracy'])), rel=1e-12, abs_=1e-12), 'derived', f'{name}: accuracy loss')
        check(same(row['mean_logit_gap_change'], fl(row['mean_logit_gap']) - fl(clean['mean_gap']), rel=1e-12, abs_=1e-12), 'derived', f'{name}: gap change')
        n = int(re.search(r'(\d+) IOI pairs', (ROOT / 'results/gpt2/README.md').read_text()).group(1))
        check(row['n_prompt_pairs'] == str(n) and row['n_prompts'] == str(2 * n), 'derived', f'{name}: prompt counts')
    if name == 'table_10_gpt2_patching.csv':
        check(row['bh_family'] == ('single heads (144)' if row['component_type'] == 'attention head' else 'blocks (24: 12 attention + 12 MLP)'),
              'derived', f'{name}: BH family of {row["name"]}')
    if name == 'table_10_gpt2_patching.csv' and row['component_type'] == 'attention head':
        heads = rows('results/gpt2/heads.csv')
        eff = fl(row['normalized_transfer'])
        n_above = sum(fl(h['effect']) > eff for h in heads)
        check(row['rank_by_transfer_descending'] == str(n_above + 1), 'derived', f'{name}: rank of {row["name"]}')
    if name == 'table_11_gpt2_selected_heads.csv':
        heads = rows('results/gpt2/heads.csv')
        eff = fl(find('results/gpt2/heads.csv', {'name': row['head']})['effect'])
        check(f'rank {sum(fl(h["effect"]) > eff for h in heads) + 1} of 144' in row['selection'], 'derived', f'{name}: selection rank of {row["head"]}')
    if name == 'table_12_replication.csv':
        check(row['pass_test'] == str(row['verdict_test'] == 'reproduces') and row['pass_validation'] == str(row['verdict_validation'] == 'reproduces'),
              'derived', f'{name}: pass flags of {row["criterion"]}')
    if name == 'table_05_activation_patching.csv' and row['row_type'] == 'model' and row['component'] == 'strongest single head':
        sp_dir = 'results' if ('on validation' in row['head_selection']) else ('results_test' if row['split'] == 'test' else 'results')
        a = [r for r in rows(f"{sp_dir}/{'cbramod' if row['model'] == 'CBraMod' else 'labram'}/activation_patching/main_primary/aggregate_primary.csv")
             if r['test_family'] == 'single_heads']
        best = max(a, key=lambda r: fl(r['normalized_transfer_pooled']))['target_id']
        check(row['target_id'] == best, 'derived', f'{name}: strongest head {row["target_id"]} != {best} ({row["split"]})')


def validate_settings(out):
    """Table 13: each numeric setting is re-derived from the file it cites; descriptive text is checked for presence of its key terms."""
    def man(sp):
        return rows(f"{'results' if sp == 'validation' else 'results_test'}/cbramod/baseline/trial_manifest.csv")
    for r in out:
        st, v, model, src = r['setting'], r['value'], r['model'], r['source']
        mm = {'CBraMod': 'cbramod', 'LaBraM-Base': 'labram'}.get(model)
        if re.match(r'(validation|test) split: subjects', st):
            subj = sorted({x['subject_id'] for x in man(st.split()[0])})
            check(v == f'{len(subj)} ({subj[0]}-{subj[-1]})', 'derived', f'table_13: {st} = {v}')
        elif re.match(r'(validation|test) split: trials$', st):
            check(v == str(len(man(st.split()[0]))), 'derived', f'table_13: {st} = {v}')
        elif re.match(r'(validation|test) split: trials per class', st):
            from collections import Counter
            c = Counter(x['label_name'] for x in man(st.split()[0]))
            check(v == '; '.join(f'{k} {c[k]}' for k in sorted(c)), 'derived', f'table_13: {st} = {v}')
        elif st == 'training split: trials':
            check(v == str(json.loads((ROOT / 'results/cbramod/run_config.json').read_text())['shared']['n_train_trials']), 'derived', f'table_13: {st}')
        elif r['section'] == 'architecture' and src.startswith('results/') and 'checks.json' in src:
            chk = next(c for c in json.loads((ROOT / src.split(' ')[0]).read_text())['checks'] if c['name'] in src)
            check(v == (json.dumps(chk[st]) if isinstance(chk[st], list) else str(chk[st])), 'derived', f'table_13: {model} {st} = {v}')
        elif st == 'ablation / tracing targets':
            check(v == str(len(rows(f'results/{mm}/targets.csv'))), 'derived', f'table_13: {model} {st} = {v}')
        elif st.startswith('head-group supplement'):
            check(v == f"{len(rows('results/labram/head_group_supplement/targets.csv'))} targets", 'derived', f'table_13: {st} = {v}')
        elif re.match(r'(zero|mean|tracing|all) conditions', st):
            c = [x for x in rows('results/comparison/condition_counts.csv') if x['model'] == model and x['method'] == st.split()[0]
                 and (x['alpha'] == (re.search(r'alpha ([0-9.]+)', st).group(1) if 'alpha' in st else ''))]
            check(len(c) == 1 and v == f"{c[0]['completed']} of {c[0]['expected']} completed", 'derived', f'table_13: {model} {st} = {v}')
        elif r['section'] == 'activation patching' and re.match(r'(validation|test): ', st):
            sp, fam = st.split(': ')
            c = find(f"{'results' if sp == 'validation' else 'results_test'}/{mm}/activation_patching/coverage.csv", {'family': fam})
            check(v == f"{c['directions']} directions x {c['targets_per_direction']} targets = {c['rows']} rows; {c['pairs']} pairs ({c['matched_pairs']} with a matched same-class control)",
                  'derived', f'table_13: {model} {st} = {v}')
        elif r['section'] == 'causal tracing':
            nz = json.loads((ROOT / f'results/{mm}/causal_tracing/noise/noise_config.json').read_text())
            exp = {'embedding sigma (SD of clean training patch embeddings)': str(nz['sigma']), 'noise SD at alpha3': str(nz['noise_std']['alpha3']),
                   'noise SD at alpha5': str(nz['noise_std']['alpha5']), 'noise draws per trial / noise seed': f"{nz['n_draws']} / {nz['noise_seed']}",
                   'corruption': nz['corruption']}[st]
            check(v == exp, 'derived', f'table_13: {model} {st} = {v}')
        elif st.endswith('confidence intervals') and model != 'GPT-2 small':
            t = (ROOT / src).read_text()
            n, seed = re.search(r'([\d,]+) resamples, seed (\d+)', v).groups()
            check(n in t and f'seed {seed}' in t, 'derived', f'table_13: {st} = {v} not stated in {src}')
        elif st == 'selected checkpoint':
            check(json.loads((ROOT / src.split(' ')[0]).read_text())['shared']['checkpoint'].endswith(v), 'derived', f'table_13: {model} {st}')
        elif r['section'] == 'fine-tuning' and src.startswith('notebooks/labram/01_LaBraM_MI_finetune.ipynb (settings cell'):
            nb = json.loads((ROOT / 'notebooks/labram/01_LaBraM_MI_finetune.ipynb').read_text())
            cell = next(''.join(c['source']) for c in nb['cells'] if 'EXPECTED_DATA' in ''.join(c['source']))
            names = {'seed': 'SEED', 'batch size': 'BATCH_SIZE', 'learning rate, encoder': 'LR', 'weight decay (AdamW)': 'WEIGHT_DECAY',
                     'gradient clipping (max norm)': 'CLIP_VALUE', 'classifier dropout': 'DROPOUT', 'label smoothing': 'LABEL_SMOOTHING',
                     'cosine schedule minimum learning rate': 'ETA_MIN'}
            if st in names:
                mt = re.search(r'BATCH_SIZE, LR, WEIGHT_DECAY, CLIP_VALUE, DROPOUT, LABEL_SMOOTHING, ETA_MIN = (.*)', cell)
                vals = dict(zip(['BATCH_SIZE', 'LR', 'WEIGHT_DECAY', 'CLIP_VALUE', 'DROPOUT', 'LABEL_SMOOTHING', 'ETA_MIN'], [float(x) for x in mt.group(1).split(',')]))
                vals['SEED'] = float(re.search(r'SEED = (\d+)', cell).group(1))
                check(float(v) == vals[names[st]], 'derived', f'table_13: {st} = {v}')
            elif st == 'epochs':
                check(f"EPOCHS = {v} if MODE == 'full'" in cell, 'derived', f'table_13: {st} = {v}')
            elif st.startswith('learning rate, classifier'):
                bs = int(re.search(r'BATCH_SIZE, LR.*? = (\d+),', cell).group(1))
                check(abs(0.001 * (bs / 256) ** 0.5 - float(v.split('= ')[-1])) < 1e-12, 'derived', f'table_13: {st} = {v}')
        elif 'upstream' in src:
            NOTES.append(f"table_13: '{st}' ({model}) = {v} is cited from upstream code that is not in this repository: {src}")
        else:
            NOTES.append(f"table_13: '{st}' ({model}) is descriptive text cited from {src}; not re-derived")
    return len(out)


# ---- 3. cross-file consistency ----------------------------------------------------------------------------------------
MODEL = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
SPLIT = {'validation': 'results', 'test': 'results_test'}
PC = ['L01-FFN', 'ALL-FFN', 'ALL-HEADS', 'ALL-HEADS+ALL-FFN']


def consistency():
    for sp, d in SPLIT.items():
        both = {r['model']: r for r in rows('results_test/validation_vs_test/baseline.csv') if r['split'] == sp}
        for m, name in MODEL.items():
            a = find(f'{d}/comparison/baseline.csv', {'model': name})
            b = find(f'{d}/{m}/baseline/baseline_metrics.csv', {})
            for col, colb in (('ba_pooled_frac', 'ba_pooled_frac'), ('ba_subject_mean_frac', 'ba_subject_mean_frac'), ('f1_weighted_pooled', 'f1_weighted'),
                              ('kappa_pooled', 'kappa'), ('n_trials', 'n_trials'), ('n_subjects', 'n_subjects')):
                check(same_rounded(a[col], b[colb]), 'consistency', f'baseline {name} {sp}: comparison {col}={a[col]} vs {m}/baseline {colb}={b[colb]}')
                check(same_rounded(a[col], both[name][col]), 'consistency', f'baseline {name} {sp}: comparison {col} vs validation_vs_test')
            # ablation: per-model summaries vs comparison/ablation_components.csv
            for meth, folder in (('zero', 'zero_ablation'), ('mean', 'mean_ablation')):
                for t in PC:
                    s = find(f'{d}/{m}/{folder}/summary.csv', {'target_id': t})
                    c = [r for r in rows(f'{d}/comparison/ablation_components.csv') if r['model'] == name and r['method'] == meth and r['target_id'] == t]
                    check(len(c) == 1, 'consistency', f'ablation_components {name} {sp} {meth} {t}: {len(c)} rows')
                    if c:
                        for col in ('clean_ba_pooled_frac', 'ablated_ba_pooled_frac', 'ba_loss_pooled_pp', 'ba_loss_subject_mean_pp', 'ba_loss_ci_low_pp',
                                    'ba_loss_ci_high_pp', 'p_sign_flip', 'q_bh'):
                            check(same_rounded(s[col], c[0][col]), 'consistency', f'ablation {name} {sp} {meth} {t} {col}: summary {s[col]} vs comparison {c[0][col]}')
                    check(same(s['ba_loss_pooled_pp'], 100 * (fl(s['clean_ba_pooled_frac']) - fl(s['ablated_ba_pooled_frac'])), rel=1e-9, abs_=1e-12),
                          'arithmetic', f'ablation {name} {sp} {meth} {t}: pooled loss = 100 (clean - ablated)')
            # tracing
            for a_ in ('3.0', '5.0'):
                for t in PC:
                    s = find(f'{d}/{m}/causal_tracing/summary.csv', {'alpha': a_, 'target_id': t})
                    c = [r for r in rows(f'{d}/comparison/tracing_components.csv') if r['model'] == name and r['alpha'] == a_ and r['target_id'] == t]
                    check(len(c) == 1, 'consistency', f'tracing_components {name} {sp} {a_} {t}: {len(c)} rows')
                    if c:
                        for col in ('te_fixed_subject_mean_logit', 'ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit',
                                    'recovery_fixed_pct', 'corrupted_ba_pooled_frac', 'restored_ba_pooled_frac'):
                            check(same_rounded(s[col], c[0][col]), 'consistency', f'tracing {name} {sp} {a_} {t} {col}: summary {s[col]} vs comparison {c[0][col]}')
                    check(same(s['ba_recovery_pooled_pp'], 100 * (fl(s['restored_ba_pooled_frac']) - fl(s['corrupted_ba_pooled_frac'])), rel=1e-9, abs_=1e-12),
                          'arithmetic', f'tracing {name} {sp} {a_} {t}: BA recovery = 100 (restored - corrupted)')
                    if s['recovery_fixed_pct']:
                        check(same(s['recovery_fixed_pct'], 100 * fl(s['ie_fixed_subject_mean_logit']) / fl(s['te_fixed_subject_mean_logit']), rel=1e-9),
                              'arithmetic', f'tracing {name} {sp} {a_} {t}: recovery = 100 IE / TE')
            # activation patching aggregates vs the comparison table; adjusted = matched - control
            cat = {'L01-FFN': ('layer_ffn', '1'), 'ALL-FFN': ('network_ffn', '0'), 'ALL-HEADS': ('network_all_heads', '0'), 'ALL-HEADS+ALL-FFN': ('network_heads_and_ffn', '0')}
            for t in PC:
                s = find(f'{d}/{m}/activation_patching/main_primary/aggregate_primary.csv', {'target_id': t})
                for st in ('normalized_transfer_pooled', 'normalized_adjusted_pooled', 'source_flip_rate'):
                    c = find(f'{d}/comparison/activation_patching/main_primary.csv', {'direction': 'mean of 4 primary directions (equal weight)', 'statistic': st,
                                                                                    'category': cat[t][0], 'layer': cat[t][1]})
                    for suf in ('', '_ci_low', '_ci_high'):
                        if st + suf in s:
                            check(same_rounded(s[st + suf], c[m + suf]), 'consistency', f'patching {name} {sp} {t} {st}{suf}: aggregate {s[st + suf]} vs comparison {c[m + suf]}')
                check(same(s['normalized_adjusted_pooled'], fl(s['normalized_transfer_matched_pooled']) - fl(s['normalized_control_matched_pooled']), rel=1e-6, abs_=1e-9),
                      'arithmetic', f'patching {name} {sp} {t}: adjusted = matched - control (pooled)')
            for r in rows(f'{d}/{m}/activation_patching/main_primary/summary.csv'):
                if r['target_id'] in PC:
                    check(same(r['normalized_adjusted_pooled'], fl(r['normalized_transfer_matched_pooled']) - fl(r['normalized_control_matched_pooled']), rel=1e-6, abs_=1e-9),
                          'arithmetic', f"patching {name} {sp} {r['direction']} {r['target_id']}: adjusted = matched - control")
            # selected heads vs the comparison table
            for c in rows(f'{d}/comparison/activation_patching/selected_heads.csv'):
                if c['model'] != name:
                    continue
                s = find(f'{d}/{m}/activation_patching/selected_heads/aggregate_primary.csv', {'target_id': f"{c['head']}/{c['variant']}"})
                for col in ('normalized_transfer_pooled', 'normalized_transfer_pooled_ci_low', 'normalized_transfer_pooled_ci_high', 'normalized_adjusted_pooled', 'source_flip_rate'):
                    check(same_rounded(s[col], c[col]), 'consistency', f"selected heads {name} {sp} {c['head']}/{c['variant']} {col}")
        # head groups: collective / halves vs the per-model files, and the descriptive sums
        for c in rows(f'{d}/comparison/head_group_collective.csv'):
            check(same(c['sum_of_halves'], fl(c['half_1']) + fl(c['half_2']), rel=1e-9, abs_=1e-12), 'arithmetic', f"head groups {c['model']} {sp} {c['method']} {c['scope']} {c['layer']}: sum of halves")
            check(same(c['collective_minus_sum'], fl(c['collective']) - fl(c['sum_of_halves']), rel=1e-9, abs_=1e-12), 'arithmetic',
                  f"head groups {c['model']} {sp} {c['method']} {c['scope']} {c['layer']}: collective - sum")


def head_groups_vs_tables():
    """table_03 joint / separate values (primary files) against head_group_collective's collective / half values."""
    for r in csv.DictReader(open(ASSETS / 'tables' / 'table_03_attention_groups.csv', newline='')):
        src = json.loads(r['sources'])
        c = find(src['collective']['file'], src['collective']['key'])
        for part, col in (('joint', 'collective'), ('separate_1', 'half_1'), ('separate_2', 'half_2')):
            check(same_rounded(r[f'{part}_value'], c[col]), 'consistency',
                  f"table_03 {r['model']} {r['split']} {r['method']} {r['alpha']} {r['scope']} {r['layer']} {part}: {r[f'{part}_value']} vs head_group_collective {col}={c[col]}")


# ---- 5. the recorded findings values against the component tables --------------------------------------------------
def findings():
    f = rows('results_test/validation_vs_test/findings.csv')

    def tol(s):
        dec = len(s.split('.')[1]) if '.' in s else 0
        return 0.5 * 10 ** (-dec) + 1e-12

    def abl(sp, m, meth, t):
        return fl(find(f'{SPLIT[sp]}/{m}/{meth}_ablation/summary.csv', {'target_id': t})['ba_loss_subject_mean_pp'])

    def agg(sp, m, t, fam='main_primary', col='normalized_transfer_pooled'):
        return fl(find(f'{SPLIT[sp]}/{m}/activation_patching/{fam}/aggregate_primary.csv', {'target_id': t})[col])

    def trc(sp, m, a, t, col):
        return fl(find(f'{SPLIT[sp]}/{m}/causal_tracing/summary.csv', {'alpha': a, 'target_id': t})[col])

    def coll(sp, method, alpha=''):
        return fl(find(f'{SPLIT[sp]}/comparison/head_group_collective.csv', {'model': 'LaBraM-Base', 'scope': 'network', 'layer': '', 'method': method, 'alpha': alpha})['collective_minus_sum'])

    def expected(part, sp):
        m = 'cbramod' if part.startswith('CBraMod') else 'labram'
        if part.endswith('zero ablation: ALL-FFN - ALL-HEADS (pp BA loss)') or part.endswith('mean ablation: ALL-FFN - ALL-HEADS (pp BA loss)'):
            meth = 'zero' if 'zero ablation' in part else 'mean'
            return abl(sp, m, meth, 'ALL-FFN') - abl(sp, m, meth, 'ALL-HEADS')
        if part.startswith('zero ablation ALL-HEADS: LaBraM - CBraMod'):
            return abl(sp, 'labram', 'zero', 'ALL-HEADS') - abl(sp, 'cbramod', 'zero', 'ALL-HEADS')
        if part.startswith('patching ALL-HEADS: LaBraM - CBraMod'):
            return agg(sp, 'labram', 'ALL-HEADS') - agg(sp, 'cbramod', 'ALL-HEADS')
        if part.startswith('patching L01-FFN: LaBraM - CBraMod'):
            return agg(sp, 'labram', 'L01-FFN') - agg(sp, 'cbramod', 'L01-FFN')
        mt = re.match(r'tracing L01-FFN, alpha (\d): CBraMod - LaBraM', part)
        if mt:
            a = f'{mt.group(1)}.0'
            return trc(sp, 'cbramod', a, 'L01-FFN', 'recovery_fixed_pct') - trc(sp, 'labram', a, 'L01-FFN', 'recovery_fixed_pct')
        mt = re.match(r'LaBraM all heads - \(A \+ B\), (zero|activation_patching|tracing)(?:, alpha (\d))?', part)
        if mt:
            return coll(sp, mt.group(1), f'{mt.group(2)}.0' if mt.group(2) else '')
        if 'first one-second position, minimum over the 13 depths' in part:
            return min(agg(sp, m, f'D{d:02d}-T1', 'residual') for d in range(13))
        if 'strongest single head' in part:
            a = [r for r in rows(f'{SPLIT[sp]}/{m}/activation_patching/main_primary/aggregate_primary.csv') if r['test_family'] == 'single_heads']
            return max(fl(r['normalized_transfer_pooled']) for r in a)
        mt = re.match(r'(?:CBraMod|LaBraM-Base) (\S+): \|pattern\| and \|value - whole head\|', part)
        if mt:                                              # protocol: |pattern-only| < 1 point and |value-only - whole head| < 1 point
            h = mt.group(1)
            v = {x: agg(sp, m, f'{h}/{x}', 'selected_heads') for x in ('full', 'pattern', 'value')}
            return 100 * max(abs(v['pattern']), abs(v['value'] - v['full']))
        mt = re.match(r'(CBraMod|LaBraM-Base), tracing alpha (\d): ALL-FFN - ALL-HEADS \(fixed-margin IE, logit\)', part)
        if mt:
            a = f'{mt.group(2)}.0'
            return trc(sp, m, a, 'ALL-FFN', 'ie_fixed_subject_mean_logit') - trc(sp, m, a, 'ALL-HEADS', 'ie_fixed_subject_mean_logit')
        raise KeyError(part)

    for r in f:
        for sp in ('validation', 'test'):
            e = expected(r['part'], sp)
            if e is None:
                NOTES.append(f"findings: '{r['part']}' ({sp}) records {r['value_' + sp]}; F7 criteria combine two quantities (|pattern| and |value - full|) and are not recomputed here")
                continue
            check(abs(fl(r['value_' + sp]) - e) <= tol(r['value_' + sp]), 'findings', f"findings {r['finding']} '{r['part']}' {sp}: recorded {r['value_' + sp]} vs recomputed {e!r}")


# ---- 6. CI plausibility (warnings) --------------------------------------------------------------------------------------
def ci_triples(name):
    out = list(csv.DictReader(open(ASSETS / 'tables' / name, newline='')))
    cols = list(out[0].keys())
    triples = []
    for c in cols:
        if c.endswith('_ci_low') and c[:-7] in cols and c[:-7] + '_ci_high' in cols:
            triples.append((c[:-7], c, c[:-7] + '_ci_high'))
        for pre in ('joint', 'separate_1', 'separate_2'):
            if c == f'{pre}_value':
                triples.append((c, f'{pre}_ci_low', f'{pre}_ci_high'))
    for est, lo, hi in [('ba_loss_subject_mean_pp', 'ba_loss_subject_mean_ci_low_pp', 'ba_loss_subject_mean_ci_high_pp'),
                        ('ie_fixed_subject_mean_logit', 'ie_fixed_ci_low_logit', 'ie_fixed_ci_high_logit'),
                        ('te_fixed_subject_mean_logit', 'te_fixed_ci_low_logit', 'te_fixed_ci_high_logit'),
                        ('ba_recovery_subject_mean_pp', 'ba_recovery_ci_low_pp', 'ba_recovery_ci_high_pp'),
                        ('joint_minus_sum', 'joint_minus_sum_ci_low', 'joint_minus_sum_ci_high'), ('normalized_transfer', 'ci_low', 'ci_high'),
                        ('value_validation', 'ci_low_validation', 'ci_high_validation'), ('value_test', 'ci_low_test', 'ci_high_test')]:
        if est in cols and lo in cols and hi in cols:
            triples.append((est, lo, hi))
    for r in out:
        for est, lo, hi in triples:
            v, a, b = fl(r[est]), fl(r[lo]), fl(r[hi])
            if any(math.isnan(x) for x in (v, a, b)):
                continue
            COUNT['ci_triples'] += 1
            ident = ' '.join(r.get(k, '') for k in ('row_type', 'model', 'split', 'method', 'alpha', 'direction', 'component', 'target_id', 'head', 'name', 'criterion') if r.get(k, ''))
            if not (a <= v <= b):
                WARNINGS.append(f'{name}: {est} = {v:.6g} lies outside its 95% CI [{a:.6g}, {b:.6g}] ({ident})')
            lw, uw = v - a, b - v
            if min(lw, uw) > 0 and max(lw, uw) > 20 * min(lw, uw) and max(lw, uw) > 0.05 * max(1.0, abs(v)):
                WARNINGS.append(f'{name}: {est} = {v:.6g} has an extremely asymmetric 95% CI [{a:.6g}, {b:.6g}] '
                                f'(half-widths {lw:.3g} / {uw:.3g}) ({ident}): as exported, not changed')


# ---- figure data -------------------------------------------------------------------------------------------------------
def figure_data():
    folder = ASSETS / 'figures' / 'source_data'
    n = 0
    for path in sorted(folder.glob('*.csv')):
        for r in csv.DictReader(open(path, newline='')):
            src = json.loads(r['sources'])
            s = find(src['main']['file'], src['main']['key'])
            scale = fl(r['scale'])
            for oc, sc in (('value', r['value_column']), ('ci_low', r['ci_low_column']), ('ci_high', r['ci_high_column'])):
                if not sc:
                    check(r[oc] == '', 'figure', f'{path.name}: {oc} without a source column')
                    continue
                check(same(r[oc], scale * fl(s[sc]), rel=1e-12, abs_=1e-15) or (r[oc] == '' and s[sc] == ''), 'figure',
                      f"{path.name}: {r['panel']} {r['series']} {r['item']} {oc}={r[oc]} vs {scale:g} x {src['main']['file']}[{sc}]={s[sc]}")
            if r['q_column']:
                check(same(r['q'], s[r['q_column']]), 'figure', f"{path.name}: {r['panel']} {r['item']} q={r['q']} vs {s[r['q_column']]}")
            n += 1
    return n


def main():
    names = sorted(p.name for p in (ASSETS / 'tables').glob('table_*.csv'))
    counts = {n: validate_table(n) for n in names}
    consistency()
    head_groups_vs_tables()
    findings()
    for n in names:
        if n != 'table_13_experimental_settings.csv':
            ci_triples(n)
    nfig = figure_data() if (ASSETS / 'figures' / 'source_data').is_dir() else 0
    lines = ['# Validation of the final-report tables and figure data', '',
             'Written by `python final_report_assets/scripts/validate.py`, an implementation separate from the builders: it reads every source',
             'file with the csv module, re-derives each value from the row named in the `sources` column, and checks consistency across the',
             'exported files. Nothing in `results/` or `results_test/` is modified; inconsistencies are reported here, not resolved.',
             'Copied values must equal their source cell exactly. Cross-file checks allow the rounding of the less precise of the two written',
             f'values or a relative difference of {REL_RECOMPUTE:g} (one quantity recomputed elsewhere by a different summation order).', '',
             f'**Result: {"PASS" if not ERRORS else "FAIL"}** ({len(ERRORS)} mismatches, {len(WARNINGS)} warnings).', '',
             '| check | count |', '|---|---:|']
    for k, v in COUNT.items():
        lines.append(f'| {k} | {v} |')
    lines += ['', '| table | rows |', '|---|---:|'] + [f'| {n} | {c} |' for n, c in counts.items()] + [f'| figure source data rows | {nfig} |', '']
    lines += ['## Mismatches', ''] + ([f'- {e}' for e in ERRORS] or ['None.']) + ['']
    lines += ['## Warnings (values as exported; reported, not changed)', ''] + ([f'- {w}' for w in WARNINGS] or ['None.']) + ['']
    lines += ['## Notes', ''] + ([f'- {n}' for n in NOTES] or ['None.']) + ['']
    (ASSETS / 'VALIDATION.md').write_text('\n'.join(lines))
    print('\n'.join(lines[6:8]))
    for e in ERRORS[:40]:
        print('ERROR', e)
    for w in WARNINGS[:40]:
        print('WARN ', w)
    sys.exit(1 if ERRORS else 0)


if __name__ == '__main__':
    main()
