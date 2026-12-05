"""Activation patching (natural cross-trial), shared by notebooks final_reproduction/04 (CBraMod) and labram/05 (LaBraM-Base).

Run with `%run -i` after the model's engine (final_engine.py / labram_engine.py) and its setup functions, with MODEL_KEY set.
The engine's OUT (the completed three-method study) is only read; every output goes to PATCH_OUT. Model-specific hooks
(capture_all, state_index, head_value, head_patch_ok, position_tests) are defined in each notebook. Validation split only:
the test split is never read. Specification: activation_patching_plan.md (repository root).
"""
import linecache

# ==== settings (activation_patching_plan.md) ==========================================================================
PATCH_SEED = 7150                       # pair sampling, control donors and the subject bootstrap
CAP, RESIDUAL_CAP, SELECTED_CAP = 30, 5, 10      # pairs per subject and direction (nested subsets)
MIN_GAP = 1.0                           # m(source) - m(base) >= 1 logit in BOTH models, m(z) = z[source_class] - z[base_class]
N_TOP_HEADS = 3
N_DEPTHS = 13                           # input of block 1 + outputs of the 12 blocks
PRIMARY = [(0, 1), (1, 0), (2, 3), (3, 2)]                                         # (base_class, source_class)
EXPLORATORY = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)]
RUNS = {0: (4, 8, 12), 1: (4, 8, 12), 2: (6, 10, 14), 3: (6, 10, 14)}             # imagery runs of each class
MATCHED_RUN = {4: 6, 8: 10, 12: 14, 6: 4, 10: 8, 14: 12}                           # same ordinal run of the other task
FAMILIES = ['main_primary', 'residual', 'selected_heads', 'main_exploratory']      # run order of the plan
PLANNED_ROWS = {'cbramod': dict(main_primary=644, residual=3588, selected_heads=864, main_exploratory=1288),
                'labram': dict(main_primary=636, residual=3588, selected_heads=864, main_exploratory=1272)}
PLAN_VAL_IDS_SHA256 = '95a56a968557f11549075a43e2dba16124881b866755c13c7be4d285c2414f59'
PLAN_VAL_DATA_SHA256_AS_PRINTED = '3b958f75fd795c943b88950a5a18052d2755276a9844a69fdda760138318'   # 60 hex digits in the plan
MODEL_NAMES = {'cbramod': 'CBraMod', 'labram': 'LaBraM-Base'}
SHORT = ['L fist', 'R fist', 'fists', 'feet']

MODEL_ROOTS = {'cbramod': PROJECT, 'labram': Path(os.environ.get('LABRAM_PROJECT_DIR', PROJECT.parent / 'LaBraM-MI')).resolve()}
STUDY_DIRS = {k: v / 'results' / 'final_three_methods' / f'seed_{SEED}' / 'validation' for k, v in MODEL_ROOTS.items()}   # read only
PATCH_DIRS = {k: v / 'results' / 'activation_patching' / f'seed_{SEED}' / 'validation' for k, v in MODEL_ROOTS.items()}
PATCH_OUT = PATCH_DIRS[MODEL_KEY]
COMPARISON_DIR = PATCH_DIRS['labram'] / 'comparison'      # cross-model tables and figures (written by the LaBraM notebook)
PLAN_FILE = REPO_ROOT / 'activation_patching_plan.md'
assert OUT != PATCH_OUT and not PATCH_OUT.is_relative_to(OUT)


def direction_name(b, s):
    return f'{CLASS_NAMES[b]}<-{CLASS_NAMES[s]}'


def stable_seed(*parts):
    """64-bit seed of a text key: SHA-256 of 'PATCH_SEED|part|...' (Python's hash() changes per process)."""
    return int.from_bytes(hashlib.sha256('|'.join(map(str, (PATCH_SEED, *parts))).encode()).digest()[:8], 'little')


def save_patch_checks():
    write_json(PATCH_OUT / 'checks.json', dict(split='val', model=MODEL_KEY, device=DEVICE_NAME, tolerances=dict(atol=ATOL, rtol=RTOL),
                                                n_checks=len(CHECKS), all_passed=all(c['passed'] for c in CHECKS), checks=CHECKS,
                                                updated_utc=now_utc()))


def stop_if_patch_failed(what):
    save_patch_checks()
    failed = [c['name'] for c in CHECKS if not c['passed']]
    if failed:
        raise RuntimeError(f'Checks failed: {failed}. {what}')


def load_functions(notebook, names):
    """Define the named top-level functions of a notebook's code cells here, from their unchanged source (reuse, no copy)."""
    text = '\n'.join(''.join(c['source']) for c in json.loads(Path(notebook).read_text())['cells'] if c['cell_type'] == 'code')
    text = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith(('%', '!')))
    nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    lines = text.splitlines()
    for name in names:
        start = min([d.lineno for d in nodes[name].decorator_list] + [nodes[name].lineno])
        src = '\n'.join(lines[start - 1:nodes[name].end_lineno]) + '\n'
        fname = f'<{Path(notebook).name}:{name}>'
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)       # inspect.getsource works on them
        exec(compile(src, fname, 'exec'), globals())
    return {n: sha256_text(ast.dump(nodes[n])) for n in names}


def official_electrodes():
    """The 64 stored channels in order: selected_channels of the official CBraMod preprocessing_physio.py
    (raw.pick_channels(selected_channels, ordered=True)); 'Fc5.' -> 'FC5', 'Fcz.' -> 'FCz', 'Fp1.' -> 'Fp1'."""
    path = CBRAMOD_SRC / 'preprocessing' / 'preprocessing_physio.py'
    text = path.read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'selected_channels')
    labels = ast.literal_eval(node.value)
    assert 'raw.pick_channels(selected_channels, ordered=True)' in text and 'data = data.reshape(bz, ch_nums, 4, 200)' in text
    names = []
    for label in labels:
        n = label.strip('.').upper()
        n = n[:-1] + 'z' if n.endswith('Z') else n
        names.append('Fp' + n[2:] if n.startswith('FP') else n)
    return labels, names


# ==== data identity and the shared pair manifest =======================================================================
def check_plan_hashes():
    """Validation IDs and data equal the plan's values and both completed studies' run configs."""
    recorded = {k: json.loads((STUDY_DIRS[k] / 'run_config.json').read_text())['shared'] for k in STUDY_DIRS}
    actual = DATA_HASHES['val_data_sha256']
    ok = (DATA_HASHES['val_trial_ids_sha256'] == PLAN_VAL_IDS_SHA256 and all(r['val_trial_ids_sha256'] == PLAN_VAL_IDS_SHA256 for r in recorded.values())
          and all(r['val_data_sha256'] == actual for r in recorded.values()) and actual.replace('ef4a', '', 1) == PLAN_VAL_DATA_SHA256_AS_PRINTED)
    record_check('validation_ids_and_data_identical_to_the_plan_and_both_completed_studies', ok, **DATA_HASHES,
                 note='the plan prints the data SHA-256 without the 4 characters "ef4a" (60 hex digits); the 64-digit value recorded '
                      'by both completed studies is verified')


def load_both_clean():
    """Clean validation logits of both completed studies (baseline/clean_logits.npz), aligned by trial ID; each file's SHA-256
    equals its run_config; this model's file equals the logits just recomputed (CLEAN), bit for bit."""
    clean = {}
    for key, folder in STUDY_DIRS.items():
        path = folder / 'baseline' / 'clean_logits.npz'
        with np.load(path) as f:
            logits, ids = f['logits'], f['trial_ids'].tolist()
        shared = json.loads((folder / 'run_config.json').read_text())['shared']
        pos = {t: i for i, t in enumerate(ids)}
        ok = (len(pos) == len(ids) == N and set(pos) == set(EVAL.trial_id) and hashlib.sha256(logits.tobytes()).hexdigest() == shared['clean_logits_sha256']
              and all(shared[k] == DATA_HASHES[k] for k in ('val_trial_ids_sha256', 'val_data_sha256')))
        record_check(f'{key}_saved_clean_logits_match_its_run_config', ok, file=rel(path), sha256=shared['clean_logits_sha256'])
        clean[key] = logits[[pos[t] for t in EVAL.trial_id]]
    record_check('own_clean_logits_recomputed_bit_identical_to_the_saved_ones', np.array_equal(clean[MODEL_KEY], CLEAN))
    return clean


def build_pairs():
    """The one deterministic pair manifest (identical for both models): eligible ordered (base, source) pairs per family,
    direction and subject, a seeded cap of 30 with nested 5 / 10 subsets, and one same-class control donor per pair."""
    clean = load_both_clean()
    trials = EVAL.reset_index(names='row')[['row', 'trial_id', 'subject_id', 'run', 'label_id']]
    for key, z in clean.items():
        trials[f'{key}_correct'] = z.argmax(1) == Y
    trials['correct_both'] = trials.cbramod_correct & trials.labram_correct
    pairs, strata, bias = [], [], []
    for family, directions in (('primary', PRIMARY), ('exploratory', EXPLORATORY)):
        for b, s in directions:
            d = direction_name(b, s)
            bases = trials[trials.label_id == b].assign(source_run=lambda t: t.run if family == 'primary' else t.run.map(MATCHED_RUN))
            cand = bases.merge(trials[trials.label_id == s], left_on=['subject_id', 'source_run'], right_on=['subject_id', 'run'],
                               suffixes=('_base', '_source')).sort_values(['row_base', 'row_source'], ignore_index=True)
            for key, z in clean.items():
                z, rb, rs = z.astype(np.float64), cand.row_base.to_numpy(), cand.row_source.to_numpy()
                cand[f'{key}_m_base'] = z[rb, s] - z[rb, b]
                cand[f'{key}_m_source'] = z[rs, s] - z[rs, b]
                cand[f'{key}_gap'] = cand[f'{key}_m_source'] - cand[f'{key}_m_base']
            cand['jointly_correct'] = cand.correct_both_base & cand.correct_both_source
            cand['eligible'] = cand.jointly_correct & (cand.cbramod_gap >= MIN_GAP) & (cand.labram_gap >= MIN_GAP)
            chosen = []
            for subject in SUBJECTS:
                c = cand[cand.subject_id == subject]
                e = c[c.eligible]
                order = np.random.default_rng(stable_seed('pairs', family, d, subject)).permutation(len(e))
                sel = e.iloc[order[:CAP]].assign(rank_in_stratum=np.arange(min(CAP, len(e))), n_eligible_in_stratum=len(e))
                donors = []
                for r in sel.itertuples():
                    pool = trials[(trials.subject_id == subject) & (trials.run == r.run_base) & (trials.label_id == b)
                                  & trials.correct_both & (trials.row != r.row_base)]
                    k = np.random.default_rng(stable_seed('control', r.trial_id_base, r.trial_id_source)).integers(len(pool)) if len(pool) else -1
                    donors.append(pool.iloc[k] if k >= 0 else None)
                sel = sel.assign(control_row=[-1 if x is None else int(x.row) for x in donors],
                                 control_trial_id=['' if x is None else x.trial_id for x in donors])
                chosen.append(sel)
                jc = c[c.jointly_correct]
                strata.append(dict(family=family, direction=d, subject_id=subject, n_same_run_candidates=len(c), n_jointly_correct=len(jc),
                                   n_gap_below_1_cbramod_only=int(((jc.cbramod_gap < MIN_GAP) & (jc.labram_gap >= MIN_GAP)).sum()),
                                   n_gap_below_1_labram_only=int(((jc.labram_gap < MIN_GAP) & (jc.cbramod_gap >= MIN_GAP)).sum()),
                                   n_gap_below_1_both=int(((jc.cbramod_gap < MIN_GAP) & (jc.labram_gap < MIN_GAP)).sum()),
                                   n_eligible=len(e), n_selected=len(sel), n_matched_control=int((sel.control_row >= 0).sum()),
                                   n_residual_subset=min(RESIDUAL_CAP, len(sel)), n_selected_head_subset=min(SELECTED_CAP, len(sel)),
                                   stratum_status='empty' if len(sel) == 0 else 'undersized (< 30 eligible)' if len(sel) < CAP else 'full'))
            chosen = pd.concat(chosen, ignore_index=True)
            stages = [('same-run candidates' if family == 'primary' else 'matched-run candidates', cand), ('jointly correct', cand[cand.jointly_correct]),
                      ('eligible: gap >= 1 in both models', cand[cand.eligible]), ('selected (cap 30)', chosen),
                      ('residual subset (cap 5)', chosen[chosen.rank_in_stratum < RESIDUAL_CAP]),
                      ('selected-head subset (cap 10)', chosen[chosen.rank_in_stratum < SELECTED_CAP])]
            for stage, t in stages:
                bias.append(dict(family=family, direction=d, stage=stage, n_pairs=len(t), n_subjects=t.subject_id.nunique(),
                                 n_unique_bases=t.row_base.nunique(), n_unique_sources=t.row_source.nunique(),
                                 **{f'{k}_{q}_mean_logit': t[f'{k}_{q}'].mean() for k in ('cbramod', 'labram') for q in ('gap', 'm_base', 'm_source')}))
            pairs.append(chosen.assign(family=family, direction=d, base_class=b, source_class=s))
    P = pd.concat(pairs, ignore_index=True).astype({'control_row': int, 'base_class': int, 'source_class': int, 'rank_in_stratum': int})
    P.insert(0, 'pair_id', [f'P{i + 1:05d}' for i in range(len(P))])
    P['matched_control'] = P.control_row >= 0
    P['in_residual_subset'] = (P.family == 'primary') & (P.rank_in_stratum < RESIDUAL_CAP)
    P['in_selected_head_subset'] = (P.family == 'primary') & (P.rank_in_stratum < SELECTED_CAP)
    r = P.control_row.clip(lower=0).to_numpy()
    for key, z in clean.items():
        z = z.astype(np.float64)
        P[f'{key}_m_control'] = np.where(P.matched_control, z[r, P.source_class.to_numpy()] - z[r, P.base_class.to_numpy()], np.nan)
    P = P.rename(columns=dict(row_base='base_row', row_source='source_row', trial_id_base='base_trial_id', trial_id_source='source_trial_id',
                              run_base='base_run'))
    P['seed'] = PATCH_SEED
    cols = ['pair_id', 'family', 'direction', 'base_class', 'source_class', 'subject_id', 'base_run', 'source_run', 'base_trial_id', 'source_trial_id',
            'control_trial_id', 'base_row', 'source_row', 'control_row', 'matched_control', 'rank_in_stratum', 'n_eligible_in_stratum',
            'in_residual_subset', 'in_selected_head_subset', *[f'{k}_{q}' for k in ('cbramod', 'labram') for q in ('m_base', 'm_source', 'gap', 'm_control')],
            'seed']
    correctness = pd.DataFrame([dict(label_id=c, label_name=CLASS_NAMES[c], n_trials=int((Y == c).sum()),
                                     cbramod_correct_frac=trials.cbramod_correct[Y == c].mean(), labram_correct_frac=trials.labram_correct[Y == c].mean(),
                                     both_correct_frac=trials.correct_both[Y == c].mean()) for c in range(N_CLASSES)])
    return P[cols], pd.DataFrame(strata), pd.DataFrame(bias), correctness


def register_pairs():
    """Build and save the pair manifest (pairs/), check it (donors, eligibility, caps, identity across models)."""
    global PAIRS, PAIRS_SHA256
    P, strata, bias, correctness = build_pairs()
    folder = PATCH_OUT / 'pairs'
    for name, df in (('pair_manifest.csv', P), ('strata.csv', strata), ('selection_bias.csv', bias), ('joint_correctness.csv', correctness)):
        write_csv(folder / name, df)
    PAIRS = pd.read_csv(folder / 'pair_manifest.csv', keep_default_na=False, na_values=[''])
    PAIRS_SHA256 = sha256_file(folder / 'pair_manifest.csv')
    t = EVAL.set_index('trial_id')
    m = PAIRS[PAIRS.matched_control]
    pred = {k: v.argmax(1) for k, v in load_both_clean_quiet().items()}
    rows = lambda col: PAIRS[col].to_numpy()
    ok_pairs = (all(t.loc[PAIRS.base_trial_id, 'label_id'].to_numpy() == rows('base_class'))
                and all(t.loc[PAIRS.source_trial_id, 'label_id'].to_numpy() == rows('source_class'))
                and all(t.loc[PAIRS.base_trial_id, 'subject_id'].to_numpy() == t.loc[PAIRS.source_trial_id, 'subject_id'].to_numpy())
                and all(EVAL.trial_id.to_numpy()[rows('base_row')] == rows('base_trial_id'))
                and all(np.where(PAIRS.family == 'primary', PAIRS.base_run == PAIRS.source_run, PAIRS.base_run.map(MATCHED_RUN) == PAIRS.source_run))
                and all((PAIRS[f'{k}_gap'] >= MIN_GAP).all() for k in ('cbramod', 'labram'))
                and all((pred[k][rows(c)] == Y[rows(c)]).all() for k in pred for c in ('base_row', 'source_row'))
                and not PAIRS.duplicated(['family', 'direction', 'base_trial_id', 'source_trial_id']).any()
                and PAIRS.groupby(['family', 'direction', 'subject_id']).size().max() <= CAP)
    record_check('pairs_jointly_correct_same_subject_run_rule_gap_at_least_1_unique_capped', ok_pairs, n_pairs=len(PAIRS),
                 per_family=PAIRS.family.value_counts().to_dict())
    ok_controls = (all(m.control_trial_id != m.base_trial_id) and all(t.loc[m.control_trial_id, 'label_id'].to_numpy() == m.base_class.to_numpy())
                   and all(t.loc[m.control_trial_id, 'subject_id'].to_numpy() == m.subject_id.to_numpy())
                   and all(t.loc[m.control_trial_id, 'run'].to_numpy() == m.base_run.to_numpy())
                   and all((pred[k][m.control_row] == Y[m.control_row]).all() for k in pred))
    record_check('control_donors_distinct_same_class_subject_run_jointly_correct', ok_controls, n_matched=len(m), n_unmatched=int((~PAIRS.matched_control).sum()))
    nested = PAIRS[PAIRS.family == 'primary']
    record_check('nested_subsets_5_within_10_within_30', bool((~nested.in_residual_subset | nested.in_selected_head_subset).all())
                 and nested.groupby(['direction', 'subject_id']).in_residual_subset.sum().max() <= RESIDUAL_CAP
                 and nested.groupby(['direction', 'subject_id']).in_selected_head_subset.sum().max() <= SELECTED_CAP)
    other = PATCH_DIRS['labram' if MODEL_KEY == 'cbramod' else 'cbramod'] / 'pairs' / 'pair_manifest.csv'
    record_check('pair_manifest_identical_across_models', not other.is_file() or sha256_file(other) == PAIRS_SHA256, sha256=PAIRS_SHA256,
                 other_model_manifest=rel(other) if other.is_file() else 'not yet built (the other notebook checks it)')
    flagged = strata[strata.stratum_status != 'full']
    print(f'pairs: {len(PAIRS)} ({PAIRS.family.value_counts().to_dict()}); matched controls {int(PAIRS.matched_control.sum())}; '
          f'strata empty {int((strata.stratum_status == "empty").sum())}, undersized {int(flagged.stratum_status.str.startswith("under").sum())} of {len(strata)}')
    return strata, bias, correctness


def load_both_clean_quiet():
    out = {}
    for key, folder in STUDY_DIRS.items():
        with np.load(folder / 'baseline' / 'clean_logits.npz') as f:
            pos = {t: i for i, t in enumerate(f['trial_ids'].tolist())}
            out[key] = f['logits'][[pos[t] for t in EVAL.trial_id]]
    return out


def family_pairs(family):
    P = PAIRS
    return {'main_primary': P[P.family == 'primary'], 'residual': P[P.in_residual_subset], 'selected_heads': P[P.in_selected_head_subset],
            'main_exploratory': P[P.family == 'exploratory']}[family].reset_index(drop=True)


def family_directions(family):
    return [direction_name(b, s) for b, s in (EXPLORATORY if family == 'main_exploratory' else PRIMARY)]


# ==== targets of the three sweeps =======================================================================================
def residual_targets():
    """897 targets: per depth (0 = input of block 1, d = output of block d) the full state, each electrode (all 4 times) and each
    one-second time position (all 64 electrodes)."""
    rows = []
    for depth in range(N_DEPTHS):
        rows.append(dict(target_id=f'D{depth:02d}-FULL', depth=depth, state_kind='full', position=-1, label='full state', test_family='residual_full'))
        rows += [dict(target_id=f'D{depth:02d}-E{c + 1:02d}', depth=depth, state_kind='electrode', position=c, label=ELECTRODES[c],
                      test_family='residual_electrode') for c in range(N_CHANNELS)]
        rows += [dict(target_id=f'D{depth:02d}-T{s + 1}', depth=depth, state_kind='time', position=s, label=f'{s}-{s + 1} s',
                      test_family='residual_time') for s in range(N_PATCHES)]
    return pd.DataFrame(rows).assign(target_order=lambda t: range(len(t)))


def selected_head_targets(heads):
    """72 targets per selected head: AV from the source, pattern only (A_src V_base), value only (A_base V_src), A_src V_src,
    then AV at each electrode (all 4 times) and each time position (all 64 electrodes) of the query / output positions."""
    rows = []
    for hid in heads:
        rows += [dict(target_id=f'{hid}/{v}', head=hid, variant=v, position=-1, label=v, test_family='selected_head_mechanism')
                 for v in ('full', 'pattern', 'value', 'pattern+value')]
        rows += [dict(target_id=f'{hid}/E{c + 1:02d}', head=hid, variant='electrode', position=c, label=ELECTRODES[c],
                      test_family='selected_head_electrode') for c in range(N_CHANNELS)]
        rows += [dict(target_id=f'{hid}/T{s + 1}', head=hid, variant='time', position=s, label=f'{s}-{s + 1} s',
                      test_family='selected_head_time') for s in range(N_PATCHES)]
    return pd.DataFrame(rows).assign(target_order=lambda t: range(len(t)))


def register_targets(table, kind):
    for r in table.to_dict('records'):
        TARGET_INFO[r['target_id']] = dict(r, kind=kind)


def main_target_table():
    """The exact targets.csv of the completed study (IDs, order, membership), identical to the engine's rebuilt list."""
    table = pd.read_csv(OUT / 'targets.csv', keep_default_na=False)
    record_check('main_targets_are_the_completed_studys_targets_csv', table.target_id.tolist() == TARGET_IDS and
                 sha256_file(OUT / 'targets.csv') == TARGETS_SHA256, n_targets=len(table), sha256=TARGETS_SHA256)
    return table


# ==== interventions =====================================================================================================
def state_site(depth):
    return ('IN',) if depth == 0 else ('STATE', depth - 1)


@contextmanager
def state_patch(depth, index, value, records=None):
    """Residual-state patch: depth 0 = the input of block 1 (forward pre-hook), depth d = the output of block d (forward hook).
    index None: the whole state becomes `value`; otherwise only state[index] is taken from `value`, the rest is the run's own."""
    def new_state(own):
        assert own.shape == value.shape and own.dtype == value.dtype
        if index is None:
            new = value
        else:
            new = own.clone()
            new[index] = value[index]
        if records is not None:
            records['state'] = dict(calls=records.get('state', {}).get('calls', 0) + 1, own=own, new=new)
        return new
    if depth == 0:
        handle = LAYERS[0].register_forward_pre_hook(lambda module, args: (new_state(args[0]), *args[1:]))
    else:
        handle = LAYERS[depth - 1].register_forward_hook(lambda module, args, output: new_state(output))
    try:
        yield
    finally:
        handle.remove()


def state_patch_ok(t, records, value):
    """The hook fired once; the selected slice equals the source's, every other position is the run's own (bit for bit)."""
    r = records.get('state')
    if r is None or r['calls'] != 1 or set(records) != {'state'}:
        return False
    if t['state_kind'] == 'full':
        return r['new'] is value
    mask = torch.zeros(r['own'].shape[1:], dtype=torch.bool, device=r['own'].device)
    mask[state_index(t['state_kind'], t['position'])[1:]] = True
    return bool(torch.equal(r['new'][:, mask], value[:, mask]) and torch.equal(r['new'][:, ~mask], r['own'][:, ~mask]))


def patch_context(tid, donor, base, records):
    """The patched run of target `tid`: activations of the donor run (cache) replace the base run's at the target only."""
    t = TARGET_INFO[tid]
    if t['kind'] == 'main':
        return restoration(tid, donor, records)
    if t['kind'] == 'state':
        return state_patch(t['depth'], state_index(t['state_kind'], t['position']), donor[state_site(t['depth'])], records)
    records['value'] = value = head_value(t, donor, base)
    return group_intervention([t['head']], 'mean', values={t['head']: value}, records=records)


def patch_ok(tid, records, donor, base):
    t = TARGET_INFO[tid]
    if t['kind'] == 'main':
        return restoration_ok(tid, records, donor, corrupt_calls=0)
    if t['kind'] == 'state':
        return state_patch_ok(t, records, donor[state_site(t['depth'])])
    return head_patch_ok(t, records, donor, base)


@torch.inference_mode()
def patch_batch(rows, target_ids, heads=()):
    """One batch of pairs: clean runs of the bases, sources and control donors (activations cached), then for every target one
    real (source -> base) and one control (donor -> base) patched run, each from an independent clean base run. Every patched
    run is checked (patch_ok) and leaves no hook behind. Unmatched pairs use the base as its own donor; their control is NaN."""
    matched = rows.matched_control.to_numpy()
    x = {'base': rows.base_row.to_numpy().copy(), 'source': rows.source_row.to_numpy().copy(), 'control': np.where(matched, rows.control_row, rows.base_row)}
    xb = X_VAL[x['base']].to(DEVICE)
    caches, clean = {}, {}
    for name, idx in x.items():
        caches[name] = {}
        with capture_all(caches[name], heads):
            clean[name] = model(xb if name == 'base' else X_VAL[idx].to(DEVICE)).float().cpu()
    real = torch.empty(len(target_ids), len(rows), N_CLASSES)
    control = torch.empty(len(target_ids), len(rows), N_CLASSES)
    for k, tid in enumerate(target_ids):
        for out, donor in ((real, 'source'), (control, 'control')):
            rec = {}
            with patch_context(tid, caches[donor], caches['base'], rec):
                out[k] = model(xb).float().cpu()
            if not patch_ok(tid, rec, caches[donor], caches['base']) or hooks_left():
                raise RuntimeError(f'patch check failed: {tid} ({donor}), pairs {rows.pair_id.iloc[0]}..{rows.pair_id.iloc[-1]}')
    control[:, ~matched] = float('nan')
    clean['control'][~matched] = float('nan')
    return dict(base_clean=clean['base'].numpy(), source_clean=clean['source'].numpy(), control_clean=clean['control'].numpy(),
                real=real.numpy(), control=control.numpy())


INTERVENTION_CODE = ['capture_all', 'state_index', 'head_value', 'head_patch_ok', 'state_patch', 'state_patch_ok', 'patch_context',
                     'patch_ok', 'patch_batch', 'restoration', 'restoration_ok', 'replace_output', 'capture_activations', 'capture_heads',
                     'group_intervention', 'intervene']


def family_run_key(family, target_ids, pairs):
    return dict(model=MODEL_KEY, checkpoint_sha256=CKPT_SHA256, weights_sha256=WEIGHTS_SHA256, **DATA_HASHES, pairs_sha256=PAIRS_SHA256,
                family=family, pair_ids_sha256=sha256_text('\n'.join(pairs.pair_id)), targets_sha256=sha256_text('\n'.join(target_ids)),
                n_pairs=len(pairs), n_targets=len(target_ids), batch_size=BATCH_SIZE, patch_seed=PATCH_SEED, torch=torch.__version__,
                code_sha256=code_sha256(INTERVENTION_CODE))


def run_family(family, target_ids, heads=()):
    """Every batch of the family's pairs x all targets, persisted per batch (chunks/<family>/) with a resume fingerprint;
    complete batches of the same configuration are reused, a different configuration is refused. Then merged into
    logits/<family>.npz. Returns the merged arrays."""
    pairs = family_pairs(family)
    key = family_run_key(family, target_ids, pairs)
    fid = sha256_text(json.dumps(key, sort_keys=True))[:16]
    folder = PATCH_OUT / 'chunks' / family
    starts = list(range(0, len(pairs), BATCH_SIZE))
    done = 0
    for start in starts:
        meta_path = folder / f'{start:05d}.json'
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta['fingerprint_id'] != fid:
                raise RuntimeError(f'{rel(folder)} holds a run of another configuration ({meta["fingerprint_id"]} != {fid}); not mixed.')
            done += 1
            continue
        rows = pairs.iloc[start:start + BATCH_SIZE]
        torch.cuda.synchronize() if DEVICE.startswith('cuda') else None
        t0 = time.perf_counter()
        out = patch_batch(rows, target_ids, heads)
        seconds = time.perf_counter() - t0
        save_npz(folder / f'{start:05d}.npz', **out)
        write_json(meta_path, dict(fingerprint_id=fid, start=start, n_pairs=len(rows), seconds=seconds, finished_utc=now_utc(),
                                   peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if DEVICE.startswith('cuda') else None,
                                   peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        if (start // BATCH_SIZE) % 10 == 0 or start == starts[-1]:
            print(f'  {family}: batch {start // BATCH_SIZE + 1}/{len(starts)} ({seconds:.1f} s)', flush=True)
    metas = [json.loads((folder / f'{s:05d}.json').read_text()) for s in starts]
    parts = [dict(np.load(folder / f'{s:05d}.npz')) for s in starts]
    merged = {k: np.concatenate([p[k] for p in parts], axis=1 if k in ('real', 'control') else 0) for k in parts[0]}
    save_npz(PATCH_OUT / 'logits' / f'{family}.npz', pair_ids=pairs.pair_id.to_numpy().astype(str), target_ids=np.array(target_ids), **merged,
             axes=np.array('real/control: target, pair, class; *_clean: pair, class (rows of pairs/pair_manifest.csv for this family)'))
    record = dict(fingerprint_id=fid, run_key=key, n_batches=len(starts), resumed_batches=done, seconds=sum(m['seconds'] for m in metas),
                  max_peak_vram_mib=max((m['peak_vram_mib'] or 0) for m in metas), logits='logits/' + f'{family}.npz',
                  logits_sha256=sha256_file(PATCH_OUT / 'logits' / f'{family}.npz'))
    update_patch_config(f'family_{family}', record)
    record_check(f'{family}_complete_every_pair_and_target_finite_where_defined',
                 merged['real'].shape == (len(target_ids), len(pairs), N_CLASSES) and np.isfinite(merged['real']).all()
                 and np.isfinite(merged['control'][:, pairs.matched_control.to_numpy()]).all()
                 and np.isnan(merged['control'][:, ~pairs.matched_control.to_numpy()]).all(),
                 n_pairs=len(pairs), n_targets=len(target_ids), fingerprint_id=fid, batches=len(starts), resumed=done)
    clean_dev = float(np.abs(merged['base_clean'] - CLEAN[pairs.base_row.to_numpy()]).max())
    record_check(f'{family}_in_batch_clean_runs_reproduce_clean_logits', bool(close(torch.from_numpy(merged['base_clean']), torch.from_numpy(CLEAN[pairs.base_row.to_numpy()])))
                 and np.array_equal(merged['source_clean'].argmax(1), pairs.source_class.to_numpy()), max_abs_err=clean_dev)
    print(f'{family}: {len(pairs)} pairs x {len(target_ids)} targets x 2 (real, control); {record["seconds"] / 60:.1f} min of GPU work '
          f'({done} of {len(starts)} batches resumed)')
    return merged


def read_patch_config():
    path = PATCH_OUT / 'run_config.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def update_patch_config(section, record):
    config = read_patch_config()
    config[section] = json.loads(json.dumps(record, default=str))
    write_json(PATCH_OUT / 'run_config.json', config)


def load_logits(family, folder=None):
    with np.load((folder or PATCH_OUT) / 'logits' / f'{family}.npz') as f:
        return {k: f[k] for k in f.files}


# ==== metrics and statistics ============================================================================================
STATS = ['normalized_transfer_pooled', 'normalized_transfer_subject_balanced', 'normalized_transfer_matched_pooled',
         'normalized_transfer_matched_subject_balanced', 'normalized_control_matched_pooled', 'normalized_adjusted_pooled',
         'normalized_adjusted_subject_balanced', 'transfer_subject_mean_logit', 'control_subject_mean_logit', 'adjusted_subject_mean_logit']


def boot_weights():
    """[N_BOOTSTRAP, 19] resample counts of the 19 validation subjects (seed PATCH_SEED; the algorithm of bootstrap_ci). The same
    draws serve every family, direction, target and both models, so real and control pairs are resampled together."""
    n = len(SUBJECTS)
    draws = np.random.default_rng(PATCH_SEED).integers(0, n, size=(N_BOOTSTRAP, n))
    W = np.zeros((N_BOOTSTRAP, n))
    np.add.at(W, (np.repeat(np.arange(N_BOOTSTRAP), n), draws.ravel()), 1)
    return W


def pair_metrics(L, pairs):
    """m(z) = z[source_class] - z[base_class] per pair (float64): gap = m(clean source) - m(clean base); transfer = m(patched base)
    - m(clean base) [target, pair]; control = m(control-patched base) - m(clean base) (NaN for unmatched pairs)."""
    i, b, s = np.arange(len(pairs)), pairs.base_class.to_numpy(), pairs.source_class.to_numpy()
    m = lambda z: z[..., i, s].astype(np.float64) - z[..., i, b].astype(np.float64)
    base = m(L['base_clean'])
    return dict(gap=m(L['source_clean']) - base, transfer=m(L['real']) - base, control=m(L['control']) - base, pred=L['real'].argmax(-1),
                control_pred=np.where(np.isnan(L['control']).any(-1), -1, np.nan_to_num(L['control'], nan=0.0).argmax(-1)),
                b=b, s=s, matched=pairs.matched_control.to_numpy(), subject=pairs.subject_id.to_numpy(), direction=pairs.direction.to_numpy())


def subject_parts(M, sel, cols):
    """Per-subject sums over the pairs of one direction (rows = the 19 subjects; absent subjects are zero rows)."""
    G = np.zeros((len(SUBJECTS), sel.sum()))
    G[np.searchsorted(SUBJECTS, M['subject'][sel]), np.arange(sel.sum())] = 1.0
    mt = M['matched'][sel].astype(float)
    tr = M['transfer'][cols][:, sel]
    ct = np.where(M['matched'][sel], M['control'][cols][:, sel], 0.0)
    gap = M['gap'][sel]
    return dict(n=G.sum(1), nm=G @ mt, g=G @ gap, gm=G @ (gap * mt), t=(tr @ G.T).T, tm=((tr * mt) @ G.T).T, c=(ct @ G.T).T)


def stat_parts(p):
    """(numerator [19, T], denominator [19] or [19, T]) of every statistic: statistic = (w @ num) / (w @ den) with w = 1 (point
    estimate) or one row of the bootstrap counts. Subject-balanced = ratio of the equally weighted subject means."""
    n, nm = p['n'][:, None], p['nm'][:, None]
    pres, presm = (p['n'] > 0).astype(float), (p['nm'] > 0).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        mt, mg = np.where(n > 0, p['t'] / n, 0.0), np.where(p['n'] > 0, p['g'] / p['n'], 0.0)
        mtm, mgm = np.where(nm > 0, p['tm'] / nm, 0.0), np.where(p['nm'] > 0, p['gm'] / p['nm'], 0.0)
        mc = np.where(nm > 0, p['c'] / nm, 0.0)
    return {'normalized_transfer_pooled': (p['t'], p['g']), 'normalized_transfer_subject_balanced': (mt, mg),
            'normalized_transfer_matched_pooled': (p['tm'], p['gm']), 'normalized_transfer_matched_subject_balanced': (mtm, mgm),
            'normalized_control_matched_pooled': (p['c'], p['gm']), 'normalized_adjusted_pooled': (p['tm'] - p['c'], p['gm']),
            'normalized_adjusted_subject_balanced': (mtm - mc, mgm), 'transfer_subject_mean_logit': (mt, pres),
            'control_subject_mean_logit': (mc, presm), 'adjusted_subject_mean_logit': (mtm - mc, presm)}


def ratio(w, num, den):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (w @ num) / (w @ den)[..., None]


def direction_block(M, sel, cols, W):
    """Point estimates, bootstrap draws and sign-flip inputs of one direction for target columns `cols`."""
    p = subject_parts(M, sel, cols)
    parts = stat_parts(p)
    one = np.ones(len(SUBJECTS))
    point = {k: ratio(one, num, den) for k, (num, den) in parts.items()}
    boot = {k: ratio(W, num, den) for k, (num, den) in parts.items()}
    presm = p['nm'] > 0
    d = ((p['tm'] - p['c']) / np.where(presm, p['nm'], 1.0)[:, None])[presm]          # [subjects with matched pairs, T]
    return p, point, boot, d


def flip_columns(M, sel, cols):
    """Source-class flip, base retention, other-class flip (pair-pooled, and the source flip as an equal-subject mean), the same for
    the matched control runs, and the predicted-class counts (all bases are correctly predicted, so these are the transitions)."""
    pred, cpred = M['pred'][cols][:, sel], M['control_pred'][cols][:, sel]
    b, s, mt, subj = M['b'][sel], M['s'][sel], M['matched'][sel], M['subject'][sel]
    src, keep = pred == s, pred == b
    out = dict(source_flip_rate=src.mean(1), base_retention_rate=keep.mean(1), other_flip_rate=(~src & ~keep).mean(1),
               source_flip_rate_subject_mean=np.mean([src[:, subj == u].mean(1) for u in np.unique(subj)], axis=0))
    if mt.any():
        out.update(control_source_flip_rate=(cpred[:, mt] == s[mt]).mean(1), control_base_retention_rate=(cpred[:, mt] == b[mt]).mean(1),
                   control_other_flip_rate=((cpred[:, mt] != s[mt]) & (cpred[:, mt] != b[mt])).mean(1))
    else:
        out.update(control_source_flip_rate=np.nan, control_base_retention_rate=np.nan, control_other_flip_rate=np.nan)
    for c in range(N_CLASSES):
        out[f'n_pred_{CLASS_NAMES[c]}'] = (pred == c).sum(1)
        out[f'n_control_pred_{CLASS_NAMES[c]}'] = (cpred[:, mt] == c).sum(1)
    return out


def ci_columns(prefix, point, boot):
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {prefix: point, f'{prefix}_ci_low': lo, f'{prefix}_ci_high': hi}


def summarize_family(family, M, pairs, targets, block=64, aggregate=True):
    """Per-direction summary (one row per direction x target), equal-direction-weight aggregate over the family's directions (primary
    families only) and subject sums. Sign-flip p (exact over subjects with matched pairs) and BH q per direction x test family."""
    W = boot_weights()
    directions = family_directions(family)
    rows, agg_rows, subj_rows, pair_rows = [], [], [], []
    for start in range(0, len(targets), block):
        cols = np.arange(start, min(start + block, len(targets)))
        tb = targets.iloc[cols]
        acc_point, acc_boot, acc_flip, n_dir = {}, {}, {}, 0
        acc_counts = dict(n_pairs=0, n_matched=0, gap_sum_logit=0.0)
        for d in directions:
            sel = M['direction'] == d
            b, s = next((b, s) for b, s in PRIMARY + EXPLORATORY if direction_name(b, s) == d)
            base = dict(family=family, direction=d, base_class=CLASS_NAMES[b], source_class=CLASS_NAMES[s])
            if not sel.any():
                rows += [dict(base, target_id=t, target_order=o, test_family=f, status='empty: no eligible pairs', n_pairs=0)
                         for t, o, f in zip(tb.target_id, tb.target_order, tb.test_family)]
                continue
            p, point, boot, d_subj = direction_block(M, sel, cols, W)
            flips = flip_columns(M, sel, cols)
            tested = (tb.test_family != 'residual_full').to_numpy()
            pvals = np.full(len(cols), np.nan)
            if len(d_subj) and tested.any():
                pvals[tested] = np.concatenate([sign_flip_test(d_subj[:, tested][:, i:i + 64])[0] for i in range(0, tested.sum(), 64)])
            table = dict(base, target_id=tb.target_id.to_numpy(), target_order=tb.target_order.to_numpy(), test_family=tb.test_family.to_numpy(),
                         status='complete', n_pairs=int(sel.sum()), n_subjects=int((p['n'] > 0).sum()), n_matched=int(M['matched'][sel].sum()),
                         n_subjects_matched=int((p['nm'] > 0).sum()), gap_sum_logit=p['g'].sum(), gap_sum_matched_logit=p['gm'].sum(),
                         gap_mean_logit=p['g'].sum() / sel.sum(), transfer_mean_logit=p['t'].sum(0) / sel.sum(),
                         control_transfer_mean_logit=p['c'].sum(0) / max(M['matched'][sel].sum(), 1) if M['matched'][sel].any() else np.nan)
            for k in STATS:
                table.update(ci_columns(k, point[k], boot[k]))
            table.update(p_sign_flip=pvals, **flips)
            rows += pd.DataFrame(table).to_dict('records')
            present = np.flatnonzero(p['n'] > 0)
            if start == 0:
                pair_rows += [(d, SUBJECTS[u], int(p['n'][u]), int(p['nm'][u]), p['g'][u], p['gm'][u]) for u in present]
            for j, t in enumerate(tb.target_id):
                subj_rows += [(d, t, SUBJECTS[u], p['t'][u, j], p['tm'][u, j], p['c'][u, j]) for u in present]
            n_dir += 1
            for k in STATS:
                acc_point[k] = acc_point.get(k, 0) + point[k]
                acc_boot[k] = acc_boot.get(k, 0) + boot[k]
            for k, v in flips.items():
                if not k.startswith('n_'):
                    acc_flip[k] = acc_flip.get(k, 0) + np.asarray(v, dtype=float)
            acc_counts['n_pairs'] += int(sel.sum())
            acc_counts['n_matched'] += int(M['matched'][sel].sum())
            acc_counts['gap_sum_logit'] += p['g'].sum()
        if aggregate and n_dir:
            table = dict(family=family, direction=f'mean of {n_dir} primary directions (equal weight)', target_id=tb.target_id.to_numpy(),
                         target_order=tb.target_order.to_numpy(), test_family=tb.test_family.to_numpy(), n_directions=n_dir, **acc_counts)
            for k in STATS:
                table.update(ci_columns(k, acc_point[k] / n_dir, acc_boot[k] / n_dir))
            table.update({k: v / n_dir for k, v in acc_flip.items()})
            agg_rows += pd.DataFrame(table).to_dict('records')
    summary = pd.DataFrame(rows)
    summary['q_bh'] = np.nan
    for (d, f), g in summary[summary.p_sign_flip.notna()].groupby(['direction', 'test_family']):
        summary.loc[g.index, 'q_bh'] = bh_qvalues(g.p_sign_flip.to_numpy())
    summary['test_note'] = np.where(summary.test_family == 'residual_full', 'positive control, not tested',
                                    np.where(summary.test_family.str.startswith('selected_head'), 'exploratory: heads selected on this validation data',
                                             'exploratory (validation), exact sign-flip over subjects, BH per model x direction x family'))
    summary = summary.sort_values(['direction', 'target_order'], key=lambda c: c.map({d: i for i, d in enumerate(directions)}) if c.name == 'direction' else c,
                                  ignore_index=True)
    subj = pd.DataFrame(subj_rows, columns=['direction', 'target_id', 'subject_id', 'transfer_sum_logit', 'transfer_sum_matched_logit',
                                            'control_sum_matched_logit'])
    subj_pairs = pd.DataFrame(pair_rows, columns=['direction', 'subject_id', 'n_pairs', 'n_matched', 'gap_sum_logit', 'gap_sum_matched_logit'])
    return summary, pd.DataFrame(agg_rows), subj, subj_pairs


def head_ranking(aggregate, head_ids):
    """Single heads ranked by the signed equal-direction mean of the subject-balanced normalized transfer on the matched-control
    subset (unadjusted); ties by target order. The top N_TOP_HEADS are the selected heads."""
    a = aggregate[aggregate.target_id.isin(head_ids)].copy()
    a = a.sort_values(['normalized_transfer_matched_subject_balanced', 'target_order'], ascending=[False, True], ignore_index=True)
    a.insert(0, 'rank', np.arange(1, len(a) + 1))
    a['selected'] = a['rank'] <= N_TOP_HEADS
    return a


# ==== coverage ==========================================================================================================
def conditions_table(family_targets):
    """Every planned target-direction row with its pair counts and status ('complete', 'empty: no eligible pairs' or 'not run')."""
    rows = []
    for family, targets in family_targets.items():
        pairs = family_pairs(family)
        have = (PATCH_OUT / 'logits' / f'{family}.npz').is_file() and targets is not None
        for d in family_directions(family):
            sel = pairs.direction == d
            for t in (targets.target_id if targets is not None else [None] * 0):
                rows.append(dict(family=family, direction=d, target_id=t, n_pairs=int(sel.sum()), n_subjects=pairs[sel].subject_id.nunique(),
                                 n_matched=int(pairs[sel].matched_control.sum()),
                                 status='empty: no eligible pairs' if not sel.any() else 'complete' if have else 'not run'))
    return pd.DataFrame(rows)


def coverage_table(conditions, family_targets):
    rows = []
    for family in FAMILIES:
        c = conditions[conditions.family == family]
        targets = family_targets.get(family)
        rows.append(dict(family=family, directions=len(family_directions(family)), targets_per_direction=0 if targets is None else len(targets),
                         planned_rows=PLANNED_ROWS[MODEL_KEY][family], rows=len(c), complete=int((c.status == 'complete').sum()),
                         empty=int(c.status.str.startswith('empty').sum()), not_run=int((c.status == 'not run').sum()), failed=0,
                         control_rows=int(((c.status == 'complete') & (c.n_matched > 0)).sum()), pairs=len(family_pairs(family)),
                         matched_pairs=int(family_pairs(family).matched_control.sum())))
    return pd.DataFrame(rows)


# ==== pilot =============================================================================================================
def clone_tree(tree):
    return {k: clone_tree(v) if isinstance(v, dict) else v.clone() for k, v in tree.items()}


def tree_equal(a, b):
    return a.keys() == b.keys() and all(tree_equal(a[k], b[k]) if isinstance(a[k], dict) else torch.equal(a[k], b[k]) for k in a)


@torch.inference_mode()
def pilot_batch(rows, target_ids, heads):
    """patch_batch with a third, identity donor (the base itself) and per-pass timing; the clean caches are compared with a
    snapshot taken before any patched run."""
    matched = rows.matched_control.to_numpy()
    idx = {'base': rows.base_row.to_numpy().copy(), 'source': rows.source_row.to_numpy().copy(), 'control': np.where(matched, rows.control_row, rows.base_row)}
    xb = X_VAL[idx['base']].to(DEVICE)
    caches, clean = {}, {}
    for name, i in idx.items():
        caches[name] = {}
        with capture_all(caches[name], heads):
            clean[name] = model(xb if name == 'base' else X_VAL[i].to(DEVICE)).float().cpu()
    snapshot = {n: clone_tree(c) for n, c in caches.items()}
    out = {d: torch.empty(len(target_ids), len(rows), N_CLASSES) for d in ('source', 'control', 'base')}
    seconds, ok = np.zeros(len(target_ids)), np.ones(len(target_ids), dtype=bool)
    for k, tid in enumerate(target_ids):
        for donor in ('source', 'control', 'base'):
            rec, t0 = {}, time.perf_counter()
            with patch_context(tid, caches[donor], caches['base'], rec):
                out[donor][k] = model(xb).float().cpu()
            if donor != 'base':
                seconds[k] += time.perf_counter() - t0
            ok[k] &= patch_ok(tid, rec, caches[donor], caches['base']) and hooks_left() == 0
    isolated = all(tree_equal(snapshot[n], caches[n]) for n in caches)
    return clean, out, seconds, ok, isolated


def run_pilot(main_ids, pilot_head):
    """Deterministic pilot on <= 16 primary pairs of the pilot subjects (4 per direction): structural checks of every
    intervention type and the runtime per family. Outputs in pilot/ only."""
    pairs = family_pairs('residual')
    pairs = pairs[pairs.subject_id.isin(PILOT_SUBJECTS)].groupby('direction', sort=False).head(4).reset_index(drop=True)
    register_targets(selected_head_targets([pilot_head]), 'head')
    groups = {'main': list(main_ids), 'residual': [f'D{d:02d}-FULL' for d in range(N_DEPTHS)] + ['D00-E01', 'D06-E33', 'D12-E64', 'D00-T1', 'D06-T3', 'D12-T4'],
              'selected_heads': [f'{pilot_head}/{v}' for v in ('full', 'pattern', 'value', 'pattern+value', 'E01', 'E64', 'T1', 'T4')]}
    targets = [t for g in groups.values() for t in g]
    weights_before = weights_sha256()
    with torch.inference_mode():
        xb = X_VAL[pairs.base_row.to_numpy().copy()].to(DEVICE)
        clean = model(xb).float().cpu()
        with group_intervention(list(HEAD_LOOKUP), 'none'):
            noop = model(xb).float().cpu()
    record_check('pilot_hook_reconstruction_noop_all_heads', close(noop, clean), max_abs_err=max_err(noop, clean),
                 bitwise=bool(torch.equal(noop, clean)))
    c, out, seconds, ok, isolated = pilot_batch(pairs, targets, [pilot_head])
    _, out_rev, _, ok_rev, _ = pilot_batch(pairs, targets[::-1], [pilot_head])
    rows = []
    for k, tid in enumerate(targets):
        fam = next(g for g, ts in groups.items() if tid in ts)
        t = TARGET_INFO[tid]
        row = dict(family=fam, target_id=tid, checks_ok=bool(ok[k] and ok_rev[len(targets) - 1 - k]), seconds_per_pass=seconds[k] / 2,
                   identity_max_abs_err=max_err(out['base'][k], c['base']), identity_bitwise=bool(torch.equal(out['base'][k], c['base'])),
                   order_independent_bitwise=bool(all(torch.equal(out[d][k], out_rev[d][len(targets) - 1 - k]) for d in ('source', 'control', 'base'))))
        if t['kind'] == 'state' and t['state_kind'] == 'full':
            row.update(source_recovery_max_abs_err=max_err(out['source'][k], c['source']), source_recovery_bitwise=bool(torch.equal(out['source'][k], c['source'])))
        rows.append(row)
    table = pd.DataFrame(rows)
    write_csv(PATCH_OUT / 'pilot' / 'pilot.csv', table)
    save_npz(PATCH_OUT / 'pilot' / 'pilot_logits.npz', pair_ids=pairs.pair_id.to_numpy().astype(str), target_ids=np.array(targets),
             **{f'clean_{k}': v.numpy() for k, v in c.items()}, **{f'patched_{k}': v.numpy() for k, v in out.items()})
    record_check('pilot_every_patched_run_checked_and_hooks_removed', bool(table.checks_ok.all()), n_targets=len(table), n_pairs=len(pairs))
    exact = table.family.isin(['residual']) | table.target_id.isin([t for t in groups['main'] if not TARGETS[t]['heads']])
    record_check('pilot_base_to_base_identity', all(close(out['base'][k], c['base']) for k in range(len(targets)))
                 and bool(table[exact].identity_bitwise.all()), max_abs_err=float(table.identity_max_abs_err.max()),
                 bitwise_state_and_ffn_patches=bool(table[exact].identity_bitwise.all()), bitwise_all=bool(table.identity_bitwise.all()))
    full = table[table.source_recovery_max_abs_err.notna()] if 'source_recovery_max_abs_err' in table else table.iloc[:0]
    record_check('pilot_full_state_patch_recovers_source_logits_at_all_13_depths', len(full) == N_DEPTHS
                 and all(close(out['source'][targets.index(t)], c['source']) for t in full.target_id),
                 max_abs_err=float(full.source_recovery_max_abs_err.max()), bitwise_depths=int(full.source_recovery_bitwise.sum()))
    record_check('pilot_clean_caches_unchanged_by_patched_runs', isolated)
    record_check('pilot_conditions_independent_of_order', bool(table.order_independent_bitwise.all()))
    record_check('pilot_weights_unchanged_and_no_hooks_left', weights_sha256() == weights_before == WEIGHTS_SHA256 and hooks_left() == 0)
    per_pass = table.groupby('family').seconds_per_pass.mean()
    n_targets = dict(main_primary=len(TARGET_IDS), residual=len(RESIDUAL_IDS), selected_heads=N_TOP_HEADS * 72, main_exploratory=len(TARGET_IDS))
    est = pd.DataFrame([dict(family=f, pairs=len(family_pairs(f)), targets=n_targets[f], patched_runs=2 * n_targets[f] * len(family_pairs(f)),
                             seconds_per_pair_target_run=per_pass[{'main_primary': 'main', 'main_exploratory': 'main'}.get(f, f)] / len(pairs))
                        for f in FAMILIES])
    est['estimated_minutes'] = est.patched_runs * est.seconds_per_pair_target_run / 60
    est['pilot_peak_vram_mib'] = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.startswith('cuda') else np.nan
    est['pilot_peak_ram_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    write_csv(PATCH_OUT / 'pilot' / 'runtime_estimate.csv', est)
    print(est.round(4).to_string(index=False))
    return table


# ==== results: summaries, coverage, final checks ========================================================================
TARGET_TABLE_OF = {}


def write_family(family, summary, aggregate, subjects, subject_pairs):
    folder = PATCH_OUT / family
    write_csv(folder / 'summary.csv', summary, float_format='%.10g')
    if len(aggregate):
        write_csv(folder / 'aggregate_primary.csv', aggregate, float_format='%.10g')
    write_csv(folder / 'subject_effects.csv', subjects, float_format='%.10g')
    write_csv(folder / 'subject_pairs.csv', subject_pairs, float_format='%.10g')


def av_check(heads):
    """pattern+value (A_src @ V_src, recomputed from the cached attention input) equals the source's full AV, per selected head."""
    rows = family_pairs('selected_heads').iloc[:BATCH_SIZE]
    caches = {}
    with torch.inference_mode():
        for name, col in (('source', 'source_row'), ('base', 'base_row')):
            caches[name] = {}
            with capture_all(caches[name], heads):
                model(X_VAL[rows[col].to_numpy().copy()].to(DEVICE))
        pv = {h: head_value(TARGET_INFO[f'{h}/pattern+value'], caches['source'], caches['base']) for h in heads}
        full = {h: head_value(TARGET_INFO[f'{h}/full'], caches['source'], caches['base']) for h in heads}
    record_check('selected_heads_pattern_plus_value_equals_full_source_AV', all(close(pv[h], full[h]) for h in heads),
                 max_abs_err={h: max_err(pv[h], full[h]) for h in heads}, bitwise={h: bool(torch.equal(pv[h], full[h])) for h in heads},
                 checked_in_sweep_batches=len(AV_ERRORS), max_abs_err_in_sweep=max(AV_ERRORS, default=None))


def pilot_consistency():
    """The separate pilot's patched logits are reproduced by the full sweeps (other batch composition: FP32 tolerance)."""
    with np.load(PATCH_OUT / 'pilot' / 'pilot_logits.npz') as f:
        pilot = {k: f[k] for k in f.files}
    a, b = [], []
    for family in ('main_primary', 'residual'):
        L = load_logits(family)
        tpos, ppos = {t: i for i, t in enumerate(L['target_ids'])}, {p: i for i, p in enumerate(L['pair_ids'])}
        if not all(p in ppos for p in pilot['pair_ids']):
            continue
        cols = [ppos[p] for p in pilot['pair_ids']]
        for k, t in enumerate(pilot['target_ids']):
            if t in tpos:
                for donor, key in (('source', 'real'), ('control', 'control')):
                    full = L[key][tpos[t]][cols]
                    keep = ~np.isnan(full).any(-1)
                    a.append(pilot[f'patched_{donor}'][k][keep])
                    b.append(full[keep])
    a, b = torch.from_numpy(np.concatenate(a)), torch.from_numpy(np.concatenate(b))
    record_check('pilot_logits_reproduced_by_the_full_sweeps', close(a, b), n_logit_rows=len(a), max_abs_err=max_err(a, b),
                 bitwise=bool(torch.equal(a, b)))


def chunk_stats():
    out = dict(gpu_seconds={}, peak_vram_mib=0.0, peak_ram_mib=0.0, first_chunk_mtime=float('inf'))
    for f in FAMILIES:
        paths = sorted((PATCH_OUT / 'chunks' / f).glob('*.json'))
        metas = [json.loads(p.read_text()) for p in paths]
        out['gpu_seconds'][f] = sum(m['seconds'] for m in metas)
        out['peak_vram_mib'] = max([out['peak_vram_mib']] + [m.get('peak_vram_mib') or 0 for m in metas])
        out['peak_ram_mib'] = max([out['peak_ram_mib']] + [m.get('peak_ram_mib') or 0 for m in metas])
        out['first_chunk_mtime'] = min([out['first_chunk_mtime']] + [p.stat().st_mtime for p in paths])
    return out


LIMITATIONS = [
    'Pairs are restricted to trials both models classify correctly with a margin gap >= 1 logit in both models (joint selection; '
    'see pairs/selection_bias.csv): effects describe confidently classified trials, not the whole validation set.',
    'Exploratory directions pair different recording runs (left/right-fist runs vs both-fists/feet runs), so run is confounded with class.',
    'LaBraM-Base was pretrained on data that include the EEG Motor Movement/Imagery Dataset (all 109 subjects).',
    'Patched runs are hybrid states that may lie off the clean-activation distribution; the matched same-class controls estimate this.',
    'The architectures differ (CBraMod: 4 spatial + 4 temporal heads per layer over 256 patches; LaBraM-Base: 10 heads per block over '
    '257 tokens incl. a class token), so only layer, network and residual targets are compared directly.',
    'Validation only, exploratory: the selected heads were chosen on the same data; no held-out confirmation.']


def write_readme(coverage):
    n = coverage.set_index('family')
    text = f"""# Activation patching: {MODEL_NAMES[MODEL_KEY]} (validation, seed 3407)

Notebook: `{'notebooks/final_reproduction/04_activation_patching.ipynb' if MODEL_KEY == 'cbramod' else 'notebooks/labram/05_activation_patching.ipynb'}`;
plan: `activation_patching_plan.md`. Pairs are identical for both models (`pairs/pair_manifest.csv`, seed {PATCH_SEED}).

| family | directions | targets | target-direction rows | pairs (matched controls) |
|---|---:|---:|---:|---:|
""" + '\n'.join(f'| {f} | {r.directions} | {r.targets_per_direction} | {r.complete} complete of {r.planned_rows} planned | {r.pairs} ({r.matched_pairs}) |'
                for f, r in n.iterrows()) + """

Files: `run_config.json` (hashes, versions, fingerprints, runtime), `checks.json`, `coverage.csv`, `conditions.csv`, `pairs/`
(manifest, strata with empty / undersized flags, selection bias, joint correctness), `targets/`, `<family>/summary.csv` (one row per
direction x target), `<family>/aggregate_primary.csv` (equal-weight mean of the 4 primary directions), `<family>/subject_effects.csv`
(per-subject sums of transfer and control per target; pair counts and gap sums in `subject_pairs.csv`), `selected_heads/ranking.csv`, `pilot/`, `figures/`, `verification.txt`. Local only: `logits/*.npz` (all
4-class logits), `chunks/`, `pilot/pilot_logits.npz`.

Definitions: m(z) = z[source class] - z[base class]; gap = m(clean source) - m(clean base); transfer = m(patched base) - m(clean base);
control = the same with a same-class donor (matched pairs only); adjusted = transfer - control. `normalized_*_pooled` = sum over pairs
/ sum of gaps; `*_subject_balanced` = ratio of equally weighted subject means; CIs: 10,000-sample subject bootstrap (seed 7150); p:
exact sign-flip test of the subject-mean adjusted transfer; q: BH per direction x test family. Full-state residual rows are positive
controls (not tested); selected-head p / q are exploratory (heads chosen on the same data).

Limitations:
""" + '\n'.join(f'- {x}' for x in LIMITATIONS) + '\n'
    write_atomic(PATCH_OUT / 'README.md', lambda p: p.write_text(text))


def finish(selected_heads):
    stats = chunk_stats()
    record_check('weights_unchanged_and_no_hooks_left_after_all_sweeps', weights_sha256() == WEIGHTS_SHA256 and hooks_left() == 0)
    record_check('completed_study_files_all_older_than_the_first_patching_batch', max(p.stat().st_mtime for p in OUT.rglob('*') if p.is_file())
                 < stats['first_chunk_mtime'], study=rel(OUT))
    final = dict(status='complete', all_checks_passed=all(c['passed'] for c in CHECKS), n_checks=len(CHECKS), selected_heads=selected_heads,
                 coverage=COVERAGE.to_dict('records'), pairs_sha256=PAIRS_SHA256, plan_sha256=sha256_file(PLAN_FILE),
                 main_targets_sha256=TARGETS_SHA256, residual_targets_sha256=sha256_file(PATCH_OUT / 'targets' / 'residual_targets.csv'),
                 selected_head_targets_sha256=sha256_file(PATCH_OUT / 'targets' / 'selected_head_targets.csv'),
                 study_run_config_sha256=sha256_file(OUT / 'run_config.json'), official_source_sha256=SOURCE_SHA256, limitations=LIMITATIONS,
                 helper_sha256=sha256_file(Path(inspect.getsourcefile(finish))), versions=VERSIONS, device=DEVICE_NAME,
                 checkpoint=rel(CKPT), checkpoint_sha256=CKPT_SHA256, weights_sha256=WEIGHTS_SHA256, data=DATA_HASHES,
                 gpu_minutes_per_family={k: round(v / 60, 2) for k, v in stats['gpu_seconds'].items()},
                 gpu_minutes_total=round(sum(stats['gpu_seconds'].values()) / 60, 2), peak_vram_mib_sweeps=round(stats['peak_vram_mib'], 1),
                 peak_ram_mib_sweeps=round(stats['peak_ram_mib'], 1) or None,
                 peak_ram_mib_this_run=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                 peak_vram_mib_this_run=round(torch.cuda.max_memory_allocated() / 2**20, 1) if DEVICE.startswith('cuda') else None,
                 notebook_seconds_this_run=round(time.perf_counter() - NOTEBOOK_T0, 1), finished_utc=now_utc(), test_split='never read')
    update_patch_config('final', final)
    write_readme(COVERAGE)
    save_patch_checks()
    print(f'{MODEL_NAMES[MODEL_KEY]}: {int(COVERAGE.complete.sum())} target-direction rows complete (+ matched controls), '
          f'{int(COVERAGE["empty"].sum())} empty, 0 failed; GPU {final["gpu_minutes_total"]} min; {len(CHECKS)} checks, '
          f'all passed: {final["all_checks_passed"]}')


# ==== figures: one row / panel per model; the comparison passes both models, so every scale is shared ====================
PCT = 100.0                                      # normalized transfer shown in % of the clean gap
DEPTH_LABELS = ['input'] + [f'L{l:02d}' for l in range(1, 13)]
COMPONENT_SERIES = {'cbramod': [('L{:02d}-S-ALL', '4 spatial heads', '#257de0', 'o'), ('L{:02d}-T-ALL', '4 temporal heads', '#f47230', '^'),
                                ('L{:02d}-ST-ALL', 'all 8 heads', '#00b894', 's'), ('L{:02d}-FFN', 'FFN', '#f2a600', 'D'),
                                ('L{:02d}-ST-ALL+FFN', '8 heads + FFN', '#ee7fac', 'v')],
                    'labram': [('L{:02d}-HEADS', 'all 10 heads', '#00b894', 's'), ('L{:02d}-FFN', 'FFN', '#f2a600', 'D'),
                               ('L{:02d}-HEADS+FFN', '10 heads + FFN', '#ee7fac', 'v')]}
COMMON_COMPONENTS = {'cbramod': ['L{:02d}-ST-ALL', 'L{:02d}-FFN', 'L{:02d}-ST-ALL+FFN'], 'labram': ['L{:02d}-HEADS', 'L{:02d}-FFN', 'L{:02d}-HEADS+FFN']}
COMMON_NAMES = ['all heads', 'FFN', 'heads + FFN']
NETWORK_SERIES = {'cbramod': [('ALL-S-HEADS', '48 spatial\nheads', '#257de0'), ('ALL-T-HEADS', '48 temporal\nheads', '#f47230'),
                              ('ALL-HEADS', 'all 96\nheads', '#00b894'), ('ALL-FFN', 'all 12\nFFNs', '#f2a600'),
                              ('ALL-HEADS+ALL-FFN', '96 heads\n+ 12 FFNs', '#ee7fac')],
                  'labram': [('ALL-HEADS', 'all 120\nheads', '#00b894'), ('ALL-FFN', 'all 12\nFFNs', '#f2a600'),
                             ('ALL-HEADS+ALL-FFN', '120 heads\n+ 12 FFNs', '#ee7fac')]}
NETWORK_COMMON = ['ALL-HEADS', 'ALL-FFN', 'ALL-HEADS+ALL-FFN']
HEAD_GRID = {'cbramod': ([f'S-H{h}' for h in range(1, 5)] + [f'T-H{h}' for h in range(1, 5)], lambda l, j: f'L{l:02d}-{"ST"[j // 4]}-H{j % 4 + 1:02d}'),
             'labram': ([f'H{h}' for h in range(1, 11)], lambda l, j: f'L{l:02d}-H{j + 1:02d}')}
RANK_COLORS = ['#257de0', '#f47230', '#00b894']
TEST_FAMILY_STYLE = [('single_heads', 'single heads', MUTED), ('layer_head_groups', 'layer head groups', '#00b894'),
                     ('layer_ffn', 'layer FFN', '#f2a600'), ('layer_heads_and_ffn', 'layer heads + FFN', '#ee7fac'), ('network', 'network-wide', '#257de0')]


def save_fig(fig, path, show=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)


def values(t, ids, c):
    v = t.loc[ids, c].to_numpy(float) * PCT
    return v, v - t.loc[ids, f'{c}_ci_low'].to_numpy(float) * PCT, t.loc[ids, f'{c}_ci_high'].to_numpy(float) * PCT - v


def limits(arrays, pad=0.06):
    lo, hi = min(float(np.nanmin(a)) for a in arrays), max(float(np.nanmax(a)) for a in arrays)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def fig_heads(data, path, show=False):
    """Signed head heatmaps: transfer and control-adjusted transfer of every single head (primary aggregate)."""
    cols = [('normalized_transfer_pooled', 'transfer'), ('normalized_adjusted_pooled', 'control-adjusted transfer')]
    grids = {(k, c): np.array([[t.loc[HEAD_GRID[k][1](l, j), c] for j in range(len(HEAD_GRID[k][0]))] for l in range(1, 13)]) * PCT
             for k, t in data.items() for c, _ in cols}
    vmax = sym_limit(*grids.values())
    fig, axes = plt.subplots(len(data), 2, figsize=(14, 4.8 * len(data)), squeeze=False, layout='constrained')
    for i, k in enumerate(data):
        for j, (c, label) in enumerate(cols):
            draw_grid(axes[i, j], grids[(k, c)], vmax, f'{MODEL_NAMES[k]}: {label}', '% of clean gap', HEAD_GRID[k][0],
                      [f'L{l:02d}' for l in range(1, 13)], '{:+.1f}', split=3.5 if k == 'cbramod' else None)
    fig.suptitle('Single heads: source AV patched into the base, mean of the 4 primary directions')
    save_fig(fig, path, show)


def fig_layers(data, path, show=False):
    """Per-layer transfer of the layer components (head groups, FFN, heads + FFN), raw and control-adjusted, with CIs."""
    cols = [('normalized_transfer_pooled', 'transfer'), ('normalized_adjusted_pooled', 'control-adjusted transfer')]
    x = np.arange(1, 13)
    drawn = {(k, c): [values(data[k], [s.format(l) for l in x], c) for s, *_ in COMPONENT_SERIES[k]] for k in data for c, _ in cols}
    lo, hi = limits([v - e0 for d in drawn.values() for v, e0, e1 in d] + [v + e1 for d in drawn.values() for v, e0, e1 in d])
    fig, axes = plt.subplots(2, len(data), figsize=(7.2 * len(data), 7.6), squeeze=False, layout='constrained')
    for j, k in enumerate(data):
        series = COMPONENT_SERIES[k]
        for i, (c, label) in enumerate(cols):
            ax = axes[i, j]
            for n, ((_, name, color, marker), (v, e0, e1)) in enumerate(zip(series, drawn[(k, c)])):
                ax.errorbar(x + (n - (len(series) - 1) / 2) * 0.12, v, yerr=[e0, e1], color=color, marker=marker, ms=4, lw=1.2,
                            elinewidth=0.9, capsize=0, label=name)
            ax.axhline(0, color=HAIRLINE, lw=1, zorder=0)
            ax.set_xticks(x, [f'L{l:02d}' for l in x], fontsize=7.5)
            ax.set_ylim(lo, hi)
            ax.set_ylabel('% of clean gap')
            ax.set_title(f'{MODEL_NAMES[k]}: {label}')
            if i == 1:
                ax.legend(fontsize=7.5, ncol=len(series), loc='upper center', bbox_to_anchor=(0.5, -0.12))
    fig.suptitle('Layer components, mean of the 4 primary directions (95% subject-bootstrap CIs)')
    save_fig(fig, path, show)


def fig_network(data, path, show=False):
    """Network-wide targets: transfer (solid) and control-adjusted transfer (hatched)."""
    from matplotlib.patches import Patch
    cols = [('normalized_transfer_pooled', 'transfer', None), ('normalized_adjusted_pooled', 'control-adjusted', '////')]
    drawn = {(k, c): values(data[k], [s for s, *_ in NETWORK_SERIES[k]], c) for k in data for c, *_ in cols}
    lo, hi = limits([v + e1 for v, e0, e1 in drawn.values()] + [v - e0 for v, e0, e1 in drawn.values()], pad=0.12)
    fig, axes = plt.subplots(1, len(data), figsize=(5.8 * len(data) + 0.6, 4.2), squeeze=False, layout='constrained')
    for j, k in enumerate(data):
        ax, series = axes[0, j], NETWORK_SERIES[k]
        x = np.arange(len(series))
        for g, (c, label, hatch) in enumerate(cols):
            v, e0, e1 = drawn[(k, c)]
            pos = x + (g - 0.5) * 0.4
            ax.bar(pos, v, width=0.37, color=[col for *_, col in series], edgecolor='white', hatch=hatch)
            ax.errorbar(pos, v, yerr=[e0, e1], fmt='none', ecolor=INK, elinewidth=1, capsize=0)
            for xi, vi, top, bottom in zip(pos, v, v + e1, v - e0):
                above = vi >= 0
                ax.text(xi, (top if above else bottom) + (0.02 if above else -0.02) * (hi - lo), f'{vi:.0f}', ha='center',
                        va='bottom' if above else 'top', fontsize=7)
        ax.axhline(0, color=HAIRLINE, lw=1)
        ax.set_xticks(x, [lab for _, lab, _ in series], fontsize=7.5)
        ax.set_ylim(lo, hi)
        ax.set_ylabel('% of clean gap')
        ax.set_title(MODEL_NAMES[k])
        ax.legend(handles=[Patch(facecolor=MUTED, label='transfer'), Patch(facecolor=MUTED, hatch='////', edgecolor='white', label='control-adjusted')],
                  fontsize=7.5, loc='upper left')
    fig.suptitle('Network-wide targets, mean of the 4 primary directions')
    save_fig(fig, path, show)


def fig_residual(data, path, show=False):
    """Residual-stream patches: electrode x depth and time x depth heatmaps, full state (positive control) per depth."""
    c = 'normalized_transfer_pooled'
    el = {k: np.array([[t.loc[f'D{d:02d}-E{e + 1:02d}', c] for e in range(64)] for d in range(N_DEPTHS)]) * PCT for k, t in data.items()}
    tm = {k: np.array([[t.loc[f'D{d:02d}-T{s + 1}', c] for s in range(4)] for d in range(N_DEPTHS)]) * PCT for k, t in data.items()}
    full = {k: np.array([t.loc[f'D{d:02d}-FULL', c] for d in range(N_DEPTHS)]) * PCT for k, t in data.items()}
    ve, vt = sym_limit(*el.values()), sym_limit(*tm.values())
    fig = plt.figure(figsize=(17, 4.9 * len(data)))
    gs = fig.add_gridspec(len(data), 3, width_ratios=[10, 1.7, 1.3], wspace=0.22, hspace=0.5, top=1 - 0.65 / (4.9 * len(data)))
    for i, k in enumerate(data):
        ax = fig.add_subplot(gs[i, 0])
        im = ax.imshow(el[k], cmap='RdBu_r', vmin=-ve, vmax=ve, aspect='auto')
        ax.set_xticks(range(64), ELECTRODES, fontsize=5.5, rotation=90)
        ax.set_yticks(range(N_DEPTHS), DEPTH_LABELS, fontsize=7)
        ax.tick_params(length=0)
        ax.set_title(f'{MODEL_NAMES[k]}: one electrode from the source (all 4 s)')
        plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01).set_label('% of clean gap')
        ax = fig.add_subplot(gs[i, 1])
        im = ax.imshow(tm[k], cmap='RdBu_r', vmin=-vt, vmax=vt, aspect='auto')
        for (a, b), v in np.ndenumerate(tm[k]):
            ax.text(b, a, f'{v:.0f}', ha='center', va='center', fontsize=6.5, color='white' if abs(v) > 0.6 * vt else INK)
        ax.set_xticks(range(4), ['0-1 s', '1-2 s', '2-3 s', '3-4 s'], fontsize=6.5, rotation=45)
        ax.set_yticks(range(N_DEPTHS), DEPTH_LABELS, fontsize=7)
        ax.tick_params(length=0)
        ax.set_title('one second (all electrodes)', fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.15, pad=0.04)
        ax = fig.add_subplot(gs[i, 2])
        ax.plot(full[k], range(N_DEPTHS), color=INK, marker='o', ms=3.5, lw=1.2)
        ax.set_ylim(N_DEPTHS - 0.5, -0.5)
        ax.set_yticks(range(N_DEPTHS), DEPTH_LABELS, fontsize=7)
        ax.set_xlim(0, 110)
        ax.axvline(100, color=HAIRLINE, lw=1)
        ax.set_xlabel('% of clean gap')
        ax.set_title('full state\n(positive control)', fontsize=9)
    fig.suptitle('Residual stream by depth (input of block 1, outputs of blocks 1-12), mean of the 4 primary directions', y=0.995)
    save_fig(fig, path, show)


def fig_selected(data, path, show=False):
    """Selected heads: AV, pattern-only, value-only and pattern+value patches, and AV at one electrode / one second."""
    c = 'normalized_transfer_pooled'
    variants = [('full', 'AV'), ('pattern', 'pattern only\nA_src V_base'), ('value', 'value only\nA_base V_src'), ('pattern+value', 'A_src V_src')]
    heads = {k: list(dict.fromkeys(i.split('/')[0] for i in t.index)) for k, t in data.items()}
    panels = {}
    for k, t in data.items():
        panels[(k, 0)] = [values(t, [f'{h}/{v}' for v, _ in variants], c) for h in heads[k]]
        panels[(k, 1)] = [values(t, [f'{h}/E{e + 1:02d}' for e in range(64)], c) for h in heads[k]]
        panels[(k, 2)] = [values(t, [f'{h}/T{s + 1}' for s in range(4)], c) for h in heads[k]]
    lims = {col: limits([v + e1 for (k, cc), d in panels.items() if cc == col for v, e0, e1 in d]
                        + [v - e0 for (k, cc), d in panels.items() if cc == col for v, e0, e1 in d]) for col in range(3)}
    fig, axes = plt.subplots(len(data), 3, figsize=(17, 4.4 * len(data)), squeeze=False, gridspec_kw=dict(width_ratios=[3.2, 6.5, 1.6]), layout='constrained')
    for i, k in enumerate(data):
        ax = axes[i, 0]
        for r, (h, (v, e0, e1)) in enumerate(zip(heads[k], panels[(k, 0)])):
            pos = np.arange(4) + (r - 1) * 0.26
            ax.bar(pos, v, width=0.24, color=RANK_COLORS[r], edgecolor='white', label=f'#{r + 1} {h}')
            ax.errorbar(pos, v, yerr=[e0, e1], fmt='none', ecolor=INK, elinewidth=0.9, capsize=0)
        ax.set_xticks(range(4), [lab for _, lab in variants], fontsize=7)
        ax.set_title(f'{MODEL_NAMES[k]}: selected heads')
        ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
        for r, (h, (v, e0, e1)) in enumerate(zip(heads[k], panels[(k, 1)])):
            axes[i, 1].plot(range(64), v, color=RANK_COLORS[r], lw=1.1, marker='o', ms=2.5, label=h)
        axes[i, 1].set_xticks(range(64), ELECTRODES, fontsize=5.5, rotation=90)
        axes[i, 1].set_title('AV at one electrode (query position, all 4 s)')
        for r, (h, (v, e0, e1)) in enumerate(zip(heads[k], panels[(k, 2)])):
            axes[i, 2].plot(range(4), v, color=RANK_COLORS[r], lw=1.1, marker='o', ms=3.5)
        axes[i, 2].set_xticks(range(4), ['0-1', '1-2', '2-3', '3-4 s'], fontsize=7)
        axes[i, 2].set_title('AV at one second')
        for col in range(3):
            axes[i, col].axhline(0, color=HAIRLINE, lw=1, zorder=0)
            axes[i, col].set_ylim(*lims[col])
        axes[i, 0].set_ylabel('% of clean gap')
    fig.suptitle('Selected heads (top 3 by primary-direction transfer; exploratory, selected on these data), 10-pair subset')
    save_fig(fig, path, show)


def fig_control(data, path, show=False):
    """Real transfer vs matched same-class control transfer for every main target (primary aggregate, matched pairs)."""
    x_col, y_col = 'normalized_transfer_matched_pooled', 'normalized_control_matched_pooled'
    allv = [t[[x_col, y_col]].to_numpy() * PCT for t in data.values()]
    lo, hi = limits(allv)
    fig, axes = plt.subplots(1, len(data), figsize=(5.6 * len(data), 5), squeeze=False, layout='constrained')
    for j, (k, t) in enumerate(data.items()):
        ax = axes[0, j]
        for fam, label, color in TEST_FAMILY_STYLE:
            s = t[t.test_family == fam]
            ax.scatter(s[x_col] * PCT, s[y_col] * PCT, s=16 if fam == 'single_heads' else 30, color=color, edgecolor='white', linewidth=0.6,
                       label=label, zorder=3)
        ax.axhline(0, color=HAIRLINE, lw=1)
        ax.plot([lo, hi], [lo, hi], color=HAIRLINE, lw=1, ls='--')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel('real transfer, source -> base (% of gap)')
        ax.set_ylabel('control transfer, same-class donor -> base (% of gap)')
        ax.set_title(f'{MODEL_NAMES[k]}: adjusted = real - control (max |control| {np.nanmax(np.abs(t[y_col])) * PCT:.1f}%)', fontsize=9)
        ax.legend(fontsize=7, loc='upper left')
    fig.suptitle('Matched controls, main targets, mean of the 4 primary directions (matched pairs)')
    save_fig(fig, path, show)


def fig_direction_grid(data, family, path, show=False):
    """Directions x common layer / network targets (all heads, FFN, heads + FFN per layer; network-wide), transfer per direction."""
    c = 'normalized_transfer_pooled'
    dirs = family_directions(family)
    ids = {k: [s.format(l) for s in COMMON_COMPONENTS[k] for l in range(1, 13)] + NETWORK_COMMON for k in data}
    grids = {k: np.array([[t.loc[(d, i), c] if (d, i) in t.index else np.nan for i in ids[k]] for d in dirs]) * PCT for k, t in data.items()}
    vmax = sym_limit(*grids.values())
    fig, axes = plt.subplots(len(data), 1, figsize=(15, (0.42 * len(dirs) + 1.6) * len(data)), squeeze=False, layout='constrained')
    for i, k in enumerate(data):
        ax = axes[i, 0]
        im = ax.imshow(grids[k], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        for (a, b), v in np.ndenumerate(grids[k]):
            if np.isfinite(v):
                ax.text(b, a, f'{v:.0f}', ha='center', va='center', fontsize=5.5, color='white' if abs(v) > 0.6 * vmax else INK)
        ax.set_xticks(range(39), [f'{l:02d}' for _ in range(3) for l in range(1, 13)] + ['heads', 'FFN', 'h+F'], fontsize=6)
        ax.set_yticks(range(len(dirs)), [d.replace('_', ' ') for d in dirs], fontsize=7)
        for xs in (11.5, 23.5, 35.5):
            ax.axvline(xs, color='white', lw=3)
        ax.tick_params(length=0)
        ax.set_title(f'{MODEL_NAMES[k]}: layer {"  |  ".join(COMMON_NAMES)}  |  network-wide (base<-source rows)', fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label('% of clean gap')
    kind = 'EXPLORATORY directions (different runs; run confounded with class)' if family == 'main_exploratory' else 'primary directions'
    fig.suptitle(f'Main sweep per direction, {kind}')
    save_fig(fig, path, show)


def model_figures(key, results, folder, show=False):
    """All figures of one or both models. results[key] = dict(main=agg, main_dirs=summary, residual=agg, selected=agg, exploratory=summary)."""
    sub = lambda name: {k: r[name] for k, r in results.items()}
    fig_heads(sub('main'), folder / 'head_heatmaps.png', show)
    fig_layers(sub('main'), folder / 'layer_components.png')
    fig_network(sub('main'), folder / 'network_wide.png')
    fig_control(sub('main'), folder / 'control_adjusted.png')
    fig_residual(sub('residual'), folder / 'residual_electrode_time_depth.png', show)
    fig_selected(sub('selected'), folder / 'selected_heads.png')
    fig_direction_grid(sub('main_dirs'), 'main_primary', folder / 'primary_directions.png')
    fig_direction_grid(sub('exploratory'), 'main_exploratory', folder / 'exploratory_directions.png')
    print('figures:', ', '.join(sorted(p.name for p in folder.glob('*.png'))))


def figure_inputs(folder):
    """The tables the figures use, read back from a model's saved CSVs."""
    read = lambda f, n: pd.read_csv(folder / f / n, keep_default_na=False, na_values=[''])
    return dict(main=read('main_primary', 'aggregate_primary.csv').set_index('target_id'),
                main_dirs=read('main_primary', 'summary.csv').set_index(['direction', 'target_id']),
                residual=read('residual', 'aggregate_primary.csv').set_index('target_id'),
                selected=read('selected_heads', 'aggregate_primary.csv').set_index('target_id'),
                exploratory=read('main_exploratory', 'summary.csv').set_index(['direction', 'target_id']))


# ==== cross-model comparison (run by the LaBraM notebook once both models are complete) =================================
COMPARE_STATS = ['normalized_transfer_pooled', 'normalized_transfer_subject_balanced', 'normalized_adjusted_pooled',
                 'normalized_adjusted_subject_balanced', 'source_flip_rate']


def common_targets():
    """Components present in both models: per layer all heads / FFN / heads + FFN, and the three network-wide targets."""
    t = {k: pd.read_csv(STUDY_DIRS[k] / 'targets.csv', keep_default_na=False) for k in MODEL_ROOTS}
    rows = [dict(category=fam, layer=l, **{f'{k}_target_id': v[(v.family == fam) & (v.layer.astype(str) == str(l))].target_id.item() for k, v in t.items()})
            for fam in ('layer_all_heads', 'layer_ffn', 'layer_heads_and_ffn') for l in range(1, 13)]
    rows += [dict(category=fam, layer=0, **{f'{k}_target_id': v[v.family == fam].target_id.item() for k, v in t.items()})
             for fam in ('network_all_heads', 'network_ffn', 'network_heads_and_ffn')]
    return pd.DataFrame(rows)


def model_point_boot(M, sel, cols, W):
    """direction_block plus the source-flip rate (ratio of per-subject flip counts to pair counts), for the comparison."""
    p, point, boot, _ = direction_block(M, sel, cols, W)
    G = np.zeros((len(SUBJECTS), sel.sum()))
    G[np.searchsorted(SUBJECTS, M['subject'][sel]), np.arange(sel.sum())] = 1.0
    flips = (M['pred'][cols][:, sel] == M['s'][sel]).astype(float) @ G.T
    point['source_flip_rate'] = ratio(np.ones(len(SUBJECTS)), flips.T, p['n'])
    boot['source_flip_rate'] = ratio(W, flips.T, p['n'])
    return point, boot


def compare_family(family, table, directions, aggregate):
    """Each model's statistics on the identical pairs and the LaBraM - CBraMod difference with its paired subject-bootstrap CI
    (the same resamples for both models); optional equal-weight aggregate over the directions."""
    W = boot_weights()
    pairs = family_pairs(family)
    M, cols = {}, {}
    for k in MODEL_ROOTS:
        L = load_logits(family, PATCH_DIRS[k])
        assert L['pair_ids'].tolist() == pairs.pair_id.tolist()
        pos = {t: i for i, t in enumerate(L['target_ids'])}
        M[k], cols[k] = pair_metrics(L, pairs), np.array([pos[t] for t in table[f'{k}_target_id']])
    rows, acc, n_dir = [], {}, 0
    for d in directions:
        sel = M['cbramod']['direction'] == d
        if not sel.any():
            continue
        res = {k: model_point_boot(M[k], sel, cols[k], W) for k in MODEL_ROOTS}
        n_dir += 1
        for stat in COMPARE_STATS:
            for k in MODEL_ROOTS:
                acc[(k, stat, 'point')] = acc.get((k, stat, 'point'), 0) + res[k][0][stat]
                acc[(k, stat, 'boot')] = acc.get((k, stat, 'boot'), 0) + res[k][1][stat]
            rows.append(comparison_rows(table, family, d, stat, {k: res[k][0][stat] for k in MODEL_ROOTS}, {k: res[k][1][stat] for k in MODEL_ROOTS},
                                        int(sel.sum()), len(set(M['cbramod']['subject'][sel]))))
    if aggregate and n_dir:
        sel = np.isin(M['cbramod']['direction'], directions)
        for stat in COMPARE_STATS:
            rows.append(comparison_rows(table, family, f'mean of {n_dir} primary directions (equal weight)', stat,
                                        {k: acc[(k, stat, 'point')] / n_dir for k in MODEL_ROOTS}, {k: acc[(k, stat, 'boot')] / n_dir for k in MODEL_ROOTS},
                                        int(sel.sum()), len(set(M['cbramod']['subject'][sel]))))
    return pd.concat(rows, ignore_index=True)


def comparison_rows(table, family, direction, stat, point, boot, n_pairs, n_subjects):
    diff = boot['labram'] - boot['cbramod']
    lo, hi = np.nanpercentile(diff, [2.5, 97.5], axis=0)
    out = table.copy()
    out.insert(0, 'family', family)
    out.insert(1, 'direction', direction)
    out.insert(2, 'statistic', stat)
    out['n_pairs'], out['n_subjects'] = n_pairs, n_subjects
    for k in MODEL_ROOTS:
        out[k] = point[k]
        out[f'{k}_ci_low'], out[f'{k}_ci_high'] = np.nanpercentile(boot[k], [2.5, 97.5], axis=0)
    out['difference_labram_minus_cbramod'] = point['labram'] - point['cbramod']
    out['difference_ci_low'], out['difference_ci_high'] = lo, hi
    return out


def build_comparison():
    """Cross-model tables (cohort, common main targets per direction and aggregate, residual aggregate, selected heads) and the
    figures of both models on shared scales, in COMPARISON_DIR. Needs both models' completed results."""
    configs = {k: json.loads((PATCH_DIRS[k] / 'run_config.json').read_text()) for k in MODEL_ROOTS}
    ready = all(c.get('final', {}).get('status') == 'complete' for c in configs.values())
    record_check('both_models_complete_before_the_comparison', ready, models=list(configs))
    if not ready:
        return None
    same = sha256_file(PATCH_DIRS['cbramod'] / 'pairs' / 'pair_manifest.csv') == sha256_file(PATCH_DIRS['labram'] / 'pairs' / 'pair_manifest.csv') == PAIRS_SHA256
    record_check('comparison_uses_the_identical_pair_manifest_of_both_models', same, sha256=PAIRS_SHA256)
    cohort = []
    for family in FAMILIES:
        pairs = family_pairs(family)
        for d in family_directions(family):
            s = pairs[pairs.direction == d]
            cohort.append(dict(family=family, direction=d, n_pairs=len(s), n_subjects=s.subject_id.nunique(), n_matched=int(s.matched_control.sum()),
                               n_unique_bases=s.base_trial_id.nunique(), n_unique_sources=s.source_trial_id.nunique(),
                               **{f'{k}_gap_mean_logit': s[f'{k}_gap'].mean() for k in MODEL_ROOTS}))
    common = common_targets()
    residual = RESIDUAL_TABLE[['target_id', 'depth', 'state_kind', 'position', 'label']].assign(
        cbramod_target_id=RESIDUAL_TABLE.target_id, labram_target_id=RESIDUAL_TABLE.target_id).drop(columns='target_id')
    tables = {'cohort.csv': pd.DataFrame(cohort),
              'main_primary.csv': compare_family('main_primary', common, family_directions('main_primary'), True),
              'main_exploratory.csv': compare_family('main_exploratory', common, family_directions('main_exploratory'), False),
              'residual_primary_mean.csv': compare_family('residual', residual, family_directions('residual'), True)}
    r = tables['residual_primary_mean.csv']
    tables['residual_primary_mean.csv'] = r[r.direction.str.startswith('mean')]
    sel = []
    for k in MODEL_ROOTS:
        a = pd.read_csv(PATCH_DIRS[k] / 'selected_heads' / 'aggregate_primary.csv')
        a = a[a.target_id.str.split('/').str[1].isin(['full', 'pattern', 'value', 'pattern+value'])]
        sel.append(a.assign(model=MODEL_NAMES[k], head=a.target_id.str.split('/').str[0], variant=a.target_id.str.split('/').str[1])
                   [['model', 'head', 'variant', 'n_pairs', *[c for s in ('normalized_transfer_pooled', 'normalized_adjusted_pooled', 'source_flip_rate')
                                                              for c in (s, f'{s}_ci_low', f'{s}_ci_high') if c in a]]])
    tables['selected_heads.csv'] = pd.concat(sel, ignore_index=True)
    for name, df in tables.items():
        write_csv(COMPARISON_DIR / name, df, float_format='%.10g')
    model_figures('both', {k: figure_inputs(PATCH_DIRS[k]) for k in MODEL_ROOTS}, COMPARISON_DIR / 'figures')
    return tables
