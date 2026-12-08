/* Result store: loads the recorded tables of a split (results/ = validation, results_test/ = test) and the validation-versus-test
   comparison (results_test/validation_vs_test/), and resolves every condition to exactly one recorded row. Nothing is computed
   here except lookups; the few derived displays (e.g. a 4 x 4 direction matrix) only arrange recorded rows. */
(function () {
  'use strict';
  const EX = window.EX, f = EX.f;
  const S = (EX.store = {});
  const memo = {};
  const once = (k, fn) => { if (!memo[k]) { memo[k] = fn(); memo[k].catch(() => delete memo[k]); } return memo[k]; };
  const T = (split, rel) => EX.table(EX.P(split, rel));
  const SUP = 'labram/head_group_supplement/';
  const ABL = { zero: 'zero_ablation', mean: 'mean_ablation' };
  S.FAMILIES = ['main_primary', 'main_exploratory', 'residual', 'selected_heads'];
  S.splitsFor = (mode) => (mode === 'comparison' ? ['validation', 'test'] : [mode]);
  const idx = (t, cols) => t.index(...cols);
  const get = (t, cols, vals) => { if (!t) return -1; const i = idx(t, cols).get(vals.join('|')); return i === undefined ? -1 : i; };

  // ---- loading ---------------------------------------------------------------------------------------------------------
  S.ablation = (split, method) => once(`abl|${split}|${method}`, async () => {
    const d = ABL[method];
    const [cbramod, labram, supp] = await Promise.all([T(split, `cbramod/${d}/summary.csv`), T(split, `labram/${d}/summary.csv`), T(split, `${SUP}${d}/summary.csv`)]);
    return { cbramod, labram, supp };
  });
  S.ablationSubjects = (split, method) => once(`ablS|${split}|${method}`, async () => {
    const d = ABL[method];
    const [cbramod, labram, supp] = await Promise.all([T(split, `cbramod/${d}/subject_effects.csv`), T(split, `labram/${d}/subject_effects.csv`), T(split, `${SUP}${d}/subject_effects.csv`)]);
    return { cbramod, labram, supp };
  });
  S.tracing = (split) => once(`trc|${split}`, async () => {
    const [cbramod, labram, supp] = await Promise.all([T(split, 'cbramod/causal_tracing/summary.csv'), T(split, 'labram/causal_tracing/summary.csv'), T(split, `${SUP}causal_tracing/summary.csv`)]);
    return { cbramod, labram, supp };
  });
  S.tracingSubjects = (split) => once(`trcS|${split}`, async () => {
    const [cbramod, labram, supp] = await Promise.all([T(split, 'cbramod/causal_tracing/subject_effects.csv'), T(split, 'labram/causal_tracing/subject_effects.csv'), T(split, `${SUP}causal_tracing/subject_effects.csv`)]);
    return { cbramod, labram, supp };
  });
  /** Patching tables of one family: per-direction summary and (except exploratory) the 4-primary-direction aggregate. */
  S.patching = (split, family) => once(`pat|${split}|${family}`, async () => {
    const out = {};
    const jobs = [];
    for (const m of ['cbramod', 'labram']) {
      jobs.push(T(split, `${m}/activation_patching/${family}/summary.csv`).then((t) => (out[m] = t)));
      if (family !== 'main_exploratory') jobs.push(T(split, `${m}/activation_patching/${family}/aggregate_primary.csv`).then((t) => (out[m + '_agg'] = t)));
    }
    if (family.startsWith('main')) {
      jobs.push(T(split, `${SUP}activation_patching/${family}/summary.csv`).then((t) => (out.supp = t)));
      if (family === 'main_primary') jobs.push(T(split, `${SUP}activation_patching/main_primary/aggregate_primary.csv`).then((t) => (out.supp_agg = t)));
    }
    await Promise.all(jobs);
    return out;
  });
  /** Confusion counts: zero / mean (method, target_id, true_label, pred_label, count; 'clean' rows) and tracing (alpha, draws, ...). */
  S.confusion = (split, method) => once(`cm|${split}|${method}`, async () => {
    const d = method === 'tracing' ? 'causal_tracing' : ABL[method];
    const [cbramod, labram, supp] = await Promise.all([T(split, `cbramod/${d}/confusion_matrices.csv`), T(split, `labram/${d}/confusion_matrices.csv`), T(split, `${SUP}${d}/confusion_matrices.csv`)]);
    return { cbramod, labram, supp };
  });
  S.collective = (split) => once(`coll|${split}`, () => T(split, 'comparison/head_group_collective.csv'));
  S.zeroVsMean = (split, model) => once(`zvm|${split}|${model}`, () => T(split, `${model}/mean_ablation/zero_vs_mean.csv`));
  S.comparison = () => once('cmp', () => EX.table('results_test/validation_vs_test/conditions.csv.gz'));
  S.agreement = () => once('agr', () => EX.table('results_test/validation_vs_test/agreement.csv'));
  S.findings = () => once('fnd', () => EX.table('results_test/validation_vs_test/findings.csv'));

  // ---- synchronous lookups (after loading) ----------------------------------------------------------------------------
  S.cache = {};
  S.ready = async function (keys) {           // keys: [['ablation', split, method], ...]
    await Promise.all(keys.map(async (k) => { S.cache[k.join('|')] = await S[k[0]](...k.slice(1)); }));
  };
  const C = (...k) => S.cache[k.join('|')];
  const isSupp = (model, target) => model === 'labram' && /^(L\d\d-HEADS-[AB]|ALL-HEADS-[AB])$/.test(target);
  S.isSupp = isSupp;
  /** zero / mean: (split, method, model, target) -> {t, i, supp} */
  S.abl = function (split, method, model, target) {
    const D = C('ablation', split, method);
    if (!D) return null;
    const t = isSupp(model, target) ? D.supp : D[model], i = get(t, ['target_id'], [target]);
    return i < 0 ? null : { t, i, supp: isSupp(model, target) };
  };
  S.ablSubj = function (split, method, model, target) {
    const D = C('ablationSubjects', split, method);
    if (!D) return [];
    const t = isSupp(model, target) ? D.supp : D[model];
    return t.where((i) => t.raw(i, 'target_id') === target).map((i) => ({ subject: t.raw(i, 'subject_id'), v: t.num(i, 'ba_loss_pp'), n: t.num(i, 'n_trials') }));
  };
  /** tracing: controls (EMB, Lxx-STATE) always from the original study (the supplement's re-runs are bit-identical). */
  S.trc = function (split, model, target, alpha) {
    const D = C('tracing', split);
    if (!D) return null;
    const t = isSupp(model, target) ? D.supp : D[model];
    const i = t.where((k) => t.raw(k, 'target_id') === target && +t.raw(k, 'alpha') === +alpha)[0];
    return i === undefined ? null : { t, i, supp: isSupp(model, target) };
  };
  S.trcFast = function (split, model, target, alpha) {
    const D = C('tracing', split);
    if (!D) return null;
    const t = isSupp(model, target) ? D.supp : D[model];
    const key = `${(+alpha).toFixed(1)}|${target}`;
    if (!t._ai) { t._ai = new Map(); for (let k = 0; k < t.n; k++) t._ai.set(`${(+t.raw(k, 'alpha')).toFixed(1)}|${t.raw(k, 'target_id')}`, k); }
    const i = t._ai.get(key);
    return i === undefined ? null : { t, i, supp: isSupp(model, target) };
  };
  S.trcSubj = function (split, model, target, alpha) {
    const D = C('tracingSubjects', split);
    if (!D) return [];
    const t = isSupp(model, target) ? D.supp : D[model];
    return t.where((i) => t.raw(i, 'target_id') === target && +t.raw(i, 'alpha') === +alpha).map((i) => ({ subject: t.raw(i, 'subject_id'), v: t.num(i, 'ie_fixed_logit'), n: t.num(i, 'n_trials') }));
  };
  /** Patching family of a target and direction. */
  S.family = function (target, direction) {
    if (/^D\d\d-/.test(target)) return 'residual';
    if (target.includes('/')) return 'selected_heads';
    const d = EX.core.directions.find((x) => x.id === direction);
    return !direction || direction === 'agg' || (d && d.kind === 'primary') ? 'main_primary' : 'main_exploratory';
  };
  /** patching: (split, model, target, direction | 'agg') -> {t, i, supp, agg, family} */
  S.pat = function (split, model, target, direction) {
    const fam = S.family(target, direction), D = C('patching', split, fam);
    if (!D) return null;
    const supp = fam.startsWith('main') && isSupp(model, target);
    if (direction === 'agg') {
      const t = supp ? D.supp_agg : D[model + '_agg'], i = get(t, ['target_id'], [target]);
      return i < 0 ? null : { t, i, supp, agg: true, family: fam };
    }
    const t = supp ? D.supp : D[model], i = get(t, ['direction', 'target_id'], [direction, target]);
    return i < 0 ? null : { t, i, supp, agg: false, family: fam };
  };
  /** Comparison row of conditions.csv.gz (per condition and, for patching, per direction). */
  S.cmp = function (model, method, target, o = {}) {
    const t = C('comparison');
    if (!t) return null;
    const study = isSupp(model, target) && method !== 'patching/residual' && method !== 'patching/selected_heads' ? 'head-group supplement' : 'original';
    const i = get(t, ['model', 'study', 'method', 'alpha', 'direction', 'target_id'], [EX.MODELS[model], study, method, o.alpha ? String(+o.alpha) : '', o.direction || '', target]);
    return i < 0 ? null : { t, i };
  };
  S.cmpMethod = (method, target, direction) => (method === 'patching' ? 'patching/' + S.family(target, direction) : method);

  // ---- display formats (shared with the verification, which re-renders them from the raw strings) ---------------------
  S.fmt = {
    pp: (v) => f.n(v, 1),
    pp2: (v) => f.n(v, 2),
    pct: (frac) => f.n(100 * frac, 1),
    rec: (v) => f.n(v, 0),
    logit: (v) => f.n(v, 3),
    ba: (frac) => f.n(100 * frac, 1) + '%',
  };
  /** The headline statistic of each method (what the big number shows). */
  S.HEAD = {
    zero: { col: 'ba_loss_subject_mean_pp', lo: 'ba_loss_ci_low_pp', hi: 'ba_loss_ci_high_pp', text: (v) => S.fmt.pp(v), unit: 'pp', name: 'balanced-accuracy loss' },
    mean: { col: 'ba_loss_subject_mean_pp', lo: 'ba_loss_ci_low_pp', hi: 'ba_loss_ci_high_pp', text: (v) => S.fmt.pp(v), unit: 'pp', name: 'balanced-accuracy loss' },
    tracing: { col: 'recovery_fixed_pct', text: (v) => S.fmt.rec(v), unit: '%', name: 'margin recovery' },
    patching: { col: 'normalized_transfer_pooled', lo: 'normalized_transfer_pooled_ci_low', hi: 'normalized_transfer_pooled_ci_high', text: (v) => S.fmt.pct(v), unit: '%', name: 'normalized transfer' },
    control: { col: 'normalized_control_matched_pooled', lo: 'normalized_control_matched_pooled_ci_low', hi: 'normalized_control_matched_pooled_ci_high', text: (v) => S.fmt.pct(v), unit: '%', name: 'same-class control transfer' },
  };
})();
