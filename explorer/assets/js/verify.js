/* In-browser integrity checks of this build (used by the Verification drawer and by explorer/verify_explorer.py):
   every registered condition resolves to its recorded row through the pages' own lookup code; every measured target is
   selectable; rendered numbers equal the source values; trial-level files exist and align; the Findings claims hold. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h;
  const V = (EX.verify = {});

  V.run = async function (opts = {}) {
    const t0 = performance.now(), checks = [];
    const add = (name, passed, detail) => checks.push({ name, passed: !!passed, detail: detail === undefined ? '' : String(detail) });
    const C = EX.core, R = C.registry;
    // 1. counts
    const sum = R.sets.reduce((a, s) => a + s.n, 0);
    const recount = R.sets.reduce((a, s) => a + s.targets.length * (s.directions ? s.directions.length : 1), 0);
    add('registry: 14,855 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416 + GPT-2 363), recounted from the sets',
      sum === 14855 && recount === 14855 && R.totals.cbramod === 7054 && R.totals.labram_original === 7022 && R.totals.labram_supplement === 416 && R.totals.gpt2 === 363,
      `${sum} / ${R.totals.cbramod} / ${R.totals.labram_original} / ${R.totals.labram_supplement} / ${R.totals.gpt2}`);
    add('registry: builder reconciliation with condition_counts.csv and every coverage table', R.checks.every((c) => c.passed), `${R.checks.length} checks`);
    // 2. every condition resolves to its recorded row (the pages' own lookups)
    const pz = EX.pages.zero({}), pm = EX.pages.mean({}), pt = EX.pages.tracing({}), pp = EX.pages.patching({});
    await Promise.all([pz.load(), pm.load(), pt.load(), pp.load()]);
    let resolved = 0, bad = [];
    for (const s of R.sets) {
      for (const t of s.targets) {
        const dirs = s.directions || [null];
        for (const d of dirs) {
          let r = null, ok = false;
          if (s.model === 'gpt2') {                          // results/gpt2/: zero ablation by condition label, patching by name
            r = (s.method === 'zero' ? pz : pp).row('gpt2', t, d, s.family);
            ok = r && (s.method === 'zero' ? r.t.raw(r.i, 'condition') === C.gpt2.zero[t] : r.t.raw(r.i, 'name') === t) && r.t.path === s.source && isFinite(r.t.num(r.i, s.method === 'zero' ? 'ioi_acc' : 'effect'));
          } else if (s.method === 'zero' || s.method === 'mean') { r = (s.method === 'zero' ? pz : pm).row(s.model, t); ok = r && r.t.raw(r.i, 'target_id') === t && (s.study === 'supplement') === r.supp; }
          else if (s.method === 'tracing') { r = pt.row(s.model, t, Number(s.alpha)); ok = r && r.t.raw(r.i, 'target_id') === t && +r.t.raw(r.i, 'alpha') === Number(s.alpha) && (s.study === 'supplement') === r.supp; }
          else { r = pp.row(s.model, t, d, s.family); ok = r && r.t.raw(r.i, 'target_id') === t && r.t.raw(r.i, 'direction') === d && (s.study === 'supplement') === r.supp && r.t.raw(r.i, 'status') === EX.R.status(s, d, t); }
          if (ok) resolved++; else if (bad.length < 10) bad.push(`${s.model}/${s.method}/${s.family}/${t}/${d || s.alpha || ''}`);
        }
      }
    }
    add('every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status)', resolved === sum && !bad.length, `${resolved} of ${sum}${bad.length ? '; e.g. ' + bad.join(', ') : ''}`);
    // 3. every measured target is selectable through the architecture or a chip
    const reach = [];
    {                                                     // GPT-2: diagram parts, whole-network chips, depth x token grid, top-3 head variants
      const row = EX.arch.row('gpt2', { measured: new Map() }), arch = new Set();
      EX.$$('[data-target]', row.svg).forEach((e) => arch.add(e.dataset.target));
      const chips = new Set(EX.arch.network('gpt2').map((x) => x[0]));
      const ok = (t) => { let mm;
        if (arch.has(t) || chips.has(t)) return true;
        if ((mm = t.match(/^r(\d+)\.pos(\d+)$/))) return arch.has(`r${mm[1]}`) && +mm[2] < C.gpt2.pos_labels.length;
        if ((mm = t.match(/^(L\d+H\d+)\|(full|pattern|value)$/))) return arch.has(mm[1]) && C.gpt2.top3.includes(mm[1]);
        return false; };
      for (const s of R.sets.filter((x) => x.model === 'gpt2')) for (const t of s.targets) if (!ok(t)) reach.push(`gpt2:${t}`);
    }
    for (const m of ['cbramod', 'labram']) {
      const row = EX.arch.row(m, { measured: new Map(), stateTargets: 'controls' });
      const rowP = EX.arch.row(m, { measured: new Map() });
      const arch = new Set([...Object.keys(row.nodes), ...Object.keys(rowP.nodes)].filter((k) => !/^RES\d+$/.test(k)));
      EX.$$('[data-target]', row.svg).forEach((e) => arch.add(e.dataset.target));
      EX.$$('[data-target]', rowP.svg).forEach((e) => arch.add(e.dataset.target));
      const chips = new Set(EX.arch.network(m).map((x) => x[0]));
      const E = C.electrodes.length;
      const ok = (t, method) => {
        if (arch.has(t) || chips.has(t)) return true;
        let mm;
        if ((mm = t.match(/^D(\d\d)-(E(\d\d)|T(\d))$/))) return arch.has(`D${mm[1]}-FULL`) && (mm[3] ? +mm[3] <= E : +mm[4] <= 4);   // depth node + slice chip / select
        if ((mm = t.match(/^(L\d\d-(?:[ST]-)?H\d\d)\/(full|pattern|value|pattern\+value|T[1-4]|E\d\d)$/))) return arch.has(mm[1]) && C.selected_heads[m].includes(mm[1]);
        return false;
      };
      for (const s of R.sets.filter((x) => x.model === m)) for (const t of s.targets) if (!ok(t, s.method)) reach.push(`${m}:${t}`);
    }
    add('every measured target has an architectural element, a network chip or a slice / variant control', !reach.length, reach.length ? reach.slice(0, 8).join(', ') : 'all reachable');
    // 4. rendered numbers equal the source (mount pages off screen for a stratified sample incl. edge cases)
    const host = h('div', { style: 'position:absolute;left:-12000px;top:0;width:1400px' });
    document.body.appendChild(host);
    const savedGo = EX.go;
    EX.go = () => {};
    const sample = [
      ['zero', { model: 'labram', target: 'ALL-HEADS-A' }], ['zero', { model: 'cbramod', target: 'L05-S-H03' }], ['mean', { model: 'labram', target: 'L12-HEADS-B' }], ['mean', { model: 'cbramod', target: 'ALL-FFN' }],
      ['tracing', { model: 'cbramod', target: 'ALL-HEADS', alpha: '3' }], ['tracing', { model: 'cbramod', target: 'L02-FFN', alpha: '3' }], ['tracing', { model: 'labram', target: 'L05-HEADS-B', alpha: '5' }], ['tracing', { model: 'labram', target: 'L07-STATE', alpha: '5' }],
      ['patching', { model: 'labram', target: 'ALL-HEADS-B', direction: 'both_feet<-left_fist' }], ['patching', { model: 'cbramod', family: 'residual', target: 'D00-T1', direction: 'right_fist<-left_fist' }],
      ['patching', { model: 'labram', family: 'selected', target: `${C.selected_heads.labram[0]}/value`, direction: 'both_fists<-both_feet' }],
      ['zero', { model: 'gpt2', target: 'ALL-HEADS' }], ['zero', { model: 'gpt2', target: 'ffn0' }], ['patching', { model: 'gpt2', target: 'L5H5' }], ['patching', { model: 'gpt2', target: 'ffn0' }],
      ['patching', { model: 'gpt2', target: 'r8.pos13' }], ['patching', { model: 'gpt2', target: 'L8H10|pattern' }], ['patching', { model: 'gpt2', target: 'L10H7' }]];
    const fmtCheck = [];
    for (const [page, params] of sample) {
      EX.clear(host);
      const pg = EX.pages[page](params);
      try {
        await pg.mount(host);
        const v = EX.$('[data-headline]', host), txt = v ? v.textContent : '';
        let src;
        if (params.model === 'gpt2' && page === 'zero') { const r = pg.row('gpt2', pg.st.target), b = pg.baseG(); src = EX.f.s(100 * (r.t.num(r.i, 'ioi_acc') - b.t.num(b.i, 'ioi_acc')), 1); }
        else if (params.model === 'gpt2') { const r = pg.row('gpt2', pg.st.target); src = EX.f.n(100 * r.t.num(r.i, 'effect'), 1) + '%'; }
        else if (page === 'zero' || page === 'mean') { const r = pg.row(pg.st.model, pg.st.target); src = EX.f.s(-r.t.num(r.i, 'ba_loss_subject_mean_pp'), 1); }
        else if (page === 'tracing') { const r = pg.row(pg.st.model, pg.st.target); src = EX.f.n(r.t.num(r.i, 'recovery_fixed_pct'), 0) + '%'; }
        else { const r = pg.row(pg.st.model, pg.st.target, pg.st.direction, pg.famKey()); src = EX.f.n(100 * r.t.num(r.i, 'normalized_transfer_pooled'), 0) + '%'; }
        fmtCheck.push({ page, target: pg.st.target, shown: txt, src, ok: txt === src && pg.st.target === params.target });
      } catch (e) { fmtCheck.push({ page, target: params.target, shown: 'error ' + e.message, src: '', ok: false }); }
      if (pg.destroy) pg.destroy();
    }
    EX.go = savedGo;
    host.remove();
    add('headline numbers rendered for a stratified sample equal the recorded values (incl. negative and >100% recovery, controls, residual, selected heads, supplement)', fmtCheck.every((x) => x.ok),
      fmtCheck.map((x) => `${x.page}/${x.target}: ${x.shown}${x.ok ? '' : ' ≠ ' + x.src}`).join('; '));
    // edge cases directly from the tables
    const neg = pt.row('cbramod', 'ALL-HEADS', 3), over = pt.row('cbramod', 'L02-FFN', 3);
    add('negative and >100% tracing recoveries are kept as recorded (never clipped)', neg.t.num(neg.i, 'recovery_fixed_pct') < 0 && over.t.num(over.i, 'recovery_fixed_pct') > 100,
      `CBraMod ALL-HEADS α 3: ${EX.f.n(neg.t.num(neg.i, 'recovery_fixed_pct'), 1)}%; L02-FFN: ${EX.f.n(over.t.num(over.i, 'recovery_fixed_pct'), 2)}%`);
    const P = pp.pairs, unmatched = P.where((i) => P.raw(i, 'matched_control') !== 'True').length;
    add('pairs without a matched control are flagged (control measures use matched pairs only)', unmatched === 207 && P.n === 5564, `${unmatched} of ${P.n} pairs unmatched`);
    add('same-class directions are not offered as contrasts (12 directed contrasts, none with base = source)', C.directions.length === 12 && C.directions.every((d) => d.base !== d.source) && C.directions.filter((d) => d.kind === 'primary').length === 4);
    // 5. trial-level data (local build only)
    const meta = await EX.localMeta();
    if (meta) {
      const N = C.trials.trial_id.length;
      const keys = [];
      for (const s of R.sets.filter((x) => x.model !== 'gpt2')) {         // GPT-2: outputs per prompt were not saved by the notebook
        const pickT = [s.targets[0], s.targets[Math.floor(s.targets.length / 2)], s.targets[s.targets.length - 1]];
        for (const t of pickT) {
          if (s.method === 'zero' || s.method === 'mean') keys.push([`logits:${s.model}/${s.method}/${t}`, N * 4]);
          else if (s.method === 'tracing') keys.push([`logits:${s.model}/tracing/alpha${EX.alpha(s.alpha)}/${t}`, 3 * N * 4]);
          else keys.push([`logits:${s.model}/patching/${s.family}/${t}`, meta.models[s.model].patching[s.family].pair_ids.length * 4, s.family]);
        }
      }
      let okn = 0; const miss = [];
      for (const [k, n, fam] of keys) {
        try {
          const p = await EX.load(k);
          if (fam) { const r = EX.f32(p.real), c = EX.f32(p.control); okn += r.length === n && c.length === n && r.every(isFinite) ? 1 : 0; }
          else { const a = EX.f32(p); okn += a.length === n && a.every(isFinite) ? 1 : 0; }
        } catch (e) { miss.push(k); }
      }
      add('trial-level logits exist, have the recorded shape and are finite (3 targets of every condition set)', okn === keys.length, `${okn} of ${keys.length}${miss.length ? '; missing ' + miss.slice(0, 3).join(', ') : ''}`);
      const fam = meta.models.labram.patching.main_primary, ctl = await EX.load('logits:labram/patching/main_primary/ALL-HEADS');
      const cc = EX.f32(ctl.control), unm = fam.pair_ids.map((id, k) => [id, k]).filter(([id]) => P.raw(P.find(['pair_id'], [id]), 'matched_control') !== 'True');
      add('control logits are NaN exactly for the unmatched pairs (main primary, LaBraM, all heads)', unm.every(([, k]) => isNaN(cc[k * 4])) && fam.pair_ids.every((id, k) => unm.some(([u]) => u === id) || isFinite(cc[k * 4])), `${unm.length} unmatched`);
      const eeg = await EX.load('eeg:' + meta.presets.trial_correct);
      add('EEG of a preset trial: 64 x 4 x 200 float32 model input', EX.f32(eeg).length === 51200 && eeg.shape.join('x') === '64x4x200');
      const clean = EX.f32(meta.models.labram.clean), ti = EX.UI.trialInfo(meta.presets.trial_correct), ti2 = EX.UI.trialInfo(meta.presets.trial_incorrect);
      const pred = (m, i) => EX.argmax(Array.from(EX.f32(meta.models[m].clean).subarray(i * 4, i * 4 + 4)));
      add('preset trials: one correct and one incorrect in both models, as their selection rules state', ['cbramod', 'labram'].every((m) => pred(m, ti.i) === ti.label && pred(m, ti2.i) !== ti2.label) && clean.length === N * 4,
        `${meta.presets.trial_correct}, ${meta.presets.trial_incorrect}`);
    } else add('trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out', true, 'aggregate only');
    // 6. Findings claims (directions recomputed from the same tables)
    if (!EX.FIND.last) { const holder = h('div', { style: 'position:absolute;left:-12000px;top:0;width:1400px' }); document.body.appendChild(holder); await EX.quiet(() => EX.pages.findings({}).mount(holder)); holder.remove(); }
    const F = EX.FIND.last;
    add('Findings 1: both EEG models lose more BA without FFNs than without heads (zero ablation)', F.nf.cbramod > F.nh.cbramod && F.nf.labram > F.nh.labram);
    add('Findings 2: attention dependence rises CBraMod < LaBraM < GPT-2 (share of above-chance accuracy lost); LaBraM > CBraMod in patching too', F.share.cbramod < F.share.labram && F.share.labram < F.share.gpt2 && F.nh.labram > F.nh.cbramod && F.ph.labram > F.ph.cbramod,
      `${EX.f.n(100 * F.share.cbramod, 1)}%, ${EX.f.n(100 * F.share.labram, 1)}%, ${EX.f.n(100 * F.share.gpt2, 1)}%`);
    add('Findings 3: strongest single head CBraMod < LaBraM < GPT-2; GPT-2 has ≥ 10 heads above 5%, the EEG models ≤ 2', F.top.cbramod.v < F.top.labram.v && F.top.labram.v < F.top.gpt2.v && F.nStrong.gpt2 >= 10 && F.nStrong.cbramod <= 2 && F.nStrong.labram <= 2,
      `${F.top.cbramod.name} ${EX.f.n(F.top.cbramod.v, 1)}%, ${F.top.labram.name} ${EX.f.n(F.top.labram.v, 1)}%, ${F.top.gpt2.name} ${EX.f.n(F.top.gpt2.v, 1)}%`);
    add('Findings 4: the first FFN moves > 90% in CBraMod and GPT-2, < 10% in LaBraM; CBraMod’s also restores more than LaBraM’s', F.c1.pt > 0.9 && F.layerFFN.gpt2[0] > 90 && F.lb1.pt < 0.1 && F.c1.tr3 > F.lb1.tr3,
      `${EX.f.n(100 * F.c1.pt, 1)}%, ${EX.f.n(F.layerFFN.gpt2[0], 1)}%, ${EX.f.n(100 * F.lb1.pt, 1)}%`);
    const addMax = Math.max(...['cbramod', 'labram', 'gpt2'].flatMap((m) => F.layerSum[m].map((v, l) => Math.abs(v - F.layerHeads[m][l]))));
    add('Findings 5: LaBraM together − sum intervals exclude 0 (zero, patching above; tracing below); within each layer heads add up (|sum − together| < 5 points, 36 layers); LaBraM network-wide together ≫ summed',
      F.lz.lo > 0 && F.lp.lo > 0 && F.lt3.hi < 0 && addMax < 5 && 100 * F.ph.labram > F.sumHeads.labram + 20, `zero [${EX.f.n(F.lz.lo, 2)}, ${EX.f.n(F.lz.hi, 2)}]; max layer |sum − together| ${EX.f.n(addMax, 2)} points; LaBraM ${EX.f.n(100 * F.ph.labram, 0)}% vs ${EX.f.n(F.sumHeads.labram, 0)}%`);
    add('Findings 6: EEG first second > 50% at every depth; GPT-2 changed name ≈ 100% at the embedding, last token ≈ 100% after the last layer, all other tokens ≈ 0',
      Math.min(...F.t1.flat()) > 0.5 && F.g9[0] > 0.99 && F.g13[12] > 0.99 && Math.max(...F.gOther) < 0.07, `EEG min ${EX.f.n(Math.min(...F.t1.flat()), 3)}; GPT-2 other tokens max ${EX.f.n(Math.max(...F.gOther), 3)}`);
    const eegPattern = Math.max(...[...F.pv.cbramod, ...F.pv.labram].map((x) => Math.abs(x.pattern)));
    add('Findings 7: EEG heads value-driven (|pattern| < 1% of the gap, value ≈ whole head); GPT-2 L5H5 pattern-driven, L8H10 and L8H6 value-driven',
      eegPattern < 1 && [...F.pv.cbramod, ...F.pv.labram].every((x) => Math.abs(x.value - x.full) < 0.5) && F.pv.gpt2[0].pattern / F.pv.gpt2[0].full > 0.95 && F.pv.gpt2[1].value / F.pv.gpt2[1].full > 0.9 && F.pv.gpt2[2].value / F.pv.gpt2[2].full > 0.9,
      `EEG max |pattern| ${EX.f.n(eegPattern, 2)}%; ${F.pv.gpt2.map((x) => `${x.hd} pattern ${EX.f.n(x.pattern, 1)}% value ${EX.f.n(x.value, 1)}%`).join('; ')}`);
    // 7. GPT-2 integration: prompts, structure of the recorded results, agreement with the teammate's three-way table
    const GP = C.gpt2.pairs;
    const promptsOk = GP.length === 120 && new Set(GP.map((p) => p.join('|'))).size === 120 && GP.every((p) => p[0] !== p[1]) && GP[0].join(' ') === 'Emma Luke store drink'
      && GP.every((p, k) => { const x = EX.ioiPair(k); return x.base.length === 14 && x.base.every((t, i) => (i === 9) === (t !== x.source[i])); });
    add('GPT-2 prompts: 120 distinct pairs regenerated as in the notebook (first: Emma / Luke, store / drink); base and source differ only at token 9', promptsOk, `${GP.length} pairs`);
    const gs = await EX.table('gpt2/subsystems.csv'), gAll = gs.find(['condition'], [C.gpt2.zero['ALL-HEADS']]);
    add('GPT-2 zero ablation: all heads → exactly 50% and a zero logit gap (the two prompts become identical at the last token)',
      Math.abs(gs.num(gAll, 'ioi_acc') - 0.5) < 1e-6 && Math.abs(gs.num(gAll, 'mean_gap')) < 1e-6, `accuracy ${EX.f.n(gs.num(gAll, 'ioi_acc'), 6)}, gap ${EX.f.n(gs.num(gAll, 'mean_gap'), 6)}`);
    const gr = await EX.table('gpt2/resid_pos.csv');
    const before = EX.range(13).flatMap((p) => EX.range(9).map((t) => Math.abs(gr.num(gr.find(['name'], [`r${p}.pos${t}`]), 'effect'))));
    add('GPT-2 residual positions 0–8 (before the changed name) move exactly 0 at every depth, as causal attention requires', before.length === 117 && Math.max(...before) === 0, `${before.length} conditions, max |effect| ${Math.max(...before)}`);
    const tw = await EX.table('gpt2/comparison_three_way.csv'), twRow = (metric) => tw.find(['metric'], [metric]);
    const pctIn = (metric, col) => +((tw.raw(twRow(metric), col) || '').match(/\(([-\d.]+)% of above-chance\)/) || [])[1];
    const shareOk = ['cbramod', 'labram', 'gpt2'].every((m, k) => Math.round(100 * F.share[m]) === pctIn('Zero all attention heads', ['CBraMod', 'LaBraM-Base', 'GPT-2 small'][k]));
    const topOk = ['cbramod', 'labram', 'gpt2'].every((m, k) => (tw.raw(twRow('Strongest single head (transfer)'), ['CBraMod', 'LaBraM-Base', 'GPT-2 small'][k]) || '').startsWith(`${F.top[m].name} ${(F.top[m].v / 100).toFixed(3)}`));
    add('Findings numbers agree with results/gpt2/comparison_three_way.csv (above-chance shares lost, strongest single head per model)', shareOk && topOk,
      `shares ${['CBraMod', 'LaBraM-Base', 'GPT-2 small'].map((c) => pctIn('Zero all attention heads', c) + '%').join(' / ')}`);
    const out = { all_passed: checks.every((c) => c.passed), checks, seconds: ((performance.now() - t0) / 1000).toFixed(1), build: meta ? 'local' : 'share' };
    V.last = out;
    return out;
  };
})();
