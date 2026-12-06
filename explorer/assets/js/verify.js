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
    add('registry: 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets', sum === 14492 && recount === 14492 && R.totals.cbramod === 7054 && R.totals.labram_original === 7022 && R.totals.labram_supplement === 416,
      `${sum} / ${R.totals.cbramod} / ${R.totals.labram_original} / ${R.totals.labram_supplement}`);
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
          if (s.method === 'zero' || s.method === 'mean') { r = (s.method === 'zero' ? pz : pm).row(s.model, t); ok = r && r.t.raw(r.i, 'target_id') === t && (s.study === 'supplement') === r.supp; }
          else if (s.method === 'tracing') { r = pt.row(s.model, t, Number(s.alpha)); ok = r && r.t.raw(r.i, 'target_id') === t && +r.t.raw(r.i, 'alpha') === Number(s.alpha) && (s.study === 'supplement') === r.supp; }
          else { r = pp.row(s.model, t, d, s.family); ok = r && r.t.raw(r.i, 'target_id') === t && r.t.raw(r.i, 'direction') === d && (s.study === 'supplement') === r.supp && r.t.raw(r.i, 'status') === EX.R.status(s, d, t); }
          if (ok) resolved++; else if (bad.length < 10) bad.push(`${s.model}/${s.method}/${s.family}/${t}/${d || s.alpha || ''}`);
        }
      }
    }
    add('every registered condition resolves to exactly its recorded row (target, alpha / direction, study, status)', resolved === sum && !bad.length, `${resolved} of ${sum}${bad.length ? '; e.g. ' + bad.join(', ') : ''}`);
    // 3. every measured target is selectable through the architecture or a chip
    const reach = [];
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
      ['patching', { model: 'labram', family: 'selected', target: `${C.selected_heads.labram[0]}/value`, direction: 'both_fists<-both_feet' }]];
    const fmtCheck = [];
    for (const [page, params] of sample) {
      EX.clear(host);
      const pg = EX.pages[page](params);
      try {
        await pg.mount(host);
        const v = EX.$('[data-headline]', host), txt = v ? v.textContent : '';
        let src;
        if (page === 'zero' || page === 'mean') { const r = pg.row(pg.st.model, pg.st.target); src = EX.f.s(-r.t.num(r.i, 'ba_loss_subject_mean_pp'), 1); }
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
      for (const s of R.sets) {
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
    add('Findings claim 1: both models lose more BA without FFNs than without heads (zero ablation)', F.nf.cbramod > F.nh.cbramod && F.nf.labram > F.nh.labram);
    add('Findings claim 2: LaBraM depends more on attention (ablation larger; paired patching difference CI above 0)', F.nh.labram > F.nh.cbramod && F.ph.labram > F.ph.cbramod);
    add('Findings claim 3: CBraMod’s block-1 FFN transfers and restores more than LaBraM’s', F.c1.pt > F.lb1.pt && F.c1.tr3 > F.lb1.tr3);
    add('Findings claim 4: LaBraM together − sum intervals exclude 0 (zero ablation, patching above; tracing below)', F.lz.lo > 0 && F.lp.lo > 0 && F.lt3.hi < 0, `zero [${EX.f.n(F.lz.lo, 2)}, ${EX.f.n(F.lz.hi, 2)}], patching [${EX.f.n(F.lp.lo, 3)}, ${EX.f.n(F.lp.hi, 3)}]`);
    add('Findings claim 5: first-second patches transfer most of the gap at every depth in both models', Math.min(...F.t1.flat()) > 0.5, `min ${EX.f.n(Math.min(...F.t1.flat()), 3)}`);
    const out = { all_passed: checks.every((c) => c.passed), checks, seconds: ((performance.now() - t0) / 1000).toFixed(1), build: meta ? 'local' : 'share' };
    V.last = out;
    return out;
  };
})();
