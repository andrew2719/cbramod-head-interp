/* In-browser integrity checks of this build (used by the Verification drawer and by explorer/verify_explorer.py), on both splits:
   every registered condition resolves to exactly its recorded row through the pages' own lookups; every measured target is
   reachable through the component selector or a section control, and every selector setting is measured; rendered headline
   numbers equal the recorded values (validation, test, comparison); the comparison rows agree with both splits' tables; the
   findings, the input diagnostics and the trial-level files are consistent; the GPT-2 reference tables have their recorded shape,
   agree with each other and with the page's numbers. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, S = EX.store, A = EX.arch;
  const V = (EX.verify = {});
  const pad = EX.pad;

  V.run = async function () {
    const t0 = performance.now(), checks = [];
    const add = (name, passed, detail) => checks.push({ name, passed: !!passed, detail: detail === undefined ? '' : String(detail) });
    const C = EX.core;
    // 1. counts
    for (const sp of EX.SPLITS) {
      const R = C.splits[sp].registry, sum = R.sets.reduce((a, s) => a + s.n, 0), recount = R.sets.reduce((a, s) => a + s.targets.length * (s.directions ? s.directions.length : 1), 0);
      add(`${sp}: registry 14,492 target conditions (CBraMod 7,054 + LaBraM 7,022 + supplement 416), recounted from the sets`, sum === 14492 && recount === 14492 && R.totals.cbramod === 7054 && R.totals.labram_original === 7022 && R.totals.labram_supplement === 416,
        `${sum} / ${R.totals.cbramod} / ${R.totals.labram_original} / ${R.totals.labram_supplement}`);
      add(`${sp}: builder reconciliation with condition_counts.csv and every coverage table`, R.checks.every((c) => c.passed), `${R.checks.length} checks`);
    }
    add('both splits share one design: identical targets, selected heads, residual targets and condition sets (builder)', C.cross_split_checks.every((c) => c.passed), `${C.cross_split_checks.length} checks`);
    // 2. every condition of both splits resolves to its recorded row through the store
    const keys = [];
    for (const sp of EX.SPLITS) {
      keys.push(['ablation', sp, 'zero'], ['ablation', sp, 'mean'], ['tracing', sp]);
      for (const fam of S.FAMILIES) keys.push(['patching', sp, fam]);
    }
    keys.push(['comparison'], ['findings'], ['agreement']);
    await S.ready(keys);
    for (const sp of EX.SPLITS) {
      let resolved = 0, total = 0;
      const bad = [];
      for (const st of C.splits[sp].registry.sets) {
        for (const t of st.targets) {
          for (const d of st.directions || [null]) {
            total++;
            let r = null, ok = false;
            if (st.method === 'zero' || st.method === 'mean') { r = S.abl(sp, st.method, st.model, t); ok = r && r.t.raw(r.i, 'target_id') === t && (st.study === 'supplement') === r.supp; }
            else if (st.method === 'tracing') { r = S.trcFast(sp, st.model, t, st.alpha); ok = r && r.t.raw(r.i, 'target_id') === t && +r.t.raw(r.i, 'alpha') === +st.alpha && (st.study === 'supplement') === r.supp; }
            else { r = S.pat(sp, st.model, t, d); ok = r && r.family === st.family && r.t.raw(r.i, 'target_id') === t && r.t.raw(r.i, 'direction') === d && (st.study === 'supplement') === r.supp && r.t.raw(r.i, 'status') === EX.R.status(st, d, t); }
            if (ok) resolved++; else if (bad.length < 8) bad.push(`${st.model}/${st.method}/${st.family}/${t}/${d || st.alpha || ''}`);
          }
        }
      }
      add(`${sp}: every registered condition resolves to exactly its recorded row (target, α / direction, family, study, status)`, resolved === total && !bad.length, `${resolved} of ${total}${bad.length ? '; e.g. ' + bad.join(', ') : ''}`);
    }
    // aggregates of the 4 primary directions resolve too
    let aggN = 0, aggBad = 0;
    for (const sp of EX.SPLITS) for (const m of ['cbramod', 'labram']) for (const fam of ['main_primary', 'residual', 'selected_heads']) {
      for (const st of C.splits[sp].registry.sets.filter((x) => x.model === m && x.method === 'patching' && x.family === fam)) for (const t of st.targets) { aggN++; const r = S.pat(sp, m, t, 'agg'); if (!r || r.t.raw(r.i, 'target_id') !== t) aggBad++; }
    }
    add('every patching target of the primary families has its 4-direction aggregate row on both splits', !aggBad, `${aggN - aggBad} of ${aggN}`);
    // 3. reachability: selector targets <-> measured targets
    const reach = [], dead = [];
    for (const m of ['cbramod', 'labram']) {
      const selT = A.allSelectorTargets(m);
      for (const t of selT) { const back = A.fromTarget(m, t); if (!back || A.toTarget(m, back) !== t) reach.push(`round-trip ${m}:${t}`); }
      for (const st of C.splits.validation.registry.sets.filter((x) => x.model === m)) {
        for (const t of st.targets) {
          let ok = selT.has(t), mm;
          if (!ok && st.method === 'tracing' && (t === 'EMB' || /^L\d\d-STATE$/.test(t))) ok = true;                                   // depth slider (0-12)
          if (!ok && (mm = t.match(/^D(\d\d)-(FULL|E(\d\d)|T([1-4]))$/))) ok = +mm[1] <= 12 && (!mm[3] || +mm[3] <= C.electrodes.length);    // residual section
          if (!ok && (mm = t.match(/^(L\d\d-(?:[ST]-)?H\d\d)\/(full|pattern|value|pattern\+value|E(\d\d)|T[1-4])$/))) ok = C.selected_heads[m].includes(mm[1]);   // selected-head sections
          if (!ok) reach.push(`${m}:${st.method}:${t}`);
        }
      }
      for (const method of ['zero', 'mean', 'tracing', 'patching']) {
        const measured = EX.R.targets(m, method, method === 'tracing' ? { alpha: 3 } : method === 'patching' ? { family: 'main_primary' } : {});
        for (const t of selT) if (!measured.has(t)) dead.push(`${m}:${method}:${t}`);
      }
    }
    add('every measured target is reachable (component selector, depth slider, residual or selected-head controls) and the selector round-trips', !reach.length, reach.length ? reach.slice(0, 6).join(', ') : `${A.allSelectorTargets('cbramod').size} + ${A.allSelectorTargets('labram').size} selector settings`);
    add('every selector setting (9 component kinds × layers × heads / groups) is measured by all four methods', !dead.length, dead.length ? dead.slice(0, 6).join(', ') : 'none unmeasured');
    // 4. rendered numbers equal the recorded values (pages mounted off screen)
    const host = h('div', { style: 'position:absolute;left:-14000px;top:0;width:1400px' });
    document.body.appendChild(host);
    const savedGo = EX.go, savedSplit = EX.shared.split, savedModel = EX.shared.model;
    EX.go = () => {};
    const sample = [
      ['zero', 'validation', { model: 'labram', target: 'ALL-HEADS-A' }], ['zero', 'test', { model: 'cbramod', target: 'L05-S-H03' }], ['zero', 'comparison', { model: 'labram', target: 'ALL-FFN' }],
      ['mean', 'validation', { model: 'labram', target: 'L12-HEADS-B' }], ['mean', 'test', { model: 'cbramod', target: 'ALL-FFN' }], ['mean', 'comparison', { model: 'cbramod', target: 'L01-FFN' }],
      ['tracing', 'validation', { model: 'cbramod', target: 'ALL-HEADS', alpha: '3' }], ['tracing', 'validation', { model: 'cbramod', target: 'L02-FFN', alpha: '3' }], ['tracing', 'test', { model: 'labram', target: 'L05-HEADS-B', alpha: '5' }],
      ['tracing', 'comparison', { model: 'labram', target: 'ALL-FFN', alpha: '5' }],
      ['patching', 'validation', { model: 'labram', target: 'ALL-HEADS-B', direction: 'both_feet<-left_fist' }], ['patching', 'test', { model: 'cbramod', target: 'L01-FFN', direction: 'agg' }],
      ['patching', 'test', { model: 'labram', target: 'L07-H02', direction: 'right_fist<-both_fists', donor: 'control' }], ['patching', 'comparison', { model: 'cbramod', target: 'ALL-HEADS', direction: 'left_fist<-right_fist' }],
    ];
    const shown = [];
    const col = { zero: 'ba_loss_subject_mean_pp', mean: 'ba_loss_subject_mean_pp', tracing: 'recovery_fixed_pct' };
    for (const [page, split, params] of sample) {
      EX.clear(host);
      EX.shared.split = split;
      const pg = EX.pages[page](params);
      try {
        await pg.mount(host);
        const els = EX.$$('.results[data-results] [data-headline]', host).filter((e) => !e.closest('.section'));
        const okAll = S.splitsFor(split).every((sp) => {
          const e = els.find((x) => x.dataset.split === sp);
          if (!e) return false;
          let r, c;
          if (page === 'zero' || page === 'mean') { r = S.abl(sp, page, params.model, params.target); c = col[page]; }
          else if (page === 'tracing') { r = S.trcFast(sp, params.model, params.target, +params.alpha); c = col.tracing; }
          else { r = S.pat(sp, params.model, params.target, params.direction); c = params.donor === 'control' ? 'normalized_control_matched_pooled' : 'normalized_transfer_pooled'; }
          const raw = r.t.raw(r.i, c), H0 = S.HEAD[page === 'patching' && params.donor === 'control' ? 'control' : page];
          return e.dataset.headline === raw && e.firstChild.textContent === H0.text(+raw);
        });
        shown.push({ page, split, target: params.target, ok: okAll && pg.st.target === params.target, text: els.map((e) => `${e.dataset.split}:${e.firstChild.textContent}`).join('|') });
      } catch (err) { shown.push({ page, split, target: params.target, ok: false, text: 'error ' + err.message }); }
      if (pg.destroy) pg.destroy();
    }
    // sections: residual, selected head, output position, depth control, diagnostics
    const secSample = [['patching', 'validation', { model: 'labram', res: 'D00-T1', sh: 'L05-H03/value', pos: 'L05-H10/E09' }], ['patching', 'test', { model: 'cbramod', res: 'D12-E36', sh: 'L04-T-H04/pattern', pos: 'L10-T-H03/T2' }],
      ['tracing', 'test', { model: 'labram', alpha: '5', depth: '7' }], ['mean', 'validation', { model: 'cbramod', dsite: 'input', dmask: 'central' }]];
    for (const [page, split, params] of secSample) {
      EX.clear(host);
      EX.shared.split = split;
      const pg = EX.pages[page](params);
      try {
        await pg.mount(host);
        const want = [];
        if (page === 'patching') {
          want.push(['residual', S.pat(split, params.model, params.res, 'agg')], ['selected', S.pat(split, params.model, params.sh, 'agg')], ['positions', S.pat(split, params.model, params.pos, 'agg')]);
        } else if (page === 'tracing') want.push(['depth', S.trcFast(split, params.model, `L${pad(+params.depth)}-STATE`, +params.alpha), 'recovery_fixed_pct']);
        else want.push(['diagnostics', null]);
        const ok = want.every(([sec, r, c]) => {
          const e = EX.$(`[data-section="${sec}"] [data-headline]`, host);
          if (!e) return false;
          if (sec === 'diagnostics') return e.dataset.headline === EX.sections.lastDiag.raw && EX.sections.lastDiag.cid === `B-${params.dsite}-${params.dmask}`;
          return r && e.dataset.headline === r.t.raw(r.i, c || 'normalized_transfer_pooled');
        });
        shown.push({ page, split, target: Object.values(params).slice(1).join(' '), ok, text: want.map(([sec]) => sec).join('+') });
      } catch (err) { shown.push({ page, split, target: 'sections', ok: false, text: 'error ' + err.message }); }
      if (pg.destroy) pg.destroy();
    }
    EX.go = savedGo; EX.shared.split = savedSplit; EX.shared.model = savedModel;
    host.remove();
    add('headline numbers rendered for a stratified sample equal the recorded values (both splits, comparison, negative and >100% recovery, supplement, exploratory direction, same-class control, residual, selected-head, position, depth and diagnostics sections)',
      shown.every((x) => x.ok), shown.map((x) => `${x.page}/${x.split}/${x.target}${x.ok ? '' : ' ✗ ' + x.text}`).join('; '));
    // edge cases kept as recorded
    const neg = S.trcFast('validation', 'cbramod', 'ALL-HEADS', 3), over = S.trcFast('validation', 'cbramod', 'L02-FFN', 3);
    add('negative and >100% tracing recoveries are kept as recorded (never clipped)', neg.t.num(neg.i, 'recovery_fixed_pct') < 0 && over.t.num(over.i, 'recovery_fixed_pct') > 100,
      `CBraMod ALL-HEADS α 3: ${EX.f.n(neg.t.num(neg.i, 'recovery_fixed_pct'), 1)}%; L02-FFN: ${EX.f.n(over.t.num(over.i, 'recovery_fixed_pct'), 2)}%`);
    // 5. comparison rows agree with both splits' tables
    const cm = S.cache.comparison;
    const cmpSample = [['cbramod', 'zero', 'ALL-FFN', {}], ['labram', 'mean', 'ALL-HEADS-B', {}], ['labram', 'tracing', 'L01-FFN', { alpha: 3 }], ['cbramod', 'tracing', 'EMB', { alpha: 5 }],
      ['labram', 'patching/main_primary', 'ALL-HEADS', { direction: 'left_fist<-right_fist' }], ['cbramod', 'patching/main_exploratory', 'L01-FFN', { direction: 'both_feet<-left_fist' }],
      ['labram', 'patching/residual', 'D06-T1', { direction: 'both_fists<-both_feet' }], ['cbramod', 'patching/selected_heads', 'L04-T-H04/value', { direction: 'right_fist<-left_fist' }],
      ['labram', 'patching/main_primary', 'ALL-HEADS-A', { direction: 'both_feet<-both_fists' }]];
    let cmpOk = 0;
    const cmpBad = [];
    for (const [m, meth, t, o] of cmpSample) {
      const r = S.cmp(m, meth, t, o);
      const stat = r && r.t.raw(r.i, 'statistic');
      const vals = EX.SPLITS.map((sp) => {
        if (meth === 'zero' || meth === 'mean') { const x = S.abl(sp, meth, m, t); return x.t.num(x.i, stat); }
        if (meth === 'tracing') { const x = S.trcFast(sp, m, t, o.alpha); return x.t.num(x.i, stat); }
        const x = S.pat(sp, m, t, o.direction); return x.t.num(x.i, stat);
      });
      const close = (a, b) => Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(b));
      if (r && close(r.t.num(r.i, 'validation'), vals[0]) && close(r.t.num(r.i, 'test'), vals[1])) cmpOk++; else cmpBad.push(`${m}/${meth}/${t}`);
    }
    add('comparison rows (validation_vs_test/conditions.csv.gz) equal both splits’ summary tables (relative 1e-6; sample over every method and family)', cmpOk === cmpSample.length, `${cmpOk} of ${cmpSample.length}${cmpBad.length ? '; differ: ' + cmpBad.join(', ') : ''}; ${EX.f.int(cm.n)} comparison rows`);
    // 6. findings
    const F = S.cache.findings, parts = F.where(() => true);
    add('findings F1-F8: 27 parts, every part meets its criterion on validation and reproduces on test (findings.csv)', parts.length === 27 && parts.every((i) => F.raw(i, 'verdict_validation') === 'reproduces' && F.raw(i, 'verdict_test') === 'reproduces' && F.raw(i, 'overall_test_verdict') === 'reproduces'),
      `${parts.length} parts, ${new Set(parts.map((i) => F.raw(i, 'finding'))).size} findings`);
    // 7. input diagnostics
    try {
      const [cue, man, chan] = await Promise.all(['cue_ablation_summary.csv', 'condition_manifest.csv', 'channel_map.csv'].map((x) => EX.table('results/cbramod/input_diagnostics/' + x)));
      const b = man.where((i) => man.raw(i, 'experiment') === 'B');
      const names = chan.col('name');
      add('input diagnostics: 28 conditions (14 position sets × raw input / embedding), each defined, channel order = the electrode order of the study', cue.n === 28 && b.length === 28 && cue.col('condition_id').every((c) => man.find(['condition_id'], [c]) >= 0) && names.join() === C.electrodes.join(),
        `${cue.n} rows; ${names.length} channels`);
    } catch (e) { add('input diagnostics tables load', false, e.message); }
    // 8. GPT-2 reference (results/gpt2/, its own page)
    try {
      const G = C.gpt2, GX = EX.gpt2, T = await GX.tables(), ref = C.catalog.filter((e) => e.split === 'reference');
      add('GPT-2 reference: the tables its page reads are indexed with their SHA-256 (split “reference” = results/gpt2/)',
        Object.values(GX.FILES).every((p) => ref.some((e) => e.path === GX.DIR + p)) && C.catalog.every((e) => (e.split === 'reference') === e.path.startsWith(GX.DIR)), `${ref.length} files`);
      const want = { heads: EX.range(144).map((k) => `L${Math.floor(k / 12)}H${k % 12}`), blocks: ['attn', 'ffn'].flatMap((b) => EX.range(12).map((l) => b + l)),
        resid: EX.range(13 * 14).map((k) => `r${Math.floor(k / 14)}.pos${k % 14}`), deep: G.top3.flatMap((x) => ['full', 'pattern', 'value'].map((v) => `${x}|${v}`)) };
      add('GPT-2: 144 single heads, 24 blocks, 13 × 14 residual positions and 3 × 3 pattern / value rows, each once with a value; 5 zero-ablation rows; 10 summary rows',
        Object.entries(want).every(([k, w]) => T[k].col('name').join() === w.join() && T[k].colNum('effect').every(isFinite)) && T.sub.n === 5 && T.cmp.n === 10,
        Object.keys(want).map((k) => `${k} ${T[k].n}`).join(', '));
      const sub = (c) => T.sub.find(['condition'], [c]), iB = sub('Baseline (untouched)'), iH = sub('Zero ALL 144 attention heads');
      const R = (d, t) => T.resid.num(T.resid.find(['name'], [`r${d}.pos${t}`]), 'effect');
      const before = EX.range(13).every((d) => EX.range(G.changed_pos).every((t) => R(d, t) === 0));
      add('GPT-2 recorded values behave as they must: clean accuracy 100%; all heads zeroed = chance with a zero gap; tokens before the changed name move exactly 0 at every depth; the whole gap sits at the changed name at the embedding and at the last token after the last layer',
        T.sub.num(iB, 'ioi_acc') === 1 && Math.abs(T.sub.num(iH, 'ioi_acc') - G.chance) < 1e-6 && T.sub.num(iH, 'mean_gap') === 0 && before && Math.abs(R(0, G.changed_pos) - 1) < 1e-3 && Math.abs(R(12, 13) - 1) < 1e-3,
        `all heads: ${T.sub.raw(iH, 'ioi_acc')} / gap ${T.sub.raw(iH, 'mean_gap')}`);
      const hd = (n) => T.heads.num(T.heads.find(['name'], [n]), 'effect');
      const top = T.heads.col('name').slice().sort((a, b) => hd(b) - hd(a)).slice(0, 3);
      const cm = (m) => T.cmp.raw(T.cmp.find(['metric'], [m]), 'GPT-2 small');
      const drop = ((T.sub.num(iH, 'ioi_acc') - T.sub.num(iB, 'ioi_acc')) * 100).toFixed(1);
      add('GPT-2 tables agree: the pattern / value heads are the three strongest single heads, with the same whole-head effect; the three-way table quotes the strongest head and the zero-ablation loss',
        top.join() === G.top3.join() && G.top3.every((x) => Math.abs(T.deep.num(T.deep.find(['name'], [`${x}|full`]), 'effect') - hd(x)) < 1e-6)
          && cm('Strongest single head (transfer)') === `${top[0]} ${hd(top[0]).toFixed(3)} (of 144)` && cm('Zero all attention heads').startsWith(`${drop} pp`), `${top.join(', ')}; ${cm('Strongest single head (transfer)')}`);
      add('GPT-2 prompt pairs: 120 distinct pairs regenerated with the notebook generator, first pair = the notebook’s printed example (builder)',
        G.checks.every((c) => c.passed) && G.pairs.length === 120 && new Set(G.pairs.map((x) => x.join())).size === 120 && G.kept === 120, G.checks.map((c) => c.detail).join());
      const host2 = h('div', { style: 'position:absolute;left:-14000px;top:0;width:1400px' });
      document.body.appendChild(host2);
      try {
        await EX.pages.gpt2({}).mount(host2);
        const els = EX.$$('[data-src]', host2), key = (t) => (t.has('name') ? 'name' : t.has('condition') ? 'condition' : 'metric');
        const bad = els.filter((e) => { const t = T[e.dataset.src], i = t ? t.find([key(t)], [e.dataset.row]) : -1;
          return i < 0 || t.raw(i, e.dataset.col) !== e.dataset.raw || GX.FMT[e.dataset.fmt](e.dataset.raw) !== e.textContent; });
        add('GPT-2 page: every number in its text is the recorded value of its file, row and column, as formatted', els.length >= 40 && !bad.length,
          `${els.length} numbers` + (bad.length ? `; differ: ${bad.slice(0, 4).map((e) => e.dataset.src + ':' + e.dataset.row).join(', ')}` : ''));
      } finally { host2.remove(); }
    } catch (e) { add('GPT-2 reference tables load and the page draws', false, e.message); }
    // 9. design facts
    add('12 directed class contrasts (4 primary, 8 exploratory), none with base = source', C.directions.length === 12 && C.directions.every((d) => d.base !== d.source) && C.directions.filter((d) => d.kind === 'primary').length === 4);
    for (const sp of EX.SPLITS) {
      const P = await EX.table(EX.P(sp, 'cbramod/activation_patching/pairs/pair_manifest.csv')), un = P.where((i) => P.raw(i, 'matched_control') !== 'True').length;
      add(`${sp}: pairs without a matched same-class control are flagged (control measures use matched pairs only)`, P.n === C.splits[sp].n_pairs && un > 0 && un < P.n, `${un} of ${P.n} pairs unmatched`);
    }
    // 10. trial-level data (local build)
    const top = await EX.localMeta();
    if (top) {
      for (const sp of top.splits) {
        const meta = await EX.localMeta(sp), N = meta.n_trials, ks = [];
        for (const st of C.splits[sp].registry.sets) {
          for (const t of [st.targets[0], st.targets[st.targets.length - 1]]) {
            if (st.method === 'zero' || st.method === 'mean') ks.push([`logits:${sp}/${st.model}/${st.method}/${t}`, N * 4]);
            else if (st.method === 'tracing') ks.push([`logits:${sp}/${st.model}/tracing/alpha${EX.alpha(st.alpha)}/${t}`, 3 * N * 4]);
            else ks.push([`logits:${sp}/${st.model}/patching/${st.family}/${t}`, meta.models[st.model].patching[st.family].pair_ids.length * 4, true]);
          }
        }
        let okn = 0;
        const miss = [];
        for (const [k, n, pair] of ks) {
          try {
            const p = await EX.load(k);
            if (pair) { const r = EX.f32(p.real), c = EX.f32(p.control); okn += r.length === n && c.length === n && r.every(isFinite) ? 1 : 0; }
            else { const a = EX.f32(p); okn += a.length === n && a.every(isFinite) ? 1 : 0; }
          } catch (e) { miss.push(k); }
        }
        add(`${sp}: trial-level logits exist, have the recorded shape and are finite (2 targets of every condition set)`, okn === ks.length, `${okn} of ${ks.length}${miss.length ? '; missing ' + miss.slice(0, 3).join(', ') : ''}`);
        const ti = EX.UI.trialInfo(sp, meta.presets.trial_correct), ti2 = EX.UI.trialInfo(sp, meta.presets.trial_incorrect);
        const pred = (m, i) => EX.argmax(EX.trialRow(meta, m, 'clean', i));
        add(`${sp}: preset example trials are correct / incorrect in both models, as their selection rules state`, ['cbramod', 'labram'].every((m) => pred(m, ti.i) === ti.label && pred(m, ti2.i) !== ti2.label), `${ti.id}, ${ti2.id}`);
        if (top.eeg) { const eeg = await EX.load('eeg:' + ti.id); add(`${sp}: EEG of a preset trial is the 64 × 4 × 200 float32 model input`, EX.f32(eeg).length === 51200 && eeg.shape.join('x') === '64x4x200'); }
      }
    } else add('trial-level data: not part of this build (GitHub Pages / offline bundle); the example panels are left out', true, 'aggregate only');
    const out = { all_passed: checks.every((c) => c.passed), checks, seconds: ((performance.now() - t0) / 1000).toFixed(1), build: top ? 'local' : 'aggregate' };
    V.last = out;
    return out;
  };
})();
