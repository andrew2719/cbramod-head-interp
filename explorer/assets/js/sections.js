/* Method-specific sections of pages 01-04 and the illustrations next to "what this intervention changes".
   Mean ablation: the earlier CBraMod raw-input / embedding diagnostics (validation only). Causal tracing: corruption strength and
   full residual restoration at each depth (positive controls). Activation patching: shared pair selection and nested subsets,
   residual-position patching (64 electrodes x 4 seconds, depth slider), selected-head pattern / value patching (A x V) and
   selected-head output-position patching. Illustrative values are drawn as such and labelled; every number is recorded. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, s = EX.s, f = EX.f, UI = EX.UI, A = EX.arch, S = EX.store, CH = EX.chart;
  const SC = (EX.sections = {});
  const KEY = { validation: 'val', test: 'test' };
  const pad = EX.pad;

  // ---- state in the URL ------------------------------------------------------------------------------------------------
  SC.stateFrom = function (method, p) {
    const st = {};
    if (method === 'tracing') st.depth = p.depth !== undefined && p.depth !== '' && isFinite(+p.depth) ? Math.max(0, Math.min(12, +p.depth)) : 6;
    if (method === 'mean') { st.dsite = p.dsite === 'input' ? 'input' : 'emb'; st.dmask = p.dmask || 'patch0'; }
    if (method === 'patching') {
      st.res = /^D\d\d-(FULL|E\d\d|T[1-4])$/.test(p.res || '') ? p.res : 'D06-T1';
      st.sh = /^L\d\d-(?:[ST]-)?H\d\d\/(full|pattern|value|pattern\+value)$/.test(p.sh || '') ? p.sh : null;
      st.pos = /^L\d\d-(?:[ST]-)?H\d\d\/(E\d\d|T[1-4])$/.test(p.pos || '') ? p.pos : null;
    }
    return st;
  };
  SC.routeParams = function (method, st) {
    if (method === 'tracing') return { depth: st.depth !== 6 ? st.depth : undefined };
    if (method === 'mean') return { dsite: st.dsite !== 'emb' ? st.dsite : undefined, dmask: st.dmask !== 'patch0' ? st.dmask : undefined };
    if (method === 'patching') return { res: st.res !== 'D06-T1' ? st.res : undefined, sh: st.sh || undefined, pos: st.pos || undefined };
    return {};
  };

  // ---- illustrations -----------------------------------------------------------------------------------------------------
  function rng(seed) { let x = seed >>> 0; return () => ((x = (Math.imul(x, 1664525) + 1013904223) >>> 0) / 4294967296); }
  /** Original activation -> zero / mean replacement (illustrative values). */
  SC.activationIllustration = function (page, wrap) {
    const zero = page.method === 'zero', m = page.st.model, id = page.st.target, info = EX.T.info(m, id);
    const R = 6, Cc = 12, cw = 12, ch = 12, gapX = 70, W = 3 * Cc * cw + 2 * gapX, H = R * ch + 52;
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', role: 'img', 'aria-label': 'illustration of the replacement' });
    const r1 = rng(11 + id.length), base = [], mean = [];
    for (let i = 0; i < R; i++) for (let j = 0; j < Cc; j++) { const mu = Math.sin(j * 0.7 + i * 0.4) * 0.5; mean.push(mu); base.push(mu + (r1() - 0.5) * 1.6); }
    const col = (v) => CH.div(v, 1.2);
    const mat = (x0, vals, title, sub, outline) => {
      svg.appendChild(s('text', { x: x0, y: 12, class: 'ttl' }, title));
      svg.appendChild(s('text', { x: x0, y: 25, class: '' }, sub));
      for (let i = 0; i < R; i++) for (let j = 0; j < Cc; j++) svg.appendChild(s('rect', { x: x0 + j * cw, y: 32 + i * ch, width: cw - 1, height: ch - 1, fill: vals ? col(vals[i * Cc + j]) : '#FFFFFF', stroke: vals ? 'none' : '#E2DFD8' }));
      if (!vals) svg.appendChild(s('text', { x: x0 + (Cc * cw) / 2, y: 32 + (R * ch) / 2 + 4, 'text-anchor': 'middle', style: 'font-size:13px;font-weight:600;fill:#A8634F' }, 'all 0'));
      if (outline) svg.appendChild(s('rect', { x: x0 - 1.5, y: 30.5, width: Cc * cw + 2, height: R * ch + 2, fill: 'none', stroke: '#C28D7C', 'stroke-width': 2 }));
    };
    mat(0, base, 'Original activation', 'one trial (tokens × features)');
    svg.appendChild(s('text', { x: Cc * cw + gapX / 2, y: 32 + (R * ch) / 2 + 5, 'text-anchor': 'middle', class: 'op' }, '→'));
    if (zero) mat(Cc * cw + gapX, null, 'Zero ablation', 'every value set to 0', true);
    else mat(Cc * cw + gapX, mean, 'Mean ablation', 'training average at each position', true);
    svg.appendChild(s('text', { x: 2 * Cc * cw + gapX + gapX / 2, y: 32 + (R * ch) / 2 + 5, 'text-anchor': 'middle', class: 'op' }, zero ? '' : '='));
    if (!zero) mat(2 * Cc * cw + 2 * gapX, mean, 'Another trial', 'gets the same values', true);
    else {
      const x0 = 2 * Cc * cw + 2 * gapX;
      svg.appendChild(s('text', { x: x0, y: 12, class: 'ttl' }, 'Downstream'));
      ['the rest of the network', 'runs as usual on', 'the changed output'].forEach((t, k) => svg.appendChild(s('text', { x: x0, y: 50 + k * 15 }, t)));
    }
    wrap.append(h('div', { class: 'label', style: 'margin-bottom:6px' }, 'What is replaced ', UI.badge('illus-b', 'illustrative values')), svg,
      h('p', { class: 'small muted', style: 'margin:6px 0 0' }, `Schematic: the colours are made-up numbers that only show the operation. Real sizes: ${[info.heads.length ? (m === 'cbramod' ? 'each head output Z_h holds 64 electrodes × 4 s × 25 features' : 'each head output Z_h holds 257 tokens × 20 features') : '', info.ffn.length ? `each FFN output holds ${m === 'cbramod' ? '256' : '257'} tokens × 200 features` : ''].filter(Boolean).join('; ')}. ${zero ? 'Zero ablation needs no statistics.' : 'Mean ablation uses each position’s average over the 6,300 training trials (computed once; the same means serve both splits).'}`));
    return wrap;
  };
  /** A pair of trials (source / base or same-class donor / base) with the copy arrow. */
  SC.pairIllustration = function (page) {
    const wrap = h('div', { class: 'illus' }), d = page.st.direction, ctl = page.st.donor === 'control';
    const p = d === 'agg' ? null : EX.dirParse(d), CN = EX.CN;
    const W = 520, H = 150, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', role: 'img', 'aria-label': 'pair of trials' });
    const card = (x, y, title, sub, hl) => {
      svg.appendChild(s('rect', { x, y, width: 170, height: 52, rx: 6, fill: '#FFFFFF', stroke: hl ? '#C28D7C' : '#D9D5CD', 'stroke-width': hl ? 2 : 1 }));
      svg.appendChild(s('text', { x: x + 12, y: y + 21, class: 'ttl' }, title));
      svg.appendChild(s('text', { x: x + 12, y: y + 38 }, sub));
    };
    card(8, 10, ctl ? 'Same-class donor' : 'Source trial', ctl ? (p ? `${CN[p.base]} · another trial` : 'base’s own class') : (p ? CN[p.source] : 'one movement'));
    card(8, 88, 'Base trial', p ? `${CN[p.base]} · receives the copy` : 'another movement', true);
    svg.appendChild(s('path', { d: 'M93,63 L93,86', stroke: '#34434B', 'stroke-width': 1.4, 'stroke-dasharray': '3 2.5', fill: 'none', 'marker-end': 'url(#arch-arrow)' }));
    svg.appendChild(s('text', { x: 100, y: 79, style: 'font-weight:600;fill:#34434B' }, 'copy'));
    const rules = ['same person, same recording run (primary)', 'or matched runs (exploratory directions)', 'both trials classified correctly by both models', 'class gap ≥ 1 logit in both models', ctl ? 'donor: same class, subject and run as the base' : 'control donor: same class as the base'];
    rules.forEach((t, k) => svg.appendChild(s('text', { x: 200, y: 22 + k * 19 }, '· ' + t)));
    const defs = s('defs', {}), mk = s('marker', { id: 'arch-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto' });
    mk.appendChild(s('path', { d: 'M0,0 L8,4 L0,8 z', fill: '#34434B' })); defs.appendChild(mk); svg.insertBefore(defs, svg.firstChild);
    wrap.append(h('div', { class: 'label', style: 'margin-bottom:6px' }, ctl ? 'Same-class donor control' : 'One pair of trials'), svg,
      h('p', { class: 'small muted', style: 'margin:6px 0 0' }, ctl ? 'The donor has the base trial’s own class, so copying from it should not move the base toward the source class. Its transfer is subtracted from the real copy on the same matched pairs (same-class-adjusted transfer).'
        : `Direction ${EX.dirName(d)}. Primary directions pair the two fists, or both fists and both feet, within one recording run; the eight exploratory directions pair different runs, so run and class are confounded.`));
    return wrap;
  };

  // ---- dispatcher -------------------------------------------------------------------------------------------------------------
  SC.render = async function (page, box) {
    EX.clear(box);
    if (page.method === 'mean') await diagnostics(page, box);
    if (page.method === 'tracing') { await corruption(page, box); await depthControls(page, box); }
    if (page.method === 'patching') { await pairs(page, box); await residual(page, box); await selectedHeads(page, box); await outputPositions(page, box); }
  };

  // ===== mean ablation: earlier CBraMod input diagnostics ======================================================================
  const DIAG = 'cbramod/input_diagnostics/';
  const MASKS = ['patch0', 'patch1', 'patch2', 'patch3', 'frontal', 'central', ...EX.range(8).map((k) => `random${k + 1}`)];
  const maskName = (k) => (/^patch/.test(k) ? `${+k.slice(5)}–${+k.slice(5) + 1} s, all 64 electrodes` : k === 'frontal' ? 'frontal F7, FT7, F8, FT8' : k === 'central' ? 'central C3, CP3, C4, CP4' : `random set ${k.slice(6)}`);
  async function diagnostics(page, box) {
    const sec = UI.section({ id: 'diagnostics', kicker: 'Earlier diagnostic · CBraMod · validation only', title: 'Raw input and embedding: replacing fixed positions by their training mean',
      intro: 'Before the final studies, CBraMod’s input was probed directly (notebook 07, same checkpoint and validation trials): the values at fixed [electrode, second] positions of the raw model input <i>x</i>, or of the patch-embedding output <i>E</i>, were replaced by their average over the 6,300 training trials. 14 position sets × 2 sites = 28 conditions.' });
    box.appendChild(sec.el);
    const body = sec.body;
    if (page.mode !== 'validation') body.appendChild(UI.notice('info', 'Validation only: these earlier diagnostics were not part of the final suite and were not run on the held-out test split. The numbers below are validation results.'));
    let cue, man;
    try { [cue, man] = await Promise.all([EX.table('results/' + DIAG + 'cue_ablation_summary.csv'), EX.table('results/' + DIAG + 'condition_manifest.csv')]); }
    catch (e) { body.appendChild(UI.notice('warn', 'The diagnostics tables are not available in this build.')); return; }
    const st = page.st, site = st.dsite, mask = MASKS.includes(st.dmask) ? st.dmask : 'patch0', cid = `B-${site}-${mask}`;
    const ctl = h('div', { class: 'sec-ctl' },
      UI.ctl('Site', UI.seg([{ value: 'input', label: 'Raw input x' }, { value: 'emb', label: 'Patch embedding E' }], site, (v) => page.set({ dsite: v }), 'site')),
      UI.ctl('Positions', UI.select(MASKS.map((k) => ({ value: k, label: maskName(k) })), mask, (v) => page.set({ dmask: v }), { 'aria-label': 'positions' })));
    body.appendChild(ctl);
    const mi = man.find(['condition_id'], [cid]), ci = cue.find(['condition_id'], [cid]);
    const chans = new Set(man.raw(mi, 'mask_channel_indices').split(';').map(Number)), secs = new Set(man.raw(mi, 'mask_patches').split(';').map(Number));
    const grid = h('div', { class: 'two' });
    body.appendChild(grid);
    const left = h('div', {});
    grid.appendChild(left);
    left.append(h('div', { class: 'plot-title' }, `Replaced positions: ${maskName(mask)}`), h('div', { class: 'plot-sub' }, `${site === 'input' ? 'raw model input x (µV / 100), all 200 samples of each second' : 'patch-embedding output E, all 200 features of each token'} · terracotta = replaced by the training mean`));
    const gx = h('div', {}); left.appendChild(gx);
    const E = EX.core.electrodes;
    CH.grid(gx, { rows: ['0–1 s', '1–2 s', '2–3 s', '3–4 s'], cols: E, labelW: 44, maxCell: 14, cellH: 16, gap: 1, colEvery: 8, top: 16,
      value: (i, j) => (chans.has(j) && secs.has(i) ? 1 : 0), color: (v) => (v ? '#C28D7C' : '#E9E6DF'), tip: (i, j, v) => `<b>${E[j]} · ${i}–${i + 1} s</b><br>${v ? 'replaced by its training mean' : 'unchanged'}` });
    const n = (c) => cue.num(ci, c);
    left.appendChild(h('div', { class: 'headline', style: 'margin-top:14px' }, h('div', { class: 'big', 'data-headline': cue.raw(ci, 'ba_drop_subject_mean_pp'), 'data-split': 'validation' }, f.n(n('ba_drop_subject_mean_pp'), 1), h('small', {}, ' pp')),
      h('div', { class: 'unit' }, 'four-class balanced-accuracy drop (mean over the 19 people)'), h('div', { class: 'ci' }, `95% CI ${f.n(n('ba_drop_subject_mean_ci95_low_pp'), 1)} to ${f.n(n('ba_drop_subject_mean_ci95_high_pp'), 1)}`),
      h('p', { class: 'say', html: `Pooled balanced accuracy ${f.pct(n('clean_ba_pooled_fraction'))} → <b>${f.pct(n('intervened_ba_pooled_fraction'))}</b>. Left vs right fist only: ${f.n(n('LR_restricted_ba_drop_subject_mean_pp'), 1)} pp; both fists vs both feet only: ${f.n(n('FF_restricted_ba_drop_subject_mean_pp'), 1)} pp. ${f.int(n('n_replaced_values_per_trial'))} values replaced per trial.` })));
    const right = h('div', {});
    grid.appendChild(right);
    const metric = st.dmetric || 'ba_drop_subject_mean';
    right.append(h('div', { class: 'plot-title' }, `All 14 position sets at the ${site === 'input' ? 'raw input' : 'patch embedding'}`), h('div', { class: 'plot-sub' }, 'four-class BA drop (pp), mean over people, 95% CI · click a row to select it'));
    const g2 = h('div', {}); right.appendChild(g2);
    CH.rows(g2, { bars: true, fmt: (v) => f.n(v, 1) + ' pp', labelW: 170, rows: MASKS.map((k) => { const i = cue.find(['condition_id'], [`B-${site}-${k}`]); return { id: k, label: maskName(k).replace(', all 64 electrodes', ''), sel: k === mask,
      series: [{ v: cue.num(i, 'ba_drop_subject_mean_pp'), lo: cue.num(i, 'ba_drop_subject_mean_ci95_low_pp'), hi: cue.num(i, 'ba_drop_subject_mean_ci95_high_pp'), color: k === mask ? '#C28D7C' : '#5E86A3' }] }; }),
    onPick: (k) => page.set({ dmask: k }) });
    right.appendChild(h('p', { class: 'small muted', style: 'margin:6px 0 0' }, 'The 8 random 4-electrode sets (seed 7150, drawn from the 56 electrodes outside the frontal and central sets) show what replacing any 16 positions costs. Source: results/cbramod/input_diagnostics/cue_ablation_summary.csv, exported byte for byte from notebook 07.'));
    const d = h('details', { class: 'more' }, h('summary', {}, 'All recorded statistics of this diagnostic (every column)'));
    d.addEventListener('toggle', () => { if (d.open && !d._done) { d._done = true; d.appendChild(UI.kvTable(cue.columns.map((c) => [c, EX.esc(cue.raw(ci, c))]))); } });
    body.appendChild(d);
    SC.lastDiag = { cid, raw: cue.raw(ci, 'ba_drop_subject_mean_pp') };
  }

  // ===== causal tracing: corruption strength =================================================================================
  async function corruption(page, box) {
    const sec = UI.section({ id: 'corruption', kicker: 'Causal tracing · the corrupted run', title: 'How much the noise damages each model',
      intro: 'The same multipliers (α = 3 and 5 times each model’s own embedding SD σ) damage LaBraM-Base more than CBraMod. Recovery is always measured relative to a model’s own damage (TE).' });
    box.appendChild(sec.el);
    const sps = S.splitsFor(page.mode), cmp = page.mode === 'comparison';
    const tabs = {};
    const jobs = sps.map(async (sp) => (tabs[sp] = await EX.table(EX.P(sp, 'comparison/tracing_corruption.csv'))));
    const two = h('div', { class: 'two' });
    sec.body.appendChild(two);
    await Promise.all(jobs);
    {
      const left = h('div', {}), right = h('div', {});
      two.append(left, right);
      left.append(h('div', { class: 'plot-title' }, 'Balanced accuracy: clean and corrupted'), h('div', { class: 'plot-sub' }, 'pooled trials and noise draws'));
      if (cmp) left.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
      const g = h('div', {}); left.appendChild(g);
      const rows = [];
      for (const m of ['cbramod', 'labram']) {
        const lab = EX.MODELS[m];
        const get = (sp, alpha, c) => { const t = tabs[sp], i = t.where((k) => t.raw(k, 'model') === lab && +t.raw(k, 'alpha') === alpha)[0]; return i === undefined ? NaN : t.num(i, c); };
        rows.push({ label: `${lab} · clean`, series: sps.map((sp) => ({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: get(sp, 3, 'clean_ba_pooled_frac'), color: '#929DA3' })) });
        for (const a of [3, 5]) rows.push({ label: `${lab} · ${a}σ`, sel: m === page.st.model && a === page.st.alpha, series: sps.map((sp) => ({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: get(sp, a, 'corrupted_ba_pooled_frac'), color: '#C28D7C' })) });
      }
      CH.rows(g, { bars: !cmp, fmt: (v) => S.fmt.ba(v), tickFmt: (v) => f.n(100 * v, 0) + '%', min: 0, max: 0.7, labelW: 150, rows });
      right.append(h('div', { class: 'plot-title' }, 'Total effect TE of the noise on the true-class margin'), h('div', { class: 'plot-sub' }, 'logit, mean over people, 95% CI; recovery = IE / TE'));
      if (cmp) right.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
      const g2 = h('div', {}); right.appendChild(g2);
      const rows2 = [];
      for (const m of ['cbramod', 'labram']) for (const a of [3, 5]) {
        const lab = EX.MODELS[m];
        rows2.push({ label: `${lab} · ${a}σ`, sel: m === page.st.model && a === page.st.alpha, series: sps.map((sp) => { const t = tabs[sp], i = t.where((k) => t.raw(k, 'model') === lab && +t.raw(k, 'alpha') === a)[0];
          return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: t.num(i, 'te_fixed_subject_mean_logit'), lo: t.num(i, 'te_fixed_ci_low_logit'), hi: t.num(i, 'te_fixed_ci_high_logit') }; }) });
      }
      CH.rows(g2, { fmt: (v) => f.n(v, 3), tickFmt: (v) => f.n(v, 1), labelW: 150, rows: rows2 });
      const notes = [];
      if (sps.includes('test')) {
        const pr = (m) => EX.core.splits.test.noise[m].pause_rule;
        const txt = ['cbramod', 'labram'].map((m) => { const p = pr(m); return p ? `${EX.MODELS[m]}: ${['alpha3', 'alpha5'].map((k) => `${k.slice(5)}σ ${p.result[k].within_rule ? 'within' : 'outside'} the rule (BA drop ${f.n(p.result[k].ba_drop_pp, 1)} pp, corrupted BA ${f.pct(p.result[k].corrupted_ba)}, TE ${f.n(p.result[k].te_subject_mean_logit, 3)})`).join('; ')}` : ''; }).filter(Boolean);
        if (txt.length) notes.push(`<b>Test pause rule</b> (BA drop ≥ 5 pp, corrupted BA ≥ 30%, TE ≥ 0.1 logit; reported, not enforced): ${txt.join('. ')}.`);
      }
      if (sps.includes('validation')) notes.push('On validation, CBraMod’s 3σ TE interval includes 0 (TE 0.109 logit), so its 3σ recovery percentages divide by a small number and can be extreme; the IE in logits is the stable quantity.');
      sec.body.appendChild(h('p', { class: 'small', style: 'margin:10px 0 0', html: notes.join(' ') }));
    }
  }

  // ===== causal tracing: full residual restoration at each depth ===============================================================
  async function depthControls(page, box) {
    const st = page.st, m = st.model, a = st.alpha, d = st.depth, id = d === 0 ? 'EMB' : `L${pad(d)}-STATE`, sps = S.splitsFor(page.mode), cmp = page.mode === 'comparison';
    const out = h('output', {}, d === 0 ? 'encoder output' : `after layer ${d}`);
    const slider = h('input', { type: 'range', min: 0, max: 12, step: 1, value: d, 'aria-label': 'depth of the restored residual stream', oninput: (e) => { out.textContent = +e.target.value === 0 ? 'encoder output' : `after layer ${e.target.value}`; }, onchange: (e) => page.set({ depth: +e.target.value }) });
    const sec = UI.section({ id: 'depth', kicker: 'Causal tracing · positive controls', title: 'Restoring the full residual stream at one depth',
      intro: 'Each depth is a separate experiment: the whole clean residual stream at that point (all tokens, all features) is put back into the noisy run, and everything after it is recomputed. Because nothing noisy is left after that point, the output must return to the clean run: these 13 runs per noise level check the restoration itself.',
      right: h('div', { class: 'slider-row' }, h('span', { class: 'label' }, 'Depth'), slider, out) });
    box.appendChild(sec.el);
    const stripBox = h('div', { class: 'figure-scroll' });
    sec.body.appendChild(stripBox);
    A.strip(stripBox, { rows: [{ label: 'Clean', role: 'clean' }, { label: 'Corrupted', role: 'corrupt' }, { label: 'Restored', role: 'restore' }], depth: d, src: 0, dst: 2, zeroLabel: 'encoder output (corruption site)', onPick: (x) => page.set({ depth: x }) });
    const two = h('div', { class: 'two', style: 'margin-top:12px' });
    sec.body.appendChild(two);
    const left = h('div', {}), right = h('div', {});
    two.append(left, right);
    const per = {};
    for (const sp of sps) {
      const r = S.trcFast(sp, m, id, a);
      if (!r) continue;
      const n = (c) => r.t.num(r.i, c);
      per[sp] = { big: S.fmt.rec(n('recovery_fixed_pct')), raw: r.t.raw(r.i, 'recovery_fixed_pct'), unit: '%', name: `margin recovery · ${d === 0 ? 'encoder output restored' : `output of layer ${d} restored`} · ${a}σ`,
        ci: `restored BA ${S.fmt.ba(n('restored_ba_pooled_frac'))} vs clean ${S.fmt.ba(n('clean_ba_pooled_frac'))}` };
    }
    const hl = h('div', { class: 'headline' });
    if (!cmp) { const x = per[page.mode]; if (x) hl.append(h('div', { class: 'big', 'data-headline': x.raw, 'data-split': page.mode }, x.big, h('small', {}, '%')), h('div', { class: 'unit' }, x.name), h('div', { class: 'ci' }, x.ci)); }
    else hl.appendChild(h('div', { class: 'pair-big' }, ...EX.SPLITS.map((sp) => h('div', {}, h('div', { class: 'tag' }, h('span', { class: 'mk ' + KEY[sp] }), EX.SPLIT_LABEL[sp]), per[sp] ? h('div', { class: 'big', 'data-headline': per[sp].raw, 'data-split': sp }, per[sp].big, h('small', {}, '%')) : '—', per[sp] ? h('div', { class: 'ci' }, per[sp].ci) : null))));
    left.appendChild(hl);
    // bitwise check from controls.csv
    const ctlRows = await Promise.all(sps.map((sp) => EX.table(EX.P(sp, `${m}/causal_tracing/controls.csv`)).then((t) => { const i = t.where((k) => t.raw(k, 'target_id') === id && +t.raw(k, 'alpha') === a)[0]; return i === undefined ? null : { sp, t, i }; })));
    left.appendChild(EX.ui2.metricList(ctlRows.filter(Boolean).map(({ sp, t, i }) => [`${cmp ? EX.SPLIT_LABEL[sp] + ': ' : ''}logits equal to the clean run`, `${t.raw(i, 'bitwise_equal_clean_draws')} of 3 draws bit for bit · max |Δlogit| ${t.raw(i, 'max_abs_logit_diff_vs_clean')}`, 'multi'])));
    left.appendChild(h('p', { class: 'small muted', style: 'margin:8px 0 0' }, `Restored site: ${ctlRows.find(Boolean) ? ctlRows.find(Boolean).t.raw(ctlRows.find(Boolean).i, 'sites') : ''}. Source: ${m}/causal_tracing/controls.csv and summary.csv.`));
    right.append(h('div', { class: 'plot-title' }, 'Margin recovery at every depth'), h('div', { class: 'plot-sub' }, `13 separate runs, ${a}σ · click a depth to select it`));
    if (cmp) right.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g = h('div', {}); right.appendChild(g);
    const ids = EX.range(13).map((x) => (x === 0 ? 'EMB' : `L${pad(x)}-STATE`));
    CH.profile(g, { x: ids.map((_, x) => (x === 0 ? 'enc' : String(x))), sel: d, fmt: (v) => f.n(v, 2) + '%', tickFmt: (v) => f.n(v, 0) + '%', min: 0, max: 110, height: 180, xlabel: 'depth',
      series: sps.map((sp) => ({ key: cmp ? KEY[sp] : 'val', name: cmp ? EX.SPLIT_LABEL[sp] : '', values: ids.map((x) => { const r = S.trcFast(sp, m, x, a); return { v: r ? r.t.num(r.i, 'recovery_fixed_pct') : NaN }; }) })), onPick: (x) => page.set({ depth: x }) });
  }

  // ===== activation patching: pairs and nested subsets =========================================================================
  async function pairs(page, box) {
    const sps = S.splitsFor(page.mode), cmp = page.mode === 'comparison', d = page.st.direction;
    const sec = UI.section({ id: 'pairs', kicker: 'Activation patching · shared by both models and every family', title: 'How the pairs are chosen',
      intro: 'The same pairs are used for both models and every target, so the two models are compared on identical trials. Each family below is evaluated on a nested subset of the same pairs, drawn per person and direction.' });
    box.appendChild(sec.el);
    const data = {};
    await Promise.all(sps.map(async (sp) => { data[sp] = { sb: await EX.table(EX.P(sp, 'cbramod/activation_patching/pairs/selection_bias.csv')), pm: await EX.table(EX.P(sp, 'cbramod/activation_patching/pairs/pair_manifest.csv')) }; }));
    const prim = EX.core.directions.filter((x) => x.kind === 'primary').map((x) => x.id);
    const dirs = d === 'agg' ? prim : [d];
    const fam = d === 'agg' || EX.core.directions.find((x) => x.id === d).kind === 'primary' ? 'primary' : 'exploratory';
    const stages = (sp) => {
      const t = data[sp].sb, out = new Map();
      t.where((i) => t.raw(i, 'family') === fam && dirs.includes(t.raw(i, 'direction'))).forEach((i) => { const k = t.raw(i, 'stage'); out.set(k, (out.get(k) || 0) + t.num(i, 'n_pairs')); });
      return out;
    };
    const two = h('div', { class: 'two' });
    sec.body.appendChild(two);
    const left = h('div', {}), right = h('div', {});
    two.append(left, right);
    left.append(h('div', { class: 'plot-title' }, `Selection, step by step · ${d === 'agg' ? 'the 4 primary directions' : EX.dirName(d)}`), h('div', { class: 'plot-sub' }, 'pairs remaining after each rule (summed over people)'));
    if (cmp) left.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const st0 = stages(sps[0]);
    const order = [...st0.keys()].filter((k) => fam === 'primary' || !/subset/.test(k)).sort((a, b) => (/residual subset/.test(a) && /selected-head subset/.test(b) ? 1 : /selected-head subset/.test(a) && /residual subset/.test(b) ? -1 : 0));
    const g = h('div', {}); left.appendChild(g);
    const nice = (k) => k.replace('same-run candidates', 'all same-run pairs, same person').replace('matched-run candidates', 'all matched-run pairs, same person').replace('jointly correct', 'both trials correct in both models')
      .replace('eligible: gap >= 1 in both models', 'class gap ≥ 1 logit in both models').replace('selected (cap 30)', 'selected: ≤ 30 per person (main family)').replace('selected-head subset (cap 10)', '⊂ selected-head subset: ≤ 10 per person').replace('residual subset (cap 5)', '⊂ residual subset: ≤ 5 per person');
    CH.rows(g, { bars: !cmp, fmt: (v) => f.int(v), tickFmt: (v) => (v >= 1000 ? f.n(v / 1000, 0) + 'k' : f.int(v)), labelW: 250, rows: order.map((k) => ({ label: nice(k), series: sps.map((sp) => ({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: stages(sp).get(k) })) })) });
    right.append(h('div', { class: 'plot-title' }, 'Nested evaluation subsets (primary directions)'), h('div', { class: 'plot-sub' }, 'every residual-subset pair is in the selected-head subset, and every selected-head pair is in the main selection'));
    for (const sp of sps) {
      const pm = data[sp].pm, P = pm.where((i) => pm.raw(i, 'family') === 'primary');
      const nAll = P.length, nSel = P.filter((i) => pm.raw(i, 'in_selected_head_subset') === 'True').length, nRes = P.filter((i) => pm.raw(i, 'in_residual_subset') === 'True').length;
      const nM = P.filter((i) => pm.raw(i, 'matched_control') === 'True').length, nExp = pm.n - nAll;
      const W = 460, H = 170, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', style: 'width:100%;max-width:520px;height:auto' });
      const nest = [[6, 6, W - 12, H - 12, `main family: ${f.int(nAll)} pairs`, 'all component targets · 4 primary directions', '#FFFFFF'],
        [150, 40, W - 162, H - 52, `selected-head subset: ${f.int(nSel)}`, 'pattern / value / positions of 3 heads', '#F5F3EE'],
        [290, 82, W - 302, H - 94, `residual subset: ${f.int(nRes)}`, '897 residual positions', '#EFEBE4']];
      nest.forEach(([x, y, w, hh, t1, t2, fill]) => { svg.appendChild(s('rect', { x, y, width: w, height: hh, rx: 8, fill, stroke: '#CFCBC2' })); svg.appendChild(s('text', { x: x + 10, y: y + 18, class: 'ttl' }, t1)); svg.appendChild(s('text', { x: x + 10, y: y + 33 }, t2)); });
      right.appendChild(h('div', { class: 'small', style: 'margin:8px 0 2px' }, cmp ? h('span', {}, h('span', { class: 'mk ' + KEY[sp] }), ' ', EX.SPLIT_LABEL[sp]) : null));
      right.appendChild(svg);
      right.appendChild(h('p', { class: 'small muted', style: 'margin:2px 0 6px' }, `${f.int(nM)} of the ${f.int(nAll)} primary pairs have a matched same-class control donor; exploratory directions add ${f.int(nExp)} pairs (main family only). ${EX.SPLIT_LABEL[sp]}: ${f.int(EX.core.splits[sp].n_pairs)} pairs in total.`));
    }
    if (sps.includes('test')) sec.body.appendChild(h('p', { class: 'small', style: 'margin:8px 0 0' }, 'Test pairs were rebuilt on the test trials with exactly the same rules and seed, so they are different trials from the validation pairs.'));
  }

  // ===== shared 64 x 4 grid (electrode rows, second columns) with recorded side strips ===========================================
  function positionGrid(el, o) {
    const E = EX.core.electrodes, W = 420, top = 26, lw = 44, cw = 46, ch = 8.4, side = 16, H = top + 64 * ch + 40;
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', style: 'width:100%;max-width:420px;height:auto', role: 'img', 'aria-label': '64 electrodes by 4 seconds' });
    const vE = Math.max(1e-9, ...(o.E || []).filter(isFinite).map(Math.abs)), vT = Math.max(1e-9, ...(o.T || []).filter(isFinite).map(Math.abs));
    for (let j = 0; j < 4; j++) svg.appendChild(s('text', { x: lw + j * cw + cw / 2, y: top - 8, 'text-anchor': 'middle' }, `${j}–${j + 1} s`));
    svg.appendChild(s('text', { x: lw + 4 * cw + 14 + side / 2, y: top - 8, 'text-anchor': 'middle' }, 'row'));
    for (let i = 0; i < 64; i++) {
      if (i % 4 === 0 || o.sel.row === i) svg.appendChild(s('text', { x: lw - 4, y: top + i * ch + ch - 1.5, 'text-anchor': 'end', style: `font-size:${o.sel.row === i ? 9.5 : 8}px;${o.sel.row === i ? 'font-weight:700;fill:#34434B' : ''}` }, E[i]));
      for (let j = 0; j < 4; j++) {
        const on = o.sel.all || o.sel.row === i || o.sel.col === j;
        const r = s('rect', { x: lw + j * cw + 0.5, y: top + i * ch + 0.5, width: cw - 1, height: ch - 1, fill: on ? '#C28D7C' : '#EDEAE4' });
        EX.hover(r, `<b>${E[i]} · ${j}–${j + 1} s</b><br>${on ? 'copied' : 'kept from the base trial'}`);
        r.style.cursor = 'pointer';
        r.addEventListener('click', () => o.onPick && o.onPick(o.mode === 'time' ? { col: j } : { row: i }));
        svg.appendChild(r);
      }
      if (o.E) {
        const v = o.E[i], c = s('rect', { x: lw + 4 * cw + 14, y: top + i * ch + 0.5, width: side, height: ch - 1, fill: CH.div(v, vE), stroke: o.sel.row === i ? '#34434B' : 'none', 'stroke-width': 1.4 });
        EX.hover(c, `<b>copy only ${E[i]}</b> (all 4 s)<br>${isFinite(v) ? f.n(100 * v, 1) + '% of the gap' : 'not measured'}`);
        c.style.cursor = 'pointer'; c.addEventListener('click', () => o.onPick && o.onPick({ row: i }));
        svg.appendChild(c);
      }
    }
    if (o.T) for (let j = 0; j < 4; j++) {
      const v = o.T[j], c = s('rect', { x: lw + j * cw + 0.5, y: top + 64 * ch + 8, width: cw - 1, height: 14, fill: CH.div(v, vT), stroke: o.sel.col === j ? '#34434B' : 'none', 'stroke-width': 1.4 });
      EX.hover(c, `<b>copy only ${j}–${j + 1} s</b> (all electrodes)<br>${isFinite(v) ? f.n(100 * v, 1) + '% of the gap' : 'not measured'}`);
      c.style.cursor = 'pointer'; c.addEventListener('click', () => o.onPick && o.onPick({ col: j }));
      svg.appendChild(c);
      if (isFinite(v)) svg.appendChild(s('text', { x: lw + j * cw + cw / 2, y: top + 64 * ch + 34, 'text-anchor': 'middle', style: 'font-size:9.5px' }, f.n(100 * v, 0) + '%'));
    }
    svg.appendChild(s('text', { x: 2, y: top + 64 * ch + 19, style: 'font-size:8.5px' }, 'column'));
    el.appendChild(svg);
    const pc = (v) => f.n(100 * v, v < 0.1 ? 1 : 0) + '%';
    el.appendChild(h('div', { class: 'small muted', style: 'margin-top:2px' }, 'Side strips: recorded transfer when only that row (electrode) or only that column (second) is copied; each strip has its own colour scale:'));
    el.appendChild(h('div', { class: 'ramp', style: 'margin-top:2px' }, 'rows', pc(-vE), h('i', { style: `background:${CH.rampCSS(vE, true)};width:90px` }), pc(vE), h('span', { style: 'width:12px' }), 'columns', pc(-vT), h('i', { style: `background:${CH.rampCSS(vT, true)};width:90px` }), pc(vT)));
  }

  /** Direction for the residual / selected-head families: the 4 primary directions (or their average) only. */
  const primaryDir = (page) => { const d = page.st.direction; return d === 'agg' || EX.core.directions.find((x) => x.id === d).kind === 'primary' ? d : 'agg'; };
  function dirNote(page, sec) { if (primaryDir(page) !== page.st.direction) sec.body.appendChild(UI.notice('info', `This family was run on the four primary directions only; showing their average instead of ${EX.dirName(page.st.direction)}.`)); }

  // ===== activation patching: residual positions ================================================================================
  async function residual(page, box) {
    const m = page.st.model, sps = S.splitsFor(page.mode), cmp = page.mode === 'comparison', d = primaryDir(page);
    await S.ready(sps.map((sp) => ['patching', sp, 'residual']));
    const id = page.st.res, mm = id.match(/^D(\d\d)-(FULL|E(\d\d)|T(\d))$/), depth = +mm[1], part = mm[2] === 'FULL' ? 'full' : mm[3] ? 'electrode' : 'time';
    const out = h('output', {}, depth === 0 ? 'input of layer 1' : `after layer ${depth}`);
    const go = (p) => { const nd = p.depth !== undefined ? p.depth : depth, np = p.part || part, e = p.e !== undefined ? p.e : mm[3] ? +mm[3] - 1 : 0, t = p.t !== undefined ? p.t : mm[4] ? +mm[4] - 1 : 0;
      page.set({ res: `D${pad(nd)}-${np === 'full' ? 'FULL' : np === 'electrode' ? 'E' + pad(e + 1) : 'T' + (t + 1)}` }); };
    const slider = h('input', { type: 'range', min: 0, max: 12, step: 1, value: depth, 'aria-label': 'residual depth', oninput: (e) => { out.textContent = +e.target.value === 0 ? 'input of layer 1' : `after layer ${e.target.value}`; }, onchange: (e) => go({ depth: +e.target.value }) });
    const sec = UI.section({ id: 'residual', kicker: 'Activation patching · residual family', title: 'Residual-position patching: copy the whole residual stream at chosen positions',
      intro: `At one depth, the entire residual-stream vector (everything all earlier components wrote) is copied from the source trial at the chosen positions: all ${m === 'labram' ? '257 tokens' : '256 tokens'} (full state), one electrode (a row: its 4 seconds) or one second (a column: all 64 electrodes). Each depth is a separate experiment.`,
      right: h('div', { class: 'slider-row' }, h('span', { class: 'label' }, 'Depth'), slider, out) });
    box.appendChild(sec.el);
    dirNote(page, sec);
    const E = EX.core.electrodes;
    sec.body.appendChild(h('div', { class: 'sec-ctl' },
      UI.ctl('Positions', UI.seg([{ value: 'full', label: 'Full state' }, { value: 'electrode', label: 'One electrode (row)' }, { value: 'time', label: 'One second (column)' }], part, (v) => go({ part: v }), 'positions')),
      part === 'electrode' ? UI.ctl('Electrode', UI.select(E.map((e, k) => ({ value: k, label: e })), mm[3] ? +mm[3] - 1 : 0, (v) => go({ e: +v }), { 'aria-label': 'electrode' })) : null,
      part === 'time' ? UI.ctl('Second', UI.seg([0, 1, 2, 3].map((k) => ({ value: k, label: `${k}–${k + 1} s` })), +mm[4] - 1, (v) => go({ t: +v }), 'second')) : null,
      h('span', { class: 'muted small' }, `${EX.dirName(d)} · ${m === 'labram' ? 'LaBraM’s class token is copied only with the full state' : 'CBraMod has no class token'}`)));
    const stripBox = h('div', { class: 'figure-scroll' });
    sec.body.appendChild(stripBox);
    A.strip(stripBox, { rows: [{ label: 'Source', role: 'source' }, { label: 'Base', role: 'base' }], depth, src: 0, dst: 1, onPick: (x) => go({ depth: x }) });
    const two = h('div', { class: 'two', style: 'grid-template-columns:minmax(0,0.75fr) minmax(0,1.25fr);margin-top:10px' });
    sec.body.appendChild(two);
    const left = h('div', {}), right = h('div', {});
    two.append(left, right);
    const sp0 = sps[0], val = (x) => { const r = S.pat(sp0, m, x, d); return r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN; };
    left.append(h('div', { class: 'plot-title' }, `Copied positions at ${depth === 0 ? 'the input of layer 1' : 'the output of layer ' + depth}`), h('div', { class: 'plot-sub' }, `electrode rows × second columns · terracotta = copied${cmp ? ' · side strips: validation' : ''}`));
    positionGrid(left, { sel: part === 'full' ? { all: true } : part === 'electrode' ? { row: +mm[3] - 1 } : { col: +mm[4] - 1 }, mode: part === 'time' ? 'time' : 'electrode',
      E: E.map((_, k) => val(`D${pad(depth)}-E${pad(k + 1)}`)), T: [1, 2, 3, 4].map((k) => val(`D${pad(depth)}-T${k}`)),
      onPick: (p) => (p.row !== undefined ? go({ part: 'electrode', e: p.row }) : go({ part: 'time', t: p.col })) });
    const res = h('div', { class: 'results', style: 'padding-top:0' });
    right.appendChild(res);
    res.appendChild(h('div', { class: 'res-head' }, h('h2', { style: 'font-size:16px' }, EX.T.info(m, id).label), ...sps.map((sp) => UI.splitBadge(sp))));
    EX.results.patching(res, { model: m, target: id, mode: page.mode, direction: d, donor: page.st.donor, page, onDirection: (x) => page.set({ direction: x }) });
    // depth profile
    const prof = h('div', { class: 'plot', style: 'margin-top:18px' });
    sec.body.appendChild(prof);
    prof.append(h('div', { class: 'plot-title' }, part === 'electrode' ? `Copying only ${E[+mm[3] - 1]} at each depth` : 'Copying one second (all electrodes) at each depth'), h('div', { class: 'plot-sub' }, `normalized transfer, ${EX.dirName(d)}${cmp ? ' · validation (circles) and test (diamonds)' : ''} · the full state transfers 100% by construction`));
    const g = h('div', {}); prof.appendChild(g);
    const series = [];
    const ids = (suf) => EX.range(13).map((x) => `D${pad(x)}-${suf}`);
    for (const sp of sps) {
      if (part === 'electrode') series.push({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], values: ids(mm[2]).map((x) => { const r = S.pat(sp, m, x, d); return { v: r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN, lo: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_low') : NaN, hi: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_high') : NaN }; }) });
      else for (let k = 1; k <= 4; k++) series.push({ key: KEY[sp], name: `${EX.SPLIT_LABEL[sp]} · ${k - 1}–${k} s`, faint: part === 'time' ? k !== +mm[4] : k !== 1, noCI: true, endLabel: sp === sps[sps.length - 1] && (k === 1 || k === (part === 'time' && +mm[4] !== 1 ? +mm[4] : 2)) ? (k === 1 || part === 'time' ? `${k - 1}–${k} s` : 'other seconds') : '', color: sp === 'test' ? '#5E86A3' : '#34434B',
        values: ids('T' + k).map((x) => { const r = S.pat(sp, m, x, d); return { v: r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN }; }) });
    }
    CH.profile(g, { x: EX.range(13).map((x) => (x === 0 ? 'in' : String(x))), sel: depth, fmt: (v) => f.n(100 * v, 1) + '%', tickFmt: (v) => f.n(100 * v, 0) + '%', height: 230, right: 54, xlabel: 'depth (0 = input of layer 1)', series, onPick: (x) => go({ depth: x }) });
  }

  // ===== activation patching: selected heads, A x V =============================================================================
  const VARIANTS = [['full', 'Full output', 'Z = A·V, all of it from the source'], ['pattern', 'Pattern only', 'where it looks: A from the source, V from the base'],
    ['value', 'Value only', 'what it reads: V from the source, A from the base'], ['pattern+value', 'Pattern + value', 'reconstructed: A and V both from the source']];
  function avFigure(variant, model) {
    const W = 296, H = 150, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', style: 'width:100%;max-width:440px;height:auto', role: 'img', 'aria-label': 'attention pattern times values' });
    const r1 = rng(7);
    const fromSrc = { A: variant !== 'value', V: variant !== 'pattern' };
    const mat = (x0, rows, cols, cw, title, sub, src, kind) => {
      svg.appendChild(s('text', { x: x0, y: 12, class: 'ttl' }, title));
      svg.appendChild(s('text', { x: x0, y: 25 }, sub));
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
        const v = kind === 'A' ? Math.exp(-Math.abs(i - j * 1.1) * (src ? 0.9 : 0.45)) : (r1() - 0.5);
        svg.appendChild(s('rect', { x: x0 + j * cw, y: 34 + i * cw, width: cw - 1, height: cw - 1, fill: kind === 'A' ? CH.seq(v) : CH.div(v, 0.6) }));
      }
      svg.appendChild(s('rect', { x: x0 - 1.5, y: 32.5, width: cols * cw + 2, height: rows * cw + 2, fill: 'none', stroke: src ? '#C28D7C' : '#B7C0C5', 'stroke-width': src ? 2 : 1 }));
      svg.appendChild(s('text', { x: x0, y: 34 + rows * cw + 14, style: `font-weight:600;fill:${src ? '#A8634F' : '#56656C'}` }, src ? 'from the source' : 'from the base'));
    };
    mat(0, 8, 8, 12, 'A  attention pattern', 'queries × keys', fromSrc.A, 'A');
    svg.appendChild(s('text', { x: 108, y: 86, class: 'op' }, '×'));
    mat(128, 8, 5, 12, 'V  values', 'keys × head dim', fromSrc.V, 'V');
    svg.appendChild(s('text', { x: 202, y: 86, class: 'op' }, '='));
    const full = variant === 'full';
    mat(222, 8, 5, 12, 'Z  head output', full ? 'copied as a whole' : 'recomputed in the base run', full || (fromSrc.A && fromSrc.V), 'V');
    return svg;
  }
  async function selectedHeads(page, box) {
    const m = page.st.model, heads = EX.core.selected_heads[m], sps = S.splitsFor(page.mode), cmp = page.mode === 'comparison', d = primaryDir(page);
    await S.ready(sps.map((sp) => ['patching', sp, 'selected_heads']));
    let id = page.st.sh;
    if (!id || !heads.includes(id.split('/')[0])) id = `${heads[0]}/full`;
    const [head, variant] = id.split('/');
    const sec = UI.section({ id: 'selected', kicker: 'Activation patching · selected-head family', title: 'Selected heads: where a head looks versus what it reads',
      intro: `The three heads of ${EX.MODELS[m]} with the largest transfer on the validation pairs (selected once, reused unchanged on test) are split into their attention pattern A and their values V. Copying only A asks whether the head passes the class difference through <i>where it looks</i>; copying only V, through <i>what it reads</i>. A and V both from the source must reproduce the full copy (a check).` });
    box.appendChild(sec.el);
    dirNote(page, sec);
    sec.body.appendChild(h('div', { class: 'sec-ctl' },
      UI.ctl('Head', UI.seg(heads.map((x) => ({ value: x, label: x })), head, (v) => page.set({ sh: `${v}/${variant}` }), 'selected head')),
      UI.ctl('Copy', UI.seg(VARIANTS.map(([v, label]) => ({ value: v, label })), variant, (v) => page.set({ sh: `${head}/${v}` }), 'what is copied')),
      h('span', { class: 'muted small' }, `${EX.T.info(m, head).label} · ${EX.dirName(d)}`)));
    const two = h('div', { class: 'two' });
    sec.body.appendChild(two);
    const left = h('div', {}), right = h('div', {});
    two.append(left, right);
    left.append(h('div', { class: 'label', style: 'margin-bottom:6px' }, VARIANTS.find((x) => x[0] === variant)[2], ' ', UI.badge('illus-b', 'illustrative values')), avFigure(variant, m),
      h('p', { class: 'small muted', style: 'margin:6px 0 0' }, `The resulting head output Z replaces the base trial’s Z for this one head at every query position (${m === 'labram' ? '257 tokens' : '256 tokens'}); all other heads, the FFNs and the residual stream stay the base trial’s.`));
    left.appendChild(h('div', { class: 'plot', style: 'margin-top:14px' }, h('div', { class: 'plot-title' }, `The four copies of ${head}`), h('div', { class: 'plot-sub' }, `normalized transfer, ${EX.dirName(d)} · the whole-head row uses all main-family pairs, the others the selected-head subset`)));
    if (cmp) left.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g = h('div', {}); left.appendChild(g);
    const rows = VARIANTS.map(([v, label]) => ({ id: v, label, sel: v === variant, series: sps.map((sp) => { const r = S.pat(sp, m, `${head}/${v}`, d); return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN, lo: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_low') : NaN, hi: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_high') : NaN, color: v === variant ? '#C28D7C' : '#5E86A3' }; }) }));
    rows.push({ label: 'whole head (main family)', series: sps.map((sp) => { const r = S.pat(sp, m, head, d); return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN, lo: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_low') : NaN, hi: r ? r.t.num(r.i, 'normalized_transfer_pooled_ci_high') : NaN, color: '#929DA3' }; }) });
    CH.rows(g, { bars: !cmp, fmt: (v) => f.n(100 * v, 2) + '%', tickFmt: (v) => f.n(100 * v, 1) + '%', labelW: 170, rows, onPick: (v) => VARIANTS.some((x) => x[0] === v) && page.set({ sh: `${head}/${v}` }) });
    const res = h('div', { class: 'results', style: 'padding-top:0' });
    right.appendChild(res);
    res.appendChild(h('div', { class: 'res-head' }, h('h2', { style: 'font-size:16px' }, `${head} · ${VARIANTS.find((x) => x[0] === variant)[1].toLowerCase()}`), ...sps.map((sp) => UI.splitBadge(sp))));
    EX.results.patching(res, { model: m, target: `${head}/${variant}`, mode: page.mode, direction: d, donor: page.st.donor, page, onDirection: (x) => page.set({ direction: x }) });
  }

  // ===== activation patching: output positions of a selected head ==============================================================
  async function outputPositions(page, box) {
    const m = page.st.model, heads = EX.core.selected_heads[m], sps = S.splitsFor(page.mode), d = primaryDir(page);
    let id = page.st.pos;
    if (!id || !heads.includes(id.split('/')[0])) id = `${heads[0]}/T1`;
    const [head, posk] = id.split('/'), isE = posk[0] === 'E', E = EX.core.electrodes;
    const sec = UI.section({ id: 'positions', kicker: 'Activation patching · selected-head family', title: 'One selected head, only at some output positions',
      intro: `Only <b>this head’s output</b> is copied, and only at the query positions of one electrode (a row) or one second (a column). Everything else, including every other head at those positions and the residual stream, stays the base trial’s. This differs from residual-position patching above, which copies the <b>entire residual vector</b> (the sum of all components) at those positions.` });
    box.appendChild(sec.el);
    dirNote(page, sec);
    const go = (p) => page.set({ pos: `${p.head || head}/${p.pos || posk}` });
    sec.body.appendChild(h('div', { class: 'sec-ctl' },
      UI.ctl('Head', UI.seg(heads.map((x) => ({ value: x, label: x })), head, (v) => go({ head: v }), 'selected head')),
      UI.ctl('Positions', UI.seg([{ value: 'E', label: 'One electrode (row)' }, { value: 'T', label: 'One second (column)' }], isE ? 'E' : 'T', (v) => go({ pos: v === 'E' ? 'E01' : 'T1' }), 'positions')),
      isE ? UI.ctl('Electrode', UI.select(E.map((e, k) => ({ value: k, label: e })), +posk.slice(1) - 1, (v) => go({ pos: 'E' + pad(+v + 1) }), { 'aria-label': 'electrode' }))
        : UI.ctl('Second', UI.seg([1, 2, 3, 4].map((k) => ({ value: k, label: `${k - 1}–${k} s` })), +posk.slice(1), (v) => go({ pos: 'T' + v }), 'second'))));
    const two = h('div', { class: 'two', style: 'grid-template-columns:minmax(0,0.75fr) minmax(0,1.25fr)' });
    sec.body.appendChild(two);
    const left = h('div', {}), right = h('div', {});
    two.append(left, right);
    const val = (x) => { const r = S.pat(sps[0], m, x, d); return r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN; };
    left.append(h('div', { class: 'plot-title' }, `${head}: copied query positions`), h('div', { class: 'plot-sub' }, `terracotta = this head’s output copied there · side strips: transfer of each row / column${sps.length > 1 ? ' (validation)' : ''}`));
    positionGrid(left, { sel: isE ? { row: +posk.slice(1) - 1 } : { col: +posk.slice(1) - 1 }, mode: isE ? 'electrode' : 'time',
      E: E.map((_, k) => val(`${head}/E${pad(k + 1)}`)), T: [1, 2, 3, 4].map((k) => val(`${head}/T${k}`)), onPick: (p) => (p.row !== undefined ? go({ pos: 'E' + pad(p.row + 1) }) : go({ pos: 'T' + (p.col + 1) })) });
    const res = h('div', { class: 'results', style: 'padding-top:0' });
    right.appendChild(res);
    res.appendChild(h('div', { class: 'res-head' }, h('h2', { style: 'font-size:16px' }, EX.T.info(m, `${head}/${posk}`).label), ...sps.map((sp) => UI.splitBadge(sp))));
    EX.results.patching(res, { model: m, target: `${head}/${posk}`, mode: page.mode, direction: d, donor: page.st.donor, page, onDirection: (x) => page.set({ direction: x }) });
  }
})();
