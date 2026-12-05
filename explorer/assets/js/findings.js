/* Page 05: Findings. Five findings, one chart each, computed from the recorded result tables when the page loads (no number
   is typed in by hand; EX.verify re-checks the direction of every claim). */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, s = EX.s, f = EX.f;
  const M2 = ['cbramod', 'labram'];
  const COL = { cbramod: '#3F5F86', labram: '#3E716C', heads: '#7F9DB3', ffn: '#B89F74', grey: '#B5BEC2' };

  async function data() {
    const T = {};
    const paths = {
      ab: 'comparison/ablation_components.csv', tc: 'comparison/tracing_components.csv', mp: 'comparison/activation_patching/main_primary.csv', coll: 'comparison/head_group_collective.csv',
      hg: 'comparison/head_groups.csv', base: 'comparison/baseline.csv',
      aggC: 'cbramod/activation_patching/main_primary/aggregate_primary.csv', aggL: 'labram/activation_patching/main_primary/aggregate_primary.csv',
      resC: 'cbramod/activation_patching/residual/aggregate_primary.csv', resL: 'labram/activation_patching/residual/aggregate_primary.csv',
      suppP: 'labram/head_group_supplement/activation_patching/main_primary/aggregate_primary.csv',
    };
    await Promise.all(Object.entries(paths).map(async ([k, p]) => (T[k] = await EX.table(p))));
    return T;
  }
  const pick = (t, conds, col) => { const i = t.where((k) => Object.entries(conds).every(([c, v]) => t.raw(k, c) === String(v)))[0]; return i === undefined ? NaN : t.num(i, col); };
  const ab = (T, model, method, target, col = 'ba_loss_subject_mean_pp') => pick(T.ab, { model: EX.MODELS[model], method, target_id: target }, col);
  const agg = (T, model, target, col) => { const t = model === 'cbramod' ? T.aggC : T.aggL, i = t.find(['target_id'], [target]); return i < 0 ? NaN : t.num(i, col); };
  const trc = (T, model, alpha, target, col) => { const t = T.tc, i = t.where((k) => t.raw(k, 'model') === EX.MODELS[model] && +t.raw(k, 'alpha') === alpha && t.raw(k, 'target_id') === target)[0]; return i === undefined ? NaN : t.num(i, col); };
  EX.FIND = { data, pick, ab, agg, trc };

  // ---- two small chart forms ---------------------------------------------------------------------------------------------
  /** Horizontal bars with 95% interval whiskers, in labelled groups. */
  const zoom = () => (document.body.classList.contains('presenting') ? 1.3 : 1);      // larger charts on a projector
  const niceMax = (vals) => { const m = Math.max(...vals.filter(isFinite)); const step = m > 50 ? 20 : m > 20 ? 10 : 5; return Math.ceil(m / step) * step; };
  function hbars(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    if (!o.max) o.max = niceMax(o.groups.flatMap((g) => g.bars.flatMap((b) => [b.v, b.hi])));
    const width = Math.max(320, (el.clientWidth || 640) / zoom()), lw = o.labelW || 190, vw = 70, rowH = 30, gapH = o.groups.length > 1 ? 26 : 6;
    const nRows = o.groups.reduce((a, g) => a + g.bars.length, 0), H = 8 + nRows * rowH + o.groups.length * gapH + 26;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const x0 = lw, x1 = width - vw, max = o.max, X = (v) => x0 + (Math.max(o.min || 0, Math.min(max, v)) - (o.min || 0)) / (max - (o.min || 0)) * (x1 - x0);
    for (const t of EX.chart.niceTicks(o.min || 0, max, 5)) {
      svg.appendChild(s('line', { x1: X(t), x2: X(t), y1: 4, y2: H - 22, class: 'gridl' }));
      svg.appendChild(s('text', { x: X(t), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, f.n(t, 0) + (o.tickUnit || '')));
    }
    svg.appendChild(s('line', { x1: X(0), x2: X(0), y1: 4, y2: H - 22, class: 'axis0' }));
    let y = 8;
    for (const g of o.groups) {
      if (o.groups.length > 1) { svg.appendChild(s('text', { x: 0, y: y + 16, class: 'glbl' }, g.label)); y += gapH; }
      for (const b of g.bars) {
        const bh = 18, yb = y + (rowH - bh) / 2;
        svg.appendChild(s('text', { x: lw - 10, y: yb + bh / 2 + 4.5, 'text-anchor': 'end', class: 'blbl' }, b.label));
        const r = s('rect', { x: Math.min(X(0), X(b.v)), y: yb, width: Math.max(1, Math.abs(X(b.v) - X(0))), height: bh, rx: 2, fill: b.color, class: b.hollow ? 'hollow' : '' });
        if (b.hollow) { r.setAttribute('fill', 'url(#fh-' + o.id + ')'); r.setAttribute('stroke', b.color); }
        svg.appendChild(r);
        let end = X(b.v);
        if (isFinite(b.lo) && isFinite(b.hi)) {
          svg.appendChild(s('line', { x1: X(b.lo), x2: X(b.hi), y1: yb + bh / 2, y2: yb + bh / 2, class: 'whisk' }));
          [b.lo, b.hi].forEach((v) => svg.appendChild(s('line', { x1: X(v), x2: X(v), y1: yb + bh / 2 - 5, y2: yb + bh / 2 + 5, class: 'whisk' })));
          end = Math.max(end, X(b.hi));
        }
        svg.appendChild(s('text', { x: end + 7, y: yb + bh / 2 + 4.5, class: 'bval' }, b.text || o.fmt(b.v)));
        EX.hover(r, `<b>${EX.esc(g.label ? g.label + ' · ' : '')}${EX.esc(b.label)}</b><br>${b.text || o.fmt(b.v)}${isFinite(b.lo) ? ` (95% interval ${o.fmt(b.lo)} to ${o.fmt(b.hi)})` : ''}`);
        y += rowH;
      }
    }
    const defs = s('defs', {}), pt = s('pattern', { id: 'fh-' + o.id, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
    pt.appendChild(s('rect', { width: 6, height: 6, fill: '#FAF9F6' })); pt.appendChild(s('line', { x1: 0, y1: 0, x2: 0, y2: 6, stroke: '#B5BEC2', 'stroke-width': 2.4 }));
    defs.appendChild(pt); svg.insertBefore(defs, svg.firstChild);
    if (o.xlabel) svg.appendChild(s('text', { x: x1, y: H - 6, 'text-anchor': 'end', class: 'tick' }, ''));
    el.appendChild(svg);
    el._render = () => hbars(el, o);
  }
  /** Lines over an ordered axis with direct labels at the right end. */
  function lines(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    const width = Math.max(300, (el.clientWidth || 600) / zoom()), H = o.height || 240, l = 40, r = o.right || 110, t = 14, b = 30;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const n = o.x.length, X = (i) => l + (i / (n - 1)) * (width - l - r), Y = (v) => t + (1 - (Math.max(o.min, Math.min(o.max, v)) - o.min) / (o.max - o.min)) * (H - t - b);
    for (const tk of EX.chart.niceTicks(o.min, o.max, 4)) {
      svg.appendChild(s('line', { x1: l, x2: width - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'axis0' : 'gridl' }));
      svg.appendChild(s('text', { x: l - 8, y: Y(tk) + 4, 'text-anchor': 'end', class: 'tick' }, f.n(tk, 0) + (o.unit || '')));
    }
    o.x.forEach((lab, i) => { if (o.xEvery ? i % o.xEvery === 0 || i === n - 1 : true) svg.appendChild(s('text', { x: X(i), y: H - 10, 'text-anchor': 'middle', class: 'tick' }, lab)); });
    if (o.xlabel) svg.appendChild(s('text', { x: width - r, y: H - 10, 'text-anchor': 'start', class: 'tick', dx: 8 }, o.xlabel));
    const ends = [];
    for (const se of o.series) {
      let d = '';
      se.values.forEach((v, i) => { if (isFinite(v)) d += (d ? 'L' : 'M') + X(i).toFixed(1) + ',' + Y(v).toFixed(1); });
      svg.appendChild(s('path', { d, fill: 'none', stroke: se.color, 'stroke-width': se.strong ? 3 : 2, opacity: se.faint ? 0.75 : 1, 'stroke-linejoin': 'round' }));
      se.values.forEach((v, i) => {
        if (!isFinite(v)) return;
        const c = s('circle', { cx: X(i), cy: Y(v), r: se.strong ? 4.2 : 3.4, fill: se.color, stroke: '#FAF9F6', 'stroke-width': 1.5 });
        EX.hover(c, `<b>${EX.esc(se.name)}</b> · ${EX.esc(o.x[i])}<br>${o.fmt(v)}`);
        svg.appendChild(c);
      });
      const lastI = se.values.length - 1;
      if (!se.nolabel) ends.push({ y: Y(se.values[lastI]), name: se.name, color: se.labelColor || se.color, strong: se.strong });
    }
    ends.sort((a, c) => a.y - c.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    ends.forEach((e) => svg.appendChild(s('text', { x: width - r + 8, y: e.y + 4, class: 'dlbl' + (e.strong ? ' strong' : ''), fill: e.color }, e.name)));
    el.appendChild(svg);
    el._render = () => lines(el, o);
  }

  class Findings {
    constructor(params) { this.p = params || {}; }
    async mount(root) {
      EX.busy();
      try { await this.build(root); } finally { EX.done(); }
    }
    async build(root) {
      const T = (this.T = await data()), C = EX.core, R = C.registry.totals;
      const art = h('article', { class: 'findings' });
      root.appendChild(art);
      const bt = T.base, ba = (m) => bt.num(bt.find(['model'], [EX.MODELS[m]]), 'ba_pooled_frac');
      const nh = { cbramod: ab(T, 'cbramod', 'zero', 'ALL-HEADS'), labram: ab(T, 'labram', 'zero', 'ALL-HEADS') }, nf = { cbramod: ab(T, 'cbramod', 'zero', 'ALL-FFN'), labram: ab(T, 'labram', 'zero', 'ALL-FFN') };
      const ph = { cbramod: agg(T, 'cbramod', 'ALL-HEADS', 'normalized_transfer_pooled'), labram: agg(T, 'labram', 'ALL-HEADS', 'normalized_transfer_pooled') };
      const pc = (v) => f.n(100 * v, 0);
      art.appendChild(h('header', { class: 'demo-head', 'data-step': 0 }, h('div', {}, h('div', { class: 'demo-num' }, '05'), h('h1', {}, 'Findings'),
        h('p', { class: 'demo-lede' }, `Two EEG foundation models, fine-tuned on the same motor-imagery task, reach almost the same accuracy (${f.pct(ba('cbramod'))} and ${f.pct(ba('labram'))}). Do they get there the same way inside? We switched parts off, replaced them with averages, restored them under noise and copied them between trials.`))));
      art.appendChild(h('div', { class: 'studymap', 'data-step': 0 },
        h('div', {}, h('b', {}, f.int(C.trials.trial_id.length)), h('span', {}, `validation trials from ${C.subjects.length} people, 4 movements`)),
        h('div', {}, h('b', {}, '2'), h('span', {}, 'models: CBraMod and LaBraM-Base')),
        h('div', {}, h('b', {}, '4'), h('span', {}, 'interventions')),
        h('div', {}, h('b', {}, f.int(R.total)), h('span', {}, 'measured conditions'))));
      const finding = (k, title, chartFn, text, tryIt) => {
        const sec = h('section', { class: 'finding', 'data-step': k });
        const chart = h('div', { class: 'fig' });
        sec.append(h('div', { class: 'f-text' }, h('div', { class: 'f-num' }, String(k)), h('h2', {}, title), h('p', { html: text }), tryIt ? h('a', { class: 'try', href: EX.hashFor(tryIt[0], tryIt[1]) }, tryIt[2] + ' →') : null), chart);
        art.appendChild(sec);
        chartFn(chart);
        return sec;
      };
      // 1. FFNs first
      finding(1, 'Both models rely most on their feed-forward networks', (el) => hbars(el, { id: 'f1', min: 0, fmt: (v) => f.n(v, 1) + ' points', tickUnit: '',
        groups: M2.map((m) => ({ label: EX.MODELS[m], bars: [
          { label: 'all attention heads off', v: nh[m], lo: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_low_pp'), hi: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_high_pp'), color: COL.heads },
          { label: 'all FFNs off', v: nf[m], lo: ab(T, m, 'zero', 'ALL-FFN', 'ba_loss_ci_low_pp'), hi: ab(T, m, 'zero', 'ALL-FFN', 'ba_loss_ci_high_pp'), color: COL.ffn }] })),
        aria: 'accuracy lost when all heads or all FFNs are set to zero' }),
      `Setting every FFN to zero costs <b>${f.n(nf.cbramod, 0)}</b> (CBraMod) and <b>${f.n(nf.labram, 0)}</b> (LaBraM) points of accuracy; every attention head, ${f.n(nh.cbramod, 0)} and ${f.n(nh.labram, 0)}. Points of balanced accuracy lost, averaged over the 19 people, with 95% intervals.`,
      ['zero', { model: 'labram', target: 'ALL-FFN' }, 'Try it: switch off all FFNs']);
      // 2. attention matters more in LaBraM
      const mp = T.mp, rh = mp.where((k) => mp.raw(k, 'direction').startsWith('mean') && mp.raw(k, 'statistic') === 'normalized_transfer_pooled' && mp.raw(k, 'category') === 'network_all_heads')[0];
      finding(2, 'But LaBraM-Base relies far more on attention', (el) => {
        EX.clear(el);
        const a = h('div', {}), b = h('div', {});
        el.append(h('div', { class: 'fig-title' }, 'Copy all heads from a trial of another movement: class difference transferred'), a,
          h('div', { class: 'fig-title', style: 'margin-top:14px' }, 'Switch all heads off: accuracy lost'), b);
        hbars(a, { id: 'f2a', min: 0, max: 100, fmt: (v) => f.n(v, 0) + '%', tickUnit: '%', labelW: 130, aria: 'transfer by copying all heads',
          groups: [{ label: '', bars: M2.map((m) => ({ label: EX.MODELS[m], v: 100 * mp.num(rh, m), lo: 100 * mp.num(rh, `${m}_ci_low`), hi: 100 * mp.num(rh, `${m}_ci_high`), color: COL[m] })) }] });
        hbars(b, { id: 'f2b', min: 0, fmt: (v) => f.n(v, 1) + ' points', labelW: 130, aria: 'accuracy lost without all heads',
          groups: [{ label: '', bars: M2.map((m) => ({ label: EX.MODELS[m], v: nh[m], lo: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_low_pp'), hi: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_high_pp'), color: COL[m] })) }] });
      },
      `Copying all heads from a trial of another movement carries over <b>${pc(mp.num(rh, 'labram'))}%</b> of the class difference in LaBraM but only <b>${pc(mp.num(rh, 'cbramod'))}%</b> in CBraMod (difference ${f.n(100 * mp.num(rh, 'difference_ci_low'), 0)}–${f.n(100 * mp.num(rh, 'difference_ci_high'), 0)} points, 95% interval). Switching all heads off costs LaBraM ${f.n(nh.labram / nh.cbramod, 0)} times as much accuracy.`,
      ['patching', { model: 'labram', target: 'ALL-HEADS' }, 'Try it: copy all heads']);
      // 3. CBraMod's first FFN
      const L = EX.range(12).map((l) => `L${EX.pad(l + 1)}`);
      const l1 = (m) => ({ zero: ab(T, m, 'zero', 'L01-FFN'), tr3: trc(T, m, 3, 'L01-FFN', 'recovery_fixed_pct'), pt: agg(T, m, 'L01-FFN', 'normalized_transfer_pooled') });
      const c1 = l1('cbramod'), lb1 = l1('labram');
      finding(3, 'CBraMod funnels the class information through its first FFN', (el) => {
        EX.clear(el);
        const box = h('div', {});
        el.append(h('div', { class: 'fig-title' }, 'Copy one FFN at a time (block 1 to 12): class difference transferred'), box);
        lines(box, { x: L.map((x, i) => String(i + 1)), min: 0, max: 100, unit: '%', height: 250,
          series: M2.map((m) => ({ name: EX.MODELS[m], color: COL[m], strong: m === 'cbramod', values: L.map((l) => 100 * agg(T, m, `${l}-FFN`, 'normalized_transfer_pooled')) })), fmt: (v) => f.n(v, 0) + '% of the class difference', aria: 'transfer by copying one FFN, by block' });
      },
      `Copying only the FFN of block 1 from another trial transfers <b>${pc(c1.pt)}%</b> of the class difference in CBraMod, against ${pc(lb1.pt)}% in LaBraM. The same part undoes ${f.n(c1.tr3, 0)}% versus ${f.n(lb1.tr3, 0)}% of the noise damage when restored, and switching it off costs ${f.n(c1.zero, 1)} versus ${f.n(lb1.zero, 1)} points. Chart: copying one FFN at a time, block 1 to 12.`,
      ['patching', { model: 'cbramod', target: 'L01-FFN' }, 'Try it: copy CBraMod’s block-1 FFN']);
      // 4. collective attention in LaBraM
      const co = T.coll, net = (m, method, alpha) => co.where((k) => co.raw(k, 'model') === EX.MODELS[m] && co.raw(k, 'scope') === 'network' && co.raw(k, 'method') === method && (alpha === undefined || +co.raw(k, 'alpha') === alpha))[0];
      const d = (m, method, alpha) => { const k = net(m, method, alpha); return { v: co.num(k, 'collective_minus_sum'), lo: co.num(k, 'ci_low'), hi: co.num(k, 'ci_high'), c: co.num(k, 'collective'), s: co.num(k, 'sum_of_halves'), a: co.num(k, 'half_1'), b: co.num(k, 'half_2') }; };
      const lz = d('labram', 'zero'), lp = d('labram', 'activation_patching'), lt3 = d('labram', 'tracing', 3), cz = d('cbramod', 'zero');
      const hg = (target, col) => pick(T.hg, { model: 'LaBraM-Base', method: 'zero', target_id: target, measure: 'BA loss', estimator: 'subject mean' }, col);
      finding(4, 'LaBraM’s attention works as a whole, not as two halves', (el) => hbars(el, { id: 'f4', max: 20, min: 0, fmt: (v) => f.n(v, 1) + ' points', labelW: 230,
        groups: [{ label: 'LaBraM-Base: accuracy lost when heads are switched off', bars: [
          { label: 'group A off (heads 1–5 of every block)', v: lz.a, lo: hg('ALL-HEADS-A', 'ci_low'), hi: hg('ALL-HEADS-A', 'ci_high'), color: COL.heads },
          { label: 'group B off (heads 6–10)', v: lz.b, lo: hg('ALL-HEADS-B', 'ci_low'), hi: hg('ALL-HEADS-B', 'ci_high'), color: COL.heads },
          { label: 'A + B, added up', v: lz.s, color: COL.grey, hollow: true },
          { label: 'all 120 heads off together', v: lz.c, lo: ab(T, 'labram', 'zero', 'ALL-HEADS', 'ba_loss_ci_low_pp'), hi: ab(T, 'labram', 'zero', 'ALL-HEADS', 'ba_loss_ci_high_pp'), color: COL.labram }] }],
        aria: 'LaBraM all heads versus its two halves' }),
      `Switching off either half of LaBraM’s heads costs about ${f.n(lz.a, 0)} points; the two add up to ${f.n(lz.s, 1)}, yet all heads together cost <b>${f.n(lz.c, 1)}</b> (extra ${f.n(lz.v, 1)} points, 95% interval ${f.n(lz.lo, 1)}–${f.n(lz.hi, 1)}). Copying heads shows the same (${pc(lp.c)}% together versus ${pc(lp.a)}% + ${pc(lp.b)}%); restoring under noise shows the reverse. CBraMod’s spatial and temporal branches simply add up (${f.s(cz.v, 1)} points). The halves are arbitrary fixed groups, so this shows that the effect is collective, not how it arises.`,
      ['zero', { model: 'labram', target: 'ALL-HEADS-A' }, 'Try it: switch off group A']);
      // 5. the first second
      const res = (m, id) => { const t = m === 'cbramod' ? T.resC : T.resL, i = t.find(['target_id'], [id]); return i < 0 ? NaN : t.num(i, 'normalized_transfer_pooled'); };
      const t1 = M2.map((m) => EX.range(13).map((dd) => res(m, `D${EX.pad(dd)}-T1`)));
      finding(5, 'In both models, the first second of the trial carries the difference', (el) => {
        EX.clear(el);
        const g = h('div', { class: 'two' }); el.appendChild(g);
        for (const m of M2) {
          const c = h('div', {}, h('div', { class: 'fig-title' }, EX.MODELS[m])); g.appendChild(c);
          const box = h('div', {}); c.appendChild(box);
          lines(box, { x: EX.range(13).map((dd) => (dd ? String(dd) : 'in')), min: 0, max: 100, unit: '%', height: 220, right: 62, xEvery: 2, xlabel: '',
            series: [1, 2, 3, 4].map((sx) => ({ name: sx === 1 ? '0–1 s' : 'other seconds', color: sx === 1 ? COL[m] : ['#C9CED1', '#B5BEC2', '#A3ADB2', '#9AA4A9'][sx - 1], labelColor: sx === 1 ? COL[m] : '#89979D',
              strong: sx === 1, faint: sx !== 1, nolabel: sx > 2, values: EX.range(13).map((dd) => 100 * res(m, `D${EX.pad(dd)}-T${sx}`)) })),
            fmt: (v) => f.n(v, 0) + '% transferred', aria: `${EX.MODELS[m]}: transfer by copying one second of the signal, by depth` });
        }
        el._render = null;
      },
      `Copying only the first second of the signal (all 64 electrodes) from another trial transfers <b>${f.n(100 * Math.min(...t1.flat()), 0)}–${f.n(100 * Math.max(...t1.flat()), 0)}%</b> of the class difference, wherever it is copied between blocks (horizontal axis: after block 0–12), in both models. The other seconds carry far less. Token positions are not raw-signal sources; this does not say which brain signal is involved.`,
      ['patching', { model: 'labram', target: 'D06-T1' }, 'Try it: copy the first second']);
      // what it means
      art.appendChild(h('section', { class: 'answer', 'data-step': 6 }, h('div', { class: 'label' }, 'What this means'),
        h('p', {}, 'Similar accuracy does not mean similar inner workings. Both models depend most on their FFNs, but CBraMod routes the class information through its first FFN, while LaBraM-Base also depends on its attention heads, collectively. In both, what distinguishes the movements sits mostly in the first second of the trial.'),
        h('p', { class: 'muted' }, 'These experiments show where each trained model’s decisions depend, not why the two models differ: their encoders, pretraining data (LaBraM’s includes recordings from this dataset), attention designs and layer scaling all differ at once.')));
      const lim = h('details', { class: 'limits' }, h('summary', {}, 'What these results do not show'));
      const ul = h('ul', {});
      ['One trained checkpoint per model and validation data only: every interval and test is exploratory, and no held-out confirmation exists.',
        'Patching uses pairs where both trials are classified correctly by both models; ablated, restored and patched runs are unusual hybrid states (the controls and mean ablation bound but do not remove this).',
        'The same noise level damages LaBraM more than CBraMod; restoration is measured relative to each model’s own damage.',
        'No complete circuit is identified; attention is not shown to be useless; nothing is claimed about unseen people, eye movements or cue decoding. LaBraM’s groups A and B are arbitrary halves, not spatial or temporal heads.'].forEach((x) => ul.appendChild(h('li', {}, x)));
      lim.appendChild(ul);
      art.appendChild(lim);
      art.appendChild(h('p', { class: 'small muted', style: 'margin-top:26px' }, 'Every number on this page is read from the recorded result tables when the page loads. ', h('button', { class: 'linkbtn', onclick: () => EX.drawer.open('verify') }, 'Data & verification'), '.'));
      this.claimsData = { nh, nf, ph, c1, lb1, lz, lp, lt3, t1 };
      EX.FIND.last = this.claimsData;
    }
  }
  EX.pages = EX.pages || {};
  EX.pages.findings = (params) => new Findings(params);
})();
