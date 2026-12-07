/* Page 05: Findings. Seven findings, each with one figure, computed from the recorded result tables when the page loads (no number
   is typed in by hand; EX.verify re-checks every claim). CBraMod and LaBraM-Base are the same-task comparison; GPT-2 small on IOI is a
   language-model reference run with the same zero-ablation and patching methods, not a controlled comparison. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, s = EX.s, f = EX.f;
  const M2 = ['cbramod', 'labram'], M3 = ['cbramod', 'labram', 'gpt2'];
  const COL = { cbramod: '#3F5F86', labram: '#3E716C', gpt2: '#8A6650', heads: '#7F9DB3', ffn: '#B89F74', grey: '#B5BEC2', pattern: '#C9A66B', value: '#5C7F99' };

  async function data() {
    const T = {};
    const paths = {
      ab: 'comparison/ablation_components.csv', tc: 'comparison/tracing_components.csv', mp: 'comparison/activation_patching/main_primary.csv', coll: 'comparison/head_group_collective.csv',
      hg: 'comparison/head_groups.csv', base: 'comparison/baseline.csv',
      aggC: 'cbramod/activation_patching/main_primary/aggregate_primary.csv', aggL: 'labram/activation_patching/main_primary/aggregate_primary.csv',
      resC: 'cbramod/activation_patching/residual/aggregate_primary.csv', resL: 'labram/activation_patching/residual/aggregate_primary.csv',
      selC: 'cbramod/activation_patching/selected_heads/aggregate_primary.csv', selL: 'labram/activation_patching/selected_heads/aggregate_primary.csv',
      suppP: 'labram/head_group_supplement/activation_patching/main_primary/aggregate_primary.csv',
      gSub: 'gpt2/subsystems.csv', gHeads: 'gpt2/heads.csv', gBlocks: 'gpt2/blocks.csv', gRes: 'gpt2/resid_pos.csv', gDeep: 'gpt2/deep.csv', g3: 'gpt2/comparison_three_way.csv',
    };
    await Promise.all(Object.entries(paths).map(async ([k, p]) => (T[k] = await EX.table(p))));
    return T;
  }
  const pick = (t, conds, col) => { const i = t.where((k) => Object.entries(conds).every(([c, v]) => t.raw(k, c) === String(v)))[0]; return i === undefined ? NaN : t.num(i, col); };
  const ab = (T, model, method, target, col = 'ba_loss_subject_mean_pp') => pick(T.ab, { model: EX.MODELS[model], method, target_id: target }, col);
  const agg = (T, model, target, col) => { const t = model === 'cbramod' ? T.aggC : T.aggL, i = t.find(['target_id'], [target]); return i < 0 ? NaN : t.num(i, col); };
  const trc = (T, model, alpha, target, col) => { const t = T.tc, i = t.where((k) => t.raw(k, 'model') === EX.MODELS[model] && +t.raw(k, 'alpha') === alpha && t.raw(k, 'target_id') === target)[0]; return i === undefined ? NaN : t.num(i, col); };
  const gv = (t, name, col = 'effect') => { const i = t.find(['name'], [name]); return i < 0 ? NaN : t.num(i, col); };
  /** Block numbers (1-12) of the k largest values, in order. */
  const topBlocks = (arr, k) => arr.map((v, i) => [v, i + 1]).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i).sort((a, b) => a - b);
  EX.FIND = { data, pick, ab, agg, trc, gv };

  // ---- chart forms -------------------------------------------------------------------------------------------------------
  const zoom = () => (document.body.classList.contains('presenting') ? 1.3 : 1);      // larger charts on a projector
  const niceMax = (vals) => { const m = Math.max(...vals.filter(isFinite)); const step = m > 50 ? 20 : m > 20 ? 10 : 5; return Math.ceil(m / step) * step; };
  /** Horizontal bars with 95% interval whiskers, in labelled groups. */
  function hbars(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    if (!o.max) o.max = niceMax(o.groups.flatMap((g) => g.bars.flatMap((b) => [b.v, b.hi])));
    const width = Math.max(o.minW || 320, (el.clientWidth || 640) / zoom()), lw = o.labelW || 190, vw = 70, rowH = o.rowH || 30, gapH = o.groups.length > 1 ? 26 : 6;
    const nRows = o.groups.reduce((a, g) => a + g.bars.length, 0), H = 8 + nRows * rowH + o.groups.length * gapH + 26;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const x0 = lw, x1 = width - vw, max = o.max, X = (v) => x0 + (Math.max(o.min || 0, Math.min(max, v)) - (o.min || 0)) / (max - (o.min || 0)) * (x1 - x0);
    let ticks = EX.chart.niceTicks(o.min || 0, max, 5);                    // fewer ticks when they would sit closer than 34 px
    for (let n = 4; n >= 2 && ticks.length > 1 && X(ticks[1]) - X(ticks[0]) < 34; n--) ticks = EX.chart.niceTicks(o.min || 0, max, n);
    for (const t of ticks) {
      svg.appendChild(s('line', { x1: X(t), x2: X(t), y1: 4, y2: H - 22, class: 'gridl' }));
      svg.appendChild(s('text', { x: X(t), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, f.n(t, o.tickDigits || 0) + (o.tickUnit || '')));
    }
    svg.appendChild(s('line', { x1: X(0), x2: X(0), y1: 4, y2: H - 22, class: 'axis0' }));
    let y = 8;
    for (const g of o.groups) {
      if (o.groups.length > 1) { svg.appendChild(s('text', { x: 0, y: y + 16, class: 'glbl' }, g.label)); y += gapH; }
      for (const b of g.bars) {
        const bh = Math.min(18, rowH - 8), yb = y + (rowH - bh) / 2;
        svg.appendChild(s('text', { x: lw - 10, y: yb + bh / 2 + 4.5, 'text-anchor': 'end', class: 'blbl' }, b.label));
        const r = s('rect', { x: Math.min(X(0), X(b.v)), y: yb, width: Math.max(1, Math.abs(X(b.v) - X(0))), height: bh, rx: 2, fill: b.color, class: b.hollow ? 'hollow' : '' });
        if (b.hollow) { r.setAttribute('fill', 'url(#fh-' + o.id + ')'); r.setAttribute('stroke', b.color); }
        svg.appendChild(r);
        let end = Math.max(X(b.v), X(0));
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
    el.appendChild(svg);
    el._render = () => hbars(el, o);
  }
  /** Lines over an ordered axis with direct labels at the right end. */
  function lines(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    const width = Math.max(260, (el.clientWidth || 600) / zoom()), H = o.height || 240, l = 40, r = o.right || 110, t = 14, b = 30;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const n = o.x.length, X = (i) => l + (i / (n - 1)) * (width - l - r), Y = (v) => t + (1 - (Math.max(o.min, Math.min(o.max, v)) - o.min) / (o.max - o.min)) * (H - t - b);
    for (const tk of EX.chart.niceTicks(o.min, o.max, 4)) {
      svg.appendChild(s('line', { x1: l, x2: width - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'axis0' : 'gridl' }));
      svg.appendChild(s('text', { x: l - 8, y: Y(tk) + 4, 'text-anchor': 'end', class: 'tick' }, f.n(tk, 0) + (o.unit || '')));
    }
    const every = o.xEvery || 1, lastShown = Math.floor((n - 1) / every) * every;
    o.x.forEach((lab, i) => { if (i % every === 0 || (i === n - 1 && i - lastShown >= every / 2 + 1)) svg.appendChild(s('text', { x: X(i), y: H - 10, 'text-anchor': 'middle', class: 'tick' }, lab)); });
    const ends = [];
    for (const se of o.series) {
      let d = '';
      se.values.forEach((v, i) => { if (isFinite(v)) d += (d ? 'L' : 'M') + X(i).toFixed(1) + ',' + Y(v).toFixed(1); });
      svg.appendChild(s('path', { d, fill: 'none', stroke: se.color, 'stroke-width': se.strong ? 3 : 2, opacity: se.faint ? 0.75 : 1, 'stroke-linejoin': 'round', 'stroke-dasharray': se.dash || null }));
      se.values.forEach((v, i) => {
        if (!isFinite(v)) return;
        const c = s('circle', { cx: X(i), cy: Y(v), r: se.strong ? 4.2 : 3.4, fill: se.color, stroke: '#FAF9F6', 'stroke-width': 1.5 });
        EX.hover(c, `<b>${EX.esc(se.name)}</b> · ${EX.esc(o.xName ? o.xName(i) : o.x[i])}<br>${o.fmt(v)}`);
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
  /** One row of dots per model (every single head), on a shared axis; a few heads labelled. */
  function strip(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    const width = Math.max(320, (el.clientWidth || 640) / zoom()), lw = o.labelW || 118, rowH = 70, H = 22 + o.rows.length * rowH + 28;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const X = (v) => lw + ((v - o.min) / (o.max - o.min)) * (width - lw - 24);
    for (const t of EX.chart.niceTicks(o.min, o.max, 6)) {
      svg.appendChild(s('line', { x1: X(t), x2: X(t), y1: 6, y2: H - 22, class: t === 0 ? 'axis0' : 'gridl' }));
      svg.appendChild(s('text', { x: X(t), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, f.n(t, 0) + '%'));
    }
    o.rows.forEach((row, r) => {
      const yc = 22 + r * rowH + rowH / 2 + 6;
      svg.appendChild(s('text', { x: 0, y: yc + 4, class: 'glbl' }, row.label));
      svg.appendChild(s('text', { x: 0, y: yc + 19, class: 'tick' }, `${row.items.length} heads`));
      row.items.forEach((it, i) => {
        const jitter = (((i * 7919) % 17) - 8) * 1.3;
        const c = s('circle', { cx: X(it.v), cy: yc + jitter, r: 3.6, fill: row.color, 'fill-opacity': 0.55, stroke: row.color, 'stroke-width': 0.8 });
        EX.hover(c, `<b>${EX.esc(row.label)} · ${EX.esc(it.name)}</b><br>${f.n(it.v, 1)}% of the gap moved`);
        svg.appendChild(c);
      });
      // labels with short leader lines, raised a step when they would collide with the previous one
      const labelled = row.items.filter((it) => row.labels.includes(it.name)).sort((a, b) => a.v - b.v);
      let lastEnd = -Infinity, level = 0;
      labelled.forEach((it) => {
        const text = `${it.name} ${f.n(it.v, 1)}%`, w = text.length * 6.6, left = it.v < 0;
        const x0 = left ? X(it.v) - 6 - w : X(it.v) + 6;
        level = x0 < lastEnd + 6 ? level + 1 : 0;
        const ty = yc - 16 - level * 13;
        svg.appendChild(s('line', { x1: X(it.v), y1: yc - 4, x2: left ? X(it.v) - 5 : X(it.v) + 5, y2: ty - 4, stroke: '#89979D', 'stroke-width': 0.8 }));
        svg.appendChild(s('text', { x: left ? X(it.v) - 6 : X(it.v) + 6, y: ty, 'text-anchor': left ? 'end' : 'start', class: 'dlbl', fill: '#2A363D' }, text));
        lastEnd = x0 + w;
      });
    });
    el.appendChild(svg);
    el._render = () => strip(el, o);
  }
  /** Scatter of the sum of a layer's single heads (x) against all its heads together (y), one point per layer and model. */
  function scatter(el, o) {
    EX.clear(el);
    el.classList.add('chart');
    const width = Math.max(300, (el.clientWidth || 560) / zoom()), H = o.height || 300, l = 46, r = 120, t = 10, b = 34;
    const svg = s('svg', { viewBox: `0 0 ${width} ${H}`, width: width * zoom(), height: H * zoom(), class: 'fchart', role: 'img', 'aria-label': o.aria || '' });
    const X = (v) => l + ((v - o.min) / (o.max - o.min)) * (width - l - r), Y = (v) => t + (1 - (v - o.min) / (o.max - o.min)) * (H - t - b);
    for (const tk of EX.chart.niceTicks(o.min, o.max, 5)) {
      svg.appendChild(s('line', { x1: X(tk), x2: X(tk), y1: t, y2: H - b, class: tk === 0 ? 'axis0' : 'gridl' }));
      svg.appendChild(s('line', { x1: l, x2: width - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'axis0' : 'gridl' }));
      svg.appendChild(s('text', { x: X(tk), y: H - b + 16, 'text-anchor': 'middle', class: 'tick' }, f.n(tk, 0) + '%'));
      svg.appendChild(s('text', { x: l - 6, y: Y(tk) + 4, 'text-anchor': 'end', class: 'tick' }, f.n(tk, 0) + '%'));
    }
    svg.appendChild(s('line', { x1: X(o.min), y1: Y(o.min), x2: X(o.max), y2: Y(o.max), stroke: '#89979D', 'stroke-dasharray': '4 4', 'stroke-width': 1.2 }));
    svg.appendChild(s('text', { x: X(o.max) + 4, y: Y(o.max) + 4, class: 'tick' }, 'adds up exactly'));
    svg.appendChild(s('text', { x: (l + width - r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'tick' }, o.xlabel));
    for (const p of o.points) {
      const c = s('circle', { cx: X(p.x), cy: Y(p.y), r: 4.6, fill: COL[p.model], 'fill-opacity': 0.75, stroke: '#FAF9F6', 'stroke-width': 1.2 });
      EX.hover(c, `<b>${EX.MODELS[p.model]} · ${EX.esc(p.label)}</b><br>single heads summed ${f.n(p.x, 1)}% · all heads together ${f.n(p.y, 1)}%`);
      svg.appendChild(c);
    }
    M3.forEach((m, k) => {
      svg.appendChild(s('circle', { cx: width - r + 14, cy: t + 44 + k * 18, r: 4.6, fill: COL[m], 'fill-opacity': 0.75 }));
      svg.appendChild(s('text', { x: width - r + 24, y: t + 48 + k * 18, class: 'dlbl', fill: COL[m] }, EX.MODELS[m]));
    });
    el.appendChild(svg);
    el._render = () => scatter(el, o);
  }

  class Findings {
    constructor(params) { this.p = params || {}; }
    async mount(root) {
      EX.busy();
      try { await this.build(root); } finally { EX.done(); }
    }
    async build(root) {
      const T = (this.T = await data()), C = EX.core, R = C.registry.totals, G = C.gpt2;
      const art = h('article', { class: 'findings' });
      root.appendChild(art);
      const bt = T.base, ba = (m) => bt.num(bt.find(['model'], [EX.MODELS[m]]), 'ba_pooled_frac');
      const pc = (v) => f.n(100 * v, 0);
      // ---- quantities used below (all read from the tables) ----------------------------------------------------------------
      const nh = { cbramod: ab(T, 'cbramod', 'zero', 'ALL-HEADS'), labram: ab(T, 'labram', 'zero', 'ALL-HEADS') }, nf = { cbramod: ab(T, 'cbramod', 'zero', 'ALL-FFN'), labram: ab(T, 'labram', 'zero', 'ALL-FFN') };
      const ph = { cbramod: agg(T, 'cbramod', 'ALL-HEADS', 'normalized_transfer_pooled'), labram: agg(T, 'labram', 'ALL-HEADS', 'normalized_transfer_pooled') };
      const gsub = (cond) => pick(T.gSub, { condition: cond }, 'ioi_acc');
      const g0 = gsub(G.baseline), gAllHeads = gsub(G.zero['ALL-HEADS']), gAllFFN = gsub(G.zero['ALL-FFN']), gFFN0 = gsub(G.zero.ffn0);
      // share of the above-chance accuracy lost when all heads are zeroed (pooled accuracy; chance 25% EEG, 50% IOI), as in the three-way table
      const share = {
        cbramod: (ab(T, 'cbramod', 'zero', 'ALL-HEADS', 'clean_ba_pooled_frac') - ab(T, 'cbramod', 'zero', 'ALL-HEADS', 'ablated_ba_pooled_frac')) / (ab(T, 'cbramod', 'zero', 'ALL-HEADS', 'clean_ba_pooled_frac') - 0.25),
        labram: (ab(T, 'labram', 'zero', 'ALL-HEADS', 'clean_ba_pooled_frac') - ab(T, 'labram', 'zero', 'ALL-HEADS', 'ablated_ba_pooled_frac')) / (ab(T, 'labram', 'zero', 'ALL-HEADS', 'clean_ba_pooled_frac') - 0.25),
        gpt2: (g0 - gAllHeads) / (g0 - 0.5) };
      const shareFFN = { cbramod: (ab(T, 'cbramod', 'zero', 'ALL-FFN', 'clean_ba_pooled_frac') - ab(T, 'cbramod', 'zero', 'ALL-FFN', 'ablated_ba_pooled_frac')) / (ab(T, 'cbramod', 'zero', 'ALL-FFN', 'clean_ba_pooled_frac') - 0.25),
        labram: (ab(T, 'labram', 'zero', 'ALL-FFN', 'clean_ba_pooled_frac') - ab(T, 'labram', 'zero', 'ALL-FFN', 'ablated_ba_pooled_frac')) / (ab(T, 'labram', 'zero', 'ALL-FFN', 'clean_ba_pooled_frac') - 0.25),
        gpt2: (g0 - gAllFFN) / (g0 - 0.5) };
      // single heads: share of the gap moved by copying one head (EEG: mean of the 4 primary directions; GPT-2: 120 IOI pairs)
      const heads = {
        cbramod: EX.range(12).flatMap((l) => EX.arch.headIds('cbramod', l + 1)).map((id) => ({ name: id, v: 100 * agg(T, 'cbramod', id, 'normalized_transfer_pooled') })),
        labram: EX.range(12).flatMap((l) => EX.arch.headIds('labram', l + 1)).map((id) => ({ name: id, v: 100 * agg(T, 'labram', id, 'normalized_transfer_pooled') })),
        gpt2: EX.range(12).flatMap((l) => EX.arch.gptHeads(l)).map((id) => ({ name: id, v: 100 * gv(T.gHeads, id) })) };
      const top = (m) => heads[m].reduce((a, b) => (b.v > a.v ? b : a));
      const nStrong = (m) => heads[m].filter((x) => x.v > 5).length;
      const sumHeads = (m) => heads[m].reduce((a, b) => a + b.v, 0);
      // layer by layer: all heads of a layer and its FFN (patching)
      const layerHeads = { cbramod: EX.range(12).map((l) => 100 * agg(T, 'cbramod', `L${EX.pad(l + 1)}-ST-ALL`, 'normalized_transfer_pooled')),
        labram: EX.range(12).map((l) => 100 * agg(T, 'labram', `L${EX.pad(l + 1)}-HEADS`, 'normalized_transfer_pooled')), gpt2: EX.range(12).map((l) => 100 * gv(T.gBlocks, `attn${l}`)) };
      const layerFFN = { cbramod: EX.range(12).map((l) => 100 * agg(T, 'cbramod', `L${EX.pad(l + 1)}-FFN`, 'normalized_transfer_pooled')),
        labram: EX.range(12).map((l) => 100 * agg(T, 'labram', `L${EX.pad(l + 1)}-FFN`, 'normalized_transfer_pooled')), gpt2: EX.range(12).map((l) => 100 * gv(T.gBlocks, `ffn${l}`)) };
      const layerSum = Object.fromEntries(M3.map((m) => [m, EX.range(12).map((l) => heads[m].slice(l * heads[m].length / 12, (l + 1) * heads[m].length / 12).reduce((a, b) => a + b.v, 0))]));
      // residual stream
      const res = (m, id) => { const t = m === 'cbramod' ? T.resC : T.resL, i = t.find(['target_id'], [id]); return i < 0 ? NaN : t.num(i, 'normalized_transfer_pooled'); };
      const t1 = M2.map((m) => EX.range(13).map((dd) => res(m, `D${EX.pad(dd)}-T1`)));
      const gPos = (t) => EX.range(13).map((p) => gv(T.gRes, `r${p}.pos${t}`));
      const g9 = gPos(9), g13 = gPos(13), gOther = EX.range(13).map((p) => Math.max(...[...EX.range(9), 10, 11, 12].map((t) => Math.abs(gv(T.gRes, `r${p}.pos${t}`)))));
      const mapR = Object.fromEntries(['CBraMod', 'LaBraM-Base', 'GPT-2 small'].map((c, k) => [M3[k], +(T.g3.raw(T.g3.find(['metric'], ['Position map r, first vs last layer']), c) || '').replace('−', '-').split(' ')[0]]));
      // what single heads pass on: full / pattern / value
      const sel = (m) => { const t = m === 'cbramod' ? T.selC : T.selL, g = (k) => { const i = t.find(['target_id'], [k]); return i < 0 ? NaN : 100 * t.num(i, 'normalized_transfer_pooled'); };
        return C.selected_heads[m].map((hd) => ({ hd, full: g(`${hd}/full`), pattern: g(`${hd}/pattern`), value: g(`${hd}/value`) })); };
      const pv = { cbramod: sel('cbramod'), labram: sel('labram'), gpt2: G.top3.map((hd) => ({ hd, full: 100 * gv(T.gDeep, `${hd}|full`), pattern: 100 * gv(T.gDeep, `${hd}|pattern`), value: 100 * gv(T.gDeep, `${hd}|value`) })) };
      // ---- header ------------------------------------------------------------------------------------------------------------
      art.appendChild(h('header', { class: 'demo-head', 'data-step': 0 }, h('div', {}, h('div', { class: 'demo-num' }, '05'), h('h1', {}, 'Findings'),
        h('p', { class: 'demo-lede' }, `Two EEG foundation models, fine-tuned on the same motor-imagery task, reach almost the same accuracy (${f.pct(ba('cbramod'))} and ${f.pct(ba('labram'))}). Do they get there the same way inside? We switched parts off, replaced them with averages, restored them under noise and copied them between trials. As a reference for what these methods find when a model is known to route information through attention, the switching-off and copying experiments were also run on GPT-2 small, a language model, on a task with a well-studied attention circuit.`))));
      art.appendChild(h('div', { class: 'studymap five', 'data-step': 0 },
        h('div', {}, h('b', {}, f.int(C.trials.trial_id.length)), h('span', {}, `EEG validation trials from ${C.subjects.length} people, 4 movements`)),
        h('div', {}, h('b', {}, String(G.pairs.length)), h('span', {}, 'IOI prompt pairs for GPT-2 (two names, chance 50%)')),
        h('div', {}, h('b', {}, '3'), h('span', {}, 'models: CBraMod, LaBraM-Base, and GPT-2 small as a reference')),
        h('div', {}, h('b', {}, '4'), h('span', {}, 'interventions on the EEG models; 2 on GPT-2')),
        h('div', {}, h('b', {}, f.int(R.total)), h('span', {}, `measured conditions (${f.int(R.cbramod + R.labram_original + R.labram_supplement)} EEG + ${f.int(R.gpt2)} GPT-2)`))));
      const link = ([page, params, label]) => h('a', { class: 'try', href: EX.hashFor(page, params) }, label + ' →');
      const finding = (k, title, chartFn, text, tries) => {
        const sec = h('section', { class: 'finding', 'data-step': k });
        const chart = h('div', { class: 'fig' });
        sec.append(h('div', { class: 'f-text' }, h('div', { class: 'f-num' }, String(k)), h('h2', {}, title), h('p', { html: text }), h('div', { class: 'tries' }, ...(tries || []).map(link))), chart);
        art.appendChild(sec);
        chartFn(chart);
        return sec;
      };
      const panels = (el, items, cls = 'three') => { EX.clear(el); const g = h('div', { class: cls }); el.appendChild(g); return items.map((title) => { const c = h('div', {}, h('div', { class: 'fig-title' }, title)), box = h('div', {}); c.appendChild(box); g.appendChild(c); return box; }); };

      // 1. FFNs first (EEG)
      finding(1, 'Both EEG models rely most on their feed-forward networks', (el) => hbars(el, { id: 'f1', min: 0, fmt: (v) => f.n(v, 1) + ' points', tickUnit: '',
        groups: M2.map((m) => ({ label: EX.MODELS[m], bars: [
          { label: 'all attention heads off', v: nh[m], lo: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_low_pp'), hi: ab(T, m, 'zero', 'ALL-HEADS', 'ba_loss_ci_high_pp'), color: COL.heads },
          { label: 'all FFNs off', v: nf[m], lo: ab(T, m, 'zero', 'ALL-FFN', 'ba_loss_ci_low_pp'), hi: ab(T, m, 'zero', 'ALL-FFN', 'ba_loss_ci_high_pp'), color: COL.ffn }] })),
        aria: 'accuracy lost when all heads or all FFNs are set to zero' }),
      `Setting every FFN to zero costs <b>${f.n(nf.cbramod, 0)}</b> (CBraMod) and <b>${f.n(nf.labram, 0)}</b> (LaBraM) points of accuracy; every attention head, ${f.n(nh.cbramod, 0)} and ${f.n(nh.labram, 0)}. Points of balanced accuracy lost, averaged over the 19 people, with 95% intervals. `
        + `GPT-2 cannot do its task without either: with all its FFNs zeroed it falls to ${f.pct(gAllFFN, 0)} (below the 50% chance), with all its heads zeroed to exactly ${f.pct(gAllHeads, 0)}.`,
      [['zero', { model: 'labram', target: 'ALL-FFN' }, 'Try it: switch off all FFNs'], ['zero', { model: 'gpt2', target: 'ALL-FFN' }, 'GPT-2: all FFNs']]);

      // 2. dependence on attention as a whole
      const mp = T.mp, rh = mp.where((k) => mp.raw(k, 'direction').startsWith('mean') && mp.raw(k, 'statistic') === 'normalized_transfer_pooled' && mp.raw(k, 'category') === 'network_all_heads')[0];
      finding(2, 'Dependence on attention rises from CBraMod to LaBraM-Base to GPT-2', (el) => {
        EX.clear(el);
        const a = h('div', {}), b = h('div', {});
        el.append(h('div', { class: 'fig-title' }, 'Switch all heads off: share of the above-chance accuracy lost'), a,
          h('div', { class: 'fig-title', style: 'margin-top:14px' }, 'EEG models: copy all heads from a trial of another movement, class difference transferred'), b);
        hbars(a, { id: 'f2a', min: 0, max: 100, fmt: (v) => f.n(v, 0) + '%', tickUnit: '%', labelW: 130, aria: 'above-chance accuracy lost without all heads',
          groups: [{ label: '', bars: M3.map((m) => ({ label: EX.MODELS[m], v: 100 * share[m], color: COL[m] })) }] });
        hbars(b, { id: 'f2b', min: 0, max: 100, fmt: (v) => f.n(v, 0) + '%', tickUnit: '%', labelW: 130, aria: 'transfer by copying all heads',
          groups: [{ label: '', bars: M2.map((m) => ({ label: EX.MODELS[m], v: 100 * mp.num(rh, m), lo: 100 * mp.num(rh, `${m}_ci_low`), hi: 100 * mp.num(rh, `${m}_ci_high`), color: COL[m] })) }] });
      },
      `Switching off every head removes <b>${pc(share.cbramod)}%</b> of CBraMod’s accuracy above chance, <b>${pc(share.labram)}%</b> of LaBraM’s and <b>${pc(share.gpt2)}%</b> of GPT-2’s. `
        + `Copying all heads from a trial of another movement carries over ${pc(mp.num(rh, 'labram'))}% of the class difference in LaBraM but only ${pc(mp.num(rh, 'cbramod'))}% in CBraMod (difference ${f.n(100 * mp.num(rh, 'difference_ci_low'), 0)}–${f.n(100 * mp.num(rh, 'difference_ci_high'), 0)} points, 95% interval). `
        + `GPT-2’s 100% is structural: it reads its answer from the last token, and only attention can carry the names there. Without heads, the two prompts of a pair look identical to it, so exactly one of each is answered right. The EEG classifiers read every token directly.`,
      [['zero', { model: 'gpt2', target: 'ALL-HEADS' }, 'Try it: GPT-2 without heads'], ['patching', { model: 'labram', target: 'ALL-HEADS' }, 'Copy all heads (LaBraM)']]);

      // 3. single heads
      finding(3, 'No single EEG head matters much; GPT-2 has a sparse circuit of strong heads', (el) => strip(el, { min: -45, max: 40, aria: 'every single head of the three models',
        rows: M3.map((m) => ({ label: EX.MODELS[m], color: COL[m], items: heads[m], labels: m === 'gpt2' ? ['L5H5', 'L8H10', 'L10H7'] : [top(m).name] })) }),
      `Copying one head at a time, the strongest EEG head moves <b>${f.n(top('cbramod').v, 1)}%</b> of the class difference in CBraMod (${top('cbramod').name}) and <b>${f.n(top('labram').v, 1)}%</b> in LaBraM (${top('labram').name}). `
        + `In GPT-2 the strongest moves <b>${f.n(top('gpt2').v, 1)}%</b> of the logit gap (${top('gpt2').name}), and ${nStrong('gpt2')} heads move more than 5% (EEG: ${nStrong('cbramod')} and ${nStrong('labram')}). `
        + `They are heads of the published IOI circuit (Wang et al., 2022), as the notebook checks, and two heads push the other way (L10H7 ${f.n(gv(T.gHeads, 'L10H7') * 100, 0)}%, L11H10 ${f.n(gv(T.gHeads, 'L11H10') * 100, 0)}%), the heads that study calls negative name movers. `
        + 'EEG effects are means over four class directions and GPT-2’s over 120 prompt pairs, so the scales are comparable only as shares of each gap.',
      [['patching', { model: 'gpt2', target: 'L5H5' }, 'Try it: copy GPT-2’s L5H5'], ['patching', { model: 'labram', target: 'L05-H10' }, 'LaBraM’s strongest head']]);

      // 4. layer by layer: the first FFN
      const l1 = (m) => ({ zero: ab(T, m, 'zero', 'L01-FFN'), tr3: trc(T, m, 3, 'L01-FFN', 'recovery_fixed_pct'), pt: agg(T, m, 'L01-FFN', 'normalized_transfer_pooled') });
      const c1 = l1('cbramod'), lb1 = l1('labram');
      finding(4, 'Layer by layer: CBraMod and GPT-2 lean on their first FFN, LaBraM spreads the work', (el) => {
        const boxes = panels(el, M3.map((m) => EX.MODELS[m]));
        M3.forEach((m, k) => lines(boxes[k], { x: EX.range(12).map((l) => String(m === 'gpt2' ? l : l + 1)), xName: (i) => (m === 'gpt2' ? `layer ${i}` : `block ${i + 1}`), min: -30, max: 100, unit: '%', height: 220, right: 52, xEvery: 2,
          series: [{ name: 'FFN', color: COL.ffn, strong: true, values: layerFFN[m] }, { name: 'heads', color: COL[m], values: layerHeads[m] }],
          fmt: (v) => f.n(v, 1) + '% moved', aria: `${EX.MODELS[m]}: copying one layer's heads or FFN` }));
      },
      `Copying only the first block’s FFN moves <b>${pc(c1.pt)}%</b> of the class difference in CBraMod and <b>${f.n(layerFFN.gpt2[0], 0)}%</b> of the logit gap in GPT-2, but ${pc(lb1.pt)}% in LaBraM. In CBraMod the same part also undoes ${f.n(c1.tr3, 0)}% of the noise damage when restored (LaBraM: ${f.n(lb1.tr3, 0)}%); switching GPT-2’s first FFN off drops it to ${f.pct(gFFN0, 0)}, below chance. `
        + `GPT-2’s attention layers matter in the middle of the network (layer 8: ${f.n(layerHeads.gpt2[8], 0)}%), and its last two push back (${f.n(layerHeads.gpt2[10], 0)}%, ${f.n(layerHeads.gpt2[11], 0)}%). LaBraM’s largest effects are spread over the FFNs of blocks ${topBlocks(layerFFN.labram, 3).join(', ')} and the heads of block ${topBlocks(layerHeads.labram, 1)[0]}. `
        + 'GPT-2’s first FFN is widely read as part of its token embedding, so the parallel with CBraMod is descriptive, not a shared mechanism. Each panel: one model, copying one layer’s heads (all together) or its FFN.',
      [['patching', { model: 'cbramod', target: 'L01-FFN' }, 'Try it: CBraMod’s first FFN'], ['patching', { model: 'gpt2', target: 'ffn0' }, 'GPT-2’s first FFN'], ['patching', { model: 'gpt2', target: 'attn8' }, 'GPT-2 layer 8 heads']]);

      // 5. collective versus individual
      const co = T.coll, net = (m, method, alpha) => co.where((k) => co.raw(k, 'model') === EX.MODELS[m] && co.raw(k, 'scope') === 'network' && co.raw(k, 'method') === method && (alpha === undefined || +co.raw(k, 'alpha') === alpha))[0];
      const d = (m, method, alpha) => { const k = net(m, method, alpha); return { v: co.num(k, 'collective_minus_sum'), lo: co.num(k, 'ci_low'), hi: co.num(k, 'ci_high'), c: co.num(k, 'collective'), s: co.num(k, 'sum_of_halves'), a: co.num(k, 'half_1'), b: co.num(k, 'half_2') }; };
      const lz = d('labram', 'zero'), lp = d('labram', 'activation_patching'), lt3 = d('labram', 'tracing', 3), cz = d('cbramod', 'zero');
      const hg = (target, col) => pick(T.hg, { model: 'LaBraM-Base', method: 'zero', target_id: target, measure: 'BA loss', estimator: 'subject mean' }, col);
      finding(5, 'Within a layer heads add up; across the network LaBraM’s heads work as a whole', (el) => {
        EX.clear(el);
        const a = h('div', {}), b = h('div', {});
        el.append(h('div', { class: 'fig-title' }, 'LaBraM-Base: accuracy lost when heads are switched off'), a,
          h('div', { class: 'fig-title', style: 'margin-top:16px' }, 'Every layer of the three models: single heads copied one at a time and summed, against all heads of the layer copied together'), b);
        hbars(a, { id: 'f5', max: 20, min: 0, fmt: (v) => f.n(v, 1) + ' points', labelW: 230, aria: 'LaBraM all heads versus its two halves',
          groups: [{ label: '', bars: [
            { label: 'group A off (heads 1–5 of every block)', v: lz.a, lo: hg('ALL-HEADS-A', 'ci_low'), hi: hg('ALL-HEADS-A', 'ci_high'), color: COL.heads },
            { label: 'group B off (heads 6–10)', v: lz.b, lo: hg('ALL-HEADS-B', 'ci_low'), hi: hg('ALL-HEADS-B', 'ci_high'), color: COL.heads },
            { label: 'A + B, added up', v: lz.s, color: COL.grey, hollow: true },
            { label: 'all 120 heads off together', v: lz.c, lo: ab(T, 'labram', 'zero', 'ALL-HEADS', 'ba_loss_ci_low_pp'), hi: ab(T, 'labram', 'zero', 'ALL-HEADS', 'ba_loss_ci_high_pp'), color: COL.labram }] }] });
        scatter(b, { min: -30, max: 65, height: 290, xlabel: 'single heads, summed', aria: 'per-layer additivity of heads',
          points: M3.flatMap((m) => EX.range(12).map((l) => ({ model: m, x: layerSum[m][l], y: layerHeads[m][l], label: m === 'gpt2' ? `layer ${l}` : `block ${l + 1}` }))) });
      },
      `Switching off either half of LaBraM’s heads costs about ${f.n(lz.a, 0)} points; the two add up to ${f.n(lz.s, 1)}, yet all heads together cost <b>${f.n(lz.c, 1)}</b> (extra ${f.n(lz.v, 1)} points, 95% interval ${f.n(lz.lo, 1)}–${f.n(lz.hi, 1)}). Copying heads shows the same: ${pc(lp.c)}% together versus ${pc(lp.a)}% + ${pc(lp.b)}% (restoring under noise shows the reverse). CBraMod’s spatial and temporal branches simply add up (${f.s(cz.v, 1)} points). `
        + `Within one layer, copied heads add up in all three models: the points sit on the diagonal (GPT-2 layer 8: ${f.n(layerSum.gpt2[8], 0)}% summed, ${f.n(layerHeads.gpt2[8], 0)}% together). Across the network they do not. LaBraM’s 120 heads copied together move <b>${pc(ph.labram)}%</b>, against ${f.n(sumHeads('labram'), 0)}% when the single heads are summed. GPT-2’s single heads sum to ${f.n(sumHeads('gpt2'), 0)}%, more than all of the gap: its strong heads lie on one chain and share the same information. `
        + 'The LaBraM halves are arbitrary fixed groups, and the sums are descriptive; this shows that effects are collective, not how they arise.',
      [['zero', { model: 'labram', target: 'ALL-HEADS-A' }, 'Try it: switch off group A'], ['patching', { model: 'gpt2', target: 'attn8' }, 'GPT-2 layer 8']]);

      // 6. where the information sits
      finding(6, 'EEG models keep the difference where it entered; GPT-2 moves it to the last token', (el) => {
        const boxes = panels(el, ['CBraMod', 'LaBraM-Base', 'GPT-2 small (grey: every other token)']);
        M2.forEach((m, k) => lines(boxes[k], { x: EX.range(13).map((dd) => (dd ? String(dd) : 'in')), min: 0, max: 100, unit: '%', height: 210, right: 70, xEvery: 3,
          series: [1, 2, 3, 4].map((sx) => ({ name: sx === 1 ? '0–1 s' : 'other s', color: sx === 1 ? COL[m] : ['#C9CED1', '#B5BEC2', '#A3ADB2', '#9AA4A9'][sx - 1], labelColor: sx === 1 ? COL[m] : '#89979D',
            strong: sx === 1, faint: sx !== 1, nolabel: sx > 2, values: EX.range(13).map((dd) => 100 * res(m, `D${EX.pad(dd)}-T${sx}`)) })),
          fmt: (v) => f.n(v, 0) + '% transferred', aria: `${EX.MODELS[m]}: copying one second of the signal, by depth` }));
        lines(boxes[2], { x: EX.range(13).map((dd) => (dd ? String(dd) : 'in')), xName: (i) => (i ? `after layer ${i - 1}` : 'embedding'), min: 0, max: 100, unit: '%', height: 210, right: 70, xEvery: 3,
          series: [{ name: 'changed name', color: COL.pattern, strong: true, values: g9.map((v) => 100 * v) }, { name: 'last token', color: COL.gpt2, strong: true, values: g13.map((v) => 100 * v) },
            { name: 'others', color: '#B5BEC2', faint: true, nolabel: true, values: gOther.map((v) => 100 * v) }],
          fmt: (v) => f.n(v, 0) + '% of the gap moved', aria: 'GPT-2: copying one token position of the signal, by depth' });
      },
      `Copying only the first second of the EEG signal (all 64 electrodes) moves <b>${f.n(100 * Math.min(...t1.flat()), 0)}–${f.n(100 * Math.max(...t1.flat()), 0)}%</b> of the class difference at every depth in both EEG models, and the electrode map at the input and after the last block is nearly the same (r = ${f.n(mapR.cbramod, 2)} and ${f.n(mapR.labram, 2)}). `
        + `In GPT-2 the difference starts on the changed name: copying that one token moves ${pc(Math.min(...g9.slice(0, 8)))}–${pc(Math.max(...g9.slice(0, 8)))}% of the gap through depth 7. It then moves to the last token in layers 7 and 8 (after layer 7: ${pc(g9[8])}% on the name, ${pc(g13[8])}% on the last token; after layer 8: ${pc(g9[9])}% and ${pc(g13[9])}%). Earlier tokens stay at exactly 0, because causal attention never lets them see the name. `
        + 'Horizontal axis: number of blocks passed. GPT-2 must route the difference because it answers from the last token alone. EEG token positions are not raw-signal sources.',
      [['patching', { model: 'gpt2', target: 'r8.pos13' }, 'Try it: GPT-2, layer by layer'], ['patching', { model: 'labram', target: 'D06-T1' }, 'EEG: copy the first second']]);

      // 7. what heads pass on
      finding(7, 'EEG heads pass on what they read; GPT-2 has heads of both kinds', (el) => {
        const boxes = panels(el, M3.map((m) => `${EX.MODELS[m]}: its 3 strongest heads`));
        M3.forEach((m, k) => hbars(boxes[k], { id: `f7${m}`, min: m === 'gpt2' ? -5 : 0, max: m === 'gpt2' ? 40 : niceMax(pv[m].map((x) => x.full)), labelW: 98, minW: 200, rowH: 22, fmt: (v) => f.n(v, 1) + '%', tickUnit: '%',
          groups: pv[m].map((x) => ({ label: x.hd, bars: [{ label: 'whole head', v: x.full, color: COL.grey }, { label: 'where it looks', v: x.pattern, color: COL.pattern }, { label: 'what it reads', v: x.value, color: COL.value }] })),
          aria: `${EX.MODELS[m]}: full, pattern-only and value-only patches` }));
      },
      `Copying only what a head reads (its values) reproduces nearly all of each EEG head’s effect, and copying only where it looks (its attention pattern) almost nothing: at most ${f.n(Math.max(...[...pv.cbramod, ...pv.labram].map((x) => Math.abs(x.pattern))), 1)}% of the gap in all six EEG heads. `
        + `GPT-2 has both kinds. For L5H5, where it looks is everything (${f.n(pv.gpt2[0].pattern, 1)}% against ${f.n(pv.gpt2[0].value, 2)}% for its values); in the IOI circuit of Wang et al. (2022) it is an induction head, one of the heads that detect that the name is repeated. `
        + `L8H10 and L8H6, the circuit’s S-inhibition heads, pass on what they read (${f.n(pv.gpt2[1].value, 1)}% and ${f.n(pv.gpt2[2].value, 1)}%). Selected heads are each model’s strongest single heads, chosen on the same data (exploratory).`,
      [['patching', { model: 'gpt2', target: 'L5H5|pattern' }, 'Try it: L5H5, only where it looks'], ['patching', { model: 'labram', target: 'L05-H10/value' }, 'LaBraM L05-H10, only what it reads']]);

      // what it means
      art.appendChild(h('section', { class: 'answer', 'data-step': 8 }, h('div', { class: 'label' }, 'What this means'),
        h('p', {}, 'Similar accuracy does not mean similar inner workings. Both EEG models depend most on their FFNs, but CBraMod routes the class information through its first FFN, while LaBraM-Base also depends on its attention heads, collectively. In both, what distinguishes the movements sits mostly in the first second of the trial and stays where it entered.'),
        h('p', {}, `Under the two interventions run on all three models (zero ablation and activation patching), GPT-2 shows what a concentrated attention circuit looks like: single heads that move up to ${f.n(top('gpt2').v, 0)}% of the gap on their own, a difference that travels from the changed name to the last token, and a head (L5H5) that acts through where it looks. `
          + `Neither EEG model shows that pattern: no single head moves more than ${f.n(top('cbramod').v, 0)}% (CBraMod) or ${f.n(top('labram').v, 0)}% (LaBraM-Base) of the class difference, LaBraM-Base’s heads matter together rather than one by one, and the strongest heads pass on what they read.`),
        h('p', { class: 'muted' }, 'These experiments show where each trained model’s decisions depend, not why the models differ. The EEG models differ in encoder, pretraining data (LaBraM’s includes recordings from this dataset), attention design and layer scaling. GPT-2 differs in modality, task, chance level and in reading its answer from one token, so it is a reference for what the methods find when a circuit exists, not a controlled comparison.')));
      const lim = h('details', { class: 'limits', 'data-step': 8 }, h('summary', {}, 'What these results do not show'));
      const ul = h('ul', {});
      ['One trained checkpoint per EEG model and validation data only: every interval and test is exploratory, and no held-out confirmation exists.',
        'Patching uses pairs where both trials are classified correctly by both EEG models; ablated, restored and patched runs are unusual hybrid states (the controls and mean ablation bound but do not remove this).',
        'The same noise level damages LaBraM more than CBraMod; restoration is measured relative to each model’s own damage.',
        'GPT-2: one task (IOI) with 120 prompt pairs from 4 templates; intervals resample pairs, not people; no same-name control; zero ablation is a single evaluation without an interval; mean ablation and causal tracing were not run. Shares of above-chance accuracy make the chance levels comparable, not the tasks.',
        'No complete circuit is identified in the EEG models; attention is not shown to be useless; nothing is claimed about unseen people, eye movements or cue decoding. LaBraM’s groups A and B are arbitrary halves, not spatial or temporal heads.'].forEach((x) => ul.appendChild(h('li', {}, x)));
      lim.appendChild(ul);
      art.appendChild(lim);
      art.appendChild(h('p', { class: 'small muted', style: 'margin-top:26px' }, 'Every number on this page is read from the recorded result tables when the page loads (EEG: results/cbramod, results/labram, results/comparison; GPT-2: results/gpt2). ', h('button', { class: 'linkbtn', onclick: () => EX.drawer.open('verify') }, 'Data & verification'), '.'));
      this.claimsData = { nh, nf, ph, c1, lb1, lz, lp, lt3, t1, share, shareFFN, gAllHeads, gAllFFN, gFFN0, g0, top: Object.fromEntries(M3.map((m) => [m, top(m)])), nStrong: Object.fromEntries(M3.map((m) => [m, nStrong(m)])),
        layerHeads, layerFFN, layerSum, sumHeads: Object.fromEntries(M3.map((m) => [m, sumHeads(m)])), g9, g13, gOther, mapR, pv };
      EX.FIND.last = this.claimsData;
    }
  }
  EX.pages = EX.pages || {};
  EX.pages.findings = (params) => new Findings(params);
})();
