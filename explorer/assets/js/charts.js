/* Charts: small hand-built SVG forms (no runtime dependency) in the site's illustration style. Each chart draws at the pixel width
   of its container, keeps sign and scale (never clips negative or >100% values: the axis extends instead), shows the recorded
   value on hover and redraws on resize (el._render). Identity is never colour alone: validation = filled circle, test = diamond,
   legends and labels name every series. */
(function () {
  'use strict';
  const EX = window.EX, s = EX.s, h = EX.h, f = EX.f;
  const C = (EX.chart = {});
  const COL = (C.COL = { val: '#34434B', test: '#5E86A3', bar: '#5E86A3', sel: '#C28D7C', selInk: '#A8634F', before: '#929DA3', after: '#C28D7C',
    clean: '#929DA3', corrupt: '#C28D7C', restored: '#6F8A67', real: '#5E86A3', control: '#B7C0C5', grid: '#ECE9E3', axis: '#85919A', ink: '#34434B' });

  function niceTicks(lo, hi, n = 5) {
    if (!isFinite(lo) || !isFinite(hi)) return [0];
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12));
    return out;
  }
  C.niceTicks = niceTicks;
  /** Domain covering every value (and 0), padded to nice ticks. */
  function domain(vals, o = {}) {
    let lo = o.min !== undefined ? o.min : Infinity, hi = o.max !== undefined ? o.max : -Infinity;
    for (const v of vals) if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (o.zero !== false) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (lo === hi) hi = lo + 1;
    const n = o.ticks || 5, step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const lo2 = Math.floor(lo / step + 1e-9) * step, hi2 = Math.ceil(hi / step - 1e-9) * step;   // whole ticks around every value
    return [lo2, hi2, niceTicks(lo2, hi2, Math.round((hi2 - lo2) / step))];
  }
  C.domain = domain;
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  function frame(el, render) {
    EX.clear(el);
    el.classList.add('chart');
    el._render = render;
    return Math.max(280, Math.floor(el.clientWidth || (el.parentNode && el.parentNode.clientWidth) || 560));
  }
  const root = (w, hgt, aria) => s('svg', { viewBox: `0 0 ${w} ${hgt}`, width: w, height: hgt, role: 'img', 'aria-label': aria || '' });
  function marker(g, x, y, key, r = 4.5, extra = {}) {
    if (key === 'test') return g.appendChild(s('rect', Object.assign({ x: x - r * 0.85, y: y - r * 0.85, width: r * 1.7, height: r * 1.7, transform: `rotate(45 ${x} ${y})`, fill: COL.test, stroke: '#FAF9F6', 'stroke-width': 1.6 }, extra)));
    return g.appendChild(s('circle', Object.assign({ cx: x, cy: y, r, fill: key === 'val' ? COL.val : key, stroke: '#FAF9F6', 'stroke-width': 1.6 }, extra)));
  }
  C.marker = marker;
  /** Legend row in HTML (identity never by colour alone). items: [{key:'val'|'test'|colour, label, kind:'dot'|'bar'|'line'}] */
  C.legend = function (items) {
    return h('div', { class: 'legend', style: 'margin:2px 0 6px' }, ...items.map((it) => h('span', { class: 'k' },
      it.key === 'val' ? h('span', { class: 'mk val' }) : it.key === 'test' ? h('span', { class: 'mk test' }) :
        h('span', { class: 'sw', style: `background:${it.key};${it.kind === 'line' ? 'height:3px;width:14px' : ''}` }), it.label)));
  };

  /** Horizontal bars (one series) or dot-and-interval rows (several series, e.g. validation and test).
      o.rows: [{label, sel, series:[{key, v, lo, hi, tip}]}] · o.fmt(v) · o.unit · o.bars (true: bars for a single series)
      · o.marks: [{v, label}] dashed reference lines (e.g. chance) */
  C.rows = function (el, o) {
    const W = frame(el, () => C.rows(el, o));
    const rows = o.rows, nS = Math.max(...rows.map((r) => r.series.length), 1);
    const all = rows.flatMap((r) => r.series.flatMap((x) => [x.v, x.lo, x.hi])).concat((o.marks || []).map((m) => m.v));
    const lw = Math.min(o.labelW || 210, W * 0.42), rpad = o.valueW !== undefined ? o.valueW : 64, rowH = o.rowH || (nS > 1 ? (o.bars ? 12 * nS + 8 : 26) : 24), top = 6, H = top + rows.length * rowH + 24;
    const [d0, d1, ticks] = domain(all, { min: o.min, max: o.max, zero: o.zero, ticks: Math.max(2, Math.min(6, Math.floor((W - lw - rpad) / 85))) });
    const X = lin(d0, d1, lw + 8, W - rpad);
    const svg = root(W, H, o.aria);
    const g = s('g', {});
    svg.appendChild(g);
    for (const t of ticks) {
      g.appendChild(s('line', { x1: X(t), x2: X(t), y1: top - 2, y2: H - 20, class: t === 0 ? 'zero' : 'grid' }));
      g.appendChild(s('text', { x: X(t), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, (o.tickFmt || o.fmt)(t)));
    }
    for (const m of o.marks || []) {
      g.appendChild(s('line', { x1: X(m.v), x2: X(m.v), y1: top - 2, y2: H - 20, stroke: COL.axis, 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }));
      if (m.label) g.appendChild(s('text', { x: X(m.v) + 4, y: H - 22, class: 'tick' }, m.label));
    }
    rows.forEach((r, i) => {
      const y = top + i * rowH, cy = y + rowH / 2;
      const grp = s('g', { class: 'hlrow' });
      grp.appendChild(s('rect', { x: 0, y, width: W, height: rowH, class: 'hl' }));
      if (r.sel) grp.appendChild(s('rect', { x: 0, y: y + 1, width: 3, height: rowH - 2, fill: COL.sel }));
      grp.appendChild(s('text', { x: lw, y: cy + 4, 'text-anchor': 'end', class: 'lbl' + (r.sel ? ' sel' : '') }, r.label));
      let maxX = X(0);
      r.series.forEach((x, k) => {
        const yy = nS > 1 ? cy + (k - (nS - 1) / 2) * (o.bars ? 12 : 8) : cy;
        if (!isFinite(x.v)) { grp.appendChild(s('text', { x: X(0) + 6, y: yy + 4, class: 'tick' }, 'not measured')); return; }
        if (o.bars) {
          const bh = nS > 1 ? 10 : Math.min(16, rowH - 8), x0 = X(0), x1 = X(x.v);
          grp.appendChild(s('rect', { x: Math.min(x0, x1), y: yy - bh / 2, width: Math.max(1.5, Math.abs(x1 - x0)), height: bh, rx: 2, fill: x.color || (r.sel ? COL.sel : COL.bar) }));
          if (nS > 1) grp.appendChild(s('text', { x: Math.max(x0, x1) + 5, y: yy + 3.5, class: 'val', style: 'font-size:10px' }, o.fmt(x.v)));
          maxX = Math.max(maxX, x1);
        }
        if (isFinite(x.lo) && isFinite(x.hi)) {
          grp.appendChild(s('line', { x1: X(x.lo), x2: X(x.hi), y1: yy, y2: yy, class: 'ci', stroke: o.bars ? COL.ink : (x.key === 'test' ? COL.test : x.key === 'val' ? COL.val : COL.ink) }));
          if (o.bars) [x.lo, x.hi].forEach((v) => grp.appendChild(s('line', { x1: X(v), x2: X(v), y1: yy - 4, y2: yy + 4, class: 'ci' })));
          maxX = Math.max(maxX, X(x.hi));
        }
        if (!o.bars) { marker(grp, X(x.v), yy, x.key || 'val', 4.4); maxX = Math.max(maxX, X(x.v)); }
      });
      if (nS === 1 && isFinite(r.series[0].v) && rpad > 30) grp.appendChild(s('text', { x: Math.min(W - 4, maxX + 6), y: cy + 4, class: 'val', 'text-anchor': maxX + 6 > W - rpad + 50 ? 'end' : 'start' }, o.fmt(r.series[0].v)));
      const tip = () => `<b>${EX.esc(r.tipLabel || r.label)}</b>` + r.series.map((x) => `<br>${x.name ? EX.esc(x.name) + ': ' : ''}${isFinite(x.v) ? o.fmt(x.v) : 'not measured'}${isFinite(x.lo) ? ` <span class="tt-k">95% CI ${o.fmt(x.lo)} to ${o.fmt(x.hi)}</span>` : ''}${x.tip ? '<br><span class="tt-k">' + x.tip + '</span>' : ''}`).join('');
      EX.hover(grp, tip);
      if (o.onPick && r.id) { grp.style.cursor = 'pointer'; grp.addEventListener('click', () => o.onPick(r.id)); }
      g.appendChild(grp);
    });
    if (o.unitLabel) svg.appendChild(s('text', { x: W - rpad, y: H - 6, 'text-anchor': 'end', class: 'tick' }, ''));
    el.appendChild(svg);
  };

  /** Values over an ordered axis (layers 1-12, depths 0-12): dots with intervals joined by a thin line; several series offset. */
  C.profile = function (el, o) {
    const W = frame(el, () => C.profile(el, o));
    const xs = o.x, n = xs.length, H = o.height || 210, l = 46, r = o.right || 14, t = 10, b = 30;
    const all = o.series.flatMap((sr) => sr.values.flatMap((p) => [p.v, sr.noCI ? NaN : p.lo, sr.noCI ? NaN : p.hi]));
    const [d0, d1, ticks] = domain(all, { min: o.min, max: o.max, zero: o.zero, ticks: 4 });
    const both = o.series.some((x) => x.key === 'test') && o.series.some((x) => x.key === 'val');
    const X = (i) => l + ((i + 0.5) / n) * (W - l - r), Y = lin(d0, d1, H - b, t);
    const svg = root(W, H, o.aria);
    for (const tk of ticks) {
      svg.appendChild(s('line', { x1: l, x2: W - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'zero' : 'grid' }));
      svg.appendChild(s('text', { x: l - 6, y: Y(tk) + 3.5, 'text-anchor': 'end', class: 'tick' }, (o.tickFmt || o.fmt)(tk)));
    }
    xs.forEach((x, i) => {
      if (o.sel === i) svg.appendChild(s('rect', { x: X(i) - (W - l - r) / n / 2, y: t, width: (W - l - r) / n, height: H - b - t, fill: '#F6EEEA' }));
      if (o.xEvery && i % o.xEvery && i !== n - 1 && o.sel !== i) return;
      svg.appendChild(s('text', { x: X(i), y: H - b + 15, 'text-anchor': 'middle', class: 'tick' + (o.sel === i ? ' sel' : ''), style: o.sel === i ? 'font-weight:650;fill:#34434B' : '' }, x));
    });
    if (o.xlabel) svg.appendChild(s('text', { x: W - r, y: H - 2, 'text-anchor': 'end', class: 'tick' }, o.xlabel));
    const nS = o.series.length;
    o.series.forEach((sr, k) => {
      const off = both ? (sr.key === 'test' ? 1 : -1) * Math.min(4, (W - l - r) / n / 6) : 0;
      const pts = sr.values.map((p, i) => [X(i) + off, p.v]).filter(([, v]) => isFinite(v));
      if (pts.length > 1 && sr.line !== false) svg.appendChild(s('path', { d: pts.map(([x, v], j) => `${j ? 'L' : 'M'}${x.toFixed(1)},${Y(v).toFixed(1)}`).join(''), fill: 'none', stroke: sr.color || (sr.key === 'test' ? COL.test : COL.val), 'stroke-width': sr.faint ? 1.2 : 1.6, opacity: sr.faint ? 0.6 : 0.85 }));
      sr.values.forEach((p, i) => {
        if (!isFinite(p.v)) return;
        const x = X(i) + off, g = s('g', {});
        if (isFinite(p.lo) && isFinite(p.hi) && !sr.noCI) g.appendChild(s('line', { x1: x, x2: x, y1: Y(p.lo), y2: Y(p.hi), stroke: sr.key === 'test' ? COL.test : COL.val, 'stroke-width': 1.2, opacity: 0.75 }));
        const selPt = o.sel === i && sr.markSel !== false;
        if (sr.key === 'test') marker(g, x, Y(p.v), 'test', selPt ? 5 : 3.8);
        else marker(g, x, Y(p.v), selPt && nS === 1 ? COL.sel : (sr.color || COL.val), selPt ? 5 : 3.6);
        g.appendChild(s('circle', { cx: x, cy: Y(p.v), r: 9, fill: 'transparent' }));
        EX.hover(g, () => `<b>${EX.esc(sr.name || '')}${sr.name ? ' · ' : ''}${EX.esc(o.xName ? o.xName(i) : String(xs[i]))}</b><br>${o.fmt(p.v)}${isFinite(p.lo) ? ` <span class="tt-k">95% CI ${o.fmt(p.lo)} to ${o.fmt(p.hi)}</span>` : ''}`);
        if (o.onPick) { g.style.cursor = 'pointer'; g.addEventListener('click', () => o.onPick(i)); }
        svg.appendChild(g);
      });
      if (sr.endLabel && pts.length) { const [x, v] = pts[pts.length - 1]; svg.appendChild(s('text', { x: x + 6, y: Y(v) + 3.5, class: 'tick', style: 'fill:#56656C' }, sr.endLabel)); }
    });
    el.appendChild(svg);
  };

  /** Heatmap grid. o.rows / o.cols: labels (o.cols may be a function of the cell width, for shorter labels on narrow screens);
      o.value(i, j) -> number; o.color(v) -> fill; o.sel {i, j} or {row} / {col}. */
  C.grid = function (el, o) {
    const W = frame(el, () => C.grid(el, o));
    const n0 = typeof o.cols === 'function' ? o.cols(Infinity).length : o.cols.length;
    const cols = typeof o.cols === 'function' ? o.cols(Math.min(o.maxCell || 46, (W - (o.labelW || 46) - 8) / n0)) : o.cols;
    const nr = o.rows.length, nc = cols.length, lw = o.labelW || 46, top = o.top || 18, gap = o.gap === undefined ? 1 : o.gap;
    const cw = Math.max(4, Math.min(o.maxCell || 46, (W - lw - 8) / nc)), ch = o.cellH || Math.min(o.maxCell || 46, Math.max(10, cw * (o.aspect || 0.62)));
    const H = top + nr * ch + (o.bottom || 6);
    const svg = root(Math.max(W, lw + nc * cw + 8), H, o.aria);
    cols.forEach((c, j) => { if (!o.colEvery || j % o.colEvery === 0 || (o.sel && o.sel.col === j)) svg.appendChild(s('text', { x: lw + j * cw + cw / 2, y: top - 5, 'text-anchor': 'middle', class: 'tick' }, c)); });
    o.rows.forEach((r, i) => { if (!o.rowEvery || i % o.rowEvery === 0 || (o.sel && o.sel.row === i)) svg.appendChild(s('text', { x: lw - 5, y: top + i * ch + ch / 2 + 3.5, 'text-anchor': 'end', class: 'tick' }, r)); });
    for (let i = 0; i < nr; i++) for (let j = 0; j < nc; j++) {
      const v = o.value(i, j), g = s('g', {});
      g.appendChild(s('rect', { x: lw + j * cw + gap / 2, y: top + i * ch + gap / 2, width: cw - gap, height: ch - gap, fill: isFinite(v) ? o.color(v) : '#F1EFEA', rx: Math.min(2, cw / 6) }));
      if (o.text && cw > 30 && isFinite(v)) g.appendChild(s('text', { x: lw + j * cw + cw / 2, y: top + i * ch + ch / 2 + 3.5, 'text-anchor': 'middle', style: `font-size:10.5px;fill:${o.textColor ? o.textColor(v) : '#34434B'}` }, o.text(v)));
      EX.hover(g, () => o.tip(i, j, v));
      if (o.onPick) { g.style.cursor = 'pointer'; g.addEventListener('click', () => o.onPick(i, j)); }
      svg.appendChild(g);
    }
    const sel = o.sel || {};
    const ring = (x, y, w, hh) => svg.appendChild(s('rect', { x, y, width: w, height: hh, fill: 'none', stroke: '#34434B', 'stroke-width': 1.8, rx: 2, 'pointer-events': 'none' }));
    if (sel.i !== undefined && sel.j !== undefined) ring(lw + sel.j * cw, top + sel.i * ch, cw, ch);
    if (sel.row !== undefined) ring(lw, top + sel.row * ch, nc * cw, ch);
    if (sel.col !== undefined) ring(lw + sel.col * cw, top, cw, nr * ch);
    if (sel.all) ring(lw, top, nc * cw, nr * ch);
    el.appendChild(svg);
  };

  /** Per-subject effects: one dot per subject, subject mean and its 95% CI. */
  C.strip = function (el, o) {
    const W = frame(el, () => C.strip(el, o));
    const groups = o.groups, H = 22 + groups.length * 40 + 8, lw = o.labelW || 78;
    const all = groups.flatMap((g) => g.points.map((p) => p.v).concat([g.lo, g.hi]));
    const [d0, d1, ticks] = domain(all, { zero: true, ticks: Math.max(2, Math.min(6, Math.floor((W - lw) / 80))) });
    const X = lin(d0, d1, lw + 8, W - 14);
    const svg = root(W, H, o.aria);
    for (const t of ticks) {
      svg.appendChild(s('line', { x1: X(t), x2: X(t), y1: 4, y2: H - 22, class: t === 0 ? 'zero' : 'grid' }));
      svg.appendChild(s('text', { x: X(t), y: H - 7, 'text-anchor': 'middle', class: 'tick' }, o.fmt(t)));
    }
    groups.forEach((g, k) => {
      const cy = 20 + k * 40, key = g.key || 'val';
      svg.appendChild(s('text', { x: lw, y: cy + 4, 'text-anchor': 'end', class: 'lbl' }, g.label));
      g.points.forEach((p, i) => {
        const jitter = ((i * 37) % 11 - 5) * 1.3, gg = s('g', {});
        gg.appendChild(s('circle', { cx: X(p.v), cy: cy + jitter, r: 3.4, fill: key === 'test' ? COL.test : '#8E9AA0', opacity: 0.75 }));
        EX.hover(gg, () => `<b>${EX.esc(p.subject)}</b><br>${o.fmt(p.v)}${p.n ? ` <span class="tt-k">(${p.n} trials)</span>` : ''}`);
        svg.appendChild(gg);
      });
      if (isFinite(g.lo)) svg.appendChild(s('line', { x1: X(g.lo), x2: X(g.hi), y1: cy + 13, y2: cy + 13, stroke: key === 'test' ? COL.test : COL.val, 'stroke-width': 1.6 }));
      if (isFinite(g.mean)) marker(svg, X(g.mean), cy + 13, key, 4.4);
    });
    el.appendChild(svg);
  };

  /** Agreement scatter: validation (x) against test (y) for every condition of a family, y = x line, selected point ringed. */
  C.scatter = function (el, o) {
    const W = frame(el, () => C.scatter(el, o));
    const size = Math.min(W, o.max || 340), H = size, l = 44, b = 30, t = 8, r = 10;
    const all = o.points.flatMap((p) => [p.x, p.y]);
    const [d0, d1, ticks] = domain(all, { zero: true, ticks: 4 });
    const X = lin(d0, d1, l, size - r), Y = lin(d0, d1, H - b, t);
    const svg = root(size, H, o.aria);
    for (const tk of ticks) {
      svg.appendChild(s('line', { x1: X(tk), x2: X(tk), y1: t, y2: H - b, class: tk === 0 ? 'zero' : 'grid' }));
      svg.appendChild(s('line', { x1: l, x2: size - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'zero' : 'grid' }));
      svg.appendChild(s('text', { x: X(tk), y: H - b + 14, 'text-anchor': 'middle', class: 'tick' }, o.fmt(tk)));
      svg.appendChild(s('text', { x: l - 5, y: Y(tk) + 3.5, 'text-anchor': 'end', class: 'tick' }, o.fmt(tk)));
    }
    svg.appendChild(s('line', { x1: X(d0), y1: Y(d0), x2: X(d1), y2: Y(d1), stroke: '#B7C0C5', 'stroke-dasharray': '4 3' }));
    svg.appendChild(s('text', { x: (l + size - r) / 2, y: H - 2, 'text-anchor': 'middle', class: 'tick' }, 'validation'));
    svg.appendChild(s('text', { x: 10, y: (t + H - b) / 2, 'text-anchor': 'middle', class: 'tick', transform: `rotate(-90 10 ${(t + H - b) / 2})` }, 'test'));
    let selP = null;
    for (const p of o.points) {
      if (!isFinite(p.x) || !isFinite(p.y)) continue;
      if (p.sel) { selP = p; continue; }
      const g = s('g', {});
      g.appendChild(s('circle', { cx: X(p.x), cy: Y(p.y), r: o.points.length > 400 ? 2 : 3, fill: p.both ? '#5E86A3' : '#A9B3B8', opacity: o.points.length > 400 ? 0.45 : 0.7 }));
      if (o.points.length <= 400) EX.hover(g, () => `<b>${EX.esc(p.label)}</b><br>validation ${o.fmt(p.x)} · test ${o.fmt(p.y)}`);
      if (o.onPick && p.id) { g.style.cursor = 'pointer'; g.addEventListener('click', () => o.onPick(p.id)); }
      svg.appendChild(g);
    }
    if (selP) {
      const g = s('g', {});
      g.appendChild(s('circle', { cx: X(selP.x), cy: Y(selP.y), r: 6.5, fill: COL.sel, stroke: '#34434B', 'stroke-width': 1.5 }));
      EX.hover(g, () => `<b>${EX.esc(selP.label)}</b> (selected)<br>validation ${o.fmt(selP.x)} · test ${o.fmt(selP.y)}`);
      svg.appendChild(g);
    }
    el.appendChild(svg);
  };

  /** Grouped bars per class: e.g. before / after, or clean / noisy / restored recall. o.groups: [{label, bars:[{name, v, color}]}] */
  C.groupBars = function (el, o) {
    const W = frame(el, () => C.groupBars(el, o));
    const nG = o.groups.length, nB = o.groups[0].bars.length, H = o.height || 170, l = 40, b = 34, t = 8, r = 6;
    const [d0, d1, ticks] = domain(o.groups.flatMap((g) => g.bars.map((x) => x.v)), { min: o.min, max: o.max, zero: true, ticks: 4 });
    const Y = lin(d0, d1, H - b, t), gw = (W - l - r) / nG, bw = Math.min(22, (gw - 14) / nB);
    const svg = root(W, H, o.aria);
    for (const tk of ticks) {
      svg.appendChild(s('line', { x1: l, x2: W - r, y1: Y(tk), y2: Y(tk), class: tk === 0 ? 'zero' : 'grid' }));
      svg.appendChild(s('text', { x: l - 6, y: Y(tk) + 3.5, 'text-anchor': 'end', class: 'tick' }, o.tickFmt(tk)));
    }
    o.groups.forEach((g, i) => {
      const x0 = l + i * gw + (gw - nB * (bw + 2)) / 2;
      g.bars.forEach((x, k) => {
        if (!isFinite(x.v)) return;
        const gg = s('g', {}), y0 = Y(0), y1 = Y(x.v);
        gg.appendChild(s('rect', { x: x0 + k * (bw + 2), y: Math.min(y0, y1), width: bw, height: Math.max(1, Math.abs(y1 - y0)), rx: 2, fill: x.color }));
        EX.hover(gg, () => `<b>${EX.esc(g.label)} · ${EX.esc(x.name)}</b><br>${o.fmt(x.v)}`);
        svg.appendChild(gg);
      });
      svg.appendChild(s('text', { x: l + i * gw + gw / 2, y: H - b + 15, 'text-anchor': 'middle', class: 'tick' }, g.label));
    });
    el.appendChild(svg);
  };

  /** Diverging colour (positive = terracotta, negative = slate, 0 = paper); sequential slate. */
  const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
  const mix = (a, b, t) => `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * t)).join(',')})`;
  const PAPER = hex('#F4F2ED'), POS = hex('#A8634F'), POS2 = hex('#DDB9AC'), NEG = hex('#4E7089'), NEG2 = hex('#B5C7D4');
  C.div = function (v, vmax) {
    if (!isFinite(v)) return '#F1EFEA';
    const t = Math.max(-1, Math.min(1, v / (vmax || 1))), a = Math.abs(t);
    const [lo, hi] = t < 0 ? [NEG2, NEG] : [POS2, POS];
    return a < 0.5 ? mix(PAPER, lo, a / 0.5) : mix(lo, hi, (a - 0.5) / 0.5);
  };
  C.seq = (t) => mix(PAPER, hex('#3E5F77'), Math.max(0, Math.min(1, t)));
  C.inkOn = (v, vmax) => (Math.abs(v / (vmax || 1)) > 0.62 ? '#FFFFFF' : '#34434B');
  C.rampCSS = (vmax, neg) => `linear-gradient(90deg, ${neg ? C.div(-vmax, vmax) + ', ' : ''}${C.div(0, vmax)}, ${C.div(vmax / 2, vmax)}, ${C.div(vmax, vmax)})`;

  let rt;
  window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => EX.$$('.chart').forEach((el) => el._render && el.isConnected && el._render()), 160); });
})();
