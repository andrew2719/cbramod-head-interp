/* Charts: hand-built SVG (no runtime dependency). Every chart draws at the pixel width of its container (text stays legible),
   keeps sign and scale, shows full-precision values on hover, can select the measured condition it shows and exports SVG / CSV. */
(function () {
  'use strict';
  const EX = window.EX, s = EX.s, h = EX.h, f = EX.f;
  const C = (EX.chart = {});

  function niceTicks(lo, hi, n = 5) {
    if (!isFinite(lo) || !isFinite(hi)) return [0];
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12));
    return out;
  }
  C.niceTicks = niceTicks;
  function extent(vals, pad = 0.06, includeZero = true) {
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!isFinite(lo)) { lo = -1; hi = 1; }
    if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const span = hi - lo || 1;
    return [lo - pad * span, hi + pad * span];
  }
  C.extent = extent;
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

  /** Container scaffold: title, subtitle, export buttons; returns {box, width}. */
  function scaffold(el, o, render) {
    EX.clear(el);
    el.classList.add('chart');
    el._render = render;
    if (o.title) el.appendChild(h('div', { class: 'title' }, o.title));
    if (o.sub) el.appendChild(h('div', { class: 'sub' }, o.sub));
    const box = h('div', { class: 'chart-body' });
    el.appendChild(box);
    if (o.exportName !== false) {
      const ex = h('div', { class: 'export' },
        h('button', { onclick: () => { const svg = box.querySelector('svg'); if (svg) EX.download((o.exportName || 'chart') + '.svg', EX.svgString(svg), 'image/svg+xml'); } }, 'SVG'),
        o.data ? h('button', { onclick: () => { const d = o.data(); EX.download((o.exportName || 'chart') + '.csv', EX.toCSV(d.columns, d.rows)); } }, 'CSV') : null);
      el.appendChild(ex);
    }
    return { box, width: Math.max(260, Math.floor(el.clientWidth || el.parentNode?.clientWidth || 640)) };
  }
  function svgRoot(width, height, cls) {
    return s('svg', { viewBox: `0 0 ${width} ${height}`, width, height, class: cls || '', role: 'img', preserveAspectRatio: 'xMinYMin meet' });
  }
  function defs(svg) {
    const d = s('defs', {});
    const p = s('pattern', { id: 'na-hatch', width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
    p.appendChild(s('rect', { width: 5, height: 5, fill: '#F4F2ED' }));
    p.appendChild(s('line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: '#D6D2CA', 'stroke-width': 1.4 }));
    d.appendChild(p);
    svg.appendChild(d);
  }
  function legendBar(svg, x, y, w, vmax, unit, label) {
    const g = s('g', { class: 'legend' });
    const n = 40;
    for (let i = 0; i < n; i++) {
      const v = -vmax + (2 * vmax * (i + 0.5)) / n;
      g.appendChild(s('rect', { x: x + (w * i) / n, y, width: w / n + 0.6, height: 8, fill: EX.color.diverging(v, vmax) }));
    }
    g.appendChild(s('text', { x, y: y + 20, 'text-anchor': 'start' }, f.s(-vmax, vmax < 1 ? 3 : vmax < 10 ? 2 : 1)));
    g.appendChild(s('text', { x: x + w / 2, y: y + 20, 'text-anchor': 'middle' }, '0'));
    g.appendChild(s('text', { x: x + w, y: y + 20, 'text-anchor': 'end' }, f.s(vmax, vmax < 1 ? 3 : vmax < 10 ? 2 : 1)));
    if (label) g.appendChild(s('text', { x: x + w / 2, y: y - 4, 'text-anchor': 'middle' }, label + (unit ? ` (${unit})` : '')));
    svg.appendChild(g);
  }

  // ---- heatmap ---------------------------------------------------------------------------------------------------------
  C.heatmap = function (el, o) {
    const { box, width } = scaffold(el, o, () => C.heatmap(el, o));
    const nr = o.rows.length, nc = o.cols.length;
    const left = o.left ?? 46, top = o.colGroups ? 40 : 26, right = 8, cellH = o.cellH ?? 18, legendH = 34;
    const cw = Math.max(8, (width - left - right) / nc);
    const W = left + cw * nc + right, H = top + cellH * nr + legendH + 8;
    const svg = svgRoot(W, H);
    defs(svg);
    let vmax = o.vmax;
    if (!vmax) { vmax = 0; for (let i = 0; i < nr; i++) for (let j = 0; j < nc; j++) { const v = o.value(i, j); if (isFinite(v)) vmax = Math.max(vmax, Math.abs(v)); } vmax = vmax || 1; }
    if (o.colGroups) for (const g of o.colGroups) {
      const x0 = left + g.from * cw, x1 = left + (g.to + 1) * cw;
      svg.appendChild(s('line', { x1: x0 + 2, x2: x1 - 2, y1: 14, y2: 14, stroke: '#89979D' }));
      svg.appendChild(s('text', { x: (x0 + x1) / 2, y: 10, 'text-anchor': 'middle', class: 'lbl', style: 'font-size:10.5px;fill:#47555C' }, g.label));
    }
    const ax = s('g', { class: 'ax' });
    o.cols.forEach((c, j) => ax.appendChild(s('text', { x: left + (j + 0.5) * cw, y: top - 6, 'text-anchor': 'middle' }, c)));
    o.rows.forEach((r, i) => ax.appendChild(s('text', { x: left - 6, y: top + (i + 0.5) * cellH + 3.5, 'text-anchor': 'end' }, r)));
    svg.appendChild(ax);
    const g = s('g', {});
    for (let i = 0; i < nr; i++) for (let j = 0; j < nc; j++) {
      const v = o.value(i, j), key = o.key ? o.key(i, j) : null;
      const na = !isFinite(v);
      const rect = s('rect', { x: left + j * cw, y: top + i * cellH, width: cw, height: cellH, class: 'cell' + (na ? ' na' : '') + (key && key === o.selected ? ' sel' : ''),
        fill: na ? 'url(#na-hatch)' : EX.color.diverging(v, vmax), tabindex: na ? null : 0, 'data-key': key || '' });
      const tip = o.tip ? o.tip(i, j) : `${o.rows[i]} · ${o.cols[j]}<br><b>${na ? 'not measured' : f.n(v, 4)}</b> ${o.unit || ''}`;
      EX.hover(rect, tip);
      if (!na && key && o.onClick) { rect.addEventListener('click', () => o.onClick(key, i, j)); rect.addEventListener('keydown', (e) => { if (e.key === 'Enter') o.onClick(key, i, j); }); }
      g.appendChild(rect);
      if (o.showValues && !na && cw >= 30 && cellH >= 15) {
        g.appendChild(s('text', { x: left + (j + 0.5) * cw, y: top + (i + 0.5) * cellH + 3.5, 'text-anchor': 'middle', 'pointer-events': 'none',
          style: `font-size:${Math.min(10.5, cw / 4.2)}px;fill:${EX.color.textOn(v, vmax)}` }, o.fmt ? o.fmt(v) : f.n(v, 1)));
      }
    }
    if (o.vsplit) for (const j of o.vsplit) g.appendChild(s('line', { x1: left + j * cw, x2: left + j * cw, y1: top, y2: top + nr * cellH, stroke: '#FAF9F6', 'stroke-width': 3 }));
    if (o.hsplit) for (const i of o.hsplit) g.appendChild(s('line', { x1: left, x2: left + nc * cw, y1: top + i * cellH, y2: top + i * cellH, stroke: '#FAF9F6', 'stroke-width': 3 }));
    svg.appendChild(g);
    legendBar(svg, left, top + nr * cellH + 22, Math.min(220, nc * cw), vmax, o.unit, o.legend || '');
    box.appendChild(svg);
    return svg;
  };

  // ---- dots with intervals (horizontal) ---------------------------------------------------------------------------------
  C.dots = function (el, o) {
    const { box, width } = scaffold(el, o, () => C.dots(el, o));
    const items = o.items, rowH = o.rowH ?? 22, labelW = Math.min(o.labelW ?? 230, width * 0.45), right = o.right ?? 70, top = 8;
    let groups = 0, prev;
    for (const it of items) { if (it.group !== undefined && it.group !== prev) groups++; prev = it.group; }
    const H = top + items.length * rowH + groups * 18 + 34;
    const svg = svgRoot(width, H);
    const vals = items.flatMap((it) => [it.value, it.lo, it.hi]).concat((o.ref || []).map((r) => r.v));
    const [d0, d1] = o.domain || extent(vals);
    const x = lin(d0, d1, labelW + 6, width - right);
    const grid = s('g', { class: 'grid' }), ax = s('g', { class: 'ax' });
    const ticks = niceTicks(d0, d1, Math.max(3, Math.floor((width - labelW - right) / 80)));
    for (const t of ticks) {
      grid.appendChild(s('line', { x1: x(t), x2: x(t), y1: top, y2: H - 26 }));
      ax.appendChild(s('text', { x: x(t), y: H - 12, 'text-anchor': 'middle' }, o.tickFmt ? o.tickFmt(t) : f.n(t, Math.abs(d1 - d0) < 0.5 ? 2 : Math.abs(d1 - d0) < 5 ? 1 : 0)));
    }
    svg.appendChild(grid);
    if (d0 < 0 && d1 > 0) svg.appendChild(s('line', { class: 'zero', x1: x(0), x2: x(0), y1: top, y2: H - 26 }));
    for (const r of o.ref || []) {
      svg.appendChild(s('line', { x1: x(r.v), x2: x(r.v), y1: top, y2: H - 26, stroke: r.color || '#89979D', 'stroke-dasharray': '4 3' }));
      svg.appendChild(s('text', { x: x(r.v) + 3, y: top + 9, class: 'lbl', style: 'font-size:10px;fill:#66737A' }, r.label));
    }
    if (o.xlabel) ax.appendChild(s('text', { x: (labelW + width - right) / 2, y: H - 1, 'text-anchor': 'middle', style: 'fill:#47555C' }, o.xlabel));
    svg.appendChild(ax);
    let y = top; prev = undefined;
    for (const it of items) {
      if (it.group !== undefined && it.group !== prev) {
        svg.appendChild(s('text', { x: 0, y: y + 12, style: 'font-size:10.5px;font-weight:600;letter-spacing:.06em;fill:#66737A;text-transform:uppercase' }, it.group));
        y += 18; prev = it.group;
      }
      const cy = y + rowH / 2;
      const lab = s('text', { x: labelW, y: cy + 4, 'text-anchor': 'end', style: `font-size:12px;fill:${it.muted ? '#89979D' : '#2A363D'};${it.bold ? 'font-weight:600' : ''}` }, it.label);
      svg.appendChild(lab);
      const col = it.color || '#34434B';
      if (isFinite(it.lo) && isFinite(it.hi)) svg.appendChild(s('line', { class: 'ciline', x1: x(it.lo), x2: x(it.hi), y1: cy, y2: cy, stroke: col }));
      if (isFinite(it.value)) {
        const mk = it.shape === 'diamond'
          ? s('path', { d: `M${x(it.value)},${cy - 5.5}l5.5,5.5l-5.5,5.5l-5.5,-5.5z`, fill: it.hollow ? '#FAF9F6' : col, stroke: col, 'stroke-width': 1.5, class: 'dot' + (it.key && it.key === o.selected ? ' sel' : '') })
          : s('circle', { cx: x(it.value), cy, r: 4.6, fill: it.hollow ? '#FAF9F6' : col, stroke: col, 'stroke-width': 1.5, class: 'dot' + (it.key && it.key === o.selected ? ' sel' : '') });
        EX.hover(mk, it.tip || `<b>${EX.esc(it.label)}</b><br>${f.n(it.value, 4)} ${o.unit || ''}${isFinite(it.lo) ? `<br>95% CI ${f.ci(it.lo, it.hi, 4)}` : ''}`);
        if (it.key && o.onClick) mk.addEventListener('click', () => o.onClick(it.key, it));
        svg.appendChild(mk);
        if (o.valueLabels !== false) svg.appendChild(s('text', { x: Math.min(width - 4, Math.max(x(it.hi ?? it.value), x(it.value)) + 8), y: cy + 4, style: 'font-size:11px;fill:#47555C' },
          (o.fmt || ((v) => f.s(v, 2)))(it.value)));
      } else {
        svg.appendChild(s('text', { x: x(0) + 6, y: cy + 4, style: 'font-size:11px;fill:#89979D;font-style:italic' }, it.naText || 'undefined'));
      }
      y += rowH;
    }
    box.appendChild(svg);
    return svg;
  };

  // ---- layer profiles -------------------------------------------------------------------------------------------------------
  C.profile = function (el, o) {
    const { box, width } = scaffold(el, o, () => C.profile(el, o));
    const H = o.height ?? 230, left = 48, right = 10, top = o.legend === false ? 10 : 30, bottom = 30;
    const svg = svgRoot(width, H);
    const nx = o.x.length;
    const vals = o.series.flatMap((se) => [...se.values, ...(se.lo || []), ...(se.hi || [])]).concat((o.ref || []).map((r) => r.v));
    const [d0, d1] = o.domain || extent(vals, 0.08);
    const y = lin(d0, d1, H - bottom, top);
    const band = (width - left - right) / nx;
    const xc = (i) => left + (i + 0.5) * band;
    const grid = s('g', { class: 'grid' }), ax = s('g', { class: 'ax' });
    for (const t of niceTicks(d0, d1, 4)) {
      grid.appendChild(s('line', { x1: left, x2: width - right, y1: y(t), y2: y(t) }));
      ax.appendChild(s('text', { x: left - 6, y: y(t) + 3.5, 'text-anchor': 'end' }, o.tickFmt ? o.tickFmt(t) : f.n(t, Math.abs(d1 - d0) < 0.6 ? 2 : Math.abs(d1 - d0) < 6 ? 1 : 0)));
    }
    o.x.forEach((lab, i) => ax.appendChild(s('text', { x: xc(i), y: H - bottom + 16, 'text-anchor': 'middle' }, lab)));
    if (o.ylabel) ax.appendChild(s('text', { x: 10, y: (top + H - bottom) / 2, transform: `rotate(-90 10 ${(top + H - bottom) / 2})`, 'text-anchor': 'middle', style: 'fill:#47555C' }, o.ylabel));
    svg.appendChild(grid); svg.appendChild(ax);
    if (d0 < 0 && d1 > 0) svg.appendChild(s('line', { class: 'zero', x1: left, x2: width - right, y1: y(0), y2: y(0) }));
    for (const r of o.ref || []) {
      svg.appendChild(s('line', { x1: left, x2: width - right, y1: y(r.v), y2: y(r.v), stroke: r.color || '#89979D', 'stroke-dasharray': '4 3' }));
      svg.appendChild(s('text', { x: width - right - 2, y: y(r.v) - 4, 'text-anchor': 'end', style: 'font-size:10px;fill:#66737A' }, r.label));
    }
    const ns = o.series.length, dodge = Math.min(7, band / (ns + 2));
    o.series.forEach((se, k) => {
      const off = (k - (ns - 1) / 2) * dodge;
      const pts = se.values.map((v, i) => (isFinite(v) ? [xc(i) + off, y(v)] : null));
      let d = '', pen = false;
      for (const p of pts) { if (!p) { pen = false; continue; } d += (pen ? 'L' : 'M') + p[0].toFixed(1) + ',' + p[1].toFixed(1); pen = true; }
      svg.appendChild(s('path', { d, fill: 'none', stroke: se.color, 'stroke-width': se.width || 1.6, 'stroke-dasharray': se.dash || null }));
      se.values.forEach((v, i) => {
        if (!isFinite(v)) return;
        const cx = xc(i) + off;
        if (se.lo && isFinite(se.lo[i])) svg.appendChild(s('line', { x1: cx, x2: cx, y1: y(se.lo[i]), y2: y(se.hi[i]), stroke: se.color, 'stroke-width': 1.1, opacity: 0.85 }));
        const key = se.keys ? se.keys[i] : null;
        const mk = se.marker === 'square' ? s('rect', { x: cx - 3.6, y: y(v) - 3.6, width: 7.2, height: 7.2, fill: se.hollow ? '#FAF9F6' : se.color, stroke: se.color, 'stroke-width': 1.4 })
          : se.marker === 'diamond' ? s('path', { d: `M${cx},${y(v) - 4.6}l4.6,4.6l-4.6,4.6l-4.6,-4.6z`, fill: se.hollow ? '#FAF9F6' : se.color, stroke: se.color, 'stroke-width': 1.4 })
          : s('circle', { cx, cy: y(v), r: 3.6, fill: se.hollow ? '#FAF9F6' : se.color, stroke: se.color, 'stroke-width': 1.4 });
        mk.setAttribute('class', 'dot' + (key && key === o.selected ? ' sel' : ''));
        EX.hover(mk, `<b>${EX.esc(se.name)}</b> · ${o.x[i]}<br>${f.n(v, 4)} ${o.unit || ''}${se.lo && isFinite(se.lo[i]) ? `<br>95% CI ${f.ci(se.lo[i], se.hi[i], 4)}` : ''}${key ? `<br><span class="tt-k">${EX.esc(key)}</span>` : ''}`);
        if (key && o.onClick) mk.addEventListener('click', () => o.onClick(key));
        svg.appendChild(mk);
      });
    });
    if (o.legend !== false) {
      let lx = left;
      o.series.forEach((se) => {
        const g = s('g', {});
        g.appendChild(s('line', { x1: lx, x2: lx + 16, y1: 10, y2: 10, stroke: se.color, 'stroke-width': 2, 'stroke-dasharray': se.dash || null }));
        const t = s('text', { x: lx + 20, y: 13.5, style: 'font-size:11px;fill:#47555C' }, se.name);
        g.appendChild(t); svg.appendChild(g);
        lx += 30 + se.name.length * 5.8;
      });
    }
    box.appendChild(svg);
    return svg;
  };

  // ---- logits of one trial / pair -------------------------------------------------------------------------------------------
  C.logits = function (el, o) {
    const { box, width } = scaffold(el, Object.assign({ exportName: o.exportName || 'logits' }, o), () => C.logits(el, o));
    const runs = o.runs, k = runs.length, rowH = 12 * k + 12, left = 82;
    const preds = runs.map((r) => (r.values ? EX.argmax(Array.from(r.values)) : -1));
    // legend items wrap onto further rows instead of running past the edge
    const leg = []; let lx = left, ly = 11.5;
    runs.forEach((r) => { const w = 30 + r.name.length * 5.9; if (lx + w > width - 4 && lx > left) { lx = left; ly += 15; } leg.push({ r, x: lx, y: ly }); lx += w; });
    const top = ly + 9;
    // reserve room for the value labels so negative labels never run into the class names
    const label = (v, ri, ci) => f.n(v, 2) + (preds[ri] === ci ? ' ← pred' : '');
    let padL = 0, padR = 14;
    runs.forEach((r, ri) => { if (r.values) Array.from(r.values).forEach((v, ci) => { const w = label(v, ri, ci).length * 5.8 + 8; if (v < 0) padL = Math.max(padL, w); else padR = Math.max(padR, w); }); });
    const H = top + rowH * 4 + 26;
    const svg = svgRoot(width, H);
    const vals = runs.flatMap((r) => (r.values ? Array.from(r.values) : []));
    const [d0, d1] = extent(vals, 0.1);
    const x = lin(d0, d1, left + padL, width - padR);
    const grid = s('g', { class: 'grid' }), ax = s('g', { class: 'ax' });
    for (const t of niceTicks(d0, d1, 5)) { grid.appendChild(s('line', { x1: x(t), x2: x(t), y1: top - 4, y2: H - 22 })); ax.appendChild(s('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }, f.n(t, 0))); }
    svg.appendChild(grid); svg.appendChild(ax);
    svg.appendChild(s('line', { class: 'zero', x1: x(0), x2: x(0), y1: top - 4, y2: H - 22 }));
    leg.forEach(({ r, x: gx, y: gy }) => {
      svg.appendChild(s('rect', { x: gx, y: gy - 8.5, width: 12, height: 9, fill: r.color, stroke: r.stroke || 'none', 'stroke-dasharray': r.dash || null }));
      svg.appendChild(s('text', { x: gx + 16, y: gy, style: 'font-size:11px;fill:#47555C' }, r.name));
    });
    o.classes.forEach((c, ci) => {
      const y0 = top + ci * rowH + 4;
      const truth = ci === o.truth;
      svg.appendChild(s('text', { x: left - 8, y: y0 + (k * 12) / 2 + 4, 'text-anchor': 'end', style: `font-size:12px;fill:#2A363D;${truth ? 'font-weight:700' : ''}` }, c + (truth ? ' ◀' : '')));
      runs.forEach((r, ri) => {
        if (!r.values) return;
        const v = r.values[ci], y = y0 + ri * 12;
        const x0 = Math.min(x(0), x(v)), w = Math.abs(x(v) - x(0));
        const bar = s('rect', { x: x0, y, width: Math.max(0.8, w), height: 10, fill: r.color, stroke: r.stroke || 'none', 'stroke-width': 1, 'stroke-dasharray': r.dash || null, class: 'logit-bar' });
        EX.hover(bar, `<b>${EX.esc(r.name)}</b> · ${c}<br>logit ${f.n(v, 5)}${preds[ri] === ci ? '<br>predicted class' : ''}`);
        svg.appendChild(bar);
        svg.appendChild(s('text', { x: v >= 0 ? x(v) + 4 : x(v) - 4, y: y + 8.5, 'text-anchor': v >= 0 ? 'start' : 'end', style: `font-size:10.5px;fill:#47555C;${preds[ri] === ci ? 'font-weight:700' : ''}` },
          label(v, ri, ci)));
      });
    });
    box.appendChild(svg);
    return svg;
  };

  // ---- confusion matrix (row-normalised) ------------------------------------------------------------------------------------
  C.confusion = function (el, o) {
    const { box, width } = scaffold(el, Object.assign({ exportName: false }, o), () => C.confusion(el, o));
    const n = 4, left = 64, top = 16, size = Math.min(34, (width - left - 8) / n), H = top + size * n + 30;
    const svg = svgRoot(width, H);
    const counts = o.counts;
    for (let i = 0; i < n; i++) {
      const tot = counts.slice(i * n, i * n + n).reduce((a, b) => a + b, 0);
      svg.appendChild(s('text', { x: left - 6, y: top + (i + 0.5) * size + 4, 'text-anchor': 'end', style: 'font-size:11px;fill:#47555C' }, o.classes[i]));
      for (let j = 0; j < n; j++) {
        const c = counts[i * n + j], p = tot ? c / tot : NaN;
        const r = s('rect', { x: left + j * size, y: top + i * size, width: size, height: size, fill: EX.color.seq(p), stroke: '#FAF9F6' });
        EX.hover(r, `true ${o.classes[i]} → predicted ${o.classes[j]}<br><b>${c}</b> trials (${f.pct(p)} of the row)`);
        svg.appendChild(r);
        svg.appendChild(s('text', { x: left + (j + 0.5) * size, y: top + (i + 0.5) * size + 4, 'text-anchor': 'middle', 'pointer-events': 'none', style: `font-size:10px;fill:${p > 0.55 ? '#fff' : '#2A363D'}` }, f.n(100 * p, 0)));
      }
    }
    o.classes.forEach((c, j) => svg.appendChild(s('text', { x: left + (j + 0.5) * size, y: top + n * size + 13, 'text-anchor': 'middle', style: 'font-size:10px;fill:#66737A' }, c.split(' ')[0])));
    svg.appendChild(s('text', { x: left + (n * size) / 2, y: top + n * size + 26, 'text-anchor': 'middle', style: 'font-size:10px;fill:#89979D' }, 'predicted (row %)'));
    box.appendChild(svg);
    return svg;
  };

  // ---- subject-level dots ----------------------------------------------------------------------------------------------------
  C.subjects = function (el, o) {
    const { box, width } = scaffold(el, o, () => C.subjects(el, o));
    const n = o.subjects.length, left = 44, right = 10, top = 10, H = o.height ?? 170, bottom = 34;
    const svg = svgRoot(width, H);
    const vals = [...o.values, o.lo, o.hi].filter(isFinite);
    const [d0, d1] = extent(vals, 0.1);
    const y = lin(d0, d1, H - bottom, top);
    const band = (width - left - right) / n;
    const grid = s('g', { class: 'grid' }), ax = s('g', { class: 'ax' });
    for (const t of niceTicks(d0, d1, 4)) { grid.appendChild(s('line', { x1: left, x2: width - right, y1: y(t), y2: y(t) })); ax.appendChild(s('text', { x: left - 6, y: y(t) + 3.5, 'text-anchor': 'end' }, f.n(t, Math.abs(d1 - d0) < 1 ? 2 : 1))); }
    svg.appendChild(grid); svg.appendChild(ax);
    if (d0 < 0 && d1 > 0) svg.appendChild(s('line', { class: 'zero', x1: left, x2: width - right, y1: y(0), y2: y(0) }));
    if (isFinite(o.lo)) svg.appendChild(s('rect', { x: left, width: width - left - right, y: y(o.hi), height: Math.max(1, y(o.lo) - y(o.hi)), fill: '#C6D6DF', opacity: 0.45 }));
    if (isFinite(o.mean)) {
      svg.appendChild(s('line', { x1: left, x2: width - right, y1: y(o.mean), y2: y(o.mean), stroke: '#3A5D77', 'stroke-width': 1.4 }));
      svg.appendChild(s('text', { x: width - right - 2, y: y(o.mean) - 4, 'text-anchor': 'end', style: 'font-size:10.5px;fill:#3A5D77' }, `subject mean ${f.s(o.mean, 2)}${isFinite(o.lo) ? ' ' + f.ci(o.lo, o.hi, 2) : ''}`));
    }
    o.subjects.forEach((sub, i) => {
      const v = o.values[i], cx = left + (i + 0.5) * band;
      ax.appendChild(s('text', { x: cx, y: H - bottom + 12, 'text-anchor': 'middle', style: 'font-size:9.5px' }, sub.replace('S0', '')));
      if (!isFinite(v)) return;
      const c = s('circle', { cx, cy: y(v), r: 4, fill: v >= 0 ? '#B0705C' : '#4F7290', stroke: '#FAF9F6' });
      EX.hover(c, `${sub}<br><b>${f.n(v, 4)}</b> ${o.unit || ''}${o.extra ? '<br>' + o.extra(i) : ''}`);
      svg.appendChild(c);
    });
    if (o.ylabel) svg.appendChild(s('text', { x: left, y: H - 4, style: 'font-size:10.5px;fill:#66737A' }, o.ylabel));
    box.appendChild(svg);
    return svg;
  };

  // ---- EEG traces (actual model input) --------------------------------------------------------------------------------------
  C.eeg = function (el, o) {
    const { box, width } = scaffold(el, Object.assign({ exportName: o.exportName || 'eeg' }, o), () => C.eeg(el, o));
    const chans = o.channels, nC = chans.length, left = 46, right = 8, top = 16, laneH = o.laneH ?? (nC > 12 ? 14 : nC > 4 ? 26 : 44);
    const note = '4 s · 200 Hz · preprocessed model input × 100 = µV', narrow = width - left - right - 30 < note.length * 5.3, bottom = narrow ? 36 : 24;
    const pw = (width - left - right) / 4, plabel = (k) => (pw >= 90 ? `patch ${k + 1} · ${k}–${k + 1} s` : pw >= 34 ? `${k}–${k + 1} s` : `${k + 1}`);
    const H = top + nC * laneH + bottom;
    const svg = svgRoot(width, H);
    const data = o.data, T = 800, uv = 100;                                     // model input = microvolts / 100
    let amp = 0;
    for (const c of chans) for (let t = 0; t < T; t++) amp = Math.max(amp, Math.abs(data[c * T + t] * uv));
    const scale = (laneH * (nC > 12 ? 0.9 : 0.55)) / (o.robust ? o.robust : amp || 1);
    const x = lin(0, T - 1, left, width - right);
    for (let k = 1; k < 4; k++) svg.appendChild(s('line', { x1: x(k * 200 - 0.5), x2: x(k * 200 - 0.5), y1: top - 6, y2: H - bottom, stroke: '#CFCCC4', 'stroke-dasharray': '3 3' }));
    for (let k = 0; k < 4; k++) svg.appendChild(s('text', { x: x(k * 200 + 100), y: top - 4, 'text-anchor': 'middle', style: 'font-size:10px;fill:#89979D' }, plabel(k)));
    chans.forEach((c, i) => {
      const cy = top + (i + 0.5) * laneH;
      let d = '';
      for (let t = 0; t < T; t++) d += (t ? 'L' : 'M') + x(t).toFixed(1) + ',' + (cy - data[c * T + t] * uv * scale).toFixed(1);
      svg.appendChild(s('path', { d, fill: 'none', stroke: o.color || '#34434B', 'stroke-width': nC > 12 ? 0.6 : 0.9 }));
      svg.appendChild(s('text', { x: left - 6, y: cy + 3.5, 'text-anchor': 'end', style: `font-size:${nC > 20 ? 8 : 10.5}px;fill:#47555C` }, o.names[c]));
    });
    const bar = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, (laneH * 0.45) / scale))));
    svg.appendChild(s('line', { x1: width - right - 2, x2: width - right - 2, y1: H - bottom - bar * scale, y2: H - bottom, stroke: '#2A363D', 'stroke-width': 1.5 }));
    svg.appendChild(s('text', { x: width - right - 6, y: H - bottom - (bar * scale) / 2 + 3, 'text-anchor': 'end', style: 'font-size:10px;fill:#47555C' }, `${bar} µV`));
    const yb = H - bottom + 18;
    svg.appendChild(s('text', { x: left, y: yb, style: 'font-size:10px;fill:#89979D' }, '0 s'));
    if (narrow) {
      svg.appendChild(s('text', { x: width - right, y: yb, 'text-anchor': 'end', style: 'font-size:10px;fill:#89979D' }, '4 s · 200 Hz'));
      svg.appendChild(s('text', { x: width - right, y: yb + 12, 'text-anchor': 'end', style: 'font-size:10px;fill:#89979D' }, 'model input × 100 = µV'));
    } else svg.appendChild(s('text', { x: width - right, y: yb, 'text-anchor': 'end', style: 'font-size:10px;fill:#89979D' }, note));
    box.appendChild(svg);
    return svg;
  };

  // ---- matrix (actual tensors, e.g. a stored training mean) --------------------------------------------------------------------
  C.matrix = function (el, o) {
    const { box, width } = scaffold(el, Object.assign({ exportName: o.exportName || 'tensor' }, o), () => C.matrix(el, o));
    const { rows, cols } = o, left = 40, top = 8, right = 8, H = o.height ?? 150, bottom = 30;
    const cw = (width - left - right) / cols, ch = (H - top - bottom) / rows;
    const canvas = h('canvas', { width: cols, height: rows, style: `position:absolute;left:${left}px;top:${top + (o.title ? 18 : 0) + (o.sub ? 18 : 0)}px;width:${cw * cols}px;height:${ch * rows}px;image-rendering:pixelated` });
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(cols, rows);
    let vmax = 0;
    for (let i = 0; i < rows * cols; i++) vmax = Math.max(vmax, Math.abs(o.value(Math.floor(i / cols), i % cols)));
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const m = EX.color.diverging(o.value(i, j), vmax).match(/\d+/g).map(Number), k = 4 * (i * cols + j);
      img.data[k] = m[0]; img.data[k + 1] = m[1]; img.data[k + 2] = m[2]; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const svg = svgRoot(width, H);
    svg.appendChild(s('rect', { x: left, y: top, width: cw * cols, height: ch * rows, fill: 'none', stroke: '#CFCCC4' }));
    svg.appendChild(s('text', { x: left, y: H - 14, style: 'font-size:10px;fill:#66737A' }, o.xlabel || ''));
    svg.appendChild(s('text', { x: 4, y: top + (ch * rows) / 2, style: 'font-size:10px;fill:#66737A', transform: `rotate(-90 10 ${top + (ch * rows) / 2})` }, o.ylabel || ''));
    svg.appendChild(s('text', { x: width - right, y: H - 14, 'text-anchor': 'end', style: 'font-size:10px;fill:#66737A' }, `range ±${f.n(vmax, 3)}`));
    const hit = s('rect', { x: left, y: top, width: cw * cols, height: ch * rows, fill: 'transparent' });
    hit.addEventListener('mousemove', (e) => {
      const r = hit.getBoundingClientRect(), j = Math.floor(((e.clientX - r.left) / r.width) * cols), i = Math.floor(((e.clientY - r.top) / r.height) * rows);
      if (i >= 0 && i < rows && j >= 0 && j < cols) EX.tip.show(e, `${o.rowName ? o.rowName(i) : 'row ' + i} · ${o.colName ? o.colName(j) : 'col ' + j}<br><b>${f.n(o.value(i, j), 6)}</b>`);
    });
    hit.addEventListener('mouseleave', EX.tip.hide);
    svg.appendChild(hit);
    const wrap = h('div', { style: 'position:relative' }, svg, canvas);
    box.appendChild(wrap);
    return svg;
  };

  // ---- distribution strip (e.g. every single head of one model) ---------------------------------------------------------------
  C.strip = function (el, o) {
    const { box, width } = scaffold(el, o, () => C.strip(el, o));
    const left = 10, right = 10, H = o.height ?? 64, cy = 26;
    const svg = svgRoot(width, H);
    const [d0, d1] = o.domain || extent(o.items.map((it) => it.value), 0.06);
    const x = lin(d0, d1, left, width - right);
    const ax = s('g', { class: 'ax' });
    for (const t of niceTicks(d0, d1, 6)) ax.appendChild(s('text', { x: x(t), y: H - 6, 'text-anchor': 'middle' }, f.n(t, Math.abs(d1 - d0) < 2 ? 2 : 1)));
    svg.appendChild(ax);
    svg.appendChild(s('line', { x1: left, x2: width - right, y1: cy, y2: cy, stroke: '#E3E0D9' }));
    if (d0 < 0 && d1 > 0) svg.appendChild(s('line', { class: 'zero', x1: x(0), x2: x(0), y1: cy - 14, y2: cy + 14 }));
    o.items.forEach((it, i) => {
      if (!isFinite(it.value)) return;
      const sel = it.key === o.selected;
      const jit = ((i * 7919) % 17) / 17 - 0.5;
      const c = s('circle', { cx: x(it.value), cy: cy + jit * 16, r: sel ? 5.5 : 3, fill: sel ? '#3A5D77' : it.color || '#89979D', opacity: sel ? 1 : 0.7, stroke: sel ? '#FAF9F6' : 'none', class: 'dot' });
      EX.hover(c, `<b>${EX.esc(it.label)}</b><br>${f.n(it.value, 4)} ${o.unit || ''}${it.rank ? `<br>rank ${it.rank} of ${o.items.length}` : ''}`);
      if (it.key && o.onClick) c.addEventListener('click', () => o.onClick(it.key));
      svg.appendChild(c);
    });
    box.appendChild(svg);
    return svg;
  };

  // re-render on resize
  window.addEventListener('resize', EX.debounce(() => EX.$$('.chart').forEach((el) => el.isConnected && el._render && el._render()), 200));
})();
