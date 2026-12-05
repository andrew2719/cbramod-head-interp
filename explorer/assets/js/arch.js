/* Architecture diagrams: one horizontal SVG per model run (EEG -> embedding -> 12 blocks -> classifier), with the run's output
   beside it as plain HTML. Heads (with their group brackets) and the FFN sit side by side in each block; every measured part is
   clickable. Geometry is schematic; counts, sites and routes are the real ones. Outputs are recorded results, never live inference. */
(function () {
  'use strict';
  const EX = window.EX, s = EX.s, h = EX.h;
  const A = (EX.arch = {});
  const W = 1392;
  const X = { in0: 4, in1: 90, emb0: 98, emb1: 188, x0: 196, b0: 206, b1: 1296, ln0: 1300, cls0: 1318, cls1: 1372 };
  const BW = (X.b1 - X.b0) / 12;
  A.W = W; A.X = X;

  A.geometry = function (compact) {
    const top = compact ? 18 : 24, colTop = top + (compact ? 12 : 18), colBot = colTop + (compact ? 92 : 140), res = colBot + (compact ? 14 : 20);
    return { H: res + (compact ? 10 : 16), top, colTop, colBot, res, compact };
  };
  const layerId = (l) => `L${EX.pad(l)}`;
  A.headIds = function (model, l) {
    const L = layerId(l);
    return model === 'cbramod' ? ['S', 'T'].flatMap((b) => [1, 2, 3, 4].map((k) => `${L}-${b}-H${EX.pad(k)}`)) : EX.range(10).map((k) => `${L}-H${EX.pad(k + 1)}`);
  };
  A.halves = (model, l) => (model === 'cbramod' ? [[`${layerId(l)}-S-ALL`, 'S', 'spatial'], [`${layerId(l)}-T-ALL`, 'T', 'temporal']]
    : [[`${layerId(l)}-HEADS-A`, 'A', 'group A'], [`${layerId(l)}-HEADS-B`, 'B', 'group B']]);
  A.allHeads = (model, l) => `${layerId(l)}-${model === 'cbramod' ? 'ST-ALL' : 'HEADS'}`;
  A.block = (model, l) => `${A.allHeads(model, l)}+FFN`;
  A.network = (model) => (model === 'cbramod'
    ? [['ALL-HEADS', 'all 96 heads', 'heads'], ['ALL-FFN', 'all 12 FFNs', 'ffn'], ['ALL-S-HEADS', 'all 48 spatial heads', 'S'], ['ALL-T-HEADS', 'all 48 temporal heads', 'T'], ['ALL-HEADS+ALL-FFN', 'heads + FFNs', 'all']]
    : [['ALL-HEADS', 'all 120 heads', 'heads'], ['ALL-FFN', 'all 12 FFNs', 'ffn'], ['ALL-HEADS-A', 'group A (60 heads)', 'A'], ['ALL-HEADS-B', 'group B (60 heads)', 'B'], ['ALL-HEADS+ALL-FFN', 'heads + FFNs', 'all']]);

  /** Drawing keys a target covers. */
  A.members = function (model, id) {
    const out = [];
    const info = EX.T.info(model, id);
    let m;
    if (id === 'EMB') return ['EMB'];
    if ((m = id.match(/^L(\d\d)-STATE$/))) return [`RES${+m[1]}`];
    if ((m = id.match(/^D(\d\d)-/))) return [`RES${+m[1]}`];
    if (info.kind === 'selected_head') return [info.head];
    for (const hd of info.heads) out.push(hd);
    for (const l of info.ffn) out.push(`L${EX.pad(l)}-FFN`);
    if (info.kind === 'half' || info.kind === 'heads') out.push(id);
    if (info.kind === 'block') out.push(id, A.allHeads(model, info.layer));
    if (/^net_/.test(info.kind)) {
      for (let l = 1; l <= 12; l++) {
        if (info.kind === 'net_half') out.push(A.halves(model, l)[/(-S-|-A$)/.test(id) ? 0 : 1][0]);
        if (info.kind === 'net_heads' || info.kind === 'net_all') out.push(A.allHeads(model, l));
      }
    }
    return out;
  };
  /** First block a target touches (for the downstream sweep). */
  A.firstLayer = function (model, id) {
    const info = EX.T.info(model, id);
    if (id === 'EMB') return 0;
    if (info.kind === 'residual') return info.depth;
    if (info.kind === 'control_state') return info.layer;
    const ls = [...info.heads.map((x) => +x.slice(1, 3)), ...info.ffn];
    return ls.length ? Math.min(...ls) : info.layer || 1;
  };

  /** Draw one run. Returns a handle {svg, nodes, mark(), select(), sweep(), setOutput(), setEEG(), paint()}. */
  A.row = function (model, o) {
    const G = A.geometry(o.compact);
    const labels = o.labels !== false;
    const svg = s('svg', { viewBox: `0 0 ${W} ${G.H}`, class: 'arch', role: 'group', 'aria-label': `${EX.MODELS[model]} architecture${o.rowLabel ? ', ' + o.rowLabel : ''}` });
    const defs = s('defs', {});
    const hm = s('pattern', { id: 'hatch-mean', width: 4, height: 4, patternUnits: 'userSpaceOnUse' });
    hm.appendChild(s('rect', { width: 4, height: 4, fill: '#D7C6AA' })); hm.appendChild(s('line', { x1: 0, y1: 2, x2: 4, y2: 2, stroke: '#9C8865', 'stroke-width': 0.9 }));
    const nz = s('pattern', { id: 'noise', width: 6, height: 6, patternUnits: 'userSpaceOnUse' });
    nz.appendChild(s('rect', { width: 6, height: 6, fill: '#EEDCD5' }));
    [[1, 1], [4, 2], [2, 4.5], [5, 5]].forEach(([a, b]) => nz.appendChild(s('circle', { cx: a, cy: b, r: 0.8, fill: '#9C5A45' })));
    defs.appendChild(hm); defs.appendChild(nz); svg.appendChild(defs);
    const nodes = {};
    const reg = (key, el) => { (nodes[key] = nodes[key] || []).push(el); return el; };
    const measured = o.measured || new Map();
    const extraTip = o.tip || (() => '');
    const target = (el, id, tip) => {
      reg(id, el);
      const ok = measured.has(id) && o.selectable !== false;
      el.classList.add('t');
      if (!ok) el.classList.add(o.selectable === false ? 'ro' : 'disabled');
      el.setAttribute('data-target', id);
      if (ok) { el.setAttribute('tabindex', '0'); el.setAttribute('role', 'button'); el.setAttribute('aria-label', EX.T.info(model, id).label); }
      EX.hover(el, () => `<b>${tip()}</b>` + (ok ? extraTip(id) : o.selectable === false ? '' : `<br><span class="tt-k">${o.unmeasuredText || 'not measured with this method'}</span>`));
      const go = (e) => { if (ok && o.onSelect) { e.stopPropagation(); EX.tip.hide(); o.onSelect(id); } };
      el.addEventListener('click', go);
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(e); } });
      return el;
    };
    const res = G.res, mid = (G.colTop + G.colBot) / 2;
    svg.appendChild(s('line', { class: 'wire res', x1: X.x0, x2: X.ln0 + 14, y1: res, y2: res }));
    // ---- input
    const g0 = s('g', {});
    if (labels) g0.appendChild(s('text', { x: X.in0, y: G.top - 6, class: 'lbl-strong' }, 'EEG'));
    g0.appendChild(s('rect', { x: X.in0, y: G.colTop, width: X.in1 - X.in0, height: G.colBot - G.colTop, class: 'box' }));
    const eegG = s('g', { class: 'eeg-thumb' });
    g0.appendChild(eegG);
    EX.hover(g0, '<b>EEG input</b><br>64 electrodes × 4 seconds (200 samples per second)');
    svg.appendChild(g0);
    svg.appendChild(s('line', { class: 'wire', x1: X.in1, x2: X.emb0, y1: mid, y2: mid }));
    // ---- embedding (the noise site of causal tracing)
    const ge = s('g', {});
    if (labels) ge.appendChild(s('text', { x: X.emb0, y: G.top - 6, class: 'lbl-strong' }, 'Embedding'));
    const eh = G.colBot - G.colTop, ew = X.emb1 - X.emb0 - 16;
    ge.appendChild(s('rect', { x: X.emb0, y: G.colTop, width: ew, height: eh, class: 'box emb' }));
    const embLines = model === 'cbramod' ? ['1-s patches', 'CNN +', 'spectrum'] : ['1-s patches', 'temporal', 'conv'];
    if (!o.compact) embLines.forEach((t, k) => ge.appendChild(s('text', { x: X.emb0 + 6, y: G.colTop + 18 + k * 15, class: 'lbl' }, t)));
    EX.hover(ge, `<b>${model === 'cbramod' ? 'Patch embedding' : 'Embedding'}</b><br>turns each 1-second patch of each electrode into a token (vector of 200 numbers)`);
    svg.appendChild(ge);
    const eNodeX = X.emb1 - 8, eNodeY = mid;
    svg.appendChild(s('line', { class: 'wire', x1: X.emb0 + ew, x2: eNodeX, y1: eNodeY, y2: eNodeY }));
    const eNode = s('circle', { cx: eNodeX, cy: eNodeY, r: 6, class: 'resnode' });
    target(eNode, 'EMB', () => 'Embedding output (the tokens entering block 1)');
    svg.appendChild(eNode);
    svg.appendChild(s('line', { class: 'wire', x1: eNodeX, x2: eNodeX, y1: eNodeY + 6, y2: res }));
    const r0 = s('circle', { cx: X.x0 + 4, cy: res, r: 5, class: 'resnode' });
    target(r0, 'D00-FULL', () => 'Signal entering block 1');
    reg('RES0', r0);
    svg.appendChild(r0);
    // ---- blocks
    for (let l = 1; l <= 12; l++) {
      const bx = X.b0 + (l - 1) * BW, L = layerId(l);
      const g = s('g', { class: 'block', 'data-layer': l });
      const hd = s('g', { class: 'lh' });
      hd.appendChild(s('rect', { x: bx + 4, y: 0, width: BW - 8, height: G.top - 1, fill: 'transparent' }));
      if (labels) hd.appendChild(s('text', { x: bx + BW / 2, y: G.top - 7, 'text-anchor': 'middle', class: 'lbl-ser' }, `${l}`));
      target(hd, A.block(model, l), () => `Block ${l}: all heads + the FFN`);
      g.appendChild(hd);
      const hx = bx + 15, hw = 24, n = model === 'cbramod' ? 8 : 10, gap = 4;
      const top = G.colTop, bot = G.colBot;
      const ch = (bot - top - gap) / n;
      if (labels) {
        const allLbl = s('text', { x: hx + hw / 2, y: top - 4, 'text-anchor': 'middle', class: 'lbl small' }, 'heads');
        target(allLbl, A.allHeads(model, l), () => `Block ${l}: all ${n} attention heads`);
        g.appendChild(allLbl);
      } else reg(A.allHeads(model, l), s('g', {}));
      g.appendChild(s('path', { class: 'wire', d: `M${bx + 3},${res} V${mid} H${hx - 8}` }));
      A.headIds(model, l).forEach((id, k) => {
        const half = k < n / 2 ? 0 : 1;
        const y = top + k * ch + (half ? gap : 0);
        const cls = model === 'cbramod' ? (half ? 'T' : 'S') : half ? 'B' : 'A';
        const r = s('rect', { x: hx, y, width: hw, height: ch - 0.8, rx: 1.2, class: `head ${cls}` });
        const name = model === 'cbramod' ? `${half ? 'temporal' : 'spatial'} head ${(k % 4) + 1}` : `head ${k + 1}`;
        target(r, id, () => `Block ${l} · ${name}`);
        if (o.selectedHeads && o.selectedHeads.includes(id)) g.appendChild(s('circle', { cx: hx + hw + 3.2, cy: y + ch / 2, r: 2, class: 'selmark' }));
        g.appendChild(r);
      });
      A.halves(model, l).forEach(([id, letter, name], half) => {
        const y0 = top + (half ? (n / 2) * ch + gap : 0), y1 = y0 + (n / 2) * ch - 0.8;
        const p = s('path', { class: 'brk', d: `M${hx - 3},${y0 + 1} H${hx - 6} V${y1 - 1} H${hx - 3}` });
        const hit = s('rect', { x: bx + 1, y: y0, width: hx - bx - 2, height: y1 - y0, class: 'brk-hit' });
        const lab = s('text', { x: hx - 9, y: (y0 + y1) / 2 + 3.5, 'text-anchor': 'end', class: 'brk-lbl' }, letter);
        const grp = s('g', {}, hit, p, lab);
        const desc = model === 'cbramod' ? `Block ${l}: the 4 ${name} heads` : `Block ${l}: ${name} (heads ${half ? '6–10' : '1–5'})`;
        target(grp, id, () => desc);
        reg(id, p);
        g.appendChild(grp);
      });
      const px = hx + hw + 2;
      g.appendChild(s('rect', { x: px, y: top, width: 4, height: bot - top, class: 'proj' }));
      const add1 = bx + 50;
      g.appendChild(s('path', { class: 'wire', d: `M${px + 4},${mid} H${add1} V${res - 4.5}` }));
      g.appendChild(s('circle', { cx: add1, cy: res, r: 4.2, class: 'add' }));
      g.appendChild(s('path', { d: `M${add1 - 2.4},${res} h4.8 M${add1},${res - 2.4} v4.8`, class: 'plus' }));
      const fx = bx + 56, fw = 22;
      g.appendChild(s('path', { class: 'wire', d: `M${add1 + 4.5},${res} H${fx - 4} V${mid} H${fx}` }));
      const fr = s('rect', { x: fx, y: top, width: fw, height: bot - top, rx: 1.5, class: 'ffn' });
      target(fr, `${L}-FFN`, () => `Block ${l} · FFN (feed-forward network)`);
      g.appendChild(fr);
      if (labels) g.appendChild(s('text', { x: fx + fw / 2, y: top - 4, 'text-anchor': 'middle', class: 'lbl small', 'pointer-events': 'none' }, 'FFN'));
      const add2 = bx + 84;
      g.appendChild(s('path', { class: 'wire', d: `M${fx + fw},${mid} H${add2} V${res - 4.5}` }));
      g.appendChild(s('circle', { cx: add2, cy: res, r: 4.2, class: 'add' }));
      g.appendChild(s('path', { d: `M${add2 - 2.4},${res} h4.8 M${add2},${res - 2.4} v4.8`, class: 'plus' }));
      const rn = s('circle', { cx: add2 + 5.5, cy: res, r: 3.6, class: 'resnode' });
      const sid = o.stateTargets === 'controls' ? `${L}-STATE` : `D${EX.pad(l)}-FULL`;
      target(rn, sid, () => `Signal after block ${l}`);
      reg(`RES${l}`, rn);
      g.appendChild(rn);
      svg.appendChild(g);
    }
    if (model === 'labram') svg.appendChild(s('rect', { x: X.ln0, y: res - 8, width: 12, height: 16, class: 'box' }));
    svg.appendChild(s('path', { class: 'wire res', d: `M${X.ln0 + 12},${res} H${X.cls0 - 6} V${mid} H${X.cls0}` }));
    const cg = s('g', {});
    if (labels) cg.appendChild(s('text', { x: (X.cls0 + X.cls1) / 2, y: G.top - 6, 'text-anchor': 'middle', class: 'lbl-strong' }, 'Classifier'));
    cg.appendChild(s('rect', { x: X.cls0, y: G.colTop, width: X.cls1 - X.cls0, height: G.colBot - G.colTop, class: 'box' }));
    cg.appendChild(s('text', { x: (X.cls0 + X.cls1) / 2, y: mid + 4, 'text-anchor': 'middle', class: 'lbl' }, '→ 4'));
    EX.hover(cg, '<b>Classifier</b> (the same design in both models)<br>all tokens → 4 class scores: left fist, right fist, both fists, both feet');
    svg.appendChild(cg);
    svg.appendChild(s('path', { class: 'wire', d: `M${X.cls1},${mid} H${W - 2}`, 'marker-end': '' }));
    svg.appendChild(s('path', { d: `M${W - 8},${mid - 4} L${W - 1},${mid} L${W - 8},${mid + 4}`, class: 'wire' }));
    const handle = { svg, nodes, model, G, row: o.rowLabel };

    /** The run's output, as HTML beside the drawing: rows of bars (fractions 0..1), a tick at an earlier value, animation. */
    const pctW = (v) => `${(100 * Math.max(0, Math.min(1, isFinite(v) ? v : 0))).toFixed(2)}%`;
    handle.setOutput = function (spec) {
      const el = o.outEl;
      if (!el) return;
      EX.clear(el);
      if (!spec || !spec.rows) return;
      if (spec.title) el.appendChild(h('div', { class: 'out-title' }, spec.title));
      for (const r of spec.rows) {
        const from = spec.animate && isFinite(r.from) ? r.from : r.value;
        const bar = h('i', { style: { width: pctW(from), background: r.color || '#34434B' } });
        const tick = isFinite(r.ghost) ? h('b', { class: 'tick', style: { left: pctW(r.ghost) }, title: 'before' }) : null;
        el.appendChild(h('div', { class: 'out-row' + (r.strong ? ' strong' : '') }, h('span', { class: 'ol' }, r.label), h('span', { class: 'ob' }, bar, tick),
          h('span', { class: 'ov' }, r.text !== undefined ? r.text : EX.f.pct(r.value, 0))));
        if (spec.animate && from !== r.value) requestAnimationFrame(() => requestAnimationFrame(() => (bar.style.width = pctW(r.value))));
      }
      if (spec.note) el.appendChild(h('div', { class: 'out-note', html: spec.note }));
    };
    handle.setEEG = function (data) {
      EX.clear(eegG);
      const lanes = [8, 10, 12, 24, 26, 40, 42, 44];
      const x0 = X.in0 + 3, x1 = X.in1 - 3, y0 = G.colTop + 6, y1 = G.colBot - 6, lane = (y1 - y0) / lanes.length;
      if (!data) {
        lanes.forEach((c, i) => {
          let d = '';
          for (let k = 0; k <= 40; k++) d += (k ? 'L' : 'M') + (x0 + (k * (x1 - x0)) / 40).toFixed(1) + ',' + (y0 + (i + 0.5) * lane + Math.sin(k * 1.7 + i) * lane * 0.22).toFixed(1);
          eegG.appendChild(s('path', { d, fill: 'none', stroke: '#B5BEC2', 'stroke-width': 0.8 }));
        });
        eegG.appendChild(s('rect', { x: X.in0 + 8, y: (y0 + y1) / 2 - 8, width: X.in1 - X.in0 - 16, height: 15, rx: 2, fill: '#F4F2ED', opacity: 0.92 }));
        eegG.appendChild(s('text', { x: (X.in0 + X.in1) / 2, y: (y0 + y1) / 2 + 3.5, 'text-anchor': 'middle', class: 'lbl small' }, 'illustration'));
        return;
      }
      let amp = 0;
      lanes.forEach((c) => { for (let t = 0; t < 800; t += 2) amp = Math.max(amp, Math.abs(data[c * 800 + t])); });
      lanes.forEach((c, i) => {
        let d = '';
        for (let t = 0; t < 800; t += 2) d += (t ? 'L' : 'M') + (x0 + (t / 799) * (x1 - x0)).toFixed(1) + ',' + (y0 + (i + 0.5) * lane - (data[c * 800 + t] / (amp || 1)) * lane * 0.48).toFixed(1);
        eegG.appendChild(s('path', { d, fill: 'none', stroke: o.eegColor || '#34434B', 'stroke-width': 0.7 }));
      });
    };
    handle.clearMarks = function () {
      EX.$$('.m-zero,.m-mean,.m-restore,.m-donor,.m-noise,.tint-corrupt,.tint-recompute,.tint-donor,.sel,.pop', svg).forEach((e) => e.classList.remove('m-zero', 'm-mean', 'm-restore', 'm-donor', 'm-noise', 'tint-corrupt', 'tint-recompute', 'tint-donor', 'sel', 'pop'));
      EX.$$('.glyph', svg).forEach((e) => e.remove());
    };
    handle.mark = function (id, cls, glyph) {
      const shapes = [];
      for (const key of A.members(model, id)) for (const el of nodes[key] || []) {
        const shape = el.tagName === 'g' ? el.querySelector('path,rect,circle') : el;
        if (shape && shape.tagName !== 'text') shapes.push(shape);
      }
      const boxes = shapes.filter((x) => x.tagName === 'rect' && (x.classList.contains('ffn') || x.classList.contains('head')));
      shapes.forEach((shape) => shape.classList.add(cls, 'pop'));
      if (glyph && boxes.length <= 12) for (const shape of boxes) {             // a glyph per part, unless that would clutter
        const bb = shape.getBBox();
        if (bb.height >= 9) svg.appendChild(s('text', { x: bb.x + bb.width / 2, y: bb.y + bb.height / 2 + 4, 'text-anchor': 'middle', class: 'glyph' }, glyph));
      }
    };
    handle.select = function (id) {
      EX.$$('.sel', svg).forEach((e) => e.classList.remove('sel'));
      if (!id) return;
      for (const key of A.members(model, id)) for (const el of nodes[key] || []) {
        const shape = el.tagName === 'g' ? (el.querySelector('path.brk') || el.querySelector('text')) : el;
        if (shape) shape.classList.add('sel');
      }
    };
    /** Tint every block from `fromLayer` on, block by block (a wave through the rest of the network). */
    handle.sweep = function (fromLayer, cls, stagger = 0) {
      const blocks = EX.$$('.block', svg).filter((b) => +b.dataset.layer >= fromLayer);
      if (!stagger) { blocks.forEach((b) => EX.$$('.head,.ffn', b).forEach((e) => e.classList.add(cls))); return Promise.resolve(); }
      return new Promise((resolve) => {
        blocks.forEach((b, k) => setTimeout(() => { EX.$$('.head,.ffn', b).forEach((e) => e.classList.add(cls)); if (k === blocks.length - 1) resolve(); }, k * stagger));
        if (!blocks.length) resolve();
      });
    };
    handle.downstream = (fromLayer, cls) => handle.sweep(fromLayer, cls, 0);
    /** Effect map: fill parts by a value (Map id -> colour). */
    handle.paint = function (colors) {
      EX.$$('[data-paint]', svg).forEach((e) => { e.style.removeProperty('fill'); e.removeAttribute('data-paint'); });
      if (!colors) return;
      // 'important' so the map also shows through the noise tint of a corrupted run
      for (const [id, col] of colors) for (const el of nodes[id] || []) if (el.tagName === 'rect' || el.tagName === 'circle') { el.style.setProperty('fill', col, 'important'); el.setAttribute('data-paint', '1'); }
    };
    handle.center = function (id) {
      const key = A.members(model, id)[0];
      const el = key && nodes[key] && nodes[key][0];
      if (!el) return null;
      const bb = (el.tagName === 'g' ? el.querySelector('path,rect,circle,text') : el).getBBox();
      return { x: bb.x + bb.width / 2, y: bb.y + bb.height / 2 };
    };
    if (o.selected) handle.select(o.selected);
    return handle;
  };

  /** A stack of aligned runs of the same model with an overlay for transfers between runs. */
  A.stack = function (container, model, rows, o) {
    EX.clear(container);
    const solo = rows.length === 1 && rows[0].solo;
    const wrap = h('div', { class: 'arch-rows' + (solo ? ' solo' : '') });
    container.appendChild(wrap);
    const handles = rows.map((r, k) => {
      const line = h('div', { class: 'arch-row' + (r.cls ? ' ' + r.cls : '') }, solo ? null : h('div', { class: 'row-label', html: r.labelHTML || `<b>${EX.esc(r.label)}</b>` }));
      const outEl = h('div', { class: 'outcell' });
      const hd = A.row(model, Object.assign({}, o, r, { rowLabel: r.label, labels: k === 0, outEl }));
      line.appendChild(h('div', { class: 'svgcell' }, hd.svg));
      line.appendChild(outEl);
      wrap.appendChild(line);
      hd.line = line;
      return hd;
    });
    const overlay = s('svg', { class: 'arch-overlay' });
    wrap.appendChild(overlay);
    return {
      handles, overlay, wrap, model,
      /** Centre of a target in run r, in overlay (CSS pixel) coordinates. */
      point(r, id) {
        const hd = handles[r], c = hd.center(id);
        if (!c) return null;
        const svgR = hd.svg.getBoundingClientRect(), wr = wrap.getBoundingClientRect();
        return { x: svgR.left - wr.left + (c.x / W) * svgR.width, y: svgR.top - wr.top + (c.y / hd.G.H) * svgR.height };
      },
    };
  };

  /** Animated packet moving between two runs (tracing: clean -> restored; patching: source -> base). */
  A.transfer = function (overlay, a, b, o = {}) {
    EX.clear(overlay);
    if (!a || !b) return Promise.resolve();
    const color = o.color || '#3A5D77';
    const d = s('defs', {});
    const m = s('marker', { id: 'mk-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto' });
    m.appendChild(s('path', { d: 'M0,0 L8,4 L0,8 z', fill: color }));
    d.appendChild(m); overlay.appendChild(d);
    const bend = Math.max(40, Math.abs(b.y - a.y) * 0.25);
    overlay.appendChild(s('path', { d: `M${a.x},${a.y} C ${a.x + bend},${a.y + (b.y - a.y) * 0.35} ${b.x + bend},${b.y - (b.y - a.y) * 0.35} ${b.x},${b.y}`, fill: 'none', stroke: color, 'stroke-width': 2,
      'stroke-dasharray': '6 4', 'marker-end': 'url(#mk-arrow)', class: 'xfer' }));
    if (o.label) {
      const right = Math.max(a.x, b.x) + bend * 0.75 + 6, room = (overlay.parentNode ? overlay.parentNode.clientWidth : 2000) - 290;   // keep clear of the output column
      overlay.appendChild(right + 70 < room ? s('text', { x: right, y: (a.y + b.y) / 2 + 4, class: 'xfer-lbl', fill: color }, o.label)
        : s('text', { x: Math.min(a.x, b.x) - 10, y: (a.y + b.y) / 2 + 4, 'text-anchor': 'end', class: 'xfer-lbl', fill: color }, o.label));
    }
    const pk = s('rect', { x: -9, y: -6, width: 18, height: 12, rx: 2.5, fill: o.fill || '#A6B9A1', stroke: color, 'stroke-width': 1.4 });
    const g = s('g', { style: `transform: translate(${a.x}px, ${a.y}px); transition: ${o.instant ? 'none' : 'transform 900ms cubic-bezier(.3,.1,.2,1)'}` }, pk);
    overlay.appendChild(g);
    return new Promise((resolve) => {
      if (o.instant) { g.style.transform = `translate(${b.x}px, ${b.y}px)`; resolve(); return; }
      requestAnimationFrame(() => requestAnimationFrame(() => { g.style.transform = `translate(${b.x}px, ${b.y}px)`; }));
      setTimeout(resolve, 920);
    });
  };

  /** Quick picks for the network-wide targets. */
  A.networkChips = function (container, model, measured, selected, onSelect) {
    EX.clear(container);
    const sw = { S: 'var(--a)', T: 'var(--b)', A: 'var(--a)', B: 'var(--b)', heads: 'linear-gradient(90deg,var(--a) 50%,var(--b) 50%)', ffn: 'var(--ffn)', all: 'linear-gradient(90deg,var(--a) 33%,var(--b) 33% 66%,var(--ffn) 66%)' };
    for (const [id, label, kind] of A.network(model)) {
      const ok = measured.has(id);
      if (!ok) continue;
      container.appendChild(h('button', { class: 'chip' + (id === selected ? ' on' : ''), 'data-target': id, onclick: () => onSelect(id) }, h('span', { class: 'sw', style: { background: sw[kind] } }), label));
    }
  };
})();
