/* Architecture diagrams: one horizontal SVG per model run (input -> embedding -> 12 blocks -> output head), with the run's output
   beside it as plain HTML. Heads and the FFN sit side by side in each block; every measured part is clickable. Geometry is schematic;
   counts, sites and routes are the real ones. Outputs are recorded results, never live inference.
   EEG models (CBraMod, LaBraM-Base): EEG -> patch embedding -> blocks 1-12 -> classifier. GPT-2 small: prompt tokens -> token +
   position embedding -> layers 0-11 (12 causal heads + MLP each) -> final LayerNorm -> LM head (as in the notebook). */
(function () {
  'use strict';
  const EX = window.EX, s = EX.s, h = EX.h;
  const A = (EX.arch = {});
  const W = 1392;
  const X = { in0: 4, in1: 90, emb0: 98, emb1: 188, x0: 196, b0: 206, b1: 1296, ln0: 1300, cls0: 1318, cls1: 1372 };
  const BW = (X.b1 - X.b0) / 12;
  const XL = { in0: 4, in1: 136, emb0: 144, emb1: 206, x0: 212, b0: 222, b1: 1290, ln0: 1295, cls0: 1316, cls1: 1372 };   // GPT-2
  const BWL = (XL.b1 - XL.b0) / 12;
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
    : model === 'gpt2' ? [['ALL-HEADS', 'all 144 heads', 'heads'], ['ALL-FFN', 'all 12 FFNs', 'ffn'], ['ALL-HEADS+ALL-FFN', 'heads + FFNs', 'all']]
      : [['ALL-HEADS', 'all 120 heads', 'heads'], ['ALL-FFN', 'all 12 FFNs', 'ffn'], ['ALL-HEADS-A', 'group A (60 heads)', 'A'], ['ALL-HEADS-B', 'group B (60 heads)', 'B'], ['ALL-HEADS+ALL-FFN', 'heads + FFNs', 'all']]);
  // GPT-2 small: layers and heads are numbered from 0, as in the notebook and the IOI literature (L5H5 = layer 5, head 5)
  A.gptHeads = (l) => EX.range(12).map((k) => `L${l}H${k}`);

  /** Drawing keys a target covers. */
  A.members = function (model, id) {
    const out = [];
    let m;
    if (model === 'gpt2') {
      if ((m = id.match(/^r(\d+)(\.pos\d+)?$/))) return [`RES${+m[1]}`];
      if ((m = id.match(/^(L\d+H\d+)\|/))) return [m[1]];
      if (/^L\d+H\d+$/.test(id)) return [id];
      if ((m = id.match(/^attn(\d+)$/))) return [...A.gptHeads(+m[1]), id];
      if (/^ffn\d+$/.test(id)) return [id];
      const H = EX.range(12).flatMap((l) => [...A.gptHeads(l), `attn${l}`]), F = EX.range(12).map((l) => `ffn${l}`);
      return id === 'ALL-HEADS' ? H : id === 'ALL-FFN' ? F : id === 'ALL-HEADS+ALL-FFN' ? [...H, ...F] : [];
    }
    const info = EX.T.info(model, id);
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
    if (model === 'gpt2') return info.layer ?? 0;
    const ls = [...info.heads.map((x) => +x.slice(1, 3)), ...info.ffn];
    return ls.length ? Math.min(...ls) : info.layer || 1;
  };
  /** First block recomputed after an intervention at this target (EEG blocks 1-12; GPT-2 layers 0-11). */
  A.sweepStart = function (model, id) {
    const info = EX.T.info(model, id), from = A.firstLayer(model, id);
    if (model !== 'gpt2') return Math.max(1, from + 1);
    return info.kind === 'residual' ? from : /^net_/.test(info.kind) ? 1 : from + 1;
  };

  // ---- shared scaffolding of a run: svg, clickable targets, and the handle every page uses ------------------------------------
  function scaffold(model, o) {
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
    return { G, labels, svg, nodes, reg, target };
  }
  const pctW = (v) => `${(100 * Math.max(0, Math.min(1, isFinite(v) ? v : 0))).toFixed(2)}%`;
  function attachCommon(handle, svg, nodes, model, o) {
    /** The run's output, as HTML beside the drawing: rows of bars (fractions 0..1), a tick at an earlier value, a dashed chance line. */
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
        const chance = isFinite(r.chance) ? h('b', { class: 'chance', style: { left: pctW(r.chance) }, title: 'chance' }) : null;
        el.appendChild(h('div', { class: 'out-row' + (r.strong ? ' strong' : '') }, h('span', { class: 'ol' }, r.label), h('span', { class: 'ob' }, bar, chance, tick),
          h('span', { class: 'ov' }, r.text !== undefined ? r.text : EX.f.pct(r.value, 0))));
        if (spec.animate && from !== r.value) requestAnimationFrame(() => requestAnimationFrame(() => (bar.style.width = pctW(r.value))));
      }
      if (spec.note) el.appendChild(h('div', { class: 'out-note', html: spec.note }));
    };
    handle.clearMarks = function () {
      EX.$$('.m-zero,.m-mean,.m-restore,.m-donor,.m-noise,.tint-corrupt,.tint-recompute,.tint-donor,.sel,.pop', svg).forEach((e) => e.classList.remove('m-zero', 'm-mean', 'm-restore', 'm-donor', 'm-noise', 'tint-corrupt', 'tint-recompute', 'tint-donor', 'sel', 'pop'));
      EX.$$('.glyph', svg).forEach((e) => e.remove());
    };
    handle.mark = function (id, cls, glyph) {
      const shapes = [];
      for (const key of A.members(model, id)) for (const el of nodes[key] || []) {
        const shape = el.tagName === 'g' ? el.querySelector('path.brk, rect:not(.brk-hit), circle') : el;     // never the invisible click area
        if (shape && shape.tagName !== 'text' && !shape.classList.contains('brk-hit')) shapes.push(shape);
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
  }
  function plus(g, x, y) {
    g.appendChild(s('circle', { cx: x, cy: y, r: 4.2, class: 'add' }));
    g.appendChild(s('path', { d: `M${x - 2.4},${y} h4.8 M${x},${y - 2.4} v4.8`, class: 'plus' }));
  }

  /** Draw one run. Returns a handle {svg, nodes, mark(), select(), sweep(), setOutput(), setInput(), paint()}. */
  A.row = function (model, o) {
    if (model === 'gpt2') return rowLM(o);
    const { G, labels, svg, nodes, reg, target } = scaffold(model, o);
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
      plus(g, add1, res);
      const fx = bx + 56, fw = 22;
      g.appendChild(s('path', { class: 'wire', d: `M${add1 + 4.5},${res} H${fx - 4} V${mid} H${fx}` }));
      const fr = s('rect', { x: fx, y: top, width: fw, height: bot - top, rx: 1.5, class: 'ffn' });
      target(fr, `${L}-FFN`, () => `Block ${l} · FFN (feed-forward network)`);
      g.appendChild(fr);
      if (labels) g.appendChild(s('text', { x: fx + fw / 2, y: top - 4, 'text-anchor': 'middle', class: 'lbl small', 'pointer-events': 'none' }, 'FFN'));
      const add2 = bx + 84;
      g.appendChild(s('path', { class: 'wire', d: `M${fx + fw},${mid} H${add2} V${res - 4.5}` }));
      plus(g, add2, res);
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
    svg.appendChild(s('path', { class: 'wire', d: `M${X.cls1},${mid} H${W - 2}` }));
    svg.appendChild(s('path', { d: `M${W - 8},${mid - 4} L${W - 1},${mid} L${W - 8},${mid + 4}`, class: 'wire' }));
    const handle = { svg, nodes, model, G, row: o.rowLabel };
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
    handle.setInput = handle.setEEG;
    return attachCommon(handle, svg, nodes, model, o);
  };

  /** GPT-2 small, as written out in the notebook: wte + wpe -> 12 x [x + attn(ln_1(x)); x + mlp(ln_2(x))] -> ln_f -> lm_head. */
  function rowLM(o) {
    const model = 'gpt2';
    const { G, labels, svg, nodes, reg, target } = scaffold(model, o);
    const res = G.res, mid = (G.colTop + G.colBot) / 2, top = G.colTop, bot = G.colBot;
    svg.appendChild(s('line', { class: 'wire res', x1: XL.x0, x2: XL.ln0, y1: res, y2: res }));
    // ---- input: the prompt's 14 tokens
    const g0 = s('g', {});
    if (labels) g0.appendChild(s('text', { x: XL.in0, y: G.top - 6, class: 'lbl-strong' }, 'Prompt'));
    g0.appendChild(s('rect', { x: XL.in0, y: top, width: XL.in1 - XL.in0, height: bot - top, class: 'box' }));
    const tokG = s('g', { class: 'tok-thumb' });
    g0.appendChild(tokG);
    EX.hover(g0, '<b>Prompt</b>: 14 GPT-2 tokens (every name, place and object is one token).<br>Base and source prompts differ only at position 9, the repeated name.');
    svg.appendChild(g0);
    svg.appendChild(s('line', { class: 'wire', x1: XL.in1, x2: XL.emb0, y1: mid, y2: mid }));
    // ---- token + position embedding = residual stream at depth 0
    const ge = s('g', {});
    if (labels) ge.appendChild(s('text', { x: XL.emb0, y: G.top - 6, class: 'lbl-strong' }, 'Embedding'));
    const ew = XL.emb1 - XL.emb0;
    ge.appendChild(s('rect', { x: XL.emb0, y: top, width: ew, height: (bot - top) * 0.46, class: 'box emb' }));
    ge.appendChild(s('rect', { x: XL.emb0, y: top + (bot - top) * 0.54, width: ew, height: (bot - top) * 0.46, class: 'box emb' }));
    if (!o.compact) {
      ge.appendChild(s('text', { x: XL.emb0 + 5, y: top + 16, class: 'lbl' }, 'token'));
      ge.appendChild(s('text', { x: XL.emb0 + 5, y: top + (bot - top) * 0.54 + 16, class: 'lbl' }, '+ position'));
    }
    EX.hover(ge, '<b>Token + position embedding</b><br>wte (50,257 × 768) + wpe (1,024 positions × 768): the residual stream at depth 0');
    svg.appendChild(ge);
    svg.appendChild(s('path', { class: 'wire', d: `M${XL.emb1},${mid} H${XL.x0 + 4} V${res - 5}` }));
    const r0 = s('circle', { cx: XL.x0 + 4, cy: res, r: 5, class: 'resnode' });
    target(r0, 'r0', () => 'Residual stream at the embedding (depth 0)');
    reg('RES0', r0);
    svg.appendChild(r0);
    // ---- 12 layers (0-11): 12 causal heads -> c_proj -> + ; MLP -> +
    for (let l = 0; l < 12; l++) {
      const bx = XL.b0 + l * BWL;
      const g = s('g', { class: 'block', 'data-layer': l });
      if (labels) g.appendChild(s('text', { x: bx + BWL / 2, y: G.top - 7, 'text-anchor': 'middle', class: 'lbl-ser' }, `${l}`));
      const hx = bx + 12, hw = 25, ch = (bot - top) / 12;
      // attention block (all 12 heads together, after c_proj): bracket and label
      const p = s('path', { class: 'brk', d: `M${hx - 3},${top + 1} H${hx - 6} V${bot - 1} H${hx - 3}` });
      const hit = s('rect', { x: bx + 1, y: top, width: hx - bx - 2, height: bot - top, class: 'brk-hit' });
      const grp = s('g', {}, hit, p);
      target(grp, `attn${l}`, () => `Layer ${l}: all 12 heads (the attention block, after c_proj)`);
      reg(`attn${l}`, p);
      g.appendChild(grp);
      if (labels) {
        const allLbl = s('text', { x: hx + hw / 2 + 3, y: top - 4, 'text-anchor': 'middle', class: 'lbl small' }, 'heads');
        target(allLbl, `attn${l}`, () => `Layer ${l}: all 12 heads (the attention block)`);
        g.appendChild(allLbl);
        // causal attention: a token attends only to itself and earlier tokens (lower-triangular mask)
        const tri = s('path', { d: `M${hx - 12},${top - 11} v7 h7 z`, class: 'causal' });
        EX.hover(tri, '<b>Causal attention</b><br>each token attends only to itself and earlier tokens (lower-triangular mask)');
        g.appendChild(tri);
      }
      g.appendChild(s('path', { class: 'wire', d: `M${bx + 3},${res} V${mid} H${hx - 8}` }));
      // pre-LayerNorm: ln_1 normalises the residual stream before the heads read it, ln_2 before the MLP (not intervened on)
      const lnGap = res - 4.2 - bot, lnH = Math.min(7, lnGap - 3);          // between the columns and the + circles
      const lnMark = (x, name, before) => {
        const m = s('rect', { x: x - 3, y: bot + (lnGap - lnH) / 2, width: 6, height: lnH, rx: 1, class: 'box ln' });
        EX.hover(m, `<b>${name}</b>: LayerNorm of the residual stream before ${before} (pre-LN)`);
        g.appendChild(m);
      };
      lnMark(bx + 3, 'ln_1', 'the attention heads');
      A.gptHeads(l).forEach((id, k) => {
        const r = s('rect', { x: hx, y: top + k * ch, width: hw, height: ch - 0.7, rx: 1, class: 'head G' });
        target(r, id, () => `Layer ${l} · head ${k} (${id})`);
        if (o.selectedHeads && o.selectedHeads.includes(id)) g.appendChild(s('circle', { cx: hx + hw + 3.2, cy: top + k * ch + ch / 2, r: 2, class: 'selmark' }));
        g.appendChild(r);
      });
      const px = hx + hw + 2;
      g.appendChild(s('rect', { x: px, y: top, width: 4, height: bot - top, class: 'proj' }));
      const add1 = bx + 49;
      g.appendChild(s('path', { class: 'wire', d: `M${px + 4},${mid} H${add1} V${res - 4.5}` }));
      plus(g, add1, res);
      const fx = bx + 55, fw = 21;
      g.appendChild(s('path', { class: 'wire', d: `M${add1 + 4.5},${res} H${fx - 4} V${mid} H${fx}` }));
      lnMark(fx - 4, 'ln_2', 'the MLP');
      const fr = s('rect', { x: fx, y: top, width: fw, height: bot - top, rx: 1.5, class: 'ffn' });
      target(fr, `ffn${l}`, () => `Layer ${l} · FFN (MLP: 768 → 3,072 → GELU → 768)`);
      g.appendChild(fr);
      if (labels) g.appendChild(s('text', { x: fx + fw / 2, y: top - 4, 'text-anchor': 'middle', class: 'lbl small', 'pointer-events': 'none' }, 'FFN'));
      const add2 = bx + 81;
      g.appendChild(s('path', { class: 'wire', d: `M${fx + fw},${mid} H${add2} V${res - 4.5}` }));
      plus(g, add2, res);
      const rn = s('circle', { cx: add2 + 4.5, cy: res, r: 3.6, class: 'resnode' });
      target(rn, `r${l + 1}`, () => `Residual stream after layer ${l} (depth ${l + 1})`);
      reg(`RES${l + 1}`, rn);
      g.appendChild(rn);
      EX.hover(g.querySelector('.proj'), '<b>c_proj</b><br>the 12 heads concatenated [14 × 768] → Linear 768 → 768 with bias');
      svg.appendChild(g);
    }
    // ---- final LayerNorm and the language-model head (tied to the token embedding)
    const lnG = s('g', {});
    lnG.appendChild(s('rect', { x: XL.ln0, y: res - 8, width: 14, height: 16, class: 'box' }));
    lnG.setAttribute('class', 'ln');
    EX.hover(lnG, '<b>ln_f</b>: final LayerNorm (each layer also normalises before attention, ln_1, and before the MLP, ln_2: the small marks on its wires)');
    svg.appendChild(lnG);
    svg.appendChild(s('path', { class: 'wire res', d: `M${XL.ln0 + 14},${res} H${XL.cls0 - 6} V${mid} H${XL.cls0}` }));
    const cg = s('g', {});
    if (labels) cg.appendChild(s('text', { x: (XL.cls0 + XL.cls1) / 2, y: G.top - 6, 'text-anchor': 'middle', class: 'lbl-strong' }, 'LM head'));
    cg.appendChild(s('rect', { x: XL.cls0, y: top, width: XL.cls1 - XL.cls0, height: bot - top, class: 'box' }));
    cg.appendChild(s('text', { x: (XL.cls0 + XL.cls1) / 2, y: mid - (o.compact ? 2 : 6), 'text-anchor': 'middle', class: 'lbl' }, 'last'));
    cg.appendChild(s('text', { x: (XL.cls0 + XL.cls1) / 2, y: mid + (o.compact ? 10 : 8), 'text-anchor': 'middle', class: 'lbl' }, 'token'));
    EX.hover(cg, '<b>LM head</b> (unembedding, tied to the token embedding)<br>50,257 next-token scores at the last position; the IOI metric reads two of them: the two names');
    svg.appendChild(cg);
    svg.appendChild(s('path', { class: 'wire', d: `M${XL.cls1},${mid} H${W - 2}` }));
    svg.appendChild(s('path', { d: `M${W - 8},${mid - 4} L${W - 1},${mid} L${W - 8},${mid + 4}`, class: 'wire' }));
    const handle = { svg, nodes, model, G, row: o.rowLabel };
    /** The prompt's tokens, wrapped inside the input box; the changed position (9) highlighted. */
    handle.setInput = function (inp) {
      EX.clear(tokG);
      if (!inp || !inp.tokens) return;
      // word-wrap the tokens inside the box, measuring each word as rendered (estimate if the drawing is not laid out yet)
      const fs = o.compact ? 10 : 11.5, lh = fs * 1.35, x0 = XL.in0 + 6, x1 = XL.in1 - 5, space = fs * 0.3;
      let x = x0, y = top + fs + (o.compact ? 3 : 7);
      inp.tokens.forEach((t, k) => {
        const text = t.trim(), el = s('text', { x: 0, y, class: 'tok' + (k === inp.changed ? ' changed' : ''), style: `font-size:${fs}px` }, text);
        tokG.appendChild(el);
        let w = 0;
        try { w = el.getComputedTextLength(); } catch (e) { w = 0; }
        if (!w) w = text.length * fs * 0.52;
        const gap = k && text !== ',' ? space : 0;
        if (x + gap + w > x1 && x > x0) { x = x0; y += lh; }
        else x += gap;
        el.setAttribute('x', x.toFixed(1)); el.setAttribute('y', y.toFixed(1));
        if (k === inp.changed) tokG.insertBefore(s('rect', { x: x - 2, y: y - fs + 1, width: w + 4, height: fs + 3, rx: 2, class: 'tok-changed' }), el);
        x += w;
      });
      if (inp.answer && y + lh < bot - 2) tokG.appendChild(s('text', { x: x0, y: y + lh, class: 'tok answer', style: `font-size:${fs}px` }, `→ ${inp.answer}`));
    };
    return attachCommon(handle, svg, nodes, model, o);
  }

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
    if (model === 'gpt2') { sw.heads = 'var(--a)'; sw.all = 'linear-gradient(90deg,var(--a) 50%,var(--ffn) 50%)'; }
    for (const [id, label, kind] of A.network(model)) {
      const ok = measured.has(id);
      if (!ok) continue;
      container.appendChild(h('button', { class: 'chip' + (id === selected ? ' on' : ''), 'data-target': id, onclick: () => onSelect(id) }, h('span', { class: 'sw', style: { background: sw[kind] } }), label));
    }
  };
})();
