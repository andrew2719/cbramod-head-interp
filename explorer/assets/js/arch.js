/* Architecture diagrams. One SVG holds every aligned run of an experiment (one row for ablation, clean / corrupted / restored for
   causal tracing, source / base for activation patching): EEG -> input encoder (drawn as its real branches) -> 12 layers, each with
   its attention heads and its FFN side by side -> classifier, with the run's recorded output at the right.
   Selected components are terracotta, the rest are muted; the whole architecture stays visible. Geometry is schematic; counts,
   groups, intervention sites and corruption sites are the real ones. Also: the component selector (9 kinds -> target IDs). */
(function () {
  'use strict';
  const EX = window.EX, s = EX.s, h = EX.h;
  const A = (EX.arch = {});
  const G = (A.G = { W: 1360, in0: 8, in1: 60, enc0: 72, enc1: 262, b0: 284, lw: 72, out0: 1208, out1: 1354 });
  G.b1 = G.b0 + 12 * G.lw;
  G.cls0 = G.b1 + 6; G.cls1 = G.cls0 + 42;
  const pad = EX.pad, L = (l) => `L${pad(l)}`;
  const lx = (l) => G.b0 + (l - 1) * G.lw;              // left edge of layer l
  const HX = 6, HW = 30, FX = 42, FW = 18;               // heads column and FFN inside a layer
  A.nodeX = (d) => G.b0 + d * G.lw - 6;                  // residual depth d (0 = input of layer 1, d = output of layer d)

  // ---- components ----------------------------------------------------------------------------------------------------------
  A.headKeys = (model, l) => (model === 'cbramod' ? ['S', 'T'].flatMap((b) => [1, 2, 3, 4].map((k) => `${L(l)}-${b}-H${pad(k)}`)) : EX.range(10).map((k) => `${L(l)}-H${pad(k + 1)}`));
  A.groupOf = (model, key) => (model === 'cbramod' ? (/-S-/.test(key) ? 1 : 2) : (+key.slice(-2) <= 5 ? 1 : 2));
  A.groupNames = (model) => (model === 'cbramod' ? { 1: 'spatial', 2: 'temporal', s1: 'S', s2: 'T' } : { 1: 'group A', 2: 'group B', s1: 'A', s2: 'B' });
  /** Drawing keys covered by a target: head IDs and Lxx-FFN; residual / control targets -> 'RES<d>' / 'EMB'. */
  A.members = function (model, id) {
    const out = new Set();
    let m;
    if (!id) return out;
    if (id === 'EMB') return new Set(['EMB']);
    if ((m = id.match(/^L(\d\d)-STATE$/))) return new Set([`RES${+m[1]}`]);
    if ((m = id.match(/^D(\d\d)-/))) return new Set([`RES${+m[1]}`]);
    const info = EX.T.info(model, id);
    if (info.kind === 'selected_head') return new Set([info.head]);
    info.heads.forEach((x) => out.add(x));
    info.ffn.forEach((l) => out.add(`${L(l)}-FFN`));
    return out;
  };

  // ---- component selector: 9 kinds -------------------------------------------------------------------------------------
  const KINDS = ['head', 'layer_group', 'layer_heads', 'layer_ffn', 'layer_block', 'net_group', 'net_heads', 'net_ffn', 'net_all'];
  A.kinds = (model) => {
    const g = model === 'cbramod' ? 'spatial / temporal heads' : 'head group A / B';
    return [
      { k: 'head', label: 'Single head', layer: true, head: true },
      { k: 'layer_group', label: `Layer-wise ${g}`, layer: true, group: true },
      { k: 'layer_heads', label: 'Layer-wise all heads', layer: true },
      { k: 'layer_ffn', label: 'Layer-wise FFN', layer: true },
      { k: 'layer_block', label: 'Layer-wise heads + FFN', layer: true },
      { k: 'net_group', label: `Network-wide ${g}`, group: true },
      { k: 'net_heads', label: 'Network-wide all heads' },
      { k: 'net_ffn', label: 'Network-wide all FFNs' },
      { k: 'net_all', label: 'Network-wide heads + FFNs' },
    ];
  };
  /** Head choices of one layer: CBraMod S1-S4, T1-T4; LaBraM H1-H10 (A = 1-5, B = 6-10). */
  A.headChoices = (model) => (model === 'cbramod' ? ['S', 'T'].flatMap((b) => [1, 2, 3, 4].map((k) => ({ value: `${b}-H${pad(k)}`, label: `${b === 'S' ? 'spatial' : 'temporal'} head ${k}` })))
    : EX.range(10).map((k) => ({ value: `H${pad(k + 1)}`, label: `head ${k + 1} (group ${k < 5 ? 'A' : 'B'})` })));
  A.groupChoices = (model) => (model === 'cbramod' ? [{ value: 'S', label: 'spatial' }, { value: 'T', label: 'temporal' }] : [{ value: 'A', label: 'group A (heads 1–5)' }, { value: 'B', label: 'group B (heads 6–10)' }]);
  A.toTarget = function (model, st) {
    const l = L(st.layer || 1), cb = model === 'cbramod';
    const grp = st.group || (cb ? 'S' : 'A');
    switch (st.kind) {
      case 'head': return `${l}-${st.head || (cb ? 'S-H01' : 'H01')}`;
      case 'layer_group': return cb ? `${l}-${grp}-ALL` : `${l}-HEADS-${grp}`;
      case 'layer_heads': return cb ? `${l}-ST-ALL` : `${l}-HEADS`;
      case 'layer_ffn': return `${l}-FFN`;
      case 'layer_block': return cb ? `${l}-ST-ALL+FFN` : `${l}-HEADS+FFN`;
      case 'net_group': return cb ? `ALL-${grp}-HEADS` : `ALL-HEADS-${grp}`;
      case 'net_heads': return 'ALL-HEADS';
      case 'net_ffn': return 'ALL-FFN';
      case 'net_all': return 'ALL-HEADS+ALL-FFN';
    }
    return 'ALL-HEADS';
  };
  A.fromTarget = function (model, id) {
    let m;
    const cb = model === 'cbramod';
    if (cb) {
      if ((m = id.match(/^L(\d\d)-([ST]-H\d\d)$/))) return { kind: 'head', layer: +m[1], head: m[2], group: m[2][0] };
      if ((m = id.match(/^L(\d\d)-([ST])-ALL$/))) return { kind: 'layer_group', layer: +m[1], group: m[2] };
      if ((m = id.match(/^L(\d\d)-ST-ALL$/))) return { kind: 'layer_heads', layer: +m[1] };
      if ((m = id.match(/^L(\d\d)-ST-ALL\+FFN$/))) return { kind: 'layer_block', layer: +m[1] };
      if ((m = id.match(/^ALL-([ST])-HEADS$/))) return { kind: 'net_group', group: m[1] };
    } else {
      if ((m = id.match(/^L(\d\d)-(H\d\d)$/))) return { kind: 'head', layer: +m[1], head: m[2], group: +m[2].slice(1) <= 5 ? 'A' : 'B' };
      if ((m = id.match(/^L(\d\d)-HEADS-([AB])$/))) return { kind: 'layer_group', layer: +m[1], group: m[2] };
      if ((m = id.match(/^L(\d\d)-HEADS$/))) return { kind: 'layer_heads', layer: +m[1] };
      if ((m = id.match(/^L(\d\d)-HEADS\+FFN$/))) return { kind: 'layer_block', layer: +m[1] };
      if ((m = id.match(/^ALL-HEADS-([AB])$/))) return { kind: 'net_group', group: m[1] };
    }
    if ((m = id.match(/^L(\d\d)-FFN$/))) return { kind: 'layer_ffn', layer: +m[1] };
    if (id === 'ALL-HEADS') return { kind: 'net_heads' };
    if (id === 'ALL-FFN') return { kind: 'net_ffn' };
    if (id === 'ALL-HEADS+ALL-FFN') return { kind: 'net_all' };
    return null;
  };
  /** Every target the selector can produce (for the verification). */
  A.allSelectorTargets = function (model) {
    const out = new Set();
    for (const k of KINDS) {
      const layers = /^layer|^head/.test(k) ? EX.range(12).map((x) => x + 1) : [1];
      for (const layer of layers) {
        if (k === 'head') A.headChoices(model).forEach((c) => out.add(A.toTarget(model, { kind: k, layer, head: c.value })));
        else if (/group/.test(k)) A.groupChoices(model).forEach((c) => out.add(A.toTarget(model, { kind: k, layer, group: c.value })));
        else out.add(A.toTarget(model, { kind: k, layer }));
      }
    }
    return out;
  };

  // ---- drawing helpers -----------------------------------------------------------------------------------------------------
  function defs(svg) {
    const d = s('defs', {});
    const sp = s('pattern', { id: 'arch-speckle', width: 5, height: 5, patternUnits: 'userSpaceOnUse' });
    sp.appendChild(s('rect', { width: 5, height: 5, fill: '#F1E1DA' }));
    [[1, 1, 0.75], [3.6, 2.2, 0.6], [2, 4, 0.7]].forEach(([x, y, r]) => sp.appendChild(s('circle', { cx: x, cy: y, r, fill: '#B0705C' })));
    const mk = s('marker', { id: 'arch-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' });
    mk.appendChild(s('path', { d: 'M0,0 L8,4 L0,8 z', fill: '#34434B' }));
    d.append(sp, mk);
    svg.appendChild(d);
  }
  const box = (g, x, y, w, hh, text, cls = 'encbox') => { g.appendChild(s('rect', { x, y, width: w, height: hh, rx: 3, class: cls })); if (text) g.appendChild(s('text', { x: x + w / 2, y: y + hh / 2 + 3.3, 'text-anchor': 'middle', class: 't-enc' }, text)); };
  const wire = (g, d, cls = 'wire') => g.appendChild(s('path', { d, class: cls }));
  function eegIcon(g, cy) {
    const x0 = G.in0, w = G.in1 - G.in0, hh = 38;
    g.appendChild(s('rect', { x: x0, y: cy - hh / 2, width: w, height: hh, rx: 3, class: 'eegbox' }));
    for (let k = 0; k < 4; k++) {
      const y0 = cy - hh / 2 + 7 + k * 8;
      let d = `M${x0 + 4},${y0}`;
      for (let i = 1; i <= 22; i++) d += ` L${(x0 + 4 + i * ((w - 8) / 22)).toFixed(1)},${(y0 + Math.sin(i * (1.3 + k * 0.4) + k) * 2.2 + Math.sin(i * 0.37 * (k + 2)) * 1.2).toFixed(1)}`;
      g.appendChild(s('path', { d, class: 'eeg' }));
    }
  }
  /** Input encoder drawn as its real branches; returns {tokenX, noiseX} (corruption site of causal tracing). */
  function encoder(g, model, cy) {
    const x0 = G.enc0, tokenX = G.enc1 - 12;
    if (model === 'cbramod') {
      wire(g, `M${G.in1},${cy} L${x0 + 6},${cy} C${x0 + 10},${cy} ${x0 + 10},${cy - 13} ${x0 + 14},${cy - 13} M${x0 + 6},${cy} C${x0 + 10},${cy} ${x0 + 10},${cy + 13} ${x0 + 14},${cy + 13}`);
      box(g, x0 + 14, cy - 21, 62, 16, 'CNN (time)');
      box(g, x0 + 14, cy + 5, 62, 16, 'FFT spectrum');
      wire(g, `M${x0 + 76},${cy - 13} C${x0 + 84},${cy - 13} ${x0 + 84},${cy} ${x0 + 88},${cy} M${x0 + 76},${cy + 13} C${x0 + 84},${cy + 13} ${x0 + 84},${cy} ${x0 + 88},${cy}`);
      g.appendChild(s('circle', { cx: x0 + 93, cy, r: 5.5, class: 'encsum' }));
      g.appendChild(s('text', { x: x0 + 93, y: cy + 3.5, 'text-anchor': 'middle', class: 't-enc' }, '+'));
      wire(g, `M${x0 + 98.5},${cy} L${x0 + 106},${cy}`);
      box(g, x0 + 106, cy - 8, 54, 16, 'pos. conv');
      wire(g, `M${x0 + 160},${cy} L${tokenX},${cy}`);
      return { tokenX, noiseX: tokenX };
    }
    wire(g, `M${G.in1},${cy} L${x0 + 6},${cy}`);
    box(g, x0 + 6, cy - 8, 74, 16, 'temporal conv');
    const nx = x0 + 96, sx = x0 + 124;
    wire(g, `M${x0 + 80},${cy} L${sx - 5.5},${cy}`);
    g.appendChild(s('circle', { cx: nx, cy, r: 3.2, class: 'node' }));
    g.appendChild(s('circle', { cx: sx, cy, r: 5.5, class: 'encsum' }));
    g.appendChild(s('text', { x: sx, y: cy + 3.5, 'text-anchor': 'middle', class: 't-enc' }, '+'));
    box(g, sx - 38, cy + 14, 76, 16, 'CLS · electrode · time');
    wire(g, `M${sx},${cy + 14} L${sx},${cy + 5.5}`);
    wire(g, `M${sx + 5.5},${cy} L${tokenX},${cy}`);
    return { tokenX, noiseX: nx };
  }
  A.encoderText = {
    cbramod: 'CBraMod encoder: every 1-second patch of every electrode goes through two branches, a time-domain CNN and its FFT magnitude spectrum; the two are added, then a convolutional positional encoding (over electrodes × seconds) is added. Result: 256 tokens (64 electrodes × 4 s).',
    labram: 'LaBraM encoder: every 1-second patch goes through a temporal convolution; a class token is prepended and learned electrode and time embeddings are added. Result: 257 tokens (class token + 64 electrodes × 4 s).',
  };

  /** One run (row). Returns component boxes for arrows: key -> {x, y, w, h}. */
  function drawRow(svg, o, row, y, H, first) {
    const model = o.model, g = s('g', { class: 'row' }), boxes = {};
    const colTop = y + 24, colBot = y + H - 10, cy = (colTop + colBot) / 2;
    if (!first) g.appendChild(s('line', { x1: G.in0, x2: G.out1, y1: y + 2, y2: y + 2, class: 'rowsep' }));
    g.appendChild(s('text', { x: G.in0, y: y + 15, class: 't-row' }, row.label || ''));
    if (row.sub) g.appendChild(s('text', { x: G.in0, y: y + 28, class: 't-sub' }, row.sub));
    eegIcon(g, cy + 6);
    const enc = encoder(g, model, cy + 6);
    const sy = cy + 6;                                                             // stream height
    const noisy = row.role === 'corrupt' || row.role === 'restore';
    const restoredDepth = row.role === 'restore' && o.resSel !== undefined ? o.resSel : null;
    // residual stream (behind the layers)
    const streamEnd = G.cls0;
    if (noisy) {
      const cleanFrom = restoredDepth === null ? null : restoredDepth === 'EMB' ? enc.noiseX : A.nodeX(restoredDepth);
      g.appendChild(s('path', { d: `M${enc.tokenX},${sy} L${streamEnd},${sy}`, class: 'stream' }));
      g.appendChild(s('path', { d: `M${enc.noiseX},${sy} L${cleanFrom === null ? streamEnd : cleanFrom},${sy}`, class: 'stream noisy' }));
    } else g.appendChild(s('path', { d: `M${enc.tokenX},${sy} L${streamEnd},${sy}`, class: 'stream' }));
    const sel = o.sel || new Set(), has = sel.size > 0 || o.resSel !== undefined;
    const fx = o.effects && o.effects.row === row.index ? o.effects : null;
    const roleSel = { single: 'sel', restore: 'sel', base: 'sel', clean: 'src', source: 'src', corrupt: 'outline' }[row.role] || 'sel';
    const pick = (el, key, label) => {
      if (o.onPick && row.pickable !== false) {
        el.classList.add('pick');
        el.setAttribute('tabindex', '0'); el.setAttribute('role', 'button'); el.setAttribute('aria-label', label);
        el.addEventListener('click', (e) => { e.stopPropagation(); EX.tip.hide(); o.onPick(key); });
        el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); o.onPick(key); } });
      }
      EX.hover(el, () => `<b>${EX.esc(label)}</b>${o.tip ? o.tip(key) : ''}`);
    };
    const nH = model === 'cbramod' ? 8 : 10, half = nH / 2, gapG = 6, gap = 2;
    const cell = (colBot - colTop - gapG - (nH - 2) * gap) / nH;
    const names = A.groupNames(model);
    for (let l = 1; l <= 12; l++) {
      const x = lx(l);
      if (first) g.appendChild(s('text', { x: x + 30, y: y + 14, 'text-anchor': 'middle', class: 't-lay' }, l === 1 ? 'layer 1' : String(l)));
      A.headKeys(model, l).forEach((key, k) => {
        const grp = k < half ? 1 : 2, yy = colTop + k * (cell + gap) + (grp === 2 ? gapG - gap : 0);
        const r = s('rect', { x: x + HX, y: yy, width: HW, height: cell, rx: Math.min(2, cell / 3), class: `cmp head g${grp}` });
        const isSel = sel.has(key);
        if (fx) { r.style.fill = fx.color(fx.get(key)); if (isSel) r.classList.add('outline'); }
        else {
          if (noisy && !(row.role === 'restore' && isSel)) r.classList.add('noisy');
          if (isSel) r.classList.add(roleSel);
          else if (has) r.classList.add('mute');
        }
        pick(r, key, EX.T.info(model, key).label);
        g.appendChild(r);
        boxes[key] = { x: x + HX, y: yy, w: HW, h: cell, lane: x + 39 };
      });
      if (l === 1) {
        const yA = colTop + (half * (cell + gap)) / 2, yB = colTop + half * (cell + gap) + gapG - gap + (half * (cell + gap)) / 2;
        g.appendChild(s('text', { x: x + HX - 4, y: yA + 3, 'text-anchor': 'end', class: 't-grp' }, names.s1));
        g.appendChild(s('text', { x: x + HX - 4, y: yB + 3, 'text-anchor': 'end', class: 't-grp' }, names.s2));
      }
      const fk = `${L(l)}-FFN`, fr = s('rect', { x: x + FX, y: colTop, width: FW, height: colBot - colTop, rx: 2, class: 'cmp ffn' });
      const fSel = sel.has(fk);
      if (fx) { fr.style.fill = fx.color(fx.get(fk)); if (fSel) fr.classList.add('outline'); }
      else {
        if (noisy && !(row.role === 'restore' && fSel)) fr.classList.add('noisy');
        if (fSel) fr.classList.add(roleSel);
        else if (has) fr.classList.add('mute');
      }
      pick(fr, fk, `Layer ${l} · FFN`);
      g.appendChild(fr);
      if (fSel && o.glyph && (row.role === 'single' || row.role === 'base')) g.appendChild(s('text', { x: x + FX + FW / 2, y: colTop + 14, 'text-anchor': 'middle', style: 'font-size:11px;font-weight:700;fill:#fff;pointer-events:none' }, o.glyph));
      boxes[fk] = { x: x + FX, y: colTop, w: FW, h: colBot - colTop, lane: x + 63 };
    }
    // residual depth nodes (for residual patching / full-state restoration)
    if (o.showNodes) {
      for (let d = 0; d <= 12; d++) {
        const key = `RES${d}`, c = s('circle', { cx: A.nodeX(d), cy: sy, r: 4, class: 'resnode' });
        if (o.resSel === d) c.classList.add(row.role === 'clean' || row.role === 'source' ? 'src' : row.role === 'corrupt' ? 'resnode' : 'sel');
        EX.hover(c, `<b>${d === 0 ? 'Input of layer 1' : 'Output of layer ' + d}</b><br><span class="tt-k">residual stream, depth ${d}</span>`);
        g.appendChild(c);
        boxes[key] = { x: A.nodeX(d) - 4, y: sy - 4, w: 8, h: 8, lane: A.nodeX(d) };
      }
    }
    // corruption site
    if (noisy) {
      const nd = s('circle', { cx: enc.noiseX, cy: sy, r: 7, class: 'noise-dot' });
      if (o.resSel === 'EMB' && row.role === 'restore') nd.setAttribute('class', 'resnode sel');
      EX.hover(nd, `<b>Corruption site</b><br>${model === 'cbramod' ? 'output of the patch embedding, after the positional encoding' : 'output of the temporal convolution, before the class token and the electrode / time embeddings'}<br><span class="tt-k">E + α·σ·ε, ε ~ N(0, 1)</span>`);
      g.appendChild(nd);
      if (row.role === 'corrupt') g.appendChild(s('text', { x: enc.noiseX, y: sy - 12, 'text-anchor': 'middle', class: 't-note' }, `+ noise ${o.alpha ? o.alpha + 'σ' : ''}`));
      boxes.EMB = { x: enc.noiseX - 7, y: sy - 7, w: 14, h: 14, lane: enc.noiseX };
    } else if (o.showNodes || o.resSel === 'EMB') {
      const nd = s('circle', { cx: enc.noiseX, cy: sy, r: 4, class: 'resnode' + (o.resSel === 'EMB' ? ' src' : '') });
      g.appendChild(nd);
      boxes.EMB = { x: enc.noiseX - 4, y: sy - 4, w: 8, h: 8, lane: enc.noiseX };
    }
    // classifier
    g.appendChild(s('rect', { x: G.cls0, y: sy - 22, width: G.cls1 - G.cls0, height: 44, rx: 3, class: 'clsbox' }));
    g.appendChild(s('text', { x: (G.cls0 + G.cls1) / 2, y: sy - 3, 'text-anchor': 'middle', class: 't-enc' }, 'classi-'));
    g.appendChild(s('text', { x: (G.cls0 + G.cls1) / 2, y: sy + 9, 'text-anchor': 'middle', class: 't-enc' }, 'fier'));
    if (first) g.appendChild(s('text', { x: (G.cls0 + G.cls1) / 2, y: y + 14, 'text-anchor': 'middle', class: 't-lay' }, '4 classes'));
    // output of the run
    if (row.out) drawOut(g, row.out, y, sy);
    svg.appendChild(g);
    return boxes;
  }
  function drawOut(g, out, y, sy) {
    const x = G.out0 + 4;
    g.appendChild(s('line', { x1: G.cls1, x2: G.out0 - 2, y1: sy, y2: sy, class: 'wire' }));
    let yy = sy - (out.items.length > 1 ? 14 : 4);
    if (out.title) g.appendChild(s('text', { x, y: yy - 14, class: 't-out' }, out.title));
    for (const it of out.items) {
      const t = s('text', { x: x + (it.key ? 12 : 0), y: yy + 6, class: 't-outv' + (it.key ? ' ' + it.key : '') }, it.text);
      if (it.key === 'val') g.appendChild(s('circle', { cx: x + 4, cy: yy + 1, r: 3.6, fill: '#34434B' }));
      if (it.key === 'test') g.appendChild(s('rect', { x: x + 1.3, y: yy - 1.7, width: 5.4, height: 5.4, fill: '#5E86A3', transform: `rotate(45 ${x + 4} ${yy + 1})` }));
      g.appendChild(t);
      if (it.note) g.appendChild(s('text', { x: x + (it.key ? 12 : 0), y: yy + 19, class: 't-out' }, it.note));
      yy += it.note ? 34 : 22;
    }
  }

  /** The aligned runs of one experiment in one SVG.
      o: {model, rows:[{role, label, sub, out}], sel:Set, resSel, src, dst, copyLabel, onPick, tip, effects, alpha, glyph, showNodes} */
  A.stack = function (container, o) {
    const n = o.rows.length, H = n === 1 ? 200 : n === 2 ? 150 : 136, gapY = n > 1 ? 10 : 0;
    const total = 6 + n * H + (n - 1) * gapY;
    const svg = s('svg', { viewBox: `0 0 ${G.W} ${total}`, class: 'arch' + ((o.sel && o.sel.size) || o.resSel !== undefined ? ' has-sel' : ''), role: 'group', 'aria-label': `${EX.MODELS[o.model]} architecture` });
    defs(svg);
    const boxes = o.rows.map((row, i) => drawRow(svg, o, Object.assign({ index: i }, row), 4 + i * (H + gapY), H, i === 0));
    // copy arrows (clean -> restored, source -> base)
    if (o.src !== undefined && o.dst !== undefined && ((o.sel && o.sel.size) || o.resSel !== undefined)) {
      const keys = o.resSel !== undefined ? [o.resSel === 'EMB' ? 'EMB' : `RES${o.resSel}`] : [...o.sel];
      const lanes = new Map();
      for (const k of keys) {
        const a = boxes[o.src][k], b = boxes[o.dst][k];
        if (!a || !b) continue;
        const lk = Math.round(a.lane);
        if (!lanes.has(lk)) lanes.set(lk, { x: a.lane, y0: a.y + a.h, y1: b.y, top: a.y });
        else { const e = lanes.get(lk); e.y0 = Math.max(e.y0, a.y + a.h); e.y1 = Math.min(e.y1, b.y); }
      }
      const g = s('g', { class: 'copies', 'pointer-events': 'none' });
      let first = true;
      for (const e of [...lanes.values()].sort((p, q) => p.x - q.x)) {
        const resid = o.resSel !== undefined;
        const y0 = resid ? e.y0 + 2 : e.y0 + 1, y1 = resid ? e.y1 - 2 : e.y1 - 2;
        g.appendChild(s('path', { d: `M${e.x},${y0} L${e.x},${y1}`, class: 'copy', 'marker-end': 'url(#arch-arrow)' }));
        if (first && o.copyLabel) {
          const ly = n === 3 ? (y0 + y1) / 2 - 30 : (y0 + y1) / 2;
          g.appendChild(s('rect', { x: e.x + 5, y: ly - 9, width: o.copyLabel.length * 6 + 10, height: 15, rx: 3, fill: '#FAF9F6', opacity: 0.92 }));
          g.appendChild(s('text', { x: e.x + 10, y: ly + 2, class: 'copy-lbl' }, o.copyLabel));
          first = false;
        }
      }
      svg.appendChild(g);
    }
    EX.clear(container).appendChild(svg);
    return { svg, boxes };
  };

  /** Larger encoder explanation (branching diagram) for the model toggle panel and the models drawer. */
  A.encoderFigure = function (model, o = {}) {
    const W = 640, Hh = 150;
    const svg = s('svg', { viewBox: `0 0 ${W} ${Hh}`, class: 'arch', style: 'min-width:0;width:100%;height:auto' });
    defs(svg);
    const g = s('g', {}), cy = 78;
    const t = (x, y, txt, cls = 't-sub', anchor = 'middle') => g.appendChild(s('text', { x, y, 'text-anchor': anchor, class: cls }, txt));
    const bx = (x, y, w, hh, txt, sub) => { box(g, x, y, w, hh, null); t(x + w / 2, y + hh / 2 + (sub ? -1 : 4), txt, 't-row'); if (sub) t(x + w / 2, y + hh / 2 + 12, sub, 't-sub'); };
    bx(6, cy - 24, 92, 48, 'EEG patch', '1 s × 200 samples');
    if (model === 'cbramod') {
      wire(g, `M98,${cy} L116,${cy} C126,${cy} 126,${cy - 32} 138,${cy - 32} M116,${cy} C126,${cy} 126,${cy + 32} 138,${cy + 32}`);
      bx(138, cy - 52, 118, 40, 'time-domain CNN', 'waveform features');
      bx(138, cy + 12, 118, 40, 'FFT magnitude', 'spectrum → linear');
      wire(g, `M256,${cy - 32} C270,${cy - 32} 270,${cy} 282,${cy} M256,${cy + 32} C270,${cy + 32} 270,${cy} 282,${cy}`);
      g.appendChild(s('circle', { cx: 290, cy, r: 9, class: 'encsum' })); t(290, cy + 4.5, '+', 't-row');
      wire(g, `M299,${cy} L318,${cy}`);
      bx(318, cy - 24, 140, 48, 'positional encoding', 'conv over electrodes × s');
      wire(g, `M458,${cy} L520,${cy}`);
      if (o.noise) { g.appendChild(s('circle', { cx: 489, cy, r: 9, class: 'noise-dot' })); t(489, cy - 16, 'noise added here', 't-note'); }
      bx(520, cy - 24, 112, 48, '256 tokens', '64 electrodes × 4 s');
    } else {
      wire(g, `M98,${cy} L132,${cy}`);
      bx(132, cy - 24, 128, 48, 'temporal conv', 'per 1-s patch');
      wire(g, `M260,${cy} L352,${cy}`);
      if (o.noise) { g.appendChild(s('circle', { cx: 292, cy, r: 9, class: 'noise-dot' })); t(292, cy - 16, 'noise added here', 't-note'); }
      g.appendChild(s('circle', { cx: 361, cy, r: 9, class: 'encsum' })); t(361, cy + 4.5, '+', 't-row');
      bx(300, cy + 30, 122, 40, 'CLS token', '+ electrode, time emb.');
      wire(g, `M361,${cy + 30} L361,${cy + 9}`);
      wire(g, `M370,${cy} L520,${cy}`);
      bx(520, cy - 24, 112, 48, '257 tokens', 'CLS + 64 × 4');
    }
    svg.appendChild(g);
    return svg;
  };

  /** Compact strip for depth sliders: the residual stream with its 13 depths, layers as small blocks, aligned runs. */
  A.strip = function (container, o) {
    const W = 1000, rowH = 46, n = o.rows.length, H = 18 + n * rowH;
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'arch strip', style: 'min-width:640px;max-width:1100px' });
    defs(svg);
    const x0 = 150, step = (W - x0 - 70) / 12.6, nx = (d) => x0 + 14 + d * step;
    for (let d = 0; d <= 12; d++) svg.appendChild(s('text', { x: nx(d), y: 12, 'text-anchor': 'middle', class: 't-lay', style: o.depth === d ? 'font-weight:700;fill:#34434B' : '' }, d === 0 ? 'in' : d));
    const pos = [];
    o.rows.forEach((row, i) => {
      const y = 18 + i * rowH, cy = y + rowH / 2;
      svg.appendChild(s('text', { x: 4, y: cy + 4, class: 't-row' }, row.label));
      const noisy = row.role === 'corrupt' || row.role === 'restore';
      svg.appendChild(s('path', { d: `M${x0 - 20},${cy} L${W - 40},${cy}`, class: 'stream' }));
      if (noisy) svg.appendChild(s('path', { d: `M${x0 - 20},${cy} L${row.role === 'restore' && o.depth !== null ? nx(o.depth) : W - 40},${cy}`, class: 'stream noisy' }));
      for (let l = 1; l <= 12; l++) {
        const bx = (nx(l - 1) + nx(l)) / 2 - 11;
        svg.appendChild(s('rect', { x: bx, y: cy - 11, width: 10, height: 22, rx: 2, class: 'cmp head g1' + (noisy && !(row.role === 'restore' && o.depth !== null && l <= o.depth) ? ' noisy' : '') + (o.depth !== null ? ' mute' : '') }));
        svg.appendChild(s('rect', { x: bx + 12, y: cy - 11, width: 8, height: 22, rx: 2, class: 'cmp ffn' + (noisy && !(row.role === 'restore' && o.depth !== null && l <= o.depth) ? ' noisy' : '') + (o.depth !== null ? ' mute' : '') }));
      }
      if (noisy) svg.appendChild(s('circle', { cx: x0 - 14, cy, r: 6, class: 'noise-dot' }));
      for (let d = 0; d <= 12; d++) {
        const c = s('circle', { cx: nx(d), cy, r: o.depth === d ? 5.5 : 3.2, class: 'resnode' + (o.depth === d ? (row.role === 'clean' || row.role === 'source' ? ' src' : row.role === 'corrupt' ? '' : ' sel') : '') });
        if (o.onPick) { c.style.cursor = 'pointer'; c.addEventListener('click', () => o.onPick(d)); }
        EX.hover(c, `<b>${d === 0 ? (o.zeroLabel || 'input of layer 1') : 'output of layer ' + d}</b>`);
        svg.appendChild(c);
      }
      pos.push(cy);
    });
    if (o.depth !== null && o.src !== undefined && o.dst !== undefined) {
      svg.appendChild(s('path', { d: `M${nx(o.depth)},${pos[o.src] + 7} L${nx(o.depth)},${pos[o.dst] - 8}`, class: 'copy', 'marker-end': 'url(#arch-arrow)' }));
    }
    EX.clear(container).appendChild(svg);
    return svg;
  };
})();
