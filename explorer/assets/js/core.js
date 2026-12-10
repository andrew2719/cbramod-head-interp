/* Core of the explorer: data access (both splits), tables, formatting, routing, targets.
   Every number shown comes from a recorded file: the aggregate tables in results/ (validation split), results_test/ (held-out
   test split and the validation-versus-test comparison) and, in the local build only, trial-level arrays.
   The page is explorer/index.html (GitHub Pages: <site>/explorer/; the website's front page is the repository root). Paths:
     data/core.js                     study index (always a script file), relative to the page
     ../results/<path>, ../results_test/<path>   result tables, read with fetch() over HTTP (GitHub Pages, python -m http.server);
                                      code passes repository paths ('results/...'), EX.REPO leads from the page to the repository root
     data/files/<repo path>.js        the same tables as script files, for a page opened from disk and for the offline bundle
     local/...                        trial-level example data (local presentation build only) */
(function () {
  'use strict';
  const EX = (window.EX = window.EX || {});
  EX.SITE = '';                          // explorer code and data, relative to the page (explorer/index.html)
  EX.REPO = '../';                       // the repository root (results/, results_test/), relative to the page
  EX.SPLITS = ['validation', 'test'];
  EX.SPLIT_LABEL = { validation: 'Validation', test: 'Test', comparison: 'Validation vs test' };
  /** Repository folder of a split's exported tables. */
  EX.root = (split) => (split === 'test' ? 'results_test/' : 'results/');
  /** Repository-relative path of a table of a split ('cbramod/zero_ablation/summary.csv' -> 'results/...' or 'results_test/...'). */
  EX.P = (split, rel) => EX.root(split) + rel;

  // ---- payload registry ------------------------------------------------------------------------------------------------
  const payloads = {}, pending = {};
  EX.register = function (key, value) {
    payloads[key] = value;
    if (pending[key]) { pending[key].resolve(value); delete pending[key]; }
  };
  EX.pathFor = function (key) {
    const S = EX.SITE;
    if (key === 'core') return S + 'data/core.js';
    if (key === 'local:meta') return S + 'local/meta.js';
    if (key.startsWith('local:')) return S + 'local/' + key.slice(6) + '/meta.js';
    if (key.startsWith('file:')) return S + 'data/files/' + key.slice(5) + '.js';
    if (key.startsWith('eeg:')) return S + 'local/eeg/' + key.slice(4) + '.js';
    if (key.startsWith('mean:')) { const [m, t] = key.slice(5).split(/\/(.+)/); return `${S}local/means/${m}/${EX.safe(t)}.js`; }
    if (key.startsWith('logits:')) {                     // logits:<split>/<model>/<method>[/<alpha | family>]/<target>
      const parts = key.slice(7).split('/');
      const n = parts[2] === 'zero' || parts[2] === 'mean' ? 3 : 4;
      return S + 'local/' + parts[0] + '/logits/' + parts.slice(1, n).join('/') + '/' + EX.safe(parts.slice(n).join('/')) + '.js';
    }
    throw new Error('unknown payload key ' + key);
  };
  /** How result tables are read: 'fetch' from results/ over HTTP, or 'payload' script files (opened from disk, offline bundle). */
  EX.dataMode = () => ((EX.core && EX.core.meta.bundle === 'share') || location.protocol === 'file:' ? 'payload' : 'fetch');
  /** URL of a non-text result file (figures, workbooks); path is repository-relative. */
  EX.rawURL = (path) => (EX.dataMode() === 'fetch' ? EX.REPO + path : EX.SITE + 'data/raw/' + path);
  EX.safe = (s) => s.replace(/\//g, '__').replace(/\+/g, '_plus_');
  EX.has = (key) => key in payloads;
  EX.load = function (key) {
    if (key in payloads) return Promise.resolve(payloads[key]);
    if (pending[key]) return pending[key].promise;
    let resolve, reject;
    const promise = new Promise((a, b) => { resolve = a; reject = b; });
    pending[key] = { promise, resolve, reject };
    const s = document.createElement('script');
    s.src = EX.pathFor(key);
    s.async = true;
    s.onerror = () => { delete pending[key]; s.remove(); reject(new Error('not available in this build: ' + s.src)); };
    s.onload = () => s.remove();
    document.head.appendChild(s);
    return promise;
  };

  // ---- DOM helpers -----------------------------------------------------------------------------------------------------
  const SVGNS = 'http://www.w3.org/2000/svg';
  function apply(node, attrs) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === 'class') node.setAttribute('class', v);
      else if (k === 'text') node.textContent = v;
      else if (k === 'html') node.innerHTML = v;
      else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
      else if (k === 'data' && typeof v === 'object') Object.entries(v).forEach(([a, b]) => (node.dataset[a] = b));
      else node.setAttribute(k, v === true ? '' : v);
    }
  }
  function append(node, children) {
    for (const c of [].concat(children ?? [])) {
      if (c === null || c === undefined || c === false) continue;
      node.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
  }
  EX.h = function (tag, attrs, ...children) { const n = document.createElement(tag); apply(n, attrs); append(n, children); return n; };
  EX.s = function (tag, attrs, ...children) { const n = document.createElementNS(SVGNS, tag); apply(n, attrs); append(n, children); return n; };
  EX.clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); return n; };
  EX.$ = (sel, root) => (root || document).querySelector(sel);
  EX.$$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  // ---- formatting (never rounds stored values: tables show raw strings; charts format for readability) -----------------
  const MINUS = '−';
  const fx = (v, d) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? (0).toFixed(d) : v.toFixed(d)).replace('-', MINUS);
  EX.f = {
    na: '—',
    n: (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? EX.f.na : fx(v, d)),
    s: (v, d = 2) => (v === null || v === undefined || !isFinite(v) ? EX.f.na : (v > 0 && fx(v, d) !== (0).toFixed(d) ? '+' : '') + fx(v, d)),
    pp: (v, d = 2) => EX.f.s(v, d) + (isFinite(v) ? ' pp' : ''),
    pct: (frac, d = 1) => (isFinite(frac) ? fx(100 * frac, d) + '%' : EX.f.na),
    spct: (frac, d = 1) => (isFinite(frac) ? EX.f.s(100 * frac, d) + '%' : EX.f.na),
    p: (v) => (!isFinite(v) ? EX.f.na : v < 0.0001 ? v.toExponential(1).replace('-', MINUS) : v < 0.001 ? v.toFixed(4) : v.toFixed(3)),
    ci: (lo, hi, d = 2, signed = true) => (isFinite(lo) && isFinite(hi) ? `[${signed ? EX.f.s(lo, d) : EX.f.n(lo, d)}, ${signed ? EX.f.s(hi, d) : EX.f.n(hi, d)}]` : ''),
    int: (v) => (isFinite(v) ? Math.round(v).toLocaleString('en-US') : EX.f.na),
  };
  EX.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ---- CSV tables --------------------------------------------------------------------------------------------------------
  function parseCSV(text) {
    const rows = [];
    let row = [], field = '', i = 0, q = false;
    const n = text.length;
    while (i < n) {
      const c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i += 2; continue; } q = false; i++; continue; }
        field += c; i++; continue;
      }
      if (c === '"') { q = true; i++; continue; }
      if (c === ',') { row.push(field); field = ''; i++; continue; }
      if (c === '\n' || c === '\r') {
        if (c === '\r' && text[i + 1] === '\n') i++;
        row.push(field); rows.push(row); row = []; field = ''; i++; continue;
      }
      field += c; i++;
    }
    if (field !== '' || row.length) { row.push(field); rows.push(row); }
    return rows;
  }
  class Table {
    constructor(path, text) {
      const all = parseCSV(text);
      this.path = path;
      this.columns = all[0] || [];
      this.rows = all.slice(1).filter((r) => r.length > 1 || r[0] !== '');
      this.ci = Object.fromEntries(this.columns.map((c, k) => [c, k]));
      this._idx = {};
    }
    get n() { return this.rows.length; }
    has(col) { return col in this.ci; }
    raw(i, col) { const k = this.ci[col]; return k === undefined ? undefined : this.rows[i][k]; }
    num(i, col) { const v = this.raw(i, col); return v === undefined || v === '' ? NaN : +v; }
    col(col) { const k = this.ci[col]; return this.rows.map((r) => r[k]); }
    colNum(col) { const k = this.ci[col]; return Float64Array.from(this.rows, (r) => (r[k] === '' ? NaN : +r[k])); }
    obj(i) { return Object.fromEntries(this.columns.map((c, k) => [c, this.rows[i][k]])); }
    index(...cols) {
      const name = cols.join('|');
      if (!this._idx[name]) {
        const ks = cols.map((c) => this.ci[c]);
        const m = new Map();
        this.rows.forEach((r, i) => m.set(ks.map((k) => r[k]).join('|'), i));
        this._idx[name] = m;
      }
      return this._idx[name];
    }
    find(cols, values) { const i = this.index(...cols).get(values.join('|')); return i === undefined ? -1 : i; }
    where(fn) { const out = []; for (let i = 0; i < this.rows.length; i++) if (fn(i)) out.push(i); return out; }
  }
  const tables = {}, texts = {};
  async function gunzip(buf) {
    const bytes = new Uint8Array(buf);
    if (!(bytes[0] === 0x1f && bytes[1] === 0x8b)) return new TextDecoder().decode(bytes);      // already decoded by the server
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).text();
  }
  /** Text of a result file, repository-relative (results/... or results_test/...): fetched over HTTP, or its script copy from disk.
      .csv.gz files are decompressed in the browser (their script copies hold the decompressed text). */
  EX.text = function (path) {
    if (EX.dataMode() === 'payload') return EX.load('file:' + path);
    if (!texts[path]) {
      texts[path] = fetch(EX.REPO + path).then((r) => {
        if (!r.ok) throw new Error(`not available: ${path} (HTTP ${r.status})`);
        return path.endsWith('.gz') ? r.arrayBuffer().then(gunzip) : r.text();
      });
      texts[path].catch(() => delete texts[path]);
    }
    return texts[path];
  };
  EX.table = function (path) {
    if (!tables[path]) tables[path] = EX.text(path).then((text) => new Table(path, text));
    return tables[path];
  };
  EX.json = (path) => EX.text(path).then((t) => JSON.parse(t));
  EX.alpha = (a) => (Number(a) === 3 ? '3' : Number(a) === 5 ? '5' : String(a));

  // ---- binary arrays ---------------------------------------------------------------------------------------------------
  EX.f32 = function (p) {
    if (!p) return null;
    if (p._arr) return p._arr;
    const bin = atob(p.b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    p._arr = new Float32Array(bytes.buffer);
    return p._arr;
  };

  // ---- routing and shared state ------------------------------------------------------------------------------------------
  EX.parseHash = function () {
    const h = location.hash.replace(/^#\/?/, '');
    const [page, query] = h.split('?');
    const params = {};
    (query || '').split('&').filter(Boolean).forEach((kv) => {
      const [k, v] = kv.split('=');
      params[decodeURIComponent(k)] = decodeURIComponent(v || '');
    });
    return { page: page || 'zero', params };
  };
  EX.hashFor = function (page, params) {
    const q = Object.entries(params || {}).filter(([, v]) => v !== undefined && v !== null && v !== '')
      .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v).replace(/%3C/g, '<').replace(/%2F/g, '/')}`).join('&');
    return `#/${page}${q ? '?' + q : ''}`;
  };
  /** Navigate (new history entry), or with replace = true only rewrite the address (no reload, no route event). */
  EX.go = function (page, params, replace) {
    const hash = EX.hashFor(page, params);
    if (replace) { if (location.hash !== hash) history.replaceState(null, '', hash); } else location.hash = hash;
  };
  EX.shared = { model: 'labram', split: 'validation', trial: null };

  // readiness (used by the browser verification): every EX.busy() is paired with an EX.done(); EX.ready() resolves once none is
  // pending (nested renders keep one shared promise, so a caller can never be left waiting on a superseded one)
  let busyCount = 0, readyResolve = null, readyPromise = new Promise((r) => (readyResolve = r));
  EX.busy = function () { busyCount += 1; if (!readyResolve) readyPromise = new Promise((r) => (readyResolve = r)); };
  EX.done = function (reset) {
    busyCount = reset ? 0 : Math.max(0, busyCount - 1);
    if (!busyCount && readyResolve) { const r = readyResolve; readyResolve = null; r(true); }
  };
  EX.ready = () => readyPromise;
  /** Run an off-screen render without touching the readiness state. */
  EX.quiet = async function (fn) {
    const b = EX.busy, d = EX.done;
    EX.busy = EX.done = () => {};
    try { return await fn(); } finally { EX.busy = b; EX.done = d; }
  };

  // ---- tooltip -------------------------------------------------------------------------------------------------------------
  EX.tip = {
    show(evt, html) {
      const t = document.getElementById('tooltip');
      t.innerHTML = html; t.hidden = false;
      const pad = 14, w = t.offsetWidth, hgt = t.offsetHeight;
    if (!evt || evt.clientX === undefined) { const r = evt && evt.target && evt.target.getBoundingClientRect ? evt.target.getBoundingClientRect() : { right: 40, bottom: 40 }; evt = { clientX: r.right, clientY: r.bottom }; }
      let x = evt.clientX + pad, y = evt.clientY + pad;
      if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
      if (y + hgt > innerHeight - 8) y = evt.clientY - hgt - pad;
      t.style.left = x + 'px'; t.style.top = y + 'px';
    },
    hide() { document.getElementById('tooltip').hidden = true; },
  };
  EX.hover = function (node, html) {
    node.addEventListener('mousemove', (e) => EX.tip.show(e, typeof html === 'function' ? html() : html));
    node.addEventListener('mouseleave', EX.tip.hide);
    return node;
  };

  // ---- downloads ---------------------------------------------------------------------------------------------------------
  EX.download = function (name, content, type = 'text/csv') {
    const blob = content instanceof Blob ? content : new Blob([content], { type });
    const a = EX.h('a', { href: URL.createObjectURL(blob), download: name });
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  };
  EX.toCSV = function (columns, rows) {
    const q = (v) => { const s = v === null || v === undefined ? '' : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
    return [columns.map(q).join(',')].concat(rows.map((r) => r.map(q).join(','))).join('\n') + '\n';
  };
  EX.svgString = function (svg) {
    const clone = svg.cloneNode(true);
    clone.setAttribute('xmlns', SVGNS);
    const css = Array.from(document.styleSheets).map((s) => { try { return Array.from(s.cssRules).map((r) => r.cssText).join('\n'); } catch (e) { return ''; } }).join('\n');
    const style = document.createElementNS(SVGNS, 'style'); style.textContent = css; clone.insertBefore(style, clone.firstChild);
    const bg = document.createElementNS(SVGNS, 'rect'); bg.setAttribute('width', '100%'); bg.setAttribute('height', '100%'); bg.setAttribute('fill', '#FAF9F6');
    clone.insertBefore(bg, style.nextSibling);
    return new XMLSerializer().serializeToString(clone);
  };

  // ---- colour --------------------------------------------------------------------------------------------------------------
  const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
  const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * t));
  const rgb = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;
  const NEG = hex('#3F6683'), NEG2 = hex('#A9C0CF'), MID = hex('#F2F0EA'), POS2 = hex('#DDB3A4'), POS = hex('#9C5A45');
  EX.color = {
    diverging(v, vmax) {
      if (!isFinite(v)) return '#ECE9E2';
      const t = Math.max(-1, Math.min(1, v / (vmax || 1)));
      const a = Math.abs(t);
      const [lo, hi] = t < 0 ? [NEG2, NEG] : [POS2, POS];
      return rgb(a < 0.5 ? mix(MID, lo, a / 0.5) : mix(lo, hi, (a - 0.5) / 0.5));
    },
    textOn(v, vmax) { return Math.abs(v / (vmax || 1)) > 0.62 ? '#FFFFFF' : '#2A363D'; },
    seq(t) { return rgb(mix(hex('#F4F2ED'), hex('#3A5D77'), Math.max(0, Math.min(1, t)))); },
    model: { cbramod: '#3F5F86', labram: '#3E716C' },
  };

  // ---- targets -------------------------------------------------------------------------------------------------------------
  EX.MODELS = { cbramod: 'CBraMod', labram: 'LaBraM-Base' };
  EX.pad = (n) => String(n).padStart(2, '0');
  EX.T = {
    /** Human label and structure of a target ID (both models, supplement, tracing controls, patching residual / selected heads). */
    info(model, id) {
      const C = EX.core, out = { id, model, kind: 'other', layer: null, heads: [], ffn: [], scope: '', label: id, study: 'original' };
      let m;
      const L = (l) => `Layer ${+l}`;
      if (id === 'EMB') return Object.assign(out, { kind: 'control_emb', scope: 'control', label: 'Clean patch embedding (positive control)' });
      if ((m = id.match(/^L(\d\d)-STATE$/))) return Object.assign(out, { kind: 'control_state', layer: +m[1], scope: 'control', label: `${L(m[1])} output (positive control)` });
      if ((m = id.match(/^D(\d\d)-(FULL|E(\d\d)|T(\d))$/))) {
        const d = +m[1], where = d === 0 ? 'input of layer 1' : `output of layer ${d}`;
        const part = m[2] === 'FULL' ? 'full state' : m[3] ? `electrode ${C.electrodes[+m[3] - 1]}` : `second ${m[4]} (${+m[4] - 1}–${m[4]} s)`;
        return Object.assign(out, { kind: 'residual', depth: d, part: m[2] === 'FULL' ? 'full' : m[3] ? 'electrode' : 'time', pos: m[3] ? +m[3] - 1 : m[4] ? +m[4] - 1 : -1,
          scope: 'residual', label: `Residual ${where} · ${part}` });
      }
      if ((m = id.match(/^(L\d\d-(?:[ST]-)?H\d\d)\/(.+)$/))) {
        const v = m[2], head = EX.T.info(model, m[1]);
        const what = { full: 'full head output A·V', pattern: 'pattern only (A_source · V_base)', value: 'value only (A_base · V_source)',
          'pattern+value': 'pattern + value (A_source · V_source)' }[v] || (v[0] === 'E' ? `electrode ${C.electrodes[+v.slice(1) - 1]} (query positions)` : `second ${v.slice(1)} (query positions)`);
        return Object.assign(out, { kind: 'selected_head', head: m[1], variant: v, layer: head.layer, heads: [m[1]], scope: 'selected', label: `${m[1]} · ${what}` });
      }
      const rows = EX.T.rows(model);
      const r = rows.get(id);
      if (!r) return out;
      out.study = r.study;
      out.heads = r.head_ids ? r.head_ids.split(';') : [];
      out.ffn = r.ffn_layers ? r.ffn_layers.split(';').map(Number) : [];
      out.layer = r.layer === null || r.layer === '' || r.layer === undefined ? null : +r.layer;
      out.scope = r.scope; out.family = r.family; out.nValues = r.n_replaced_values_per_trial;
      const nh = out.heads.length;
      if (model === 'cbramod') {
        if ((m = id.match(/^L(\d\d)-([ST])-H(\d\d)$/))) out.label = `${L(m[1])} · ${m[2] === 'S' ? 'spatial' : 'temporal'} head ${+m[3]}`, out.kind = 'head';
        else if ((m = id.match(/^L(\d\d)-([ST])-ALL$/))) out.label = `${L(m[1])} · 4 ${m[2] === 'S' ? 'spatial' : 'temporal'} heads`, out.kind = 'half';
        else if ((m = id.match(/^L(\d\d)-ST-ALL$/))) out.label = `${L(m[1])} · all 8 heads`, out.kind = 'heads';
        else if ((m = id.match(/^ALL-([ST])-HEADS$/))) out.label = `All 48 ${m[1] === 'S' ? 'spatial' : 'temporal'} heads`, out.kind = 'net_half';
      } else {
        if ((m = id.match(/^L(\d\d)-H(\d\d)$/))) out.label = `${L(m[1])} · head ${+m[2]} (group ${+m[2] <= 5 ? 'A' : 'B'})`, out.kind = 'head';
        else if ((m = id.match(/^L(\d\d)-HEADS-([AB])$/))) out.label = `${L(m[1])} · group ${m[2]} (heads ${m[2] === 'A' ? '1–5' : '6–10'})`, out.kind = 'half';
        else if ((m = id.match(/^L(\d\d)-HEADS$/))) out.label = `${L(m[1])} · all 10 heads`, out.kind = 'heads';
        else if ((m = id.match(/^ALL-HEADS-([AB])$/))) out.label = `Group ${m[1]} of all blocks (60 heads)`, out.kind = 'net_half';
      }
      if ((m = id.match(/^L(\d\d)-FFN$/))) out.label = `${L(m[1])} · FFN`, out.kind = 'ffn';
      else if ((m = id.match(/^L(\d\d)-(ST-ALL|HEADS)\+FFN$/))) out.label = `${L(m[1])} · all heads + FFN`, out.kind = 'block';
      else if (id === 'ALL-HEADS') out.label = `All ${nh} heads`, out.kind = 'net_heads';
      else if (id === 'ALL-FFN') out.label = 'All 12 FFNs', out.kind = 'net_ffn';
      else if (id === 'ALL-HEADS+ALL-FFN') out.label = `All ${nh} heads + all 12 FFNs`, out.kind = 'net_all';
      return out;
    },
    rows(model) {
      const C = EX.core;
      if (!EX.T._rows) EX.T._rows = {};
      if (!EX.T._rows[model]) {
        const m = new Map();
        const add = (cols, study) => {
          const n = cols.target_id.length;
          for (let i = 0; i < n; i++) {
            const r = { study };
            for (const k of Object.keys(cols)) r[k] = cols[k][i];
            m.set(r.target_id, r);
          }
        };
        add(C.targets[model], 'original');
        if (model === 'labram') add(C.targets.labram_supplement, 'supplement');
        EX.T._rows[model] = m;
      }
      return EX.T._rows[model];
    },
    short(id) { return id; },
  };

  // ---- conditions (registry built by the data builder from the manifests) ------------------------------------------------
  EX.R = {
    reg(split) { return EX.core.splits[split === 'test' ? 'test' : 'validation'].registry; },
    sets(filter, split) {
      return EX.R.reg(split).sets.filter((s) => Object.entries(filter || {}).every(([k, v]) => v === undefined || s[k] === v));
    },
    /** Measured (model, method[, alpha | family, direction]) target set, original and supplement together. The two splits share
        one design (checked by the builder), so the validation registry answers 'is it measured' for both. */
    targets(model, method, opts = {}) {
      const out = new Map();
      for (const s of EX.R.sets({ model, method }, opts.split)) {
        if (opts.alpha !== undefined && s.alpha !== null && Number(s.alpha) !== Number(opts.alpha)) continue;
        if (opts.family && s.family !== opts.family) continue;
        if (opts.direction && s.directions && !s.directions.includes(opts.direction)) continue;
        for (const t of s.targets) out.set(t, s);
      }
      return out;
    },
    status(set, direction, target) {
      if (!set) return 'not measured';
      const st = set.status && set.status[`${direction}|${target}`];
      return st || 'complete';
    },
    count(split) { return EX.R.reg(split).totals; },
  };

  // ---- small utilities --------------------------------------------------------------------------------------------------
  EX.range = (n) => Array.from({ length: n }, (_, i) => i);
  EX.mean = (a) => { let s = 0, n = 0; for (const v of a) if (isFinite(v)) { s += v; n++; } return n ? s / n : NaN; };
  EX.argmax = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
  EX.debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  EX.reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches || document.body.classList.contains('reduced-motion');
  EX.sleep = (ms) => new Promise((r) => setTimeout(r, ms));
})();
