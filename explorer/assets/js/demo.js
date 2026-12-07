/* Pages 01-04: one interactive demo per intervention. Click a part of the model, watch the intervention, see what it does to
   the output. Every number is a recorded result of the completed experiments (nothing is recomputed or inferred live). */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, f = EX.f, UI = EX.UI, A = EX.arch;
  const CLS = ['left_fist', 'right_fist', 'both_fists', 'both_feet'];
  const CN = ['Left fist', 'Right fist', 'Both fists', 'Both feet'];
  EX.CLASSES_ORDER = CLS;
  EX.CLASS_NAMES = CN;
  const SUP = 'labram/head_group_supplement/';

  const CFG = {
    zero: {
      num: '01', title: 'Zero ablation', verb: 'set to zero', mark: 'm-zero', glyph: '0', color: '#C28D7C',
      lede: 'Switch one part of the network off by setting its output to zero, and let everything after it run as usual. If the model gets worse, it was relying on that part.',
      hint: 'Click any attention head or FFN to set its output to zero',
    },
    mean: {
      num: '02', title: 'Mean ablation', verb: 'replaced by its average', mark: 'm-mean', glyph: 'μ', color: '#BFA77F',
      lede: 'A gentler removal: replace one part’s output with its average over the training trials. The part keeps its typical signal but loses everything specific to the trial at hand.',
      hint: 'Click any attention head or FFN to replace its output with its training average',
    },
    tracing: {
      num: '03', title: 'Causal tracing', verb: 'restored',
      lede: 'Add noise to the tokens entering the network so that the model gets worse, then put back one part’s clean output. If the model recovers, that part carries the information it needs.',
      hint: 'Click a part to restore its clean output inside the noisy run',
    },
    patching: {
      num: '04', title: 'Activation patching', verb: 'copied from the source',
      lede: 'Take two trials of different movements from the same person. Copy one part’s output from the source trial into the base trial. If the base trial now looks like the source’s movement, that part carries the difference.',
      ledeG: 'Take two prompts that differ in a single word: the name that is repeated. Copy one part’s output from the source prompt into the base prompt. If the base prompt now prefers the source’s answer, that part carries the difference.',
      hint: 'Click a part to copy it from the source trial into the base trial',
    },
  };

  const softmax = (z) => { const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
  const mix = (a, b, t) => `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * t)).join(',')})`;
  const PAPER = hex('#F1EFE9');
  const ramp = (v, vmax, pos, neg) => (!isFinite(v) ? '#ECE9E2' : mix(PAPER, hex(v >= 0 ? pos : neg), Math.pow(Math.min(1, Math.abs(v) / (vmax || 1)), 0.75)));
  function permutation(n, seed) { const a = EX.range(n); let x = seed >>> 0; for (let i = n - 1; i > 0; i--) { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; const j = x % (i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  /** IOI prompt pair k (EX.core.gpt2.pairs: the notebook's 120 pairs). Base repeats N1 at position 9 (answer N2); source repeats N2 (answer N1). */
  function ioiPair(k) {
    const [n1, n2, place, obj] = EX.core.gpt2.pairs[k];
    const make = (s2) => ['When', ` ${n1}`, ' and', ` ${n2}`, ' went', ' to', ' the', ` ${place}`, ',', ` ${s2}`, ' gave', ' a', ` ${obj}`, ' to'];
    return { n1, n2, place, obj, base: make(n1), source: make(n2) };
  }
  EX.ioiPair = ioiPair;
  const parseDir = (d) => { const [b, s] = d.split('<-'); return { base: CLS.indexOf(b), source: CLS.indexOf(s) }; };
  const dirName = (d) => { const p = parseDir(d); return `${CN[p.source]} → ${CN[p.base]}`; };

  // GPT-2 small (IOI) was measured with zero ablation and activation patching only; mean ablation and causal tracing stay EEG-only
  const MODELS_FOR = { zero: ['cbramod', 'labram', 'gpt2'], mean: ['cbramod', 'labram'], tracing: ['cbramod', 'labram'], patching: ['cbramod', 'labram', 'gpt2'] };

  class DemoPage {
    constructor(method, params) {
      this.method = method;
      this.cfg = CFG[method];
      const p = params || {};
      const ok = (m) => m && MODELS_FOR[method].includes(m);
      this.st = {
        model: ok(p.model) ? p.model : ok(EX.shared.model) ? EX.shared.model : 'labram',
        target: p.target || (method === 'tracing' ? 'L01-FFN' : 'ALL-HEADS'),
        alpha: +p.alpha || 3,
        direction: p.direction || 'agg',
        pair: p.pair || null,
        ioi: isFinite(+p.ioi) && p.ioi !== undefined ? Math.max(0, Math.min(119, +p.ioi)) : 0,
        trial: p.trial || EX.shared.trial || null,
        map: p.map === '1',
      };
      this.seq = 0;
      this.animateNext = false;
    }
    get isAbl() { return this.method === 'zero' || this.method === 'mean'; }
    get gpt() { return this.st.model === 'gpt2'; }
    routeParams() {
      const s = this.st, g = s.model === 'gpt2';
      return { model: s.model, target: s.target, alpha: this.method === 'tracing' ? s.alpha : undefined, direction: this.method === 'patching' && !g && s.direction !== 'agg' ? s.direction : undefined,
        pair: this.method === 'patching' && !g ? s.pair : undefined, ioi: g && s.ioi ? s.ioi : undefined, trial: this.method !== 'patching' && !g ? s.trial : undefined, map: s.map ? 1 : undefined };
    }
    route() { EX.go(this.method, this.routeParams(), true); }

    // ---- data ------------------------------------------------------------------------------------------------------------
    async load() {
      const m = this.method, all = (o) => Promise.all(Object.entries(o).map(async ([k, p]) => [k, await EX.table(p)])).then(Object.fromEntries);
      if (this.isAbl) {
        const dir = m === 'zero' ? 'zero_ablation' : 'mean_ablation';
        this.T = await all({ cbramod: `cbramod/${dir}/summary.csv`, labram: `labram/${dir}/summary.csv`, supp: `${SUP}${dir}/summary.csv` });
        if (m === 'mean') this.Z = await all({ cbramod: 'cbramod/zero_ablation/summary.csv', labram: 'labram/zero_ablation/summary.csv', supp: `${SUP}zero_ablation/summary.csv` });
      } else if (m === 'tracing') {
        this.T = await all({ cbramod: 'cbramod/causal_tracing/summary.csv', labram: 'labram/causal_tracing/summary.csv', supp: `${SUP}causal_tracing/summary.csv` });
        this.idx = {};
        for (const k of ['cbramod', 'labram', 'supp']) { const t = this.T[k], mp = new Map(); for (let i = 0; i < t.n; i++) mp.set(`${+t.raw(i, 'alpha')}|${t.raw(i, 'target_id')}`, i); this.idx[k] = mp; }
      } else {
        const S = {}, Ag = {};
        for (const mm of ['cbramod', 'labram']) for (const fam of ['main_primary', 'main_exploratory', 'residual', 'selected_heads']) {
          S[`${mm}|${fam}`] = `${mm}/activation_patching/${fam}/summary.csv`;
          if (fam !== 'main_exploratory') Ag[`${mm}|${fam}`] = `${mm}/activation_patching/${fam}/aggregate_primary.csv`;
        }
        S['supp|main_primary'] = `${SUP}activation_patching/main_primary/summary.csv`;
        S['supp|main_exploratory'] = `${SUP}activation_patching/main_exploratory/summary.csv`;
        Ag['supp|main_primary'] = `${SUP}activation_patching/main_primary/aggregate_primary.csv`;
        [this.S, this.A, this.pairs] = await Promise.all([all(S), all(Ag), EX.table('labram/activation_patching/pairs/pair_manifest.csv')]);
      }
      // GPT-2 reference tables (results/gpt2/, written by notebooks/gpt2/01_gpt2_ioi_comparison.ipynb)
      if (m === 'zero') this.G = await all({ sub: 'gpt2/subsystems.csv' });
      if (m === 'patching') this.G = await all({ heads: 'gpt2/heads.csv', blocks: 'gpt2/blocks.csv', resid: 'gpt2/resid_pos.csv', deep: 'gpt2/deep.csv' });
      this.meta = await EX.localMeta();
    }
    /** Recorded GPT-2 row: zero ablation from subsystems.csv (by condition), patching from heads / blocks / resid_pos / deep (by name). */
    rowG(target) {
      const G = this.G || {};
      if (this.method === 'zero') {
        const label = EX.core.gpt2.zero[target], i = label && G.sub ? G.sub.find(['condition'], [label]) : -1;
        return i >= 0 ? { t: G.sub, i, supp: false, gpt2: true } : null;
      }
      const t = /^L\d+H\d+$/.test(target) ? G.heads : /^(attn|ffn)\d+$/.test(target) ? G.blocks : /^r\d+\.pos\d+$/.test(target) ? G.resid : target.includes('|') ? G.deep : null;
      const i = t ? t.find(['name'], [target]) : -1;
      return i >= 0 ? { t, i, supp: false, gpt2: true } : null;
    }
    /** GPT-2 zero-ablation baseline (untouched model). */
    baseG() { const t = this.G.sub; return { t, i: t.find(['condition'], [EX.core.gpt2.baseline]) }; }
    /** Recorded summary row. zero / mean: (model, target); tracing: (model, target, alpha); patching: (model, target, direction | 'agg', family). */
    row(model, target, a, b) {
      if (model === 'gpt2') return this.rowG(target);
      if (this.isAbl) {
        if (model === 'labram') { const i = this.T.supp.find(['target_id'], [target]); if (i >= 0) return { t: this.T.supp, i, supp: true }; }
        const t = this.T[model], i = t.find(['target_id'], [target]);
        return i >= 0 ? { t, i, supp: false } : null;
      }
      if (this.method === 'tracing') {
        const alpha = a === undefined ? this.st.alpha : a, control = target === 'EMB' || /-STATE$/.test(target);
        if (model === 'labram' && !control) { const i = this.idx.supp.get(`${alpha}|${target}`); if (i !== undefined) return { t: this.T.supp, i, supp: true }; }
        const i = this.idx[model].get(`${alpha}|${target}`);
        return i === undefined ? null : { t: this.T[model], i, supp: false };
      }
      const dir = a === undefined ? this.st.direction : a, fam = b || this.famKey(dir, target);
      if (dir === 'agg') {
        if (fam === 'main_exploratory') return null;
        const keys = model === 'labram' && fam === 'main_primary' ? ['supp|main_primary', 'labram|main_primary'] : [`${model}|${fam}`];
        for (const k of keys) { const t = this.A[k], i = t ? t.find(['target_id'], [target]) : -1; if (i >= 0) return { t, i, supp: k.startsWith('supp'), agg: true }; }
        return null;
      }
      const keys = model === 'labram' && fam.startsWith('main') ? [`supp|${fam}`, `labram|${fam}`] : [`${model}|${fam}`];
      for (const k of keys) { const t = this.S[k], i = t ? t.find(['direction', 'target_id'], [dir, target]) : -1; if (i >= 0) return { t, i, supp: k.startsWith('supp'), agg: false }; }
      return null;
    }
    val(model, target, col, a, b) { const r = this.row(model, target, a, b); return r ? r.t.num(r.i, col) : NaN; }
    family(target = this.st.target) {
      if (this.st.model === 'gpt2') return /^r\d+\.pos\d+$/.test(target) ? 'residual' : target.includes('|') ? 'selected' : 'main';
      return /^D\d\d-/.test(target) ? 'residual' : target.includes('/') ? 'selected' : 'main';
    }
    famKey(dir = this.st.direction, target = this.st.target) {
      const fam = this.family(target);
      if (this.st.model === 'gpt2') return fam === 'residual' ? 'residual_positions' : fam === 'selected' ? 'top3_heads' : /^(attn|ffn)\d+$/.test(target) ? 'blocks' : 'single_heads';
      if (fam === 'residual') return 'residual';
      if (fam === 'selected') return 'selected_heads';
      return dir === 'agg' || EX.core.directions.find((d) => d.id === dir)?.kind === 'primary' ? 'main_primary' : 'main_exploratory';
    }
    measuredSet(model = this.st.model) {
      if (this.isAbl) return EX.R.targets(model, this.method);
      if (this.method === 'tracing') return EX.R.targets(model, 'tracing', { alpha: this.st.alpha });
      if (model === 'gpt2') {
        const fam = this.family();
        if (fam !== 'main') return EX.R.targets('gpt2', 'patching', { family: fam === 'residual' ? 'residual_positions' : 'top3_heads' });
        return new Map([...EX.R.targets('gpt2', 'patching', { family: 'single_heads' }), ...EX.R.targets('gpt2', 'patching', { family: 'blocks' })]);
      }
      const fam = this.famKey(), opts = { family: fam };
      if (this.st.direction !== 'agg') opts.direction = this.st.direction;
      return EX.R.targets(model, 'patching', opts);
    }
    /** What the architecture lets you click (patching: all three families at once). */
    archMeasured(model = this.st.model) {
      if (this.method !== 'patching') return this.measuredSet(model);
      if (model === 'gpt2') {                              // heads, attention blocks, FFNs, and the 13 residual depths (positions below)
        const out = new Map([...EX.R.targets('gpt2', 'patching', { family: 'single_heads' }), ...EX.R.targets('gpt2', 'patching', { family: 'blocks' })]);
        for (let d = 0; d <= 12; d++) out.set(`r${d}`, true);
        return out;
      }
      const dir = this.st.direction, out = new Map();
      const add = (fam) => { const o = { family: fam }; if (dir !== 'agg') o.direction = dir; for (const [k, v] of EX.R.targets(model, 'patching', o)) out.set(k, v); };
      add(dir === 'agg' || EX.core.directions.find((d) => d.id === dir)?.kind === 'primary' ? 'main_primary' : 'main_exploratory');
      if (dir === 'agg' || EX.core.directions.find((d) => d.id === dir)?.kind === 'primary') {
        for (let d = 0; d <= 12; d++) out.set(`D${EX.pad(d)}-FULL`, true);
      }
      return out;
    }
    defaultTarget() {
      if (this.st.model === 'gpt2') return this.method === 'patching' ? (this.family() === 'residual' ? 'r0.pos9' : this.family() === 'selected' ? 'L5H5|pattern' : 'L5H5') : 'ALL-HEADS';
      return this.method === 'tracing' ? 'L01-FFN' : 'ALL-HEADS';
    }

    // ---- page --------------------------------------------------------------------------------------------------------------
    async mount(root) {
      EX.busy();
      try {
        this.root = root;
        await this.load();
        this.build(root);
        await this.render(true);
      } finally { EX.done(); }
    }
    update(params) {
      const p = params || {};
      Object.assign(this.st, {
        model: p.model && MODELS_FOR[this.method].includes(p.model) ? p.model : this.st.model, target: p.target || this.st.target, alpha: +p.alpha || this.st.alpha,
        direction: p.direction || 'agg', pair: p.pair || this.st.pair, ioi: p.ioi !== undefined && isFinite(+p.ioi) ? +p.ioi : this.st.ioi,
        trial: p.trial || this.st.trial, map: p.map === '1',
      });
      this.animateNext = true;
      this.render(true);
      return true;
    }
    destroy() { this.seq++; if (this._stopResid) this._stopResid(); }
    build(root) {
      const c = this.cfg;
      this.switchBox = h('div', { class: 'model-switch' });
      this.ledeEl = h('p', { class: 'demo-lede' }, c.lede);
      root.appendChild(h('header', { class: 'demo-head' },
        h('div', {}, h('div', { class: 'demo-num' }, c.num), h('h1', {}, c.title), this.ledeEl), this.switchBox));
      this.hintEl = h('div', { class: 'hint' });
      this.optBox = h('div', { class: 'opts' });
      this.chipBox = h('div', { class: 'chips' });
      root.appendChild(h('div', { class: 'demo-bar' }, h('div', { class: 'bar-left' }, this.hintEl, this.optBox), h('div', { class: 'bar-right' }, h('span', { class: 'label' }, 'Whole network'), this.chipBox)));
      this.promptBox = h('div', { class: 'prompt-line', hidden: true });       // GPT-2: the IOI prompts, token by token
      root.appendChild(this.promptBox);
      this.stageBox = h('div', { class: 'stage' });
      root.appendChild(this.stageBox);
      this.subBox = h('div', { class: 'subpanel' });
      this.mapBox = h('div', { class: 'mapbar' });
      root.appendChild(h('div', { class: 'under-stage' }, this.subBox, this.mapBox));
      this.outBox = h('div', { class: 'outcome' });
      root.appendChild(this.outBox);
    }
    async select(target, opts = {}) {
      this.st.target = target;
      if (opts.direction) this.st.direction = opts.direction;
      this.animateNext = true;
      await this.render(false);
    }
    async setModel(m) {
      const was = this.st.model;
      this.st.model = m; EX.shared.model = m;
      if ((was === 'gpt2') !== (m === 'gpt2')) { this.st.target = this.defaultTarget(); if (this.method === 'patching') this.st.target = m === 'gpt2' ? 'L5H5' : 'ALL-HEADS'; }
      this.animateNext = true;
      await this.render(true);
    }
    /** Presenter hook: apply a scripted state and replay the intervention. */
    async apply(p) { Object.assign(this.st, p); this.animateNext = true; await this.render(true); }

    async render(rebuild) {
      EX.busy();
      try {
        if (!MODELS_FOR[this.method].includes(this.st.model)) this.st.model = 'labram';
        const m = this.st.model;
        if (this.method === 'patching' && m !== 'gpt2') {
          if (this.family() !== 'main' && this.st.direction !== 'agg' && EX.core.directions.find((d) => d.id === this.st.direction).kind !== 'primary') this.st.direction = 'agg';
        }
        if (!this.measuredSet().has(this.st.target)) {
          if (this.method === 'patching' && this.family() !== 'main' && m !== 'gpt2') this.st.target = this.family() === 'residual' ? 'D06-FULL' : `${EX.core.selected_heads[m][0]}/full`;
          if (!this.measuredSet().has(this.st.target)) this.st.target = this.defaultTarget();
          if (!this.measuredSet().has(this.st.target)) { this.st.target = m === 'gpt2' && this.method === 'patching' ? 'L5H5' : 'ALL-HEADS'; }
        }
        this.renderSwitch();
        this.renderBar();
        const key = `${m}|${this.method === 'tracing' ? this.st.alpha : ''}|${this.method === 'patching' ? this.st.direction : ''}`;
        if (rebuild || !this.stack || this.stackKey !== key) { this.buildStack(); this.stackKey = key; }
        this.renderSub();
        await this.loadExample();
        const animate = this.animateNext && !EX.reducedMotion();
        this.animateNext = false;
        this.renderOutcome();
        this.paintMap();
        this.route();
        await this.play(!animate);
      } finally { EX.done(); }
    }
    renderSwitch() {
      this.ledeEl.textContent = this.gpt && this.cfg.ledeG ? this.cfg.ledeG : this.cfg.lede;
      const opts = MODELS_FOR[this.method].map((v) => ({ value: v, label: EX.MODELS[v], title: v === 'gpt2' ? 'GPT-2 small on the IOI language task: a reference, not a controlled comparison' : '' }));
      EX.clear(this.switchBox).appendChild(UI.seg(opts, this.st.model, (v) => this.setModel(v), 'model'));
      if (this.gpt) this.switchBox.appendChild(h('div', { class: 'switch-note' }, 'language-model reference · IOI task'));
    }
    renderBar() {
      const m = this.st.model;
      let hint = this.method === 'patching' && this.family() === 'residual' ? 'Click a dot between two blocks to choose where the signal is copied' : this.cfg.hint;
      if (m === 'gpt2' && this.method === 'zero') hint = 'Click the first FFN or a whole-network shortcut: the four parts zero-ablated in GPT-2';
      if (m === 'gpt2' && this.method === 'patching' && this.family() === 'residual') hint = 'Pick a depth (dot between layers) and a token below: copy that one position of the signal';
      if (m === 'gpt2' && this.method === 'patching' && this.family() !== 'residual') hint = 'Click a head, a layer’s heads, or an FFN to copy it from the source prompt into the base prompt';
      this.hintEl.innerHTML = `<span class="hint-dot"></span>${hint}.`;
      EX.clear(this.optBox);
      if (this.method === 'tracing') {
        this.optBox.append(h('span', { class: 'label' }, 'Noise'), UI.seg([{ value: 3, label: 'moderate (3σ)' }, { value: 5, label: 'strong (5σ)' }], this.st.alpha, (v) => { this.st.alpha = v; this.animateNext = true; this.render(true); }, 'noise level'));
      }
      if (this.method === 'patching') {
        const fam = this.family();
        const g = m === 'gpt2';
        this.optBox.append(h('span', { class: 'label' }, 'Copy'), UI.seg([{ value: 'main', label: 'a part of the model' }, { value: 'residual', label: g ? 'one token of the signal' : 'the signal between blocks' }], fam === 'residual' ? 'residual' : 'main',
          (v) => this.select(v === 'residual' ? (g ? 'r0.pos9' : 'D06-FULL') : g ? 'L5H5' : 'ALL-HEADS'), 'what to copy'));
      }
      A.networkChips(this.chipBox, m, this.measuredSet(), this.st.target, (id) => this.select(id));
      this.chipBox.parentNode.hidden = !this.chipBox.children.length;
      this.renderPromptLine();
    }
    /** GPT-2: the example prompt pair as tokens, with the changed name (position 9) and the two candidate answers. */
    renderPromptLine() {
      const box = this.promptBox;
      box.hidden = !this.gpt;
      EX.clear(box);
      if (!this.gpt) return;
      const P = ioiPair(this.st.ioi), rows = this.method === 'patching' ? [['source', P.source, P.n1], ['base', P.base, P.n2]] : [['base', P.base, P.n2], ['source', P.source, P.n1]];
      const resid = this.method === 'patching' && this.family() === 'residual', pos = resid ? EX.T.info('gpt2', this.st.target).pos : -1;
      box.appendChild(h('div', { class: 'pl-head' }, h('span', { class: 'label' }, `IOI prompt pair ${this.st.ioi + 1} of 120`),
        h('button', { class: 'linkbtn', onclick: () => { this.st.ioi = (this.st.ioi + 1) % 120; this.animateNext = true; this.render(false); } }, '↻ another pair'),
        h('span', { class: 'muted small' }, 'regenerated exactly as in the notebook; outputs per prompt were not saved')));
      for (const [role, toks, ans] of rows) {
        const line = h('div', { class: 'pl-row ' + role }, h('span', { class: 'pl-role' }, role === 'base' ? 'Base prompt' : 'Source prompt'));
        toks.forEach((t, k) => line.appendChild(h('span', { class: 'tok' + (k === 9 ? ' changed' : '') + (k === pos ? ' picked' : ''), title: `position ${k}: ${EX.core.gpt2.pos_labels[k]}`,
          onclick: resid ? () => this.select(`r${EX.T.info('gpt2', this.st.target).depth}.pos${k}`) : null }, h('i', {}, String(k)), t.trim())));
        line.appendChild(h('span', { class: 'pl-ans' }, '→ ', h('b', {}, ans), h('small', {}, ` correct · ${ans === P.n1 ? P.n2 : P.n1} wrong`)));
        box.appendChild(line);
      }
    }
    buildStack() {
      const m = this.st.model, measured = this.archMeasured();
      const tip = (id) => this.tipFor(id);
      let rows;
      if (this.isAbl) rows = [{ label: EX.MODELS[m], solo: true }];
      else if (m === 'gpt2') rows = [{ label: 'Source', labelHTML: '<b>Source prompt</b><span>the other name repeated</span>', cls: 'source' }, { label: 'Base', labelHTML: '<b>Base prompt</b><span>receives the copy</span>', cls: 'base' }];
      else if (this.method === 'tracing') rows = [
        { label: 'Clean', labelHTML: '<b>1 · Clean</b><span>original input</span>' },
        { label: 'Noisy', labelHTML: `<b>2 · Noisy</b><span>noise added (${this.st.alpha}σ)</span>`, cls: 'noisy' },
        { label: 'Restored', labelHTML: '<b>3 · Noisy + one part restored</b><span>click a part here</span>', cls: 'restored' }];
      else rows = [{ label: 'Source', labelHTML: '<b>Source trial</b><span>another movement</span>', cls: 'source' }, { label: 'Base', labelHTML: '<b>Base trial</b><span>receives the copy</span>', cls: 'base' }];
      this.stack = A.stack(this.stageBox, m, rows, {
        measured, tip, compact: rows.length > 1, stateTargets: this.method === 'tracing' ? 'controls' : undefined,
        selectedHeads: this.method === 'patching' ? (m === 'gpt2' ? EX.core.gpt2.top3 : EX.core.selected_heads[m]) : null,
        onSelect: (id) => this.archSelect(id),
        unmeasuredText: m === 'gpt2' ? 'not measured for GPT-2 with this method' : this.method === 'patching' && this.family() === 'residual' ? 'switch to “a part of the model” to copy this' : 'not measured with this method',
      });
      this.stack.model = m;
    }
    archSelect(id) {
      if (this.method === 'patching' && /^L\d\d-(?:[ST]-)?H\d\d$/.test(id) && this.family() === 'selected' && this.st.target.startsWith(id + '/')) return;
      if (this.gpt && this.method === 'patching') {
        if (this.family() === 'selected' && this.st.target.startsWith(id + '|')) return;
        const m = id.match(/^r(\d+)$/);
        if (m) {                                          // a depth: keep the chosen token, or start where the signal is largest at that depth
          const cur = EX.T.info('gpt2', this.st.target);
          const pos = cur.kind === 'residual' ? cur.pos : EX.range(14).reduce((b, t) => (this.val('gpt2', `r${m[1]}.pos${t}`, 'effect') > this.val('gpt2', `r${m[1]}.pos${b}`, 'effect') ? t : b), 0);
          return this.select(`r${m[1]}.pos${pos}`);
        }
      }
      this.select(id);
    }

    // ---- tooltips and effect map -----------------------------------------------------------------------------------------
    tipFor(id) {
      const m = this.st.model;
      if (m === 'gpt2') {
        if (this.method === 'zero') { const v = this.val('gpt2', id, 'ioi_acc'); return isFinite(v) ? `<br>set to zero: IOI accuracy ${f.pct(v, 1)} <span class="tt-k">(240 prompts; chance 50%)</span>` : ''; }
        const d = id.match(/^r(\d+)$/);
        if (d) {
          const best = EX.range(14).reduce((b, t) => (this.val('gpt2', `r${d[1]}.pos${t}`, 'effect') > this.val('gpt2', `r${d[1]}.pos${b}`, 'effect') ? t : b), 0);
          return `<br>largest here: token ${best} (${EX.core.gpt2.pos_labels[best]}), ${f.n(100 * this.val('gpt2', `r${d[1]}.pos${best}`, 'effect'), 0)}% of the gap`;
        }
        const v = this.val('gpt2', id, 'effect');
        return isFinite(v) ? `<br>copied: moves ${f.n(100 * v, 1)}% of the logit gap <span class="tt-k">(120 pairs)</span>` : '';
      }
      if (this.isAbl) { const v = this.val(m, id, 'ba_loss_subject_mean_pp'); return isFinite(v) ? `<br>${this.cfg.verb}: accuracy ${f.s(-v, 1)} points <span class="tt-k">(all trials)</span>` : ''; }
      if (this.method === 'tracing') { const v = this.val(m, id, 'recovery_fixed_pct'); return isFinite(v) ? `<br>restored: undoes ${f.n(v, 0)}% of the noise damage <span class="tt-k">(all trials)</span>` : ''; }
      const r = this.row(m, id, this.st.direction, this.famKey(this.st.direction, id));
      if (!r) return '';
      return `<br>copied: ${f.n(100 * r.t.num(r.i, 'normalized_transfer_pooled'), 0)}% of the class difference transfers <span class="tt-k">(all pairs)</span>`;
    }
    mapSpec() {
      const m = this.st.model, dir = this.st.direction;
      if (m === 'gpt2') {
        if (this.method === 'zero') return null;                     // only four network-level conditions: nothing to map part by part
        if (this.family() === 'residual') {
          const pos = EX.T.info('gpt2', this.st.target).pos;
          return { residual: pos, get: (d) => 100 * this.val('gpt2', `r${d}.pos${pos}`, 'effect'), pos: '#3A5D77', neg: '#9C5A45', vmax: 100,
            label: `logit gap moved by copying token ${pos} (${EX.core.gpt2.pos_labels[pos]}) at each depth (%)`, fmt: (v) => f.n(v, 0) };
        }
        return { gpt2: true, get: (id) => 100 * this.val('gpt2', id, 'effect'), pos: '#3A5D77', neg: '#9C5A45', vmax: 50, label: 'logit gap moved by copying a part (%, 120 pairs)', fmt: (v) => f.n(v, 0) };
      }
      if (this.isAbl) return { get: (id) => this.val(m, id, 'ba_loss_subject_mean_pp'), pos: '#9C5A45', neg: '#3F6683', label: `accuracy lost when a part is ${this.cfg.verb} (points)`, fmt: (v) => f.n(v, 1) };
      if (this.method === 'tracing') return { get: (id) => this.val(m, id, 'recovery_fixed_pct'), pos: '#4A6845', neg: '#9C5A45', vmax: 100, label: 'noise damage undone by restoring a part (%)', fmt: (v) => f.n(v, 0) };
      if (this.family() === 'residual') {
        const info = EX.T.info(m, this.st.target), suf = this.st.target.split('-')[1];
        return { residual: suf, get: (d) => 100 * this.val(m, `D${EX.pad(d)}-${suf}`, 'normalized_transfer_pooled', dir, 'residual'), pos: '#3A5D77', neg: '#9C5A45', vmax: 100, label: `class difference transferred by copying ${info.part === 'full' ? 'the whole signal' : info.part === 'time' ? `second ${info.pos + 1}` : 'this electrode'} at each depth (%)`, fmt: (v) => f.n(v, 0) };
      }
      return { get: (id) => 100 * this.val(m, id, 'normalized_transfer_pooled', dir, this.famKey(dir, id)), pos: '#3A5D77', neg: '#9C5A45', vmax: 100, label: 'class difference transferred by copying a part (%)', fmt: (v) => f.n(v, 0) };
    }
    paintMap() {
      const sp = this.mapSpec(), m = this.st.model, hs = this.stack.handles, rowIdx = this.method === 'tracing' ? 2 : this.method === 'patching' ? 1 : 0;
      EX.clear(this.mapBox);
      hs.forEach((hd) => hd.paint(null));
      if (!sp) return;
      const toggle = h('button', { class: 'toggle' + (this.st.map ? ' on' : ''), 'aria-pressed': String(this.st.map), onclick: () => { this.st.map = !this.st.map; this.route(); this.paintMap(); } },
        h('span', { class: 'knob' }), 'Color every part by its effect');
      this.mapBox.appendChild(toggle);
      if (!this.st.map) return;
      const colors = new Map(), vals = [];
      if (sp.residual !== undefined) {
        for (let d = 0; d <= 12; d++) vals.push([`RES${d}`, sp.get(d)]);
      } else if (sp.gpt2) {
        for (let l = 0; l < 12; l++) { for (const id of A.gptHeads(l)) vals.push([id, sp.get(id)]); vals.push([`ffn${l}`, sp.get(`ffn${l}`)]); }
      } else {
        for (let l = 1; l <= 12; l++) { for (const id of A.headIds(m, l)) vals.push([id, sp.get(id)]); vals.push([`L${EX.pad(l)}-FFN`, sp.get(`L${EX.pad(l)}-FFN`)]); }
      }
      const vmax = sp.vmax || Math.max(...vals.map(([, v]) => Math.abs(v)).filter(isFinite), 1e-9);
      for (const [id, v] of vals) colors.set(id, ramp(v, vmax, sp.pos, sp.neg));
      const own = new Set(A.members(m, this.st.target).concat(EX.T.info(m, this.st.target).head || []));   // the selected part keeps its mark
      for (const k of own) colors.delete(k);
      hs[rowIdx].paint(colors);
      const neg = vals.some(([, v]) => v < 0);
      const grad = `linear-gradient(90deg, ${neg ? ramp(-vmax, vmax, sp.pos, sp.neg) + ', ' : ''}${ramp(0, vmax, sp.pos, sp.neg)}, ${ramp(vmax, vmax, sp.pos, sp.neg)})`;
      this.mapBox.append(h('span', { class: 'legend' }, h('span', { class: 'lg-lbl' }, neg ? '−' + sp.fmt(vmax) : '0'), h('i', { style: { background: grad } }), h('span', { class: 'lg-lbl' }, sp.fmt(vmax) + (sp.vmax ? '+' : '')), h('span', { class: 'muted' }, sp.label)));
    }

    // ---- example trial / pair (local build) -------------------------------------------------------------------------------
    trialSeq() { if (!this._perm) this._perm = permutation(EX.core.trials.trial_id.length, 3407); return this._perm; }
    nextTrial() {
      const T = EX.core.trials.trial_id, cur = T.indexOf(this.st.trial), perm = this.trialSeq(), k = perm.indexOf(cur);
      this.st.trial = T[perm[(k + 1) % perm.length]];
      EX.shared.trial = this.st.trial;
      this.animateNext = true;
      this.render(false);
    }
    pairCandidates() {
      const P = this.pairs, fam = this.famKey(), dir = this.st.direction;
      const ids = this.meta ? this.meta.models[this.st.model].patching[fam].pair_ids : [];
      const set = new Set(ids);
      return P.where((i) => set.has(P.raw(i, 'pair_id')) && (dir === 'agg' ? EX.core.directions.find((d) => d.id === P.raw(i, 'direction')).kind === 'primary' : P.raw(i, 'direction') === dir));
    }
    nextPair() {
      const cand = this.pairCandidates(), P = this.pairs;
      if (!cand.length) return;
      const perm = permutation(cand.length, 7150), cur = cand.findIndex((i) => P.raw(i, 'pair_id') === this.st.pair), k = perm.indexOf(cur);
      this.st.pair = P.raw(cand[perm[(k + 1) % perm.length]], 'pair_id');
      this.animateNext = true;
      this.render(false);
    }
    async loadExample() {
      this.ex = null;
      const meta = this.meta, m = this.st.model;
      if (m === 'gpt2') { this.ex = { kind: 'ioi', k: this.st.ioi, pair: ioiPair(this.st.ioi) }; return; }   // the prompts are known; outputs per prompt were not saved
      if (!meta) return;
      if (this.method === 'patching') {
        const fam = this.famKey(), fp = meta.models[m].patching[fam], P = this.pairs;
        let cand = this.pairCandidates();
        if (!cand.length) return;
        if (!cand.some((i) => P.raw(i, 'pair_id') === this.st.pair)) {
          const pre = cand.find((i) => P.raw(i, 'pair_id') === meta.presets.pair) ?? cand.find((i) => P.raw(i, 'matched_control') === 'True') ?? cand[0];
          this.st.pair = P.raw(pre, 'pair_id');
        }
        const pi = P.find(['pair_id'], [this.st.pair]), k = fp.pair_ids.indexOf(this.st.pair);
        const lg = await EX.load(`logits:${m}/patching/${fam}/${this.st.target}`).catch(() => null);
        const r4 = (a, i) => (a ? Array.from(EX.f32(a).subarray(i * 4, i * 4 + 4)) : null);
        const d = parseDir(P.raw(pi, 'direction'));
        const [eegB, eegS] = await Promise.all([EX.load('eeg:' + P.raw(pi, 'base_trial_id')).catch(() => null), EX.load('eeg:' + P.raw(pi, 'source_trial_id')).catch(() => null)]);
        this.ex = { kind: 'pair', pi, P, bi: d.base, si: d.source, direction: P.raw(pi, 'direction'), base: r4(fp.base_clean, k), source: r4(fp.source_clean, k),
          patched: lg ? r4(lg.real, k) : null, control: lg && P.raw(pi, 'matched_control') === 'True' ? r4(lg.control, k) : null, eegB: eegB && EX.f32(eegB), eegS: eegS && EX.f32(eegS) };
        return;
      }
      if (!this.st.trial) this.st.trial = meta.presets.trial_correct;
      const ti = UI.trialInfo(this.st.trial) || UI.trialInfo(meta.presets.trial_correct), N = EX.core.trials.trial_id.length;
      const eeg = await EX.load('eeg:' + ti.id).catch(() => null);
      const clean = EX.trialRow(meta, m, 'clean', ti.i);
      if (this.method === 'tracing') {
        const a = this.st.alpha, ai = a === 3 ? 0 : 1, C = EX.f32(meta.models[m].corrupted), off = (ai * 3 * N + ti.i) * 4;
        const lg = await EX.load(`logits:${m}/tracing/alpha${a}/${this.st.target}`).catch(() => null);
        this.ex = { kind: 'trial', ti, eeg: eeg && EX.f32(eeg), clean, noisy: Array.from(C.subarray(off, off + 4)), restored: lg ? Array.from(EX.f32(lg).subarray(ti.i * 4, ti.i * 4 + 4)) : null };
      } else {
        const lg = await EX.load(`logits:${m}/${this.method}/${this.st.target}`).catch(() => null);
        this.ex = { kind: 'trial', ti, eeg: eeg && EX.f32(eeg), clean, after: lg ? Array.from(EX.f32(lg).subarray(ti.i * 4, ti.i * 4 + 4)) : null };
      }
    }

    // ---- the intervention, animated ---------------------------------------------------------------------------------------
    outputs() {
      const m = this.st.model, r = this.row(m, this.st.target);
      const n = (c) => (r ? r.t.num(r.i, c) : NaN);
      if (m === 'gpt2' && this.method === 'zero') {
        const b = this.baseG(), b0 = b.t.num(b.i, 'ioi_acc');
        return { before: [{ label: 'correct name', value: b0, chance: 0.5, color: '#89979D', text: f.pct(b0, 1) }],
          after: [{ label: 'correct name', value: n('ioi_acc'), from: b0, ghost: b0, chance: 0.5, color: this.cfg.color, text: f.pct(n('ioi_acc'), 1) }],
          gap: [b.t.num(b.i, 'mean_gap'), n('mean_gap')] };
      }
      if (m === 'gpt2') {
        const fl = n('flip');
        return { source: [{ label: 'its own answer', value: 1, color: '#3A5D77', text: '100%' }],
          base: [{ label: 'source’s answer', value: 0, color: '#3A5D77' }, { label: 'its own answer', value: 1, color: '#89979D' }],
          // one decimal: flips are k / 120, so whole percents can show e.g. 28% + 73% for 27.5% + 72.5%
          patched: [{ label: 'source’s answer', value: fl, from: 0, color: '#3A5D77', strong: true, text: f.pct(fl, 1) },
            { label: 'its own answer', value: 1 - fl, from: 1, color: '#89979D', text: f.pct(1 - fl, 1) }] };
      }
      if (this.isAbl) {
        return { before: CLS.map((c, k) => ({ label: CN[k], value: n(`clean_recall_${c}_frac`), color: '#89979D' })),
          after: CLS.map((c, k) => ({ label: CN[k], value: n(`ablated_recall_${c}_frac`), from: n(`clean_recall_${c}_frac`), ghost: n(`clean_recall_${c}_frac`), color: this.cfg.color })) };
      }
      if (this.method === 'tracing') {
        return { clean: CLS.map((c, k) => ({ label: CN[k], value: n(`clean_recall_${c}_frac`), color: '#89979D' })),
          noisy: CLS.map((c, k) => ({ label: CN[k], value: n(`corrupted_recall_${c}_frac`), ghost: n(`clean_recall_${c}_frac`), color: '#C28D7C' })),
          restored: CLS.map((c, k) => ({ label: CN[k], value: n(`restored_recall_${c}_frac`), from: n(`corrupted_recall_${c}_frac`), ghost: n(`clean_recall_${c}_frac`), color: '#7E9A79' })) };
      }
      const dir = this.st.direction, d = dir === 'agg' ? null : parseDir(dir);
      const lab = d ? [`${CN[d.source]} (source)`, `${CN[d.base]} (own)`, 'another'] : ['source’s movement', 'its own movement', 'another movement'];
      const rr = this.row(m, this.st.target, dir, this.famKey());
      const q = (c) => (rr ? rr.t.num(rr.i, c) : NaN);
      return { source: [{ label: d ? `${CN[d.source]} (own)` : 'its own movement', value: 1, color: '#3A5D77', text: '100%' }],
        base: [{ label: lab[0], value: 0, color: '#3A5D77' }, { label: lab[1], value: 1, color: '#89979D' }, { label: lab[2], value: 0, color: '#B5BEC2' }],
        patched: [{ label: lab[0], value: q('source_flip_rate'), from: 0, ghost: q('control_source_flip_rate'), color: '#3A5D77', strong: true },
          { label: lab[1], value: q('base_retention_rate'), from: 1, ghost: q('control_base_retention_rate'), color: '#89979D' },
          { label: lab[2], value: q('other_flip_rate'), from: 0, ghost: q('control_other_flip_rate'), color: '#B5BEC2' }] };
    }
    async play(instant) {
      const token = ++this.seq, live = () => token === this.seq;
      const wait = (ms) => (instant ? Promise.resolve() : EX.sleep(ms));
      const st = this.stack, hs = st.handles, m = this.st.model, id = this.st.target, info = EX.T.info(m, id), O = this.outputs();
      const at = info.kind === 'selected_head' ? info.head : id;
      const from = A.firstLayer(m, id);
      const shown = this.method === 'tracing' ? [0, 2] : hs.map((_, k) => k);             // runs where the selected part is outlined
      hs.forEach((hd, k) => { hd.clearMarks(); hd.select(shown.includes(k) ? at : null); });
      EX.clear(st.overlay);
      const ex = this.ex, tick = '<b class="tick-key"></b>', sweepFrom = A.sweepStart(m, id);
      if (m === 'gpt2') {
        const P = ex.pair;
        if (this.method === 'zero') {
          const [r] = hs, gap = O.gap;
          r.setInput({ tokens: P.base, changed: 9, answer: P.n2 });
          r.setOutput({ title: 'Answers with the correct name', rows: O.before, note: '240 prompts (base and source) · dashed: 50% chance' });
          await wait(250); if (!live()) return;
          r.mark(id, this.cfg.mark, this.cfg.glyph);
          await r.sweep(sweepFrom, 'tint-recompute', instant ? 0 : 55); if (!live()) return;
          r.setOutput({ title: 'Answers with the correct name', rows: O.after, animate: !instant,
            note: `${tick} before · dashed: 50% chance<br>mean logit gap ${f.n(gap[0], 2)} → ${f.n(gap[1], 2)}` });
        } else {
          const [sr, bs] = hs;
          sr.setInput({ tokens: P.source, changed: 9, answer: P.n1 });
          bs.setInput({ tokens: P.base, changed: 9, answer: P.n2 });
          sr.setOutput({ title: 'Prefers', rows: O.source, note: 'source prompts, all 120 pairs' });
          bs.setOutput({ rows: O.base, note: 'base prompts, before the copy' });
          await wait(300); if (!live()) return;
          bs.mark(at, 'm-donor');
          await A.transfer(st.overlay, st.point(0, at), st.point(1, at), { instant, label: 'copy', fill: '#8CA8BC', color: '#3A5D77' }); if (!live()) return;
          await bs.sweep(sweepFrom, 'tint-recompute', instant ? 0 : 45); if (!live()) return;
          bs.setOutput({ rows: O.patched, animate: !instant, note: 'after the copy (no same-name control in this experiment)' });
        }
      } else if (this.isAbl) {
        const [r] = hs;
        r.setEEG(ex && ex.eeg);
        r.setOutput({ title: 'Correct, per movement', rows: O.before, note: 'share of all 1,734 trials' });
        await wait(250); if (!live()) return;
        r.mark(id, this.cfg.mark, this.cfg.glyph);
        await r.sweep(Math.max(1, from + 1), 'tint-recompute', instant ? 0 : 55); if (!live()) return;
        r.setOutput({ title: 'Correct, per movement', rows: O.after, animate: !instant, note: `all 1,734 trials · ${tick} before` });
      } else if (this.method === 'tracing') {
        const [c, nz, rs] = hs;
        [c, nz, rs].forEach((hd) => hd.setEEG(ex && ex.eeg));
        c.setOutput({ title: 'Correct, per movement', rows: O.clean, note: 'all 1,734 trials' });
        nz.mark('EMB', 'm-noise'); rs.mark('EMB', 'm-noise');
        nz.sweep(1, 'tint-corrupt'); rs.sweep(1, 'tint-corrupt');
        nz.setOutput({ rows: O.noisy, note: `${tick} clean` });
        rs.setOutput({ rows: O.noisy.map((x) => Object.assign({}, x, { color: '#C28D7C' })), note: `${tick} clean` });
        await wait(300); if (!live()) return;
        rs.mark(id === 'EMB' ? 'EMB' : id, 'm-restore');
        await A.transfer(st.overlay, st.point(0, at), st.point(2, at), { instant, label: 'clean copy', fill: '#A6B9A1', color: '#4A6845' }); if (!live()) return;
        await rs.sweep(Math.max(1, from + 1), 'tint-recompute', instant ? 0 : 45); if (!live()) return;
        rs.setOutput({ rows: O.restored, animate: !instant, note: `${tick} clean` });
      } else {
        const [sr, bs] = hs;
        sr.setEEG(ex && ex.eegS); bs.setEEG(ex && ex.eegB);
        sr.setOutput({ title: 'Classified as', rows: O.source, note: 'source trials, all pairs' });
        bs.setOutput({ rows: O.base, note: 'base trials, before the copy' });
        await wait(300); if (!live()) return;
        bs.mark(at, 'm-donor');
        await A.transfer(st.overlay, st.point(0, at), st.point(1, at), { instant, label: 'copy', fill: '#8CA8BC', color: '#3A5D77' }); if (!live()) return;
        await bs.sweep(Math.max(1, from + 1), 'tint-recompute', instant ? 0 : 45); if (!live()) return;
        bs.setOutput({ rows: O.patched, animate: !instant, note: `after the copy · ${tick} control copy` });
      }
      if (!instant) EX.$$('.outcome .reveal', this.root).forEach((e, k) => setTimeout(() => e.classList.add('in'), 120 * k));
      else EX.$$('.outcome .reveal', this.root).forEach((e) => e.classList.add('in'));
    }

    // ---- the result ------------------------------------------------------------------------------------------------------
    renderOutcome() {
      const box = EX.clear(this.outBox), m = this.st.model, info = EX.T.info(m, this.st.target);
      let name = info.label;
      if (info.kind === 'selected_head') {
        const v = info.variant, part = { full: 'all of it (detail pairs)', pattern: 'only where it looks', value: 'only what it reads', 'pattern+value': 'where it looks + what it reads' }[v]
          || (v[0] === 'T' ? `only ${+v.slice(1) - 1}–${v.slice(1)} s` : `only electrode ${EX.core.electrodes[+v.slice(1) - 1]}`);
        name = `${EX.T.info(m, info.head).label} · ${part}`;
      }
      const what = h('div', { class: 'what' }, h('span', { class: 'label' }, 'Selected'), h('b', {}, name), ` · ${m === 'gpt2' && this.method === 'patching' ? 'copied from the source prompt' : this.cfg.verb}`,
        info.study === 'supplement' ? h('span', { class: 'tag' }, 'supplementary experiment: groups A / B are arbitrary halves of the heads') : null,
        m === 'gpt2' ? h('span', { class: 'tag gpt' }, 'GPT-2 small on IOI: a language-model reference, not a controlled comparison') : null);
      box.appendChild(what);
      const grid = h('div', { class: 'cards' + (this.ex ? '' : ' single') });
      box.appendChild(grid);
      if (this.ex) grid.appendChild(m === 'gpt2' ? this.promptCard() : this.exampleCard());
      else if (!this.meta) grid.classList.add('single');
      grid.appendChild(m === 'gpt2' ? this.cohortCardG() : this.cohortCard());
      if (!this.meta && m !== 'gpt2') box.appendChild(h('p', { class: 'small muted', style: 'margin-top:10px' }, 'This version shows the complete results for all trials; single-trial examples are part of the local presentation build.'));
    }
    /** GPT-2: the actual prompt pair, the changed token and the two candidate answers (no per-prompt outputs exist). */
    promptCard() {
      const ex = this.ex, P = ex.pair, card = h('div', { class: 'card reveal' });
      card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'The task: indirect object identification'),
        h('button', { class: 'linkbtn', onclick: () => { this.st.ioi = (this.st.ioi + 1) % 120; this.animateNext = true; this.render(false); } }, '↻ another pair')));
      card.appendChild(h('p', { class: 'say ioi' }, ...P.base.map((t, k) => (k === 9 ? h('mark', {}, t) : t)), ' ', h('span', { class: 'blank' }, P.n2)));
      card.appendChild(h('p', { class: 'say', style: 'font-size:16px;margin-top:-4px' }, `${P.n1} is named twice, so the indirect object, `, h('b', {}, P.n2), ', comes next. ',
        `In the source prompt only the highlighted name changes, to ${P.n2}, and the answer becomes ${P.n1}. The two candidate names make chance 50%.`));
      card.appendChild(h('div', { class: 'fine' }, h('b', {}, 'Measure. '), 'The preference between the two names is the logit difference LD = logit(',
        h('i', {}, P.n1), ') − logit(', h('i', {}, P.n2), '). Patching: the share of the clean LD gap between the prompts that a copied part moves (summed over 120 pairs). ',
        'These are the notebook’s exact prompts, regenerated from its seeded generator; outputs of single prompts were not saved, so no per-prompt numbers are shown.'));
      return card;
    }
    /** GPT-2: the recorded measurement of the selected condition (results/gpt2/). */
    cohortCardG() {
      const card = h('div', { class: 'card cohort reveal' }), r = this.row('gpt2', this.st.target);
      if (!r) { card.appendChild(UI.notice('warn', 'Not measured for GPT-2.')); return card; }
      const n = (c) => r.t.num(r.i, c), src = r.t.path;
      if (this.method === 'zero') {
        const b = this.baseG(), b0 = b.t.num(b.i, 'ioi_acc'), acc = n('ioi_acc'), id = this.st.target;
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'All 120 prompt pairs · 240 prompts')));
        card.appendChild(h('div', { class: 'headline' }, h('div', { class: 'stat' }, h('div', { class: 'v', 'data-headline': '' }, f.s(100 * (acc - b0), 1)), h('div', { class: 'u' }, 'points of accuracy'))));
        const why = id === 'ALL-HEADS' || id === 'ALL-HEADS+ALL-FFN'
          ? 'Exactly chance: without attention no token can read another, so the last token cannot see either name. Base and source prompts then look identical to the model, and exactly one of each pair is answered correctly.'
          : acc < 0.5 ? 'Below chance: the model now mostly picks the wrong name (the mean logit gap reverses).' : 'Above chance but far below the intact model.';
        card.appendChild(h('p', { class: 'say' }, `IOI accuracy goes from ${f.pct(b0, 1)} to `, h('b', {}, f.pct(acc, 1)), ` (chance 50%). ${why}`));
        card.appendChild(accBars([['Intact', b0, '#89979D'], ['Set to zero', acc, this.cfg.color], ['Chance', 0.5, '#D4D1CA']]));
        card.appendChild(h('div', { class: 'fine' }, `Share of the above-chance accuracy lost: ${f.n(100 * (b0 - acc) / (b0 - 0.5), 0)}%. Mean logit gap ${f.n(b.t.num(b.i, 'mean_gap'), 2)} → ${f.n(n('mean_gap'), 2)}. `
          + `Accuracy = mean of base and source prompts answered with the right name; one evaluation of all 240 prompts, without an interval. Source: results/${src}.`));
        return card;
      }
      const eff = n('effect'), sig = r.t.raw(r.i, 'real') === 'True';
      card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'All 120 prompt pairs · one direction (base ← source)')));
      card.appendChild(h('div', { class: 'headline' }, h('div', { class: 'stat' }, h('div', { class: 'v', 'data-headline': '' }, f.n(100 * eff, 1) + '%'), h('div', { class: 'u' }, 'of the logit gap moved'))));
      card.appendChild(h('p', { class: 'say', html: `In <b>${f.pct(n('flip'), 1)}</b> of pairs the base prompt then prefers the source’s answer. `
        + (eff < 0 ? 'A negative effect: copying this part pushes the base prompt further toward its own answer.' : '') }));
      card.appendChild(accBars([['Gap moved', Math.max(0, eff), '#3A5D77'], ['Prompts flipped', n('flip'), '#8CA8BC']]));
      card.appendChild(h('div', { class: 'fine' }, `95% interval ${f.n(100 * n('lo'), 1)} to ${f.n(100 * n('hi'), 1)}% (1,000 bootstrap resamples of the pairs); p = ${f.p(n('p'))} (two-sided bootstrap sign test); `
        + `${sig ? 'significant' : 'not significant'} after Benjamini–Hochberg correction (q = 0.05) within this sweep of ${r.t.n} conditions. `
        + `Effect = Σ ΔLD / Σ clean gap over the 120 pairs. No same-name control was run for GPT-2. Source: results/${src}.`));
      return card;
    }
    sentence(before, after, truth, labels = ['Before', 'After']) {
      const pb = softmax(before), pa = softmax(after), kb = EX.argmax(before), ka = EX.argmax(after);
      const ok = (k) => (k === truth ? '<span class="ok">correct</span>' : '<span class="bad">wrong</span>');
      if (kb === ka) return `The model still answers <b>${CN[ka]}</b> (${ok(ka)}); its confidence goes from ${f.pct(pb[kb], 0)} to ${f.pct(pa[ka], 0)}.`;
      return `The answer changes from <b>${CN[kb]}</b> (${f.pct(pb[kb], 0)}, ${ok(kb)}) to <b>${CN[ka]}</b> (${f.pct(pa[ka], 0)}, ${ok(ka)}).`;
    }
    probBars(runs, truth) {
      const wrap = h('div', { class: 'probs' });
      runs.forEach((r) => {
        if (!r.z) return;
        const p = softmax(r.z), k = EX.argmax(r.z);
        const col = h('div', { class: 'prob-run' }, h('div', { class: 'prob-title' }, r.name));
        p.forEach((v, c) => col.appendChild(h('div', { class: 'prob' + (c === k ? ' top' : '') + (c === truth ? ' truth' : '') }, h('span', { class: 'pl' }, CN[c]),
          h('span', { class: 'pb' }, h('i', { style: { width: `${(100 * v).toFixed(1)}%`, background: r.color } })), h('span', { class: 'pv' }, f.pct(v, 0)))));
        wrap.appendChild(col);
      });
      return wrap;
    }
    exampleCard() {
      const ex = this.ex, card = h('div', { class: 'card reveal' });
      if (ex.kind === 'trial') {
        const ti = ex.ti;
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'One example trial'), h('button', { class: 'linkbtn', onclick: () => this.nextTrial() }, '↻ another trial')));
        card.appendChild(h('div', { class: 'card-sub' }, `Subject ${ti.subject} · actual movement: `, h('b', {}, CN[ti.label])));
        if (this.method === 'tracing') {
          card.appendChild(h('p', { class: 'say', html: ex.restored ? traceSentence(ex, ti.label) : '' }));
          card.appendChild(this.probBars([{ name: 'Clean', z: ex.clean, color: '#89979D' }, { name: 'Noisy', z: ex.noisy, color: '#C28D7C' }, { name: 'Restored', z: ex.restored, color: '#7E9A79' }], ti.label));
        } else {
          card.appendChild(h('p', { class: 'say', html: ex.after ? this.sentence(ex.clean, ex.after, ti.label) : '' }));
          card.appendChild(this.probBars([{ name: 'Before', z: ex.clean, color: '#89979D' }, { name: this.method === 'zero' ? 'Set to zero' : 'Set to average', z: ex.after, color: this.cfg.color }], ti.label));
        }
      } else {
        const P = ex.P, g = (c) => P.raw(ex.pi, c);
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'One example pair'), h('button', { class: 'linkbtn', onclick: () => this.nextPair() }, '↻ another pair')));
        card.appendChild(h('div', { class: 'card-sub' }, `Subject ${g('subject_id')} · source: `, h('b', {}, CN[ex.si]), ' · base: ', h('b', {}, CN[ex.bi])));
        if (ex.patched) {
          const kb = EX.argmax(ex.base), ka = EX.argmax(ex.patched), pa = softmax(ex.patched);
          const msg = ka === ex.si ? `After the copy the base trial is classified as <b>${CN[ka]}</b> (${f.pct(pa[ka], 0)}): it now looks like the source’s movement.`
            : ka === kb ? (Math.abs(pa[ex.si] - softmax(ex.base)[ex.si]) < 0.01 ? `After the copy the base trial is still classified as <b>${CN[ka]}</b> (${f.pct(pa[ka], 0)}); its score for ${CN[ex.si]} barely changes.`
              : `After the copy the base trial is still classified as <b>${CN[ka]}</b> (${f.pct(pa[ka], 0)}); its score for ${CN[ex.si]} moves from ${f.pct(softmax(ex.base)[ex.si], 0)} to ${f.pct(pa[ex.si], 0)}.`)
              : `After the copy the base trial is classified as <b>${CN[ka]}</b> (${f.pct(pa[ka], 0)}), neither its own nor the source’s movement.`;
          card.appendChild(h('p', { class: 'say', html: msg }));
        }
        card.appendChild(this.probBars([{ name: 'Base, before', z: ex.base, color: '#89979D' }, { name: 'Base, after the copy', z: ex.patched, color: '#3A5D77' }, { name: 'Source', z: ex.source, color: '#C6D6DF' }], ex.bi));
      }
      card.appendChild(h('div', { class: 'fine' }, 'Recorded outputs of the experiment for this trial (one example, not evidence on its own).'));
      return card;
    }
    cohortCard() {
      const m = this.st.model, card = h('div', { class: 'card cohort reveal' });
      if (this.isAbl) {
        const r = this.row(m, this.st.target), n = (c) => r.t.num(r.i, c);
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'All 1,734 validation trials · 19 people')));
        card.appendChild(h('div', { class: 'headline' }, h('div', { class: 'stat' }, h('div', { class: 'v', 'data-headline': '' }, f.s(-n('ba_loss_subject_mean_pp'), 1)), h('div', { class: 'u' }, 'points of accuracy'))));
        card.appendChild(h('p', { class: 'say' }, `Balanced accuracy goes from ${f.pct(n('clean_ba_pooled_frac'))} to `, h('b', {}, f.pct(n('ablated_ba_pooled_frac'))), '.'));
        card.appendChild(accBars([['Before', n('clean_ba_pooled_frac'), '#89979D'], [this.method === 'zero' ? 'Set to zero' : 'Set to average', n('ablated_ba_pooled_frac'), this.cfg.color]]));
        const extra = [`Average over the 19 people, 95% interval ${f.s(-n('ba_loss_ci_high_pp'), 1)} to ${f.s(-n('ba_loss_ci_low_pp'), 1)} points.`];
        if (this.method === 'mean') { const zr = this.zeroRow(m, this.st.target); if (zr) extra.push(`Setting it to zero instead: ${f.s(-zr.t.num(zr.i, 'ba_loss_subject_mean_pp'), 1)} points.`); }
        card.appendChild(h('div', { class: 'fine' }, extra.join(' ')));
      } else if (this.method === 'tracing') {
        const r = this.row(m, this.st.target), n = (c) => r.t.num(r.i, c), rec = n('recovery_fixed_pct');
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, 'All 1,734 validation trials · 3 noise draws')));
        card.appendChild(h('div', { class: 'headline' }, h('div', { class: 'stat' }, h('div', { class: 'v', 'data-headline': '' }, f.n(rec, 0) + '%'), h('div', { class: 'u' }, 'of the noise damage undone'))));
        card.appendChild(accBars([['Clean', n('clean_ba_pooled_frac'), '#89979D'], ['Noisy', n('corrupted_ba_pooled_frac'), '#C28D7C'], ['Restored', n('restored_ba_pooled_frac'), '#7E9A79']]));
        const note = rec < 0 ? 'Below 0%: after restoring this part the output is even further from the clean run than the noisy run is.'
          : rec > 100 ? 'Above 100%: restoring this part overshoots the clean run slightly.'
            : EX.T.info(m, this.st.target).scope === 'control' ? 'Check: restoring the whole signal brings everything back (100% by construction).' : '';
        card.appendChild(h('div', { class: 'fine' }, `Balanced accuracy of the three runs. Damage undone = how far the correct-class score moves back from noisy to clean (averaged over people and noise draws). ${note}`));
      } else {
        const dir = this.st.direction, r = this.row(m, this.st.target, dir, this.famKey());
        card.appendChild(h('div', { class: 'card-head' }, h('span', { class: 'label' }, dir === 'agg' ? 'All pairs · average of 4 directions' : `All pairs · ${dirName(dir)}`), this.directionSelect()));
        if (!r) { card.appendChild(UI.notice('warn', 'Not measured for this direction.')); return card; }
        const n = (c) => r.t.num(r.i, c);
        card.appendChild(h('div', { class: 'headline' }, h('div', { class: 'stat' }, h('div', { class: 'v', 'data-headline': '' }, f.n(100 * n('normalized_transfer_pooled'), 0) + '%'), h('div', { class: 'u' }, 'of the class difference transferred'))));
        card.appendChild(h('p', { class: 'say', html: `In <b>${f.pct(n('source_flip_rate'), 0)}</b> of pairs the base trial is then classified as the source’s movement. Copying from another trial of the base’s own movement instead (control): ${isFinite(n('control_source_flip_rate')) ? f.pct(n('control_source_flip_rate'), 1) : '—'}.` }));
        card.appendChild(accBars([['Switched to the source', n('source_flip_rate'), '#3A5D77'], ['Control copy', n('control_source_flip_rate'), '#B5BEC2']]));
        card.appendChild(h('div', { class: 'fine' }, `${f.int(n('n_pairs'))} pairs of trials, both classified correctly by both models. Transferred = how far the base trial’s score difference moves toward the source’s (95% interval ${f.n(100 * n('normalized_transfer_pooled_ci_low'), 0)}–${f.n(100 * n('normalized_transfer_pooled_ci_high'), 0)}%).`
          + (dir !== 'agg' && EX.core.directions.find((d) => d.id === dir).kind !== 'primary' ? ' Exploratory direction: the two trials come from different recording runs.' : '')));
      }
      return card;
    }
    zeroRow(model, target) {
      if (model === 'labram') { const i = this.Z.supp.find(['target_id'], [target]); if (i >= 0) return { t: this.Z.supp, i }; }
      const t = this.Z[model], i = t.find(['target_id'], [target]);
      return i >= 0 ? { t, i } : null;
    }
    directionSelect() {
      const fam = this.family(), opts = [{ value: 'agg', label: 'average of the 4 main directions' }];
      for (const d of EX.core.directions) if (d.kind === 'primary' || fam === 'main') opts.push({ value: d.id, label: dirName(d.id) + (d.kind === 'primary' ? '' : ' (exploratory)') });
      return UI.select(opts, this.st.direction, (v) => { this.st.direction = v; this.st.pair = null; this.animateNext = true; this.render(true); }, { 'aria-label': 'direction', class: 'mini' });
    }

    // ---- progressive options (patching: signal slices, selected heads) ---------------------------------------------------
    renderSub() {
      if (this._stopResid) { this._stopResid(); this._stopResid = null; }      // stop a running depth animation before redrawing
      EX.clear(this.subBox);
      this.subBox.classList.toggle('wide', false);
      if (this.method !== 'patching') return;
      const m = this.st.model, id = this.st.target, info = EX.T.info(m, id);
      if (m === 'gpt2') return this.renderSubG(info);
      if (this.family() === 'residual') {
        const d = info.depth, suf = id.split('-')[1];
        const chip = (s, label) => h('button', { class: 'chip' + (suf === s ? ' on' : ''), onclick: () => this.select(`D${EX.pad(d)}-${s}`) }, label);
        const E = EX.core.electrodes;
        this.subBox.append(h('span', { class: 'label' }, d === 0 ? 'Copy from the signal entering block 1' : `Copy from the signal after block ${d}`),
          chip('FULL', 'all of it'), chip('T1', '0–1 s only'), chip('T2', '1–2 s only'), chip('T3', '2–3 s only'), chip('T4', '3–4 s only'),
          UI.select([{ value: '', label: 'one electrode…' }, ...E.map((e, k) => ({ value: `E${EX.pad(k + 1)}`, label: e }))], /^E\d\d$/.test(suf) ? suf : '', (v) => v && this.select(`D${EX.pad(d)}-${v}`), { 'aria-label': 'electrode', class: 'mini' }),
          h('span', { class: 'muted small' }, 'click another dot between blocks to change where'));
        return;
      }
      const head = info.kind === 'selected_head' ? info.head : info.kind === 'head' && EX.core.selected_heads[m].includes(id) ? id : null;
      if (!head) return;
      const v = info.kind === 'selected_head' ? info.variant : null;
      const go = (x) => this.select(`${head}/${x}`, { direction: EX.core.directions.find((d) => d.id === this.st.direction)?.kind === 'exploratory' ? 'agg' : undefined });
      const chip = (x, label) => h('button', { class: 'chip' + (v === x ? ' on' : ''), onclick: () => go(x) }, label);
      this.subBox.append(h('span', { class: 'label' }, 'This head was studied in detail'),
        chip('full', 'copy all of it'), chip('pattern', 'only where it looks'), chip('value', 'only what it reads'), chip('pattern+value', 'where it looks + what it reads'),
        UI.select([{ value: '', label: 'only part of the trial…' }, ...[1, 2, 3, 4].map((s) => ({ value: `T${s}`, label: `only ${s - 1}–${s} s` })), ...EX.core.electrodes.map((e, k) => ({ value: `E${EX.pad(k + 1)}`, label: `only electrode ${e}` }))],
          v && /^[TE]\d/.test(v) ? v : '', (x) => x && go(x), { 'aria-label': 'part of the trial', class: 'mini' }),
        v ? h('button', { class: 'linkbtn small', onclick: () => this.select(head) }, '← whole-head result (all pairs)') : h('span', { class: 'muted small' }, '(a subset of the pairs)'));
    }
  }

  /** GPT-2 options under the diagram: the residual depth x token explorer, or the top-3 heads' full / pattern / value variants. */
  DemoPage.prototype.renderSubG = function (info) {
    const box = this.subBox, G = EX.core.gpt2;
    if (this.family() === 'residual') {
      box.classList.add('wide');
      const depth = info.depth, pos = info.pos, P = ioiPair(this.st.ioi);
      const val = (d, t) => this.val('gpt2', `r${d}.pos${t}`, 'effect');
      const panel = h('div', { class: 'resgrid' });
      box.appendChild(panel);
      panel.appendChild(h('div', { class: 'rg-head' },
        h('div', {}, h('span', { class: 'label' }, 'Where the difference lives, layer by layer'),
          h('p', { class: 'rg-sub' }, 'Each cell: copy one token’s residual signal at one depth from the source prompt into the base prompt. Darker = more of the logit gap moved. ',
            'Tokens before the changed name (positions 0–8) are identical in both prompts and, with causal attention, can never see it: copying them moves nothing.')),
        h('div', { class: 'rg-ctrl' })));
      const ctrl = EX.$('.rg-ctrl', panel);
      const grid = h('div', { class: 'rg-grid', role: 'grid', 'aria-label': 'residual depth by token position' });
      panel.appendChild(grid);
      // header row: the base prompt's tokens (position 9 differs between the prompts)
      grid.appendChild(h('div', { class: 'rg-corner' }, 'depth'));
      P.base.forEach((t, k) => grid.appendChild(h('div', { class: 'rg-tok' + (k === 9 ? ' changed' : '') + (k === pos ? ' on' : ''), title: `position ${k}: ${G.pos_labels[k]}` },
        h('i', {}, String(k)), k === 9 ? `${P.n1}/${P.n2}` : t.trim())));
      const cells = [];
      for (let d = 0; d <= 12; d++) {
        grid.appendChild(h('div', { class: 'rg-depth' + (d === depth ? ' on' : '') }, d === 0 ? 'embedding' : `after L${d - 1}`));
        for (let t = 0; t < 14; t++) {
          const v = val(d, t), id = `r${d}.pos${t}`;
          const c = h('button', { class: 'rg-cell' + (d === depth && t === pos ? ' on' : ''), style: { background: ramp(v, 1, '#3A5D77', '#9C5A45') }, 'data-target': id, 'aria-label': `${id}: ${f.n(100 * v, 1)}%`,
            onclick: () => this.select(id) }, Math.abs(v) >= 0.05 ? f.n(100 * v, 0) : '');
          c.style.color = Math.abs(v) > 0.55 ? '#FFFFFF' : '#2A363D';
          EX.hover(c, `<b>${EX.T.info('gpt2', id).label}</b><br>${f.n(100 * v, 1)}% of the logit gap moved · flips ${f.pct(this.val('gpt2', id, 'flip'), 1)} of the pairs`);
          cells.push([d, t, c]);
          grid.appendChild(c);
        }
      }
      // play through the depths: watch the influential position move from the changed name to the last token
      const slider = h('input', { type: 'range', min: 0, max: 12, step: 1, value: depth, 'aria-label': 'depth' });
      const lbl = h('span', { class: 'rg-depthlbl' });
      const showDepth = (d) => {
        lbl.textContent = d === 0 ? 'depth 0 · embedding' : `depth ${d} · after layer ${d - 1}`;
        cells.forEach(([dd, , c]) => c.classList.toggle('dim', dd !== d));
        EX.$$('.rg-depth', grid).forEach((e, k) => e.classList.toggle('hl', k === d));
      };
      let timer = null;
      const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = '▶ Play'; cells.forEach(([, , c]) => c.classList.remove('dim')); EX.$$('.rg-depth', grid).forEach((e) => e.classList.remove('hl')); };
      const playBtn = h('button', { class: 'btn small', onclick: () => {
        if (timer) return stop();
        let d = 0; playBtn.textContent = '❚❚ Pause'; showDepth(d); slider.value = d;
        timer = setInterval(() => { d += 1; if (d > 12) { stop(); this.select(`r12.pos${pos}`); return; } slider.value = d; showDepth(d); }, EX.reducedMotion() ? 120 : 700);
      } }, '▶ Play');
      slider.addEventListener('input', () => { if (timer) stop(); showDepth(+slider.value); });
      slider.addEventListener('change', () => this.select(`r${slider.value}.pos${pos}`));
      ctrl.append(playBtn, slider, lbl);
      lbl.textContent = depth === 0 ? 'depth 0 · embedding' : `depth ${depth} · after layer ${depth - 1}`;
      panel.appendChild(h('p', { class: 'rg-foot' }, `Calibration printed by the notebook: copying every position moves ${f.n(100 * G.calibration['copy all at embedding'], 0)}% at the embedding and `
        + `${f.n(100 * G.calibration['copy all at last layer'], 0)}% after the last layer; copying nothing moves ${f.n(100 * G.calibration['copy nothing'], 0)}%. Source: results/gpt2/resid_pos.csv (182 conditions).`));
      this._stopResid = stop;
      return;
    }
    const head = info.kind === 'selected_head' ? info.head : info.kind === 'head' && G.top3.includes(info.id) ? info.id : null;
    if (!head) {
      if (this.family() === 'main') box.appendChild(h('span', { class: 'muted small' }, `The three strongest heads (${G.top3.join(', ')}, marked with a dot) were also split into where they look and what they read: click one.`));
      return;
    }
    const v = info.kind === 'selected_head' ? info.variant : null;
    const chip = (x, label) => h('button', { class: 'chip' + (v === x ? ' on' : ''), onclick: () => this.select(`${head}|${x}`) }, label);
    box.append(h('span', { class: 'label' }, `${head}: one of the 3 strongest heads, studied in detail`),
      chip('full', 'copy all of it'), chip('pattern', 'only where it looks'), chip('value', 'only what it reads'));
    if (v) box.append(h('button', { class: 'linkbtn small', onclick: () => this.select(head) }, '← single-head result'));
  };

  function traceSentence(ex, truth) {
    const say = (z) => { const k = EX.argmax(z), p = softmax(z); return `<b>${CN[k]}</b> (${f.pct(p[k], 0)}, ${k === truth ? '<span class="ok">correct</span>' : '<span class="bad">wrong</span>'})`; };
    return `Clean, the model answers ${say(ex.clean)}. With noise: ${say(ex.noisy)}. With noise and this part restored: ${say(ex.restored)}.`;
  }
  function accBars(items) {
    const wrap = h('div', { class: 'accbars' });
    for (const [label, v, color] of items) wrap.appendChild(h('div', { class: 'acc' }, h('span', { class: 'al' }, label), h('span', { class: 'ab' }, h('i', { style: { width: `${isFinite(v) ? (100 * v).toFixed(1) : 0}%`, background: color } })), h('span', { class: 'av' }, isFinite(v) ? f.pct(v, 1) : '—')));
    return wrap;
  }

  EX.DemoPage = DemoPage;
  EX.pages = EX.pages || {};
  for (const m of ['zero', 'mean', 'tracing', 'patching']) EX.pages[m] = (params) => new DemoPage(m, params);
})();
