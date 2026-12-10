/* Pages 01-04: one page per method (zero ablation, mean ablation, causal tracing, activation patching). Each page: model toggle and
   component selector -> architecture diagram of the aligned runs -> what the intervention changes (with an illustration) -> the
   recorded result of the selected condition (validation, test or both) -> method-specific sections (sections.js).
   Every number is a recorded value of the completed experiments; nothing is recomputed or inferred live. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, s = EX.s, f = EX.f, UI = EX.UI, A = EX.arch, S = EX.store, CH = EX.chart;
  const CLS = ['left_fist', 'right_fist', 'both_fists', 'both_feet'];
  const CN = (EX.CN = ['Left fist', 'Right fist', 'Both fists', 'Both feet']);
  const dirParse = (EX.dirParse = (d) => { const [b, src] = d.split('<-'); return { base: CLS.indexOf(b), source: CLS.indexOf(src) }; });
  const dirName = (EX.dirName = (d) => (d === 'agg' ? 'average of the 4 primary directions' : ((p) => `${CN[p.source]} → ${CN[p.base]}`)(dirParse(d))));
  const KEY = { validation: 'val', test: 'test' };
  const SPL = (sp) => (sp === 'test' ? 'test' : 'validation');

  const CFG = {
    zero: { num: '01', title: 'Zero ablation', def: 'ALL-HEADS', glyph: '0',
      lede: 'Switch a component off by setting its output to zero, and let the rest of the network run as usual. If balanced accuracy drops, the model was relying on that component.' },
    mean: { num: '02', title: 'Mean ablation', def: 'ALL-HEADS', glyph: 'μ',
      lede: 'A gentler removal: replace a component’s output by its average over the training trials, position by position. The typical signal stays; only what is specific to the trial at hand is removed.' },
    tracing: { num: '03', title: 'Causal tracing', def: 'L01-FFN',
      lede: 'Add noise at the input so that the model gets worse, then put back the clean output of one component. If the model recovers, that component carries what the network needs.' },
    patching: { num: '04', title: 'Activation patching', def: 'ALL-HEADS',
      lede: 'Take two trials of different movements from the same person. Copy one component’s output from the source trial into the base trial. If the base trial moves toward the source’s movement, that component carries the class difference.' },
  };
  EX.METHOD_CFG = CFG;

  // ---- shared helpers ------------------------------------------------------------------------------------------------------
  const nRep = (model, id) => { const r = EX.T.rows(model).get(id); return r ? r.n_replaced_values_per_trial : null; };
  EX.labelOf = function (model, id) {
    const info = EX.T.info(model, id);
    return info.label;
  };
  const splitWord = (sp) => (sp === 'test' ? 'test' : 'validation');
  const nTrials = (sp) => EX.core.splits[SPL(sp)].n_trials, nSubj = (sp) => EX.core.splits[SPL(sp)].subjects.length;
  const metricList = (pairs) => { const dl = h('dl', { class: 'metric-list' }); for (const [k, v, cls] of pairs) { if (v === null || v === undefined) continue; dl.append(h('dt', {}, k), h('dd', { class: cls || '', html: v })); } return dl; };
  const ci = (lo, hi, fmt) => (isFinite(lo) && isFinite(hi) ? `95% CI ${fmt(lo)} to ${fmt(hi)}` : '');
  const sig = (q) => (isFinite(q) ? `q = ${f.p(q)}${q < 0.05 ? ' (significant)' : ''}` : '');
  EX.ui2 = { metricList, ci };

  /** Headline: one split (big number) or both (validation | test side by side). spec: {big, unit, ci, name, say} per split */
  function headline(mode, per, cmpExtra) {
    const box = h('div', { class: 'headline' });
    if (mode !== 'comparison') {
      const x = per[mode];
      if (!x) { box.appendChild(UI.notice('warn', 'Not measured for this selection.')); return box; }
      box.append(h('div', { class: 'big', 'data-headline': x.raw === undefined ? '' : x.raw, 'data-split': mode }, x.big, h('small', {}, x.unit)),
        h('div', { class: 'unit' }, x.name), x.ci ? h('div', { class: 'ci' }, x.ci) : null, x.say ? h('p', { class: 'say', html: x.say }) : null);
      return box;
    }
    const pb = h('div', { class: 'pair-big' });
    for (const sp of EX.SPLITS) {
      const x = per[sp];
      pb.appendChild(h('div', {}, h('div', { class: 'tag' }, h('span', { class: 'mk ' + KEY[sp] }), EX.SPLIT_LABEL[sp]),
        x ? h('div', { class: 'big', 'data-headline': x.raw === undefined ? '' : x.raw, 'data-split': sp }, x.big, h('small', {}, x.unit)) : h('div', { class: 'big' }, '—'),
        x && x.ci ? h('div', { class: 'ci' }, x.ci) : null));
    }
    box.append(pb, h('div', { class: 'unit', style: 'margin-top:6px' }, per.validation ? per.validation.name : ''));
    if (cmpExtra) box.appendChild(cmpExtra);
    return box;
  }
  /** Replication facts of one condition from conditions.csv.gz. */
  function cmpFacts(row, fmt, unit) {
    if (!row) return h('p', { class: 'say muted' }, 'This aggregate has no per-condition test (it averages the four primary directions); compare the two intervals.');
    const t = row.t, i = row.i, b = (c) => t.raw(i, c) === 'True';
    const items = [
      ['Test − validation', `${f.s(t.num(i, 'difference'), Math.abs(t.num(i, 'difference')) < 0.1 ? 3 : 2)} ${unit}`],
      ['Same sign on both splits', b('same_sign') ? 'yes' : '<b>no</b>'],
      ['Test value inside the validation 95% CI', b('test_in_validation_ci') ? 'yes' : 'no'],
      ['Significant on validation', isFinite(t.num(i, 'validation_q')) ? `${b('validation_significant') ? 'yes' : 'no'} (q = ${f.p(t.num(i, 'validation_q'))})` : (b('validation_significant') ? 'yes' : 'no (no test for this row)')],
      ['Significant on test', isFinite(t.num(i, 'test_q')) ? `${b('test_significant') ? 'yes' : 'no'} (q = ${f.p(t.num(i, 'test_q'))})` : (b('test_significant') ? 'yes' : 'no (no test for this row)')],
      ['Replicated (significant on both, same sign)', b('replicated') ? '<b>yes</b>' : 'no'],
    ];
    const box = h('div', {});
    box.appendChild(metricList(items));
    box.appendChild(h('p', { class: 'small muted', style: 'margin:8px 0 0' }, `Statistic: ${t.raw(i, 'unit')}. Significant = q < 0.05 within the predeclared test family (BH). Source: results_test/validation_vs_test/conditions.csv.gz.`));
    return box;
  }
  EX.cmpFacts = cmpFacts;

  class MethodPage {
    constructor(method, params) {
      this.method = method;
      this.cfg = CFG[method];
      this.st = this.stateFrom(params || {});
      this.seq = 0;
    }
    stateFrom(p) {
      const st = { model: p.model === 'cbramod' || p.model === 'labram' ? p.model : EX.shared.model || 'labram', target: p.target || this.cfg.def,
        alpha: +p.alpha === 5 ? 5 : 3, direction: p.direction || 'agg', donor: p.donor === 'control' ? 'control' : 'source', map: p.map === '1' };
      Object.assign(st, EX.sections.stateFrom(this.method, p));
      return st;
    }
    get mode() { return EX.shared.split; }
    routeParams() {
      const s0 = this.st;
      return Object.assign({ model: s0.model, target: s0.target, split: this.mode !== 'validation' ? this.mode : undefined,
        alpha: this.method === 'tracing' ? s0.alpha : undefined, direction: this.method === 'patching' && s0.direction !== 'agg' ? s0.direction : undefined,
        donor: this.method === 'patching' && s0.donor === 'control' ? 'control' : undefined, map: s0.map ? 1 : undefined }, EX.sections.routeParams(this.method, s0));
    }
    route() { EX.go(this.method, this.routeParams(), true, true); }

    async mount(root) {
      EX.busy();
      try {
        this.root = root;
        this.build(root);
        await this.render();
      } finally { EX.done(); }
    }
    update(params) {
      const p = params || {};
      const next = this.stateFrom(p);
      Object.assign(this.st, next);
      this.render();
      return true;
    }
    destroy() { this.seq++; }
    async apply(p) { Object.assign(this.st, p); if (p.model) EX.shared.model = p.model; await this.render(); }
    set(p) { Object.assign(this.st, p); if (p.model) EX.shared.model = p.model; this.render(); }

    build(root) {
      const c = this.cfg;
      this.splitNote = h('div', { class: 'split-note' });
      root.appendChild(h('header', { class: 'page-head' }, h('div', {}, h('div', { class: 'page-num' }, c.num), h('h1', {}, c.title), h('p', { class: 'lede' }, c.lede)), this.splitNote));
      this.ctlBox = h('div', { class: 'controls', role: 'toolbar', 'aria-label': 'experiment settings' });
      root.appendChild(this.ctlBox);
      this.figBox = h('div', { class: 'figure-scroll' });
      root.appendChild(h('div', { class: 'figure' }, this.figBox));
      this.footBox = h('div', { class: 'fig-foot' });
      root.appendChild(this.footBox);
      this.encBox = h('details', { class: 'more', style: 'margin-top:0' });
      root.appendChild(this.encBox);
      this.expBox = h('div', { class: 'explain' });
      root.appendChild(this.expBox);
      this.resBox = h('div', { class: 'results', 'data-results': this.method });
      root.appendChild(this.resBox);
      this.secBox = h('div', {});
      root.appendChild(this.secBox);
      const ref = { zero: ['GPT-2 small, a language model with a known attention circuit, went through zero ablation too (all heads, all MLPs, the first MLP) → ', 'zero'],
        patching: ['The same activation patching on GPT-2 small: single heads, whole blocks, the residual stream token by token, pattern versus value → ', 'heads'] }[this.method];
      if (ref) root.appendChild(h('p', { class: 'ref-note' }, 'Reference: ' + ref[0], h('a', { href: EX.hashFor('gpt2', { sec: ref[1] }) }, 'GPT-2 reference')));
    }
    /** Tables needed for the current mode. */
    async ensure() {
      const keys = [], sps = S.splitsFor(this.mode);
      for (const sp of sps) {
        if (this.method === 'zero' || this.method === 'mean') {
          keys.push(['ablation', sp, this.method], ['ablationSubjects', sp, this.method], ['collective', sp]);
          if (this.method === 'mean') keys.push(['ablation', sp, 'zero'], ['zeroVsMean', sp, 'cbramod'], ['zeroVsMean', sp, 'labram']);
        } else if (this.method === 'tracing') keys.push(['tracing', sp], ['tracingSubjects', sp], ['collective', sp]);
        else keys.push(['patching', sp, 'main_primary'], ['patching', sp, 'main_exploratory'], ['collective', sp]);
      }
      if (this.mode === 'comparison') keys.push(['comparison'], ['agreement']);
      await S.ready(keys);
    }
    normalize() {
      const s0 = this.st;
      if (this.method === 'tracing' && (s0.target === 'EMB' || /-STATE$/.test(s0.target))) { s0.depth = s0.target === 'EMB' ? 0 : +s0.target.slice(1, 3); s0.target = this.cfg.def; }
      if (!A.fromTarget(s0.model, s0.target)) s0.target = this.cfg.def;
      if (this.method === 'patching' && s0.direction !== 'agg' && !EX.core.directions.some((d) => d.id === s0.direction)) s0.direction = 'agg';
    }

    async render() {
      const token = ++this.seq;
      EX.busy();
      try {
        this.normalize();
        await this.ensure();
        if (token !== this.seq) return;
        this.renderSplitNote();
        this.renderControls();
        this.renderFigure();
        this.renderExplain();
        this.renderResults();
        await EX.sections.render(this, this.secBox);
        this.route();
      } catch (e) {
        console.error(e);
        EX.clear(this.resBox).appendChild(UI.notice('warn', `This view could not be drawn: ${EX.esc(e.message)}`));
      } finally { EX.done(); }
    }
    renderSplitNote() {
      const m = this.mode, el = EX.clear(this.splitNote);
      if (m === 'comparison') el.innerHTML = '<b>Validation vs test</b>: every number shown for both splits, with replication.';
      else el.innerHTML = `<b>${m === 'test' ? 'Held-out test split' : 'Validation split'}</b> · ${f.int(nTrials(m))} trials, ${nSubj(m)} people · ${m === 'test' ? 'run once with the validation-selected settings' : 'used to develop the analysis'}`;
    }

    // ---- controls ---------------------------------------------------------------------------------------------------------
    renderControls() {
      const box = EX.clear(this.ctlBox), m = this.st.model, sel = A.fromTarget(m, this.st.target);
      box.appendChild(UI.ctl('Model', UI.seg([{ value: 'cbramod', label: 'CBraMod' }, { value: 'labram', label: 'LaBraM-Base' }], m, (v) => this.switchModel(v), 'model')));
      box.appendChild(h('span', { class: 'ctl-sep' }));
      const kinds = A.kinds(m), k = kinds.find((x) => x.k === sel.kind);
      box.appendChild(UI.ctl('Component', UI.select(kinds.map((x) => ({ value: x.k, label: x.label })), sel.kind, (v) => this.setSel({ kind: v }), { 'aria-label': 'component', 'data-ctl': 'kind' })));
      if (k.layer) box.appendChild(UI.ctl('Layer', UI.select(EX.range(12).map((i) => ({ value: i + 1, label: String(i + 1) })), sel.layer, (v) => this.setSel({ layer: +v }), { 'aria-label': 'layer', 'data-ctl': 'layer' })));
      if (k.head) box.appendChild(UI.ctl('Head', UI.select(A.headChoices(m), sel.head, (v) => this.setSel({ head: v }), { 'aria-label': 'head', 'data-ctl': 'head' })));
      if (k.group) box.appendChild(UI.ctl('Group', UI.seg(A.groupChoices(m), sel.group, (v) => this.setSel({ group: v }), 'head group')));
      if (this.method === 'tracing') {
        box.appendChild(h('span', { class: 'ctl-sep' }));
        box.appendChild(UI.ctl('Noise', UI.seg([{ value: 3, label: '3σ' }, { value: 5, label: '5σ' }], this.st.alpha, (v) => this.set({ alpha: +v }), 'noise level')));
      }
      if (this.method === 'patching') {
        box.appendChild(h('span', { class: 'ctl-sep' }));
        const opts = [{ value: 'agg', label: 'Average of the 4 primary directions' },
          { group: 'Primary (same recording run)', options: EX.core.directions.filter((d) => d.kind === 'primary').map((d) => ({ value: d.id, label: dirName(d.id) })) },
          { group: 'Exploratory (different runs)', options: EX.core.directions.filter((d) => d.kind !== 'primary').map((d) => ({ value: d.id, label: dirName(d.id) })) }];
        box.appendChild(UI.ctl('Direction', UI.select(opts, this.st.direction, (v) => this.set({ direction: v }), { 'aria-label': 'class direction (source → base)', 'data-ctl': 'direction' })));
        box.appendChild(UI.ctl('Donor', UI.seg([{ value: 'source', label: 'Different class' }, { value: 'control', label: 'Same-class control' }], this.st.donor, (v) => this.set({ donor: v }), 'donor')));
      }
    }
    setSel(p) {
      const m = this.st.model, cur = A.fromTarget(m, this.st.target) || {};
      const next = Object.assign({ layer: 1 }, cur, p);
      if (p.kind && p.kind !== cur.kind) { if (!next.layer) next.layer = 1; }
      if (next.kind === 'head' && !next.head) next.head = A.headChoices(m)[0].value;
      if (/group/.test(next.kind) && !next.group) next.group = A.groupChoices(m)[0].value;
      this.set({ target: A.toTarget(m, next) });
    }
    switchModel(v) {
      const cur = A.fromTarget(this.st.model, this.st.target) || { kind: 'net_heads' };
      const next = { kind: cur.kind, layer: cur.layer || 1 };
      if (cur.kind === 'head') next.head = A.headChoices(v)[0].value;
      if (/group/.test(cur.kind)) next.group = A.groupChoices(v)[cur.group === 'T' || cur.group === 'B' ? 1 : 0].value;
      this.set({ model: v, target: A.toTarget(v, next) });
    }
    pick(key) {
      if (/-FFN$/.test(key)) return this.set({ target: key });
      if (/^L\d\d-/.test(key)) return this.set({ target: key });
    }

    // ---- values of single components (tooltips, effect map, context charts) -----------------------------------------------
    /** Recorded headline value of a target on a split (zero / mean: BA loss pp; tracing: recovery %; patching: transfer fraction). */
    value(sp, model, id, o = {}) {
      const col = o.col;
      if (this.method === 'zero' || this.method === 'mean') { const r = S.abl(sp, this.method, model, id); return r ? r.t.num(r.i, col || 'ba_loss_subject_mean_pp') : NaN; }
      if (this.method === 'tracing') { const r = S.trcFast(sp, model, id, o.alpha || this.st.alpha); return r ? r.t.num(r.i, col || 'recovery_fixed_pct') : NaN; }
      const r = S.pat(sp, model, id, o.direction || this.st.direction); return r ? r.t.num(r.i, col || (this.st.donor === 'control' ? 'normalized_control_matched_pooled' : 'normalized_transfer_pooled')) : NaN;
    }
    valueFmt(v) {
      if (!isFinite(v)) return 'not measured';
      if (this.method === 'zero' || this.method === 'mean') return `${S.fmt.pp(v)} pp BA loss`;
      if (this.method === 'tracing') return `${S.fmt.rec(v)}% recovery`;
      return `${S.fmt.pct(v)}% of the gap`;
    }
    tip(key) {
      const sp = this.mode === 'comparison' ? 'validation' : this.mode, m = this.st.model;
      const v = this.value(sp, m, key);
      const extra = this.mode === 'comparison' ? ` · test ${this.valueFmt(this.value('test', m, key))}` : '';
      return `<br>${this.mode === 'comparison' ? 'validation ' : ''}${this.valueFmt(v)}${extra}<br><span class="tt-k">click to select</span>`;
    }

    // ---- the figure ---------------------------------------------------------------------------------------------------------
    rowsOut() {
      const m = this.st.model, id = this.st.target, sps = S.splitsFor(this.mode), cmp = this.mode === 'comparison';
      const item = (sp, text) => ({ key: cmp ? KEY[sp] : null, text });
      if (this.method === 'zero' || this.method === 'mean') {
        return [{ role: 'single', label: EX.MODELS[m], sub: this.method === 'zero' ? 'selected output set to 0' : 'selected output → training mean',
          out: { title: 'balanced accuracy', items: sps.map((sp) => { const r = S.abl(sp, this.method, m, id); return item(sp, r ? `${S.fmt.ba(r.t.num(r.i, 'clean_ba_pooled_frac'))} → ${S.fmt.ba(r.t.num(r.i, 'ablated_ba_pooled_frac'))}` : '—'); }) } }];
      }
      if (this.method === 'tracing') {
        const a = this.st.alpha, rr = (sp) => S.trcFast(sp, m, id, a);
        const col = (c) => sps.map((sp) => { const r = rr(sp); return item(sp, r ? S.fmt.ba(r.t.num(r.i, c)) : '—'); });
        return [{ role: 'clean', label: 'Clean run', sub: 'original input', out: { title: 'balanced accuracy', items: col('clean_ba_pooled_frac') } },
          { role: 'corrupt', label: 'Corrupted run', sub: `noise ${a}σ at the input`, out: { items: col('corrupted_ba_pooled_frac') } },
          { role: 'restore', label: 'Restored run', sub: 'noisy + one clean copy', out: { items: col('restored_ba_pooled_frac') } }];
      }
      const d = this.st.direction, p = d === 'agg' ? null : dirParse(d), ctl = this.st.donor === 'control';
      const flip = sps.map((sp) => { const r = S.pat(sp, m, id, d); return item(sp, r ? `${S.fmt.pct(r.t.num(r.i, ctl ? 'control_source_flip_rate' : 'source_flip_rate'))}%` : '—'); });
      return [{ role: 'source', label: ctl ? 'Same-class donor' : 'Source trial', sub: ctl ? (p ? `${CN[p.base]}, another trial` : 'base’s own class, another trial') : (p ? CN[p.source] : 'other movement'),
        out: { title: ctl ? 'donor class' : 'classified as', items: [{ text: ctl ? 'base’s own class' : 'source class' }] } },
      { role: 'base', label: 'Base trial', sub: p ? `${CN[p.base]}, receives the copy` : 'receives the copy', out: { title: 'now classified as source', items: flip } }];
    }
    effects() {
      if (!this.st.map) return null;
      const m = this.st.model, sp = this.mode === 'comparison' ? 'validation' : this.mode, vals = new Map();
      for (let l = 1; l <= 12; l++) { for (const k of A.headKeys(m, l)) vals.set(k, this.value(sp, m, k)); vals.set(`L${EX.pad(l)}-FFN`, this.value(sp, m, `L${EX.pad(l)}-FFN`)); }
      const fin = [...vals.values()].filter(isFinite);
      const vmax = this.method === 'tracing' ? 100 : Math.max(...fin.map(Math.abs), 1e-9);
      const row = this.method === 'zero' || this.method === 'mean' ? 0 : this.method === 'tracing' ? 2 : 1;
      this.mapInfo = { vmax, neg: fin.some((v) => v < 0), sp };
      return { row, get: (k) => vals.get(k), color: (v) => CH.div(v, vmax) };
    }
    renderFigure() {
      const m = this.st.model, id = this.st.target, rows = this.rowsOut();
      const o = { model: m, rows, sel: A.members(m, id), onPick: (k) => this.pick(k), tip: (k) => this.tip(k), effects: this.effects(), alpha: this.st.alpha, glyph: this.cfg.glyph };
      if (this.method === 'tracing') Object.assign(o, { src: 0, dst: 2, copyLabel: 'clean copy' });
      if (this.method === 'patching') Object.assign(o, { src: 0, dst: 1, copyLabel: 'copy' });
      A.stack(this.figBox, o);
      // legend + effect map
      const foot = EX.clear(this.footBox), names = A.groupNames(m);
      const lg = h('span', { class: 'legend' },
        h('span', { class: 'k' }, h('span', { class: 'sw', style: 'background:var(--slate)' }), `${m === 'cbramod' ? 'spatial heads (S)' : 'heads 1–5 (A)'}`),
        h('span', { class: 'k' }, h('span', { class: 'sw', style: 'background:var(--sage)' }), `${m === 'cbramod' ? 'temporal heads (T)' : 'heads 6–10 (B)'}`),
        h('span', { class: 'k' }, h('span', { class: 'sw', style: 'background:var(--sand)' }), 'FFN'),
        h('span', { class: 'k' }, h('span', { class: 'sw', style: 'background:var(--terra)' }), this.method === 'tracing' ? 'restored (clean copy)' : this.method === 'patching' ? 'receives the copy' : 'intervened'),
        this.method === 'tracing' ? h('span', { class: 'k' }, h('span', { class: 'sw noise' }), 'corrupted activations') : null,
        this.method === 'tracing' || this.method === 'patching' ? h('span', { class: 'k' }, h('span', { class: 'sw ring' }), 'copied from') : null);
      foot.appendChild(lg);
      const right = h('span', { style: 'display:inline-flex;gap:14px;align-items:center;flex-wrap:wrap' });
      if (this.st.map && this.mapInfo) {
        const what = this.method === 'zero' || this.method === 'mean' ? 'BA loss (pp)' : this.method === 'tracing' ? 'margin recovery (%)' : 'normalized transfer';
        const fmt = (v) => (this.method === 'patching' ? S.fmt.pct(v) + '%' : this.method === 'tracing' ? f.n(v, 0) + '%' : f.n(v, 1));
        right.appendChild(h('span', { class: 'ramp' }, this.mapInfo.neg ? fmt(-this.mapInfo.vmax) : '0', h('i', { style: `background:${CH.rampCSS(this.mapInfo.vmax, this.mapInfo.neg)}` }), fmt(this.mapInfo.vmax) + (this.method === 'tracing' ? '+' : ''),
          h('span', { class: 'muted' }, `${what} of each head and FFN alone${this.mode === 'comparison' ? ' (validation)' : ''}`)));
      }
      right.appendChild(UI.toggle('Colour every head and FFN by its own effect', this.st.map, (v) => this.set({ map: v })));
      foot.appendChild(right);
      // encoder explanation (branching diagram), collapsed by default
      const enc = EX.clear(this.encBox);
      enc.appendChild(h('summary', {}, `How ${EX.MODELS[m]} encodes the input: ${m === 'cbramod' ? 'two branches (time-domain CNN + FFT spectrum) and a positional convolution' : 'a temporal convolution plus class token and electrode / time embeddings'}`));
      enc.appendChild(h('div', { class: 'two', style: 'padding:4px 0 16px' }, h('div', { class: 'illus' }, A.encoderFigure(m, { noise: this.method === 'tracing' })),
        h('div', {}, h('p', { style: 'margin:0 0 8px' }, A.encoderText[m]), h('p', { class: 'small muted', style: 'margin:0' }, m === 'cbramod' ? 'The other model (LaBraM-Base) uses a single temporal convolution and learned embeddings instead.' : 'The other model (CBraMod) uses two branches, a time-domain CNN and the FFT spectrum, and a convolutional positional encoding.'))));
    }

    // ---- what the intervention changes ---------------------------------------------------------------------------------
    renderExplain() {
      const box = EX.clear(this.expBox), m = this.st.model, id = this.st.target, info = EX.T.info(m, id), sp = this.mode === 'test' ? 'test' : 'validation';
      const label = info.label, n = nRep(m, id);
      const nh = info.heads.length, nf = info.ffn.length;
      const comp = [nh ? `${nh} head${nh > 1 ? 's' : ''}` : null, nf ? `${nf} FFN${nf > 1 ? 's' : ''}` : null].filter(Boolean).join(' + ');
      let what, facts = [];
      const supp = S.isSupp(m, id) ? h('span', {}, ' ', UI.badge('supp', 'head-group supplement', 'groups A / B are fixed, arbitrary halves of the heads, not spatial or temporal heads')) : null;
      if (this.method === 'zero') what = `Every value of <b>${EX.esc(label)}</b> is set to <b>0</b> in each trial; all other components run unchanged and everything after it is recomputed.`;
      else if (this.method === 'mean') what = `Each value of <b>${EX.esc(label)}</b> is replaced by its <b>average at the same position over the 6,300 training trials</b>. The typical signal stays; what is specific to the trial is removed.`;
      else if (this.method === 'tracing') what = `Noise of <b>${this.st.alpha}σ</b> is added at the corruption site (${m === 'cbramod' ? 'after the patch embedding and its positional encoding' : 'after the temporal convolution, before the class token and embeddings'}); then the clean output of <b>${EX.esc(label)}</b>, recorded in the clean run of the same trial, is put back into the noisy run.`;
      else {
        const d = this.st.direction, p = d === 'agg' ? null : dirParse(d);
        what = this.st.donor === 'control'
          ? `<b>Control:</b> the output of <b>${EX.esc(label)}</b> is copied from another trial of the base trial’s <b>own class</b>${p ? ` (${CN[p.base]})` : ''}, same person. A shift here is not class information; subtracting it gives the same-class-adjusted transfer.`
          : `In a pair of trials from the same person, the output of <b>${EX.esc(label)}</b> is copied from the source trial${p ? ` (<b>${CN[p.source]}</b>)` : ''} into the base trial${p ? ` (<b>${CN[p.base]}</b>)` : ''}; the rest of the base trial stays as it was.`;
      }
      if (comp) facts.push(['components', comp]);
      if (n && this.method !== 'patching' && this.method !== 'tracing') facts.push(['values replaced per trial', f.int(n)]);
      if (n && (this.method === 'tracing' || this.method === 'patching')) facts.push([this.method === 'tracing' ? 'values restored per trial' : 'values copied per trial', f.int(n)]);
      if (this.method === 'tracing') { const nz = EX.core.splits[sp].noise[m]; facts.push(['noise SD', `${f.n(nz.noise_std['alpha' + this.st.alpha], 4)} (= ${this.st.alpha} × σ ${f.n(nz.sigma, 4)})`], ['draws', nz.n_draws]); }
      if (this.method === 'patching') {
        const sps = S.splitsFor(this.mode), rs = sps.map((x) => S.pat(x, m, id, this.st.direction));
        if (rs.every(Boolean)) facts.push([sps.length > 1 ? 'pairs (validation / test)' : 'pairs', rs.map((r) => f.int(r.t.num(r.i, 'n_pairs'))).join(' / ')],
          ['with a matched control', rs.map((r) => f.int(r.t.num(r.i, 'n_matched'))).join(' / ')]);
      } else facts.push([this.mode === 'comparison' ? 'trials (validation / test)' : 'trials', this.mode === 'comparison' ? `${f.int(nTrials('validation'))} / ${f.int(nTrials('test'))}` : f.int(nTrials(sp))]);
      const left = h('div', {}, h('div', { class: 'label' }, 'What this intervention changes'), h('p', { class: 'what', html: what }, supp),
        h('div', { class: 'facts' }, ...facts.map(([k, v]) => h('span', {}, `${k}: `, h('b', {}, String(v))))));
      box.append(left, this.illustration());
    }
    illustration() {
      const wrap = h('div', { class: 'illus' });
      if (this.method === 'tracing') {
        wrap.append(h('div', { class: 'label', style: 'margin-bottom:4px' }, `Corruption site · ${EX.MODELS[this.st.model]}`), A.encoderFigure(this.st.model, { noise: true }),
          h('p', { class: 'small muted', style: 'margin:4px 0 0' }, 'The two models are corrupted at different points of their encoders (marked). σ is each model’s own SD of the clean patch embedding over the training trials; both models use the same multipliers α = 3 and 5.'));
        return wrap;
      }
      if (this.method === 'patching') return EX.sections.pairIllustration(this);
      return EX.sections.activationIllustration(this, wrap);
    }

    // ---- results -------------------------------------------------------------------------------------------------------------
    renderResults() {
      const box = EX.clear(this.resBox), m = this.st.model, id = this.st.target;
      const head = h('div', { class: 'res-head' }, h('h2', {}, `Result · ${EX.labelOf(m, id)}`), h('span', { class: 'muted' }, EX.MODELS[m]),
        ...S.splitsFor(this.mode).map((sp) => UI.splitBadge(sp)), S.isSupp(m, id) ? UI.badge('supp', 'supplement') : null,
        this.method === 'tracing' ? UI.badge('', `α = ${this.st.alpha}`) : null, this.method === 'patching' ? UI.badge('', dirName(this.st.direction)) : null);
      box.appendChild(head);
      const ctx = { model: m, target: id, mode: this.mode, alpha: this.st.alpha, direction: this.st.direction, donor: this.st.donor, page: this };
      if (this.method === 'zero' || this.method === 'mean') EX.results.ablation(box, this.method, ctx);
      else if (this.method === 'tracing') EX.results.tracing(box, ctx);
      else EX.results.patching(box, ctx);
    }
  }

  // ===== result renderers (also used by the sections: residual and selected-head patching, depth controls) ===================
  const R = (EX.results = {});
  const fmtFor = { pp: (v) => f.n(v, 1) + ' pp', pct: (v) => f.n(100 * v, 1) + '%', rec: (v) => f.n(v, 0) + '%', logit: (v) => f.n(v, 3) };

  /** Context plot: the same component kind across layers / heads / network-wide targets, for one or both splits. */
  R.context = function (el, ctx, o) {
    const m = ctx.model, sel = A.fromTarget(m, ctx.target), sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison';
    if (!sel) return false;
    const val = (sp, id) => o.get(sp, id), lo = (sp, id) => (o.lo ? o.lo(sp, id) : NaN), hi = (sp, id) => (o.hi ? o.hi(sp, id) : NaN);
    if (sel.kind === 'head') {
      const heads = A.headChoices(m);
      if (!cmp) {
        const sp = sps[0], vals = [];
        const v = (i, j) => val(sp, A.toTarget(m, { kind: 'head', layer: i + 1, head: heads[j].value }));
        for (let i = 0; i < 12; i++) for (let j = 0; j < heads.length; j++) vals.push(v(i, j));
        const vmax = o.vmax || Math.max(...vals.filter(isFinite).map(Math.abs), 1e-9);
        el.append(h('div', { class: 'plot-title' }, `Every single head of ${EX.MODELS[m]}`), h('div', { class: 'plot-sub' }, `${o.what} · layer (rows) × head (columns) · click a cell to select it`));
        const g = h('div', {}); el.appendChild(g);
        CH.grid(g, { rows: EX.range(12).map((i) => String(i + 1)), cols: heads.map((x) => (m === 'cbramod' ? x.value.replace('-H0', '') : x.value.replace('H0', '').replace('H', ''))), labelW: 26, maxCell: 40, aspect: 0.55,
          value: v, color: (x) => CH.div(x, vmax), sel: { i: sel.layer - 1, j: heads.findIndex((x) => x.value === sel.head) },
          tip: (i, j, x) => `<b>Layer ${i + 1} · ${heads[j].label}</b><br>${o.fmt(x)}`, onPick: (i, j) => ctx.page && ctx.page.set({ target: A.toTarget(m, { kind: 'head', layer: i + 1, head: heads[j].value }) }) });
        el.appendChild(h('div', { class: 'ramp', style: 'margin-top:4px' }, o.fmt(-vmax), h('i', { style: `background:${CH.rampCSS(vmax, true)}` }), o.fmt(vmax)));
        return true;
      }
      const pts = [];
      for (let l = 1; l <= 12; l++) for (const hc of heads) { const id = A.toTarget(m, { kind: 'head', layer: l, head: hc.value }); pts.push({ id, label: `Layer ${l} · ${hc.label}`, x: val('validation', id), y: val('test', id), sel: id === ctx.target }); }
      el.append(h('div', { class: 'plot-title' }, `All ${pts.length} single heads: validation vs test`), h('div', { class: 'plot-sub' }, `${o.what}; dashed line: equal on both splits · click a point to select it`));
      const g = h('div', {}); el.appendChild(g);
      CH.scatter(g, { points: pts, fmt: o.tick || o.fmt, onPick: (id) => ctx.page && ctx.page.set({ target: id }) });
      return true;
    }
    if (sel.kind.startsWith('layer')) {
      const ids = EX.range(12).map((i) => A.toTarget(m, Object.assign({}, sel, { layer: i + 1 })));
      el.append(h('div', { class: 'plot-title' }, `${A.kinds(m).find((k) => k.k === sel.kind).label}${sel.group ? ' · ' + A.groupChoices(m).find((g) => g.value === sel.group).label : ''}, layer 1 to 12`),
        h('div', { class: 'plot-sub' }, `${o.what} · 95% CI · click a layer to select it`));
      if (cmp) el.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
      const g = h('div', {}); el.appendChild(g);
      CH.profile(g, { x: ids.map((_, i) => String(i + 1)), sel: sel.layer - 1, fmt: o.fmt, tickFmt: o.tick, xlabel: 'layer', xName: (i) => `layer ${i + 1}`,
        series: sps.map((sp) => ({ key: cmp ? KEY[sp] : 'val', name: cmp ? EX.SPLIT_LABEL[sp] : '', values: ids.map((id) => ({ v: val(sp, id), lo: lo(sp, id), hi: hi(sp, id) })) })),
        onPick: (i) => ctx.page && ctx.page.set({ target: ids[i] }) });
      return true;
    }
    const net = m === 'cbramod' ? ['ALL-HEADS', 'ALL-S-HEADS', 'ALL-T-HEADS', 'ALL-FFN', 'ALL-HEADS+ALL-FFN'] : ['ALL-HEADS', 'ALL-HEADS-A', 'ALL-HEADS-B', 'ALL-FFN', 'ALL-HEADS+ALL-FFN'];
    el.append(h('div', { class: 'plot-title' }, 'Every network-wide intervention'), h('div', { class: 'plot-sub' }, `${o.what} · 95% CI · click a row to select it`));
    if (cmp) el.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g = h('div', {}); el.appendChild(g);
    CH.rows(g, { bars: !cmp, fmt: o.fmt, tickFmt: o.tick, labelW: 150,
      rows: net.map((id) => ({ id, label: EX.labelOf(m, id).replace(' of all blocks', ''), sel: id === ctx.target, series: sps.map((sp) => ({ key: KEY[sp], name: cmp ? EX.SPLIT_LABEL[sp] : '', v: val(sp, id), lo: lo(sp, id), hi: hi(sp, id) })) })),
      onPick: (id) => ctx.page && ctx.page.set({ target: id }) });
    return true;
  };

  /** Group collective: halves alone, their sum, all heads together (head_group_collective.csv of each split). */
  R.collective = function (el, ctx, method) {
    const m = ctx.model, sel = A.fromTarget(m, ctx.target);
    if (!sel || !['layer_group', 'layer_heads', 'net_group', 'net_heads'].includes(sel.kind)) return false;
    const scope = sel.kind.startsWith('layer') ? 'layer' : 'network', sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison';
    const rowFor = (sp) => {
      const t = S.cache[`collective|${sp}`];
      if (!t) return null;
      const i = t.where((k) => t.raw(k, 'model') === EX.MODELS[m] && t.raw(k, 'scope') === scope && (scope === 'network' || +t.raw(k, 'layer') === sel.layer)
        && t.raw(k, 'method') === method && (method !== 'tracing' || +t.raw(k, 'alpha') === +ctx.alpha))[0];
      return i === undefined ? null : { t, i };
    };
    const rows0 = sps.map(rowFor);
    if (!rows0[0]) return false;
    const r0 = rows0[0], unit = r0.t.raw(r0.i, 'unit'), names = A.groupNames(m);
    const fmt = unit === 'pp' ? (v) => f.n(v, 1) + ' pp' : unit === 'logit' ? (v) => f.n(v, 3) : (v) => f.n(100 * v, 1) + '%';
    const cats = [['half_1', `${cap(names[1])} alone`], ['half_2', `${cap(names[2])} alone`], ['sum_of_halves', 'sum of the two'], ['collective', 'all heads together']];
    el.append(h('div', { class: 'plot-title' }, `Halves versus all heads together${scope === 'layer' ? ` · layer ${sel.layer}` : ' · all layers'}`),
      h('div', { class: 'plot-sub' }, `${r0.t.raw(r0.i, 'measure')} (${unit === 'fraction' ? 'share of the gap' : unit}); ${m === 'cbramod' ? 'genuine spatial / temporal branches' : 'groups A / B are arbitrary fixed halves'}`));
    if (cmp) el.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g = h('div', {}); el.appendChild(g);
    CH.rows(g, { bars: !cmp, fmt, tickFmt: unit === 'pp' ? (v) => f.n(v, Math.abs(v) < 5 && v % 1 ? 1 : 0) : unit === 'logit' ? (v) => f.n(v, 2) : (v) => f.n(100 * v, 0) + '%', labelW: 150, rows: cats.map(([c, label]) => ({ label, sel: (c === 'collective' && /heads/.test(sel.kind)) || (c === 'half_1' && sel.group && (sel.group === 'S' || sel.group === 'A')) || (c === 'half_2' && (sel.group === 'T' || sel.group === 'B')),
      series: sps.map((sp, k) => { const r = rows0[k]; return { key: KEY[sp], name: cmp ? EX.SPLIT_LABEL[sp] : '', v: r ? r.t.num(r.i, c) : NaN }; }) })) });
    const parts = sps.map((sp, k) => { const r = rows0[k]; return r ? `${cmp ? EX.SPLIT_LABEL[sp] + ': ' : ''}together − sum <b>${fmt(r.t.num(r.i, 'collective_minus_sum'))}</b> (95% CI ${fmt(r.t.num(r.i, 'ci_low'))} to ${fmt(r.t.num(r.i, 'ci_high'))})` : ''; });
    el.appendChild(h('p', { class: 'small', style: 'margin:6px 0 0', html: parts.join(' · ') + '. Descriptive, not a test.' }));
    return true;
  };
  const cap = (x) => x[0].toUpperCase() + x.slice(1);

  // ---- zero / mean ablation -----------------------------------------------------------------------------------------------
  R.ablation = function (box, method, ctx) {
    const m = ctx.model, id = ctx.target, sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison', H0 = S.HEAD[method];
    const per = {};
    for (const sp of sps) {
      const r = S.abl(sp, method, m, id);
      if (!r) continue;
      const n = (c) => r.t.num(r.i, c);
      per[sp] = { big: S.fmt.pp(n(H0.col)), raw: r.t.raw(r.i, H0.col), unit: ' pp', name: 'balanced-accuracy loss (clean − ablated, mean over people)', ci: ci(n(H0.lo), n(H0.hi), (v) => f.n(v, 1)),
        say: `Balanced accuracy goes from <b>${S.fmt.ba(n('clean_ba_pooled_frac'))}</b> to <b>${S.fmt.ba(n('ablated_ba_pooled_frac'))}</b> over all ${f.int(n('n_trials'))} ${splitWord(sp)} trials (${n('n_subjects')} people).` };
    }
    const grid = h('div', { class: 'res-grid' });
    box.appendChild(grid);
    const left = h('div', {});
    grid.appendChild(left);
    const crow = cmp ? S.cmp(m, method, id) : null;
    left.appendChild(headline(ctx.mode, per, cmp ? cmpFacts(crow, 'pp', 'pp') : null));
    if (!cmp && per[ctx.mode]) {
      const r = S.abl(ctx.mode, method, m, id), n = (c) => r.t.num(r.i, c);
      left.appendChild(metricList([
        ['BA loss, pooled trials', `${f.n(n('ba_loss_pooled_pp'), 2)} pp`],
        ['True-class margin drop', `${f.n(n('margin_drop_subject_mean_logit'), 3)} logit <span class="muted">[${f.n(n('margin_drop_ci_low_logit'), 3)}, ${f.n(n('margin_drop_ci_high_logit'), 3)}]</span>`],
        ['Cohen’s κ', `${f.n(n('clean_kappa'), 3)} → ${f.n(n('ablated_kappa'), 3)}`],
        ['Weighted F1', `${S.fmt.ba(n('clean_f1_weighted'))} → ${S.fmt.ba(n('ablated_f1_weighted'))}`],
        ['Predictions changed', `${f.int(n('n_pred_changed'))} of ${f.int(n('n_trials'))} <span class="muted">(${f.int(n('n_correct_to_wrong'))} correct → wrong, ${f.int(n('n_wrong_to_correct'))} wrong → correct)</span>`, 'multi'],
        ['Sign-flip test', `p = ${f.p(n('p_sign_flip'))} · ${sig(n('q_bh'))} <span class="muted">(${r.t.raw(r.i, 'test_family')}, ${n('test_family_size')} tests)</span>`, 'multi'],
      ]));
    }
    left.appendChild(h('div', { class: 'defs', html: `<p><b>Balanced-accuracy loss</b>: balanced accuracy is the mean of the four per-class recalls (chance = 25%). Loss = clean − ${method === 'zero' ? 'zeroed' : 'mean-replaced'}, in percentage points, computed within each person and averaged; the 95% CI is a bootstrap over people. Negative = accuracy went up.</p>` }));
    const plots = h('div', { class: 'plots' });
    grid.appendChild(plots);
    // 1. per movement
    const p1 = h('div', { class: 'plot' }); plots.appendChild(p1);
    p1.append(h('div', { class: 'plot-title' }, 'Recall per movement'), h('div', { class: 'plot-sub' }, cmp ? 'clean and ablated, both splits (pooled trials)' : 'share of trials of each movement classified correctly (pooled)'));
    const leg = cmp ? [{ key: '#929DA3', label: 'clean (validation)' }, { key: '#C28D7C', label: 'ablated (validation)' }, { key: '#C9D2D8', label: 'clean (test)' }, { key: '#E2BFB3', label: 'ablated (test)' }] : [{ key: '#929DA3', label: 'clean' }, { key: '#C28D7C', label: method === 'zero' ? 'set to zero' : 'set to mean' }];
    p1.appendChild(CH.legend(leg));
    const g1 = h('div', {}); p1.appendChild(g1);
    CH.groupBars(g1, { max: 1, fmt: (v) => S.fmt.ba(v), tickFmt: (v) => f.n(100 * v, 0) + '%', groups: CLS.map((c, k) => ({ label: CN[k], bars: sps.flatMap((sp) => { const r = S.abl(sp, method, m, id); const n = (cc) => (r ? r.t.num(r.i, cc) : NaN);
      return [{ name: `clean${cmp ? ' · ' + sp : ''}`, v: n(`clean_recall_${c}_frac`), color: sp === 'test' && cmp ? '#C9D2D8' : '#929DA3' }, { name: `ablated${cmp ? ' · ' + sp : ''}`, v: n(`ablated_recall_${c}_frac`), color: sp === 'test' && cmp ? '#E2BFB3' : '#C28D7C' }]; }) })) });
    // 2. per person
    const p2 = h('div', { class: 'plot' }); plots.appendChild(p2);
    p2.append(h('div', { class: 'plot-title' }, 'Per person'), h('div', { class: 'plot-sub' }, 'BA loss of each person (dot), the mean over people and its 95% CI (bar)'));
    const g2 = h('div', {}); p2.appendChild(g2);
    CH.strip(g2, { fmt: (v) => f.n(v, 1) + ' pp', groups: sps.map((sp) => { const r = S.abl(sp, method, m, id); return { label: EX.SPLIT_LABEL[sp], key: KEY[sp], points: S.ablSubj(sp, method, m, id), mean: r ? r.t.num(r.i, H0.col) : NaN, lo: r ? r.t.num(r.i, H0.lo) : NaN, hi: r ? r.t.num(r.i, H0.hi) : NaN }; }) });
    // 3. context
    const p3 = h('div', { class: 'plot wide' }); plots.appendChild(p3);
    R.context(p3, ctx, { what: 'BA loss (pp)', fmt: (v) => f.n(v, 1) + ' pp', tick: (v) => f.n(v, Math.abs(v) < 10 && v % 1 ? 1 : 0), get: (sp, x) => { const r = S.abl(sp, method, m, x); return r ? r.t.num(r.i, H0.col) : NaN; },
      lo: (sp, x) => { const r = S.abl(sp, method, m, x); return r ? r.t.num(r.i, H0.lo) : NaN; }, hi: (sp, x) => { const r = S.abl(sp, method, m, x); return r ? r.t.num(r.i, H0.hi) : NaN; } });
    // 4. halves vs together
    const p4 = h('div', { class: 'plot' });
    if (R.collective(p4, ctx, method)) plots.appendChild(p4);
    // 5. zero vs mean (mean page)
    if (method === 'mean') { const p5 = h('div', { class: 'plot' }); if (R.zeroVsMean(p5, ctx)) plots.appendChild(p5); }
    if (cmp) { const p6 = h('div', { class: 'plot' }); if (R.agreement(p6, ctx, method)) plots.appendChild(p6); }
    R.confusion(plots, ctx, method);
    R.example(plots, ctx, method);
    R.details(box, ctx, sps.map((sp) => ({ sp, r: S.abl(sp, method, m, id), file: EX.P(sp, S.isSupp(m, id) ? `labram/head_group_supplement/${method === 'zero' ? 'zero_ablation' : 'mean_ablation'}/summary.csv` : `${m}/${method === 'zero' ? 'zero_ablation' : 'mean_ablation'}/summary.csv`) })));
  };
  R.zeroVsMean = function (el, ctx) {
    const m = ctx.model, id = ctx.target, sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison';
    const rows = [['Set to zero', 'zero'], ['Set to the training mean', 'mean']];
    el.append(h('div', { class: 'plot-title' }, 'Zero versus mean replacement'), h('div', { class: 'plot-sub' }, 'BA loss of the same component with each replacement (pp, 95% CI)'));
    if (cmp) el.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g = h('div', {}); el.appendChild(g);
    CH.rows(g, { bars: !cmp, fmt: (v) => f.n(v, 1) + ' pp', labelW: 150, rows: rows.map(([label, meth]) => ({ label, sel: meth === 'mean',
      series: sps.map((sp) => { const r = S.abl(sp, meth, m, id); return { key: KEY[sp], name: cmp ? EX.SPLIT_LABEL[sp] : '', v: r ? r.t.num(r.i, 'ba_loss_subject_mean_pp') : NaN, lo: r ? r.t.num(r.i, 'ba_loss_ci_low_pp') : NaN, hi: r ? r.t.num(r.i, 'ba_loss_ci_high_pp') : NaN, color: meth === 'mean' ? '#C28D7C' : '#929DA3' }; }) })) });
    const txt = sps.map((sp) => {
      const t = S.cache[`zeroVsMean|${sp}|${m}`];
      if (!t) return '';
      const i = t.where((k) => t.raw(k, 'target_id') === id && /BA loss/.test(t.raw(k, 'metric')))[0];
      return i === undefined ? '' : `${cmp ? EX.SPLIT_LABEL[sp] + ': ' : ''}zero − mean <b>${f.s(t.num(i, 'difference_subject_mean'), 2)} pp</b> (95% CI ${f.s(t.num(i, 'ci_low'), 2)} to ${f.s(t.num(i, 'ci_high'), 2)})`;
    }).filter(Boolean);
    if (txt.length) el.appendChild(h('p', { class: 'small', style: 'margin:6px 0 0', html: txt.join(' · ') + '. Descriptive (zero_vs_mean.csv).' }));
    return true;
  };
  /** Agreement of the condition's family (agreement.csv) as text. */
  R.agreement = function (el, ctx, method) {
    const t = S.cache.agreement, crow = S.cmp(ctx.model, S.cmpMethod(method, ctx.target, ctx.direction), ctx.target, { alpha: method === 'tracing' ? ctx.alpha : undefined, direction: method === 'patching' && ctx.direction !== 'agg' ? ctx.direction : undefined });
    if (!t || !crow) return false;
    const fam = crow.t.raw(crow.i, 'test_family'), study = crow.t.raw(crow.i, 'study'), meth = crow.t.raw(crow.i, 'method');
    const i = t.where((k) => t.raw(k, 'model') === EX.MODELS[ctx.model] && t.raw(k, 'study') === study && t.raw(k, 'method') === meth && t.raw(k, 'test_family') === fam
      && (meth !== 'tracing' || +t.raw(k, 'alpha') === +ctx.alpha))[0];
    if (i === undefined) return false;
    const n = (c) => t.num(i, c);
    el.append(h('div', { class: 'plot-title' }, `How this family replicates (${fam.replace(/_/g, ' ')})`), h('div', { class: 'plot-sub' }, `${f.int(n('n_conditions'))} conditions of ${EX.MODELS[ctx.model]}${meth.startsWith('patching') ? ' (each direction counted once)' : ''}`));
    el.appendChild(metricList([
      ['Pearson r, validation vs test', isFinite(n('pearson_r')) ? f.n(n('pearson_r'), 3) : '— (constant)'],
      ['Same sign', f.pct(n('same_sign_share'), 0)],
      ['Test inside the validation 95% CI', f.pct(n('test_in_validation_ci_share'), 0)],
      ['Significant on validation / on test', `${f.int(n('n_validation_significant'))} / ${f.int(n('n_test_significant'))}`],
      ['Of those significant on validation: replicated', isFinite(n('replicated_share_of_validation_significant')) ? f.pct(n('replicated_share_of_validation_significant'), 0) : '—'],
    ]));
    el.appendChild(h('p', { class: 'small muted', style: 'margin:6px 0 0' }, 'Source: results_test/validation_vs_test/agreement.csv.'));
    return true;
  };
  /** 'All recorded statistics' of the selected condition: every column, raw strings, per split. */
  R.details = function (box, ctx, list) {
    const d = h('details', { class: 'more' }, h('summary', {}, 'All recorded statistics of this condition (every column, values as stored)'));
    d.addEventListener('toggle', () => {
      if (!d.open || d._done) return;
      d._done = true;
      const items = list.filter((x) => x.r);
      const cols = items[0] ? items[0].r.t.columns : [];
      const t = h('table', { class: 'dt kv' }, h('tr', {}, h('th', {}, 'column'), ...items.map((x) => h('th', {}, EX.SPLIT_LABEL[x.sp]))));
      for (const c of cols) t.appendChild(h('tr', {}, h('td', {}, c), ...items.map((x) => h('td', { class: 'n', style: 'white-space:normal;max-width:460px' }, x.r.t.raw(x.r.i, c)))));
      d.append(h('div', { class: 'small muted', style: 'margin-bottom:6px' }, 'Source: ', ...items.map((x, k) => h('span', {}, k ? ' · ' : '', h('code', {}, x.file)))), h('div', { class: 'tablewrap' }, t));
    });
    box.appendChild(d);
  };

  // ---- causal tracing ------------------------------------------------------------------------------------------------------
  R.tracing = function (box, ctx) {
    const m = ctx.model, id = ctx.target, a = ctx.alpha, sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison';
    const per = {};
    for (const sp of sps) {
      const r = S.trcFast(sp, m, id, a);
      if (!r) continue;
      const n = (c) => r.t.num(r.i, c), flag = r.t.raw(r.i, 'recovery_fixed_flag');
      per[sp] = { big: isFinite(n('recovery_fixed_pct')) ? S.fmt.rec(n('recovery_fixed_pct')) : '—', raw: r.t.raw(r.i, 'recovery_fixed_pct'), unit: '%', name: 'margin recovery: share of the noise damage undone (fixed margin)',
        ci: `IE ${f.n(n('ie_fixed_subject_mean_logit'), 3)} logit (95% CI ${f.n(n('ie_fixed_ci_low_logit'), 3)} to ${f.n(n('ie_fixed_ci_high_logit'), 3)}) of TE ${f.n(n('te_fixed_subject_mean_logit'), 3)}` + (flag ? ` · flag: ${flag}` : ''),
        say: `With noise, balanced accuracy falls from <b>${S.fmt.ba(n('clean_ba_pooled_frac'))}</b> to <b>${S.fmt.ba(n('corrupted_ba_pooled_frac'))}</b>; with this component restored it is <b>${S.fmt.ba(n('restored_ba_pooled_frac'))}</b> (${splitWord(sp)}, ${f.int(n('n_trials'))} trials × ${n('n_draws')} noise draws).` };
    }
    const grid = h('div', { class: 'res-grid' });
    box.appendChild(grid);
    const left = h('div', {});
    grid.appendChild(left);
    const crow = cmp ? S.cmp(m, 'tracing', id, { alpha: a }) : null;
    left.appendChild(headline(ctx.mode, per, cmp ? cmpFacts(crow, 'logit', 'logit IE') : null));
    if (!cmp && per[ctx.mode]) {
      const r = S.trcFast(ctx.mode, m, id, a), n = (c) => r.t.num(r.i, c);
      left.appendChild(metricList([
        ['Indirect effect IE (fixed margin)', `${f.n(n('ie_fixed_subject_mean_logit'), 3)} logit`],
        ['Total effect TE of the noise', `${f.n(n('te_fixed_subject_mean_logit'), 3)} logit <span class="muted">[${f.n(n('te_fixed_ci_low_logit'), 3)}, ${f.n(n('te_fixed_ci_high_logit'), 3)}]</span>`],
        ['Recovery, dynamic margin', isFinite(n('recovery_dynamic_pct')) ? `${f.n(n('recovery_dynamic_pct'), 1)}%` : '—'],
        ['Correct-class probability recovered', `${f.n(n('prob_recovery_subject_mean_pp'), 2)} pp`],
        ['BA recovered (mean over people)', `${f.n(n('ba_recovery_subject_mean_pp'), 2)} pp <span class="muted">[${f.n(n('ba_recovery_ci_low_pp'), 2)}, ${f.n(n('ba_recovery_ci_high_pp'), 2)}]</span>`],
        ['Wrong → correct / correct → wrong', `${f.int(n('n_wrong_to_correct'))} / ${f.int(n('n_correct_to_wrong'))} of ${f.int(n('n_trial_draws'))} trial-draws`, 'multi'],
        r.t.raw(r.i, 'is_control') === 'True' ? ['Positive control', 'full state restored'] : ['Sign-flip test (IE)', `p = ${f.p(n('p_sign_flip'))} · ${sig(n('q_bh'))}`, 'multi'],
      ]));
    }
    left.appendChild(h('div', { class: 'defs', html: '<p><b>Margin recovery</b>: the true-class margin is the correct class’s logit minus the strongest wrong class (fixed to the clean run’s competitor). Noise lowers it by TE; restoring the component raises it by IE. Recovery = mean IE / mean TE. Below 0%: worse than the noisy run; above 100%: overshoots the clean run. Values are kept as recorded, never clipped.</p>' }));
    const plots = h('div', { class: 'plots' });
    grid.appendChild(plots);
    const p1 = h('div', { class: 'plot' }); plots.appendChild(p1);
    p1.append(h('div', { class: 'plot-title' }, 'Balanced accuracy of the three runs'), h('div', { class: 'plot-sub' }, 'pooled trials and noise draws'));
    if (cmp) p1.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
    const g1 = h('div', {}); p1.appendChild(g1);
    CH.rows(g1, { bars: !cmp, fmt: (v) => S.fmt.ba(v), tickFmt: (v) => f.n(100 * v, 0) + '%', min: 0, max: 0.8, labelW: 110,
      rows: [['Clean', 'clean_ba_pooled_frac', '#929DA3'], ['Corrupted', 'corrupted_ba_pooled_frac', '#C28D7C'], ['Restored', 'restored_ba_pooled_frac', '#6F8A67']].map(([label, c, color]) => ({ label,
        series: sps.map((sp) => { const r = S.trcFast(sp, m, id, a); return { key: KEY[sp], name: cmp ? EX.SPLIT_LABEL[sp] : '', v: r ? r.t.num(r.i, c) : NaN, color }; }) })) });
    const p2 = h('div', { class: 'plot' }); plots.appendChild(p2);
    p2.append(h('div', { class: 'plot-title' }, 'Per person'), h('div', { class: 'plot-sub' }, 'indirect effect IE of each person (logit), the mean over people and its 95% CI'));
    const g2 = h('div', {}); p2.appendChild(g2);
    CH.strip(g2, { fmt: (v) => f.n(v, 2), groups: sps.map((sp) => { const r = S.trcFast(sp, m, id, a); return { label: EX.SPLIT_LABEL[sp], key: KEY[sp], points: S.trcSubj(sp, m, id, a), mean: r ? r.t.num(r.i, 'ie_fixed_subject_mean_logit') : NaN, lo: r ? r.t.num(r.i, 'ie_fixed_ci_low_logit') : NaN, hi: r ? r.t.num(r.i, 'ie_fixed_ci_high_logit') : NaN }; }) });
    const p3 = h('div', { class: 'plot wide' }); plots.appendChild(p3);
    if (cmp) R.context(p3, ctx, { what: 'indirect effect IE (logit)', fmt: (v) => f.n(v, 3), tick: (v) => f.n(v, 2), get: (sp, x) => { const r = S.trcFast(sp, m, x, a); return r ? r.t.num(r.i, 'ie_fixed_subject_mean_logit') : NaN; },
      lo: (sp, x) => { const r = S.trcFast(sp, m, x, a); return r ? r.t.num(r.i, 'ie_fixed_ci_low_logit') : NaN; }, hi: (sp, x) => { const r = S.trcFast(sp, m, x, a); return r ? r.t.num(r.i, 'ie_fixed_ci_high_logit') : NaN; } });
    else R.context(p3, ctx, { what: 'margin recovery (%)', vmax: 100, fmt: (v) => f.n(v, 0) + '%', tick: (v) => f.n(v, 0) + '%', get: (sp, x) => { const r = S.trcFast(sp, m, x, a); return r ? r.t.num(r.i, 'recovery_fixed_pct') : NaN; } });
    const p4 = h('div', { class: 'plot' });
    if (R.collective(p4, ctx, 'tracing')) plots.appendChild(p4);
    if (cmp) { const p6 = h('div', { class: 'plot' }); if (R.agreement(p6, ctx, 'tracing')) plots.appendChild(p6); }
    R.confusion(plots, ctx, 'tracing');
    R.example(plots, ctx, 'tracing');
    R.details(box, ctx, sps.map((sp) => ({ sp, r: S.trcFast(sp, m, id, a), file: EX.P(sp, S.isSupp(m, id) ? 'labram/head_group_supplement/causal_tracing/summary.csv' : `${m}/causal_tracing/summary.csv`) })));
  };

  // ---- activation patching -----------------------------------------------------------------------------------------------
  R.patching = function (box, ctx) {
    const m = ctx.model, id = ctx.target, d = ctx.direction, sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison', ctl = ctx.donor === 'control';
    const H0 = ctl ? S.HEAD.control : S.HEAD.patching, fam = S.family(id, d);
    const per = {};
    for (const sp of sps) {
      const r = S.pat(sp, m, id, d);
      if (!r) continue;
      const n = (c) => r.t.num(r.i, c);
      per[sp] = { big: S.fmt.pct(n(H0.col)), raw: r.t.raw(r.i, H0.col), unit: '%', name: ctl ? 'same-class donor: share of the class gap moved (control, matched pairs)' : 'normalized transfer: share of the class gap moved toward the source',
        ci: ci(n(H0.lo), n(H0.hi), (v) => f.n(100 * v, 1) + '%'),
        say: ctl ? `A donor of the base’s own class moves <b>${S.fmt.pct(n('normalized_control_matched_pooled'))}%</b> of the gap and flips <b>${S.fmt.pct(n('control_source_flip_rate'))}%</b> of base trials to the source class. The real copy moves <b>${S.fmt.pct(n('normalized_transfer_matched_pooled'))}%</b> on the same matched pairs; the difference, the same-class-adjusted transfer, is <b>${S.fmt.pct(n('normalized_adjusted_pooled'))}%</b>.`
          : `After the copy, <b>${S.fmt.pct(n('source_flip_rate'))}%</b> of base trials are classified as the source class (same-class donor instead: ${S.fmt.pct(n('control_source_flip_rate'))}%). Same-class-adjusted transfer: <b>${S.fmt.pct(n('normalized_adjusted_pooled'))}%</b>.` };
    }
    const grid = h('div', { class: 'res-grid' });
    box.appendChild(grid);
    const left = h('div', {});
    grid.appendChild(left);
    const crow = cmp && d !== 'agg' ? S.cmp(m, 'patching/' + fam, id, { direction: d }) : null;
    left.appendChild(headline(ctx.mode, per, cmp ? cmpFacts(crow, 'fraction', 'of the gap') : null));
    if (!cmp && per[ctx.mode]) {
      const r = S.pat(ctx.mode, m, id, d), n = (c) => r.t.num(r.i, c), pc = (c) => `${S.fmt.pct(n(c))}%`;
      left.appendChild(metricList([
        ['Normalized transfer (pooled)', `${pc('normalized_transfer_pooled')} <span class="muted">[${S.fmt.pct(n('normalized_transfer_pooled_ci_low'))}, ${S.fmt.pct(n('normalized_transfer_pooled_ci_high'))}]</span>`],
        ['… subject-balanced', `${pc('normalized_transfer_subject_balanced')}`],
        ['Same-class-adjusted transfer', `${pc('normalized_adjusted_pooled')} <span class="muted">[${S.fmt.pct(n('normalized_adjusted_pooled_ci_low'))}, ${S.fmt.pct(n('normalized_adjusted_pooled_ci_high'))}]</span>`],
        ['Same-class control transfer', `${pc('normalized_control_matched_pooled')}`],
        ['Source-class flips: copy / control', `${pc('source_flip_rate')} / ${pc('control_source_flip_rate')}`],
        ['Base class kept: copy / control', `${pc('base_retention_rate')} / ${pc('control_base_retention_rate')}`],
        ['Transfer (mean over people)', `${f.n(n('transfer_subject_mean_logit'), 3)} logit`],
        ['Pairs (matched control)', `${f.int(n('n_pairs'))} (${f.int(n('n_matched'))})${r.agg ? ' over 4 directions' : ''}`],
        r.agg ? null : ['Sign-flip test', `p = ${f.p(n('p_sign_flip'))} · ${sig(n('q_bh'))}`, 'multi'],
      ].filter(Boolean)));
    }
    left.appendChild(h('div', { class: 'defs', html:
      '<p><b>Normalized transfer</b>: m = logit(source class) − logit(base class). The gap is m(source trial) − m(base trial); the transfer is how far the base trial’s m moves after the copy. Pooled share = Σ transfer / Σ gap.</p>'
      + '<p><b>Source-class flips</b>: share of pairs whose base trial is classified as the source class after the copy (a decision, not a margin).</p>'
      + '<p><b>Same-class-adjusted transfer</b>: transfer minus the transfer from a donor of the base trial’s own class (matched pairs); it removes shifts that are not class information.</p>' }));
    const plots = h('div', { class: 'plots' });
    grid.appendChild(plots);
    // 1. all twelve directions
    const p1 = h('div', { class: 'plot' }); plots.appendChild(p1);
    R.directionMatrix(p1, ctx);
    // 2. outcome of the base trials
    const p2 = h('div', { class: 'plot' }); plots.appendChild(p2);
    p2.append(h('div', { class: 'plot-title' }, 'What the base trial is classified as'), h('div', { class: 'plot-sub' }, 'after copying from the source trial vs from a same-class donor (share of pairs)'));
    p2.appendChild(CH.legend(cmp ? [{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }] : [{ key: '#5E86A3', label: 'copy from the source' }, { key: '#B7C0C5', label: 'same-class control' }]));
    const g2 = h('div', {}); p2.appendChild(g2);
    const outs = [['source class', 'source_flip_rate', 'control_source_flip_rate'], ['own (base) class', 'base_retention_rate', 'control_base_retention_rate'], ['another class', 'other_flip_rate', 'control_other_flip_rate']];
    CH.rows(g2, { bars: !cmp, fmt: (v) => S.fmt.pct(v) + '%', tickFmt: (v) => f.n(100 * v, 0) + '%', min: 0, max: 1, labelW: 150,
      rows: cmp ? outs.flatMap(([label, c, cc]) => [[`${label} · copy`, c], [`${label} · control`, cc]]).map(([label, c]) => ({ label, series: sps.map((sp) => { const r = S.pat(sp, m, id, d); return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: r ? r.t.num(r.i, c) : NaN }; }) }))
        : outs.map(([label, c, cc]) => { const r = S.pat(ctx.mode, m, id, d); return { label, series: [{ color: '#5E86A3', name: 'copy from the source', v: r ? r.t.num(r.i, c) : NaN }, { color: '#B7C0C5', name: 'same-class control', v: r ? r.t.num(r.i, cc) : NaN }] }; }) });
    // 3. context
    if (fam.startsWith('main')) {
      const p3 = h('div', { class: 'plot wide' }); plots.appendChild(p3);
      const col = ctl ? 'normalized_control_matched_pooled' : 'normalized_transfer_pooled';
      R.context(p3, ctx, { what: `${ctl ? 'same-class control transfer' : 'normalized transfer'} (${dirName(d)})`, fmt: (v) => f.n(100 * v, 1) + '%', tick: (v) => f.n(100 * v, 0) + '%', vmax: ctl ? undefined : 1,
        get: (sp, x) => { const r = S.pat(sp, m, x, d); return r ? r.t.num(r.i, col) : NaN; }, lo: (sp, x) => { const r = S.pat(sp, m, x, d); return r ? r.t.num(r.i, col + '_ci_low') : NaN; }, hi: (sp, x) => { const r = S.pat(sp, m, x, d); return r ? r.t.num(r.i, col + '_ci_high') : NaN; } });
      const p4 = h('div', { class: 'plot' });
      if (d === 'agg' && !ctl && R.collective(p4, ctx, 'activation_patching')) plots.appendChild(p4);
    }
    if (cmp && d !== 'agg') { const p6 = h('div', { class: 'plot' }); if (R.agreement(p6, ctx, 'patching')) plots.appendChild(p6); }
    R.example(plots, ctx, 'patching');
    const fileOf = (sp) => { const r = S.pat(sp, m, id, d); return EX.P(sp, `${r && r.supp ? 'labram/head_group_supplement' : m}/activation_patching/${fam}/${d === 'agg' ? 'aggregate_primary' : 'summary'}.csv`); };
    R.details(box, ctx, sps.map((sp) => ({ sp, r: S.pat(sp, m, id, d), file: fileOf(sp) })));
  };
  /** Confusion matrices of the runs (recorded counts; rows = actual movement, shown as the share of that movement's trials). */
  R.confusion = function (plots, ctx, method) {
    if (ctx.mode === 'comparison') return;
    const el = h('div', { class: 'plot' });
    plots.appendChild(el);
    EX.busy();
    S.confusion(ctx.mode, method).then((D) => {
      const m = ctx.model, id = ctx.target, t = S.isSupp(m, id) ? D.supp : D[m];
      const runs = method === 'tracing'
        ? [['Clean', (i) => t.raw(i, 'target_id') === 'clean'], [`Corrupted ${ctx.alpha}σ`, (i) => t.raw(i, 'target_id') === 'corrupted' && +t.raw(i, 'alpha') === +ctx.alpha], ['Restored', (i) => t.raw(i, 'target_id') === id && +t.raw(i, 'alpha') === +ctx.alpha]]
        : [['Clean', (i) => t.raw(i, 'target_id') === 'clean' && t.raw(i, 'method') === method], [method === 'zero' ? 'Set to zero' : 'Set to the mean', (i) => t.raw(i, 'target_id') === id && t.raw(i, 'method') === method]];
      el.append(h('div', { class: 'plot-title' }, 'Confusion matrices'), h('div', { class: 'plot-sub' }, `rows: actual movement · columns: predicted · share of that movement’s trials${method === 'tracing' ? ' (corrupted and restored: all 3 noise draws)' : ''}`));
      const wrap = h('div', { style: `display:grid;grid-template-columns:repeat(${runs.length},minmax(0,1fr));gap:10px` });
      el.appendChild(wrap);
      const short = ['L fist', 'R fist', 'fists', 'feet'];
      runs.forEach(([name, pick], k) => {
        const tt = t, M = EX.range(4).map(() => [0, 0, 0, 0]);
        tt.where(pick).forEach((i) => { const a = CLS.indexOf(tt.raw(i, 'true_label')), b = CLS.indexOf(tt.raw(i, 'pred_label')); if (a >= 0 && b >= 0) M[a][b] += tt.num(i, 'count'); });
        const rowSum = M.map((r) => r.reduce((x, y) => x + y, 0));
        const g = h('div', {}); wrap.appendChild(h('div', {}, h('div', { class: 'small', style: 'font-weight:600;margin-bottom:2px' }, name), g));
        CH.grid(g, { rows: short, cols: short, labelW: 40, maxCell: 40, aspect: 0.7, top: 16, value: (i, j) => (rowSum[i] ? M[i][j] / rowSum[i] : NaN), color: (v) => CH.seq(v * 1.25),
          text: (v) => f.n(100 * v, 0), textColor: (v) => (v > 0.45 ? '#FFFFFF' : '#34434B'), tip: (i, j, v) => `<b>${CN[i]} → predicted ${CN[j]}</b><br>${f.int(M[i][j])} of ${f.int(rowSum[i])} (${f.pct(v)})` });
      });
    }).catch(() => el.remove()).finally(() => EX.done());
  };
  /** One example trial or pair: recorded single-trial outputs from the saved logits (local presentation build only). */
  const softmax = (z) => { const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  function permutation(n, seed) { const a = EX.range(n); let x = seed >>> 0; for (let i = n - 1; i > 0; i--) { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; const j = x % (i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  R.example = function (plots, ctx, method) {
    if (ctx.mode === 'comparison' || !ctx.page) return;
    const el = h('div', { class: 'plot', 'data-example': method });
    plots.appendChild(el);
    const job = (async () => {
      const sp = ctx.mode, meta = await EX.localMeta(sp);
      if (!meta) { el.remove(); return; }
      const m = ctx.model, page = ctx.page, N = meta.n_trials, CNs = EX.CN;
      const runs = [];
      let title = '', sub = '', truth = -1, again = null, eegId = null;
      if (method === 'patching') {
        const fam = S.family(ctx.target, ctx.direction), fp = meta.models[m].patching[fam], P = await EX.table(EX.P(sp, 'cbramod/activation_patching/pairs/pair_manifest.csv'));
        const ids = new Set(fp.pair_ids), dir = ctx.direction;
        const cand = P.where((i) => ids.has(P.raw(i, 'pair_id')) && P.raw(i, 'matched_control') === 'True' && (dir === 'agg' ? EX.core.directions.find((d) => d.id === P.raw(i, 'direction')).kind === 'primary' : P.raw(i, 'direction') === dir));
        if (!cand.length) { el.remove(); return; }
        const key = `pair_${sp}`;
        if (!page.st[key] || !cand.some((i) => P.raw(i, 'pair_id') === page.st[key])) page.st[key] = P.raw(cand.find((i) => P.raw(i, 'pair_id') === meta.presets.pair) ?? cand[0], 'pair_id');
        const pi = P.find(['pair_id'], [page.st[key]]), k = fp.pair_ids.indexOf(page.st[key]);
        const lg = await EX.load(`logits:${sp}/${m}/patching/${fam}/${ctx.target}`).catch(() => null);
        const r4 = (a) => (a ? Array.from(EX.f32(a).subarray(k * 4, k * 4 + 4)) : null);
        const pd = EX.dirParse(P.raw(pi, 'direction'));
        truth = pd.base;
        title = 'One example pair';
        sub = `${P.raw(pi, 'subject_id')} · source ${CNs[pd.source]} (${P.raw(pi, 'source_trial_id')}) → base ${CNs[pd.base]} (${P.raw(pi, 'base_trial_id')})`;
        runs.push(['Base, before', r4(fp.base_clean), '#929DA3'], ['Base, after the copy', lg && r4(lg.real), '#C28D7C'], ['Base, same-class control', lg && r4(lg.control), '#B7C0C5'], ['Source trial', r4(fp.source_clean), '#5E86A3']);
        eegId = P.raw(pi, 'base_trial_id');
        again = () => { const perm = permutation(cand.length, 7150), cur = cand.findIndex((i) => P.raw(i, 'pair_id') === page.st[key]); page.st[key] = P.raw(cand[perm[(perm.indexOf(cur) + 1) % perm.length]], 'pair_id'); page.render(); };
      } else {
        const key = `trial_${sp}`, T = EX.core.splits[sp].trials;
        if (!page.st[key]) page.st[key] = meta.presets.trial_correct;
        const ti = EX.UI.trialInfo(sp, page.st[key]);
        truth = ti.label;
        const clean = EX.trialRow(meta, m, 'clean', ti.i);
        title = 'One example trial';
        sub = `${ti.subject} · ${ti.id} · actual movement: ${CNs[ti.label]}`;
        eegId = ti.id;
        if (method === 'tracing') {
          const a = ctx.alpha, ai = a === 3 ? 0 : 1, Cz = EX.f32(meta.models[m].corrupted), off = (ai * 3 * N + ti.i) * 4;
          const id = ctx.target, lg = await EX.load(`logits:${sp}/${m}/tracing/alpha${a}/${id}`).catch(() => null);
          runs.push(['Clean', clean, '#929DA3'], [`Corrupted (${a}σ, draw 1)`, Array.from(Cz.subarray(off, off + 4)), '#C28D7C'], ['Restored (draw 1)', lg ? Array.from(EX.f32(lg).subarray(ti.i * 4, ti.i * 4 + 4)) : null, '#6F8A67']);
        } else {
          const lg = await EX.load(`logits:${sp}/${m}/${method}/${ctx.target}`).catch(() => null);
          runs.push(['Clean', clean, '#929DA3'], [method === 'zero' ? 'Set to zero' : 'Set to the mean', lg ? Array.from(EX.f32(lg).subarray(ti.i * 4, ti.i * 4 + 4)) : null, '#C28D7C']);
        }
        again = () => { const perm = permutation(T.trial_id.length, 3407), cur = T.trial_id.indexOf(page.st[key]); page.st[key] = T.trial_id[perm[(perm.indexOf(cur) + 1) % perm.length]]; page.render(); };
      }
      el.append(h('div', { class: 'plot-title', style: 'display:flex;justify-content:space-between;gap:10px' }, h('span', {}, title, ' ', UI.badge('', 'local build')), h('button', { class: 'linkbtn small', onclick: again }, '↻ another')),
        h('div', { class: 'plot-sub' }, sub));
      const g = h('div', {}); el.appendChild(g);
      CH.groupBars(g, { max: 1, height: 150, fmt: (v) => f.pct(v, 1), tickFmt: (v) => f.n(100 * v, 0) + '%',
        groups: CNs.map((c, k) => ({ label: c + (k === truth ? ' ✓' : ''), bars: runs.filter((r) => r[1]).map(([name, z, color]) => ({ name, v: softmax(z)[k], color })) })) });
      el.appendChild(CH.legend(runs.filter((r) => r[1]).map(([name, , color]) => ({ key: color, label: name }))));
      if (EX.local.top && EX.local.top.eeg && eegId) {
        const eeg = await EX.load('eeg:' + eegId).catch(() => null);
        if (eeg) el.appendChild(R.eegMini(EX.f32(eeg), eegId));
      }
      el.appendChild(h('div', { class: 'small muted', style: 'margin-top:4px' }, 'Recorded outputs of the experiment for this one trial (softmax of the saved logits; ✓ = actual class). One example, not evidence on its own.'));
    })();
    EX.busy();
    job.catch((e) => { console.error(e); el.remove(); }).finally(() => EX.done());
  };
  /** Six central electrodes of the model input (recorded EEG of the example trial). */
  R.eegMini = function (x, id) {
    const E = EX.core.electrodes, chans = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4'].map((c) => E.indexOf(c)).filter((k) => k >= 0);
    const W = 520, lane = 18, H = chans.length * lane + 18, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', style: 'width:100%;height:auto;margin-top:6px', role: 'img', 'aria-label': `EEG of trial ${id}` });
    let mx = 1e-9;
    for (const c of chans) for (let t = 0; t < 800; t++) mx = Math.max(mx, Math.abs(x[c * 800 + t]));
    chans.forEach((c, k) => {
      const y0 = 8 + k * lane + lane / 2;
      svg.appendChild(s('text', { x: 0, y: y0 + 3.5 }, E[c]));
      let d = '';
      for (let t = 0; t < 800; t += 2) d += `${t ? 'L' : 'M'}${(36 + (t / 800) * (W - 40)).toFixed(1)},${(y0 - (x[c * 800 + t] / mx) * lane * 0.48).toFixed(1)}`;
      svg.appendChild(s('path', { d, fill: 'none', stroke: '#8E9AA0', 'stroke-width': 0.9 }));
    });
    for (let sec = 0; sec <= 4; sec++) svg.appendChild(s('line', { x1: 36 + (sec / 4) * (W - 40), x2: 36 + (sec / 4) * (W - 40), y1: 4, y2: H - 10, stroke: '#E2DFD8' }));
    [0, 1, 2, 3, 4].forEach((sec) => svg.appendChild(s('text', { x: 36 + (sec / 4) * (W - 40), y: H - 1, 'text-anchor': 'middle', style: 'font-size:9.5px' }, `${sec} s`)));
    return svg;
  };

  /** 4 x 4 matrix of the class directions (source rows, base columns) for the selected target; main family: all 12. */
  R.directionMatrix = function (el, ctx) {
    const m = ctx.model, id = ctx.target, sps = S.splitsFor(ctx.mode), cmp = ctx.mode === 'comparison', ctl = ctx.donor === 'control';
    const col = ctl ? 'normalized_control_matched_pooled' : 'normalized_transfer_pooled', fam = S.family(id, 'agg');
    const avail = (dd) => fam.startsWith('main') || EX.core.directions.find((x) => x.id === dd).kind === 'primary';
    el.append(h('div', { class: 'plot-title' }, fam.startsWith('main') ? 'All twelve class directions' : 'The four primary directions'),
      h('div', { class: 'plot-sub' }, `${ctl ? 'same-class control' : 'normalized transfer'} for each source (row) → base (column); click a cell to select that direction`));
    const wrap = h('div', { class: cmp ? 'two' : '' }); el.appendChild(wrap);
    for (const sp of sps) {
      const g = h('div', {});
      if (cmp) wrap.appendChild(h('div', {}, h('div', { class: 'small', style: 'margin-bottom:2px' }, h('span', { class: 'mk ' + KEY[sp] }), ' ', EX.SPLIT_LABEL[sp]), g));
      else wrap.appendChild(g);
      CH.grid(g, { rows: CN.map((x) => x.replace('Both ', 'both ')), cols: CN.map((x) => x.replace('Both ', 'both ')), labelW: 66, maxCell: 62, aspect: 0.52, top: 18,
        value: (i, j) => { if (i === j) return NaN; const dd = `${CLS[j]}<-${CLS[i]}`; if (!avail(dd)) return NaN; const r = S.pat(sp, m, id, dd); return r ? r.t.num(r.i, col) : NaN; },
        color: (v) => CH.div(v, 1), text: (v) => f.n(100 * v, 0) + '%', textColor: (v) => CH.inkOn(v, 1),
        sel: ctx.direction !== 'agg' ? { i: dirParse(ctx.direction).source, j: dirParse(ctx.direction).base } : undefined,
        tip: (i, j, v) => (i === j ? 'same class: not a contrast' : `<b>${CN[i]} → ${CN[j]}</b> (source → base)<br>${isFinite(v) ? f.n(100 * v, 1) + '% of the gap' : 'not measured in this family'}<br><span class="tt-k">${EX.core.directions.find((x) => x.id === `${CLS[j]}<-${CLS[i]}`).kind}</span>`),
        onPick: (i, j) => { if (i !== j && ctx.page && avail(`${CLS[j]}<-${CLS[i]}`)) ctx.onDirection ? ctx.onDirection(`${CLS[j]}<-${CLS[i]}`) : ctx.page.set({ direction: `${CLS[j]}<-${CLS[i]}` }); } });
    }
    el.appendChild(h('div', { class: 'small muted', style: 'margin-top:4px' }, 'rows: source class · columns: base class · diagonal: same class (no contrast) · primary directions pair left/right fists and both fists/feet within a recording run'));
  };

  EX.MethodPage = MethodPage;
  EX.pages = EX.pages || {};
  for (const m of ['zero', 'mean', 'tracing', 'patching']) EX.pages[m] = (params) => new MethodPage(m, params);
})();
