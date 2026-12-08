/* Secondary views (right-hand drawer): the two models and their encoders, all result files of both splits, verification and the
   metric definitions. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, f = EX.f, UI = EX.UI, s = EX.s;
  const D = (EX.drawer = {});
  let current = null;

  D.open = function (name, opts = {}) {
    const el = document.getElementById('drawer');
    el.hidden = false;
    current = name;
    EX.$$('[data-drawer]').forEach((b) => b.classList.toggle('on', b.dataset.drawer === name));
    EX.clear(el);
    const titles = { intro: 'The two models and their input encoders', library: 'All result files', verify: 'Verification, coverage and definitions' };
    el.appendChild(h('div', { class: 'drawer-head' }, h('h2', {}, titles[name]), h('button', { class: 'btn small', onclick: D.close, 'aria-label': 'close' }, 'Close')));
    const body = h('div', {});
    el.appendChild(body);
    ({ intro, library, verify })[name](body, opts);
    el.setAttribute('tabindex', '-1');
    el.focus();
  };
  D.close = function () { document.getElementById('drawer').hidden = true; current = null; EX.$$('[data-drawer]').forEach((b) => b.classList.remove('on')); };
  D.toggle = (name) => (current === name ? D.close() : D.open(name));

  // ---- models ---------------------------------------------------------------------------------------------------------------
  function intro(body) {
    const C = EX.core;
    body.appendChild(h('p', {}, `Input: ${C.arch.input}. Both models read exactly the same trials on each split (validation ${f.int(C.splits.validation.n_trials)} trials of ${C.splits.validation.subjects.length} people; held-out test ${f.int(C.splits.test.n_trials)} trials of ${C.splits.test.subjects.length} people).`));
    for (const m of ['cbramod', 'labram']) {
      const a = C.arch[m];
      body.appendChild(h('h3', {}, `${a.name} (${a.checkpoint})`));
      body.appendChild(h('div', { class: 'illus' }, EX.arch.encoderFigure(m, { noise: true })));
      body.appendChild(h('p', { class: 'small' }, EX.arch.encoderText[m], ' The marked point is where causal tracing adds its noise.'));
      body.appendChild(UI.kvTable([['encoder', EX.esc(a.encoder)], ['attention', EX.esc(a.attention)], ['layers', `${a.layers} · ${EX.esc(a.norm)}; FFN ${a.d_model} → ${a.d_ffn} → ${a.d_model}`],
        ['tokens', EX.esc(a.token_layout)], ['head intervention site', EX.esc(a.head_site)], ['FFN intervention site', EX.esc(a.ffn_site)], ['noise site (tracing)', EX.esc(a.noise_site)],
        ['residual depths (patching)', EX.esc(a.residual)], ['pretraining', EX.esc(a.pretraining)]]));
    }
    body.appendChild(h('p', { class: 'small', style: 'margin-top:12px' }, h('b', {}, 'Classifier. '), EX.esc(C.arch.classifier)));
    const g = h('div', { class: 'two', style: 'margin-top:12px' });
    body.appendChild(g);
    g.append(connectivity('cbramod'), connectivity('labram'));
    body.appendChild(UI.notice('', 'Equal width is not equal function: a CBraMod branch and a LaBraM half both have 100 features per token (4 × 25 versus 5 × 20), but CBraMod’s branches are genuinely spatial and temporal while LaBraM’s groups A / B are fixed, arbitrary halves of full-attention heads. The encoders and pretraining also differ.'));
  }
  function connectivity(model) {
    const W = 360, H = 230, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'mini', style: 'width:100%;height:auto' });
    const gx = 70, gy = 34, cw = 52, ch = 20, rows = 6;
    for (let i = 0; i < rows; i++) for (let j = 0; j < 4; j++) svg.appendChild(s('rect', { x: gx + j * cw, y: gy + i * ch, width: cw - 4, height: ch - 4, fill: '#EEEBE5', stroke: '#D9D5CD' }));
    for (let j = 0; j < 4; j++) svg.appendChild(s('text', { x: gx + j * cw + cw / 2 - 2, y: gy - 8, 'text-anchor': 'middle' }, `${j}–${j + 1} s`));
    for (let i = 0; i < rows; i++) svg.appendChild(s('text', { x: gx - 6, y: gy + i * ch + 13, 'text-anchor': 'end' }, ['FC3', 'C3', 'Cz', 'C4', 'CP4', '…'][i]));
    const q = { i: 2, j: 1 }, qx = gx + q.j * cw + (cw - 4) / 2, qy = gy + q.i * ch + (ch - 4) / 2;
    const line = (i, j, col, dash) => svg.appendChild(s('line', { x1: qx, y1: qy, x2: gx + j * cw + (cw - 4) / 2, y2: gy + i * ch + (ch - 4) / 2, stroke: col, 'stroke-width': 1.2, 'stroke-dasharray': dash || null, opacity: 0.85 }));
    if (model === 'cbramod') {
      for (let i = 0; i < rows; i++) if (i !== q.i) line(i, q.j, '#5E86A3');
      for (let j = 0; j < 4; j++) if (j !== q.j) line(q.i, j, '#6F8A67', '3 2');
      svg.appendChild(s('text', { x: 8, y: H - 26 }, 'spatial heads: other electrodes, same second'));
      svg.appendChild(s('text', { x: 8, y: H - 12 }, 'temporal heads (dashed): other seconds, same electrode'));
    } else {
      for (let i = 0; i < rows; i++) for (let j = 0; j < 4; j++) if (i !== q.i || j !== q.j) line(i, j, '#8E9AA0');
      svg.appendChild(s('rect', { x: gx + 4 * cw + 8, y: gy + 2 * ch, width: 30, height: ch - 4, fill: '#E3E0D9', stroke: '#CFCCC4' }));
      svg.appendChild(s('text', { x: gx + 4 * cw + 23, y: gy + 2 * ch - 4, 'text-anchor': 'middle' }, 'CLS'));
      line(2, 4.15, '#8E9AA0', '2 2');
      svg.appendChild(s('text', { x: 8, y: H - 26 }, 'every head attends to all 257 tokens'));
      svg.appendChild(s('text', { x: 8, y: H - 12 }, '(groups A / B have the same connectivity)'));
    }
    svg.appendChild(s('rect', { x: qx - (cw - 4) / 2, y: qy - (ch - 4) / 2, width: cw - 4, height: ch - 4, fill: 'none', stroke: '#34434B', 'stroke-width': 1.8 }));
    svg.appendChild(s('text', { x: 8, y: 14, class: 'ttl' }, `${EX.MODELS[model]}: which tokens one query token can attend to`));
    return h('div', {}, svg, h('div', { class: 'small muted' }, UI.badge('illus-b', 'schematic'), ' connectivity only, not measured attention weights'));
  }

  // ---- data library -------------------------------------------------------------------------------------------------------------
  function library(body, opts) {
    const cat = EX.core.catalog;
    const sum = (sp) => cat.filter((e) => e.split === sp);
    body.appendChild(h('p', { class: 'small' }, `${cat.length} files: ${sum('validation').length} of results/ (validation split), ${sum('test').length} of results_test/ (held-out test split) and ${sum('comparison').length} validation-versus-test tables, each with its SHA-256. Every CSV is browsable with every original column, values exactly as stored. The GPT-2 language-model reference (results/gpt2/) stays in the repository and on the branch gpt2-website; it is not part of this website.`));
    let which = opts.split || 'all';
    const q = h('input', { type: 'search', placeholder: 'filter files (path, description, model…)', style: 'width:100%;margin:6px 0' });
    const seg = h('div', {});
    const list = h('div', { class: 'tablewrap', style: 'max-height:320px' });
    const view = h('div', { style: 'margin-top:14px' });
    body.append(seg, q, list, view);
    const drawSeg = () => EX.clear(seg).appendChild(UI.seg([{ value: 'all', label: 'All' }, { value: 'validation', label: 'Validation' }, { value: 'test', label: 'Test' }, { value: 'comparison', label: 'Comparison' }], which, (v) => { which = v; drawSeg(); draw(); }, 'split'));
    const draw = () => {
      const k = q.value.toLowerCase();
      const t = h('table', { class: 'dt' });
      t.appendChild(h('tr', {}, ...['file', 'split', 'rows × cols', 'description'].map((x) => h('th', {}, x))));
      cat.filter((e) => (which === 'all' || e.split === which) && (!k || `${e.path} ${e.description} ${e.study} ${e.model}`.toLowerCase().includes(k))).forEach((e) => {
        t.appendChild(h('tr', { style: 'cursor:pointer', onclick: () => show(e) }, h('td', {}, h('code', {}, e.path)), h('td', {}, e.split), h('td', { class: 'n' }, e.rows !== undefined ? `${f.int(e.rows)} × ${e.columns.length}` : e.kind), h('td', { style: 'white-space:normal' }, e.description)));
      });
      EX.clear(list).appendChild(t);
    };
    const show = async (e) => {
      EX.clear(view);
      view.appendChild(h('div', { class: 'small' }, h('b', {}, e.path), ` · ${f.int(e.bytes)} bytes · SHA-256 `, h('code', {}, e.sha256)));
      if (e.kind === 'csv' || e.kind === 'csv.gz') { const t = await EX.table(e.path); const box = h('div', {}); view.appendChild(box); UI.table(box, t, { name: e.path.replace(/\//g, '_'), source: e.path }); }
      else if (e.kind === 'png') view.appendChild(h('img', { src: EX.rawURL(e.path), alt: e.path, style: 'max-width:100%;border:1px solid var(--rule)' }));
      else if (e.kind === 'xlsx') view.appendChild(h('a', { href: EX.rawURL(e.path), download: e.path.split('/').pop() }, 'download workbook'));
      else {
        const text = await EX.text(e.path);
        let shown = text;
        if (e.kind === 'json') { try { shown = JSON.stringify(JSON.parse(text), null, 2); } catch (err) { /* keep */ } }
        view.appendChild(h('div', {}, h('button', { class: 'btn small', onclick: () => EX.download(e.path.split('/').pop(), text, 'text/plain') }, 'download')));
        view.appendChild(h('pre', { style: 'white-space:pre-wrap;font:12px/1.45 var(--mono);background:var(--panel);border:1px solid var(--rule);padding:10px;max-height:520px;overflow:auto' }, shown));
      }
    };
    q.addEventListener('input', EX.debounce(draw, 150));
    drawSeg();
    draw();
    if (opts.file) { q.value = opts.file; draw(); const e = cat.find((x) => x.path === opts.file); if (e) show(e); }
  }

  // ---- verification ---------------------------------------------------------------------------------------------------------------
  function verify(body) {
    const C = EX.core;
    for (const sp of EX.SPLITS) {
      const R = C.splits[sp].registry;
      body.appendChild(h('h3', {}, `${EX.SPLIT_LABEL[sp]} split · ${f.int(R.totals.total)} target conditions`));
      body.appendChild(h('p', { class: 'small' }, `CBraMod ${f.int(R.totals.cbramod)} + LaBraM-Base ${f.int(R.totals.labram_original)} (original) + ${f.int(R.totals.labram_supplement)} (head-group supplement), counted from the ${sp === 'test' ? 'results_test/' : 'results/'} manifests (not a hand-written list); includes measured directions, noise levels and the 13 tracing positive controls per α of the original studies.`));
      const t = h('table', { class: 'dt' });
      t.appendChild(h('tr', {}, ...['model', 'study', 'method', 'family', 'α', 'directions', 'targets', 'conditions', 'not complete'].map((x) => h('th', {}, x))));
      R.sets.forEach((st) => t.appendChild(h('tr', {}, h('td', {}, EX.MODELS[st.model]), h('td', {}, st.study), h('td', {}, st.method), h('td', {}, st.family), h('td', { class: 'n' }, st.alpha ?? ''),
        h('td', { class: 'n' }, st.directions ? st.directions.length : ''), h('td', { class: 'n' }, st.targets.length), h('td', { class: 'n' }, f.int(st.n)), h('td', { class: 'n' }, Object.keys(st.status || {}).length))));
      body.appendChild(h('details', { class: 'more' }, h('summary', {}, 'condition sets'), h('div', { class: 'tablewrap', style: 'max-height:300px' }, t)));
      body.appendChild(h('ul', { class: 'small' }, ...R.checks.map((c) => h('li', {}, `${c.passed ? 'PASS' : 'FAIL'} · ${c.name} (${c.detail})`))));
      const cf = C.splits[sp].configs;
      body.appendChild(UI.kvTable([
        ['CBraMod zero, mean, tracing', `${EX.esc(cf.cbramod.final.status || '')}; independent recomputation passed: ${cf.cbramod.final.verification_passed}`],
        ['LaBraM-Base zero, mean, tracing', `${EX.esc(cf.labram.final.status || '')}; independent recomputation passed: ${cf.labram.final.verification_passed}`],
        ['CBraMod activation patching', `${EX.esc(cf.cbramod.patching_final.status || '')}; verification passed: ${cf.cbramod.patching_verification.passed} (${cf.cbramod.patching_verification.n_checks} checks)`],
        ['LaBraM-Base activation patching', `${EX.esc(cf.labram.patching_final.status || '')}; verification passed: ${cf.labram.patching_verification.passed} (${cf.labram.patching_verification.n_checks} checks)`],
        ['head-group supplement', `${EX.esc(cf.labram_supplement.final.status || '')}; ${cf.labram_supplement.final.n_checks} notebook checks; independent recomputation passed: ${cf.labram_supplement.verification.passed} (${cf.labram_supplement.verification.n_checks} checks)`]]));
    }
    body.appendChild(h('h3', {}, 'The two splits share one design'));
    body.appendChild(h('ul', { class: 'small' }, ...C.cross_split_checks.map((c) => h('li', {}, `${c.passed ? 'PASS' : 'FAIL'} · ${c.name}${c.detail ? ' (' + c.detail + ')' : ''}`))));
    body.appendChild(h('p', { class: 'small' }, 'Test-run protocol, predeclared criteria and the full validation-versus-test report: notebooks/test_split/README.md and results_test/README.md in the repository.'));
    body.appendChild(h('h3', {}, 'Explorer data integrity (this build)'));
    const out = h('div', {});
    body.appendChild(h('p', {}, h('button', { class: 'btn', onclick: async (e) => { e.target.disabled = true; EX.clear(out).appendChild(h('p', { class: 'muted' }, 'running… (about half a minute)')); const r = await EX.verify.run();
      EX.clear(out).appendChild(h('p', {}, h('b', {}, r.all_passed ? 'All checks passed' : 'FAILURES'), ` · ${r.checks.length} checks · ${r.seconds} s`));
      out.appendChild(h('ul', { class: 'small' }, ...r.checks.map((c) => h('li', {}, `${c.passed ? 'PASS' : 'FAIL'} · ${c.name}${c.detail ? ' (' + c.detail + ')' : ''}`)))); e.target.disabled = false; } }, 'Run the in-browser checks'),
      ' ', h('span', { class: 'muted small' }, 'every registered condition of both splits resolves to its recorded row; every selector setting; rendered numbers equal the recorded values')));
    body.appendChild(out);
    body.appendChild(h('h3', {}, 'How the numbers are defined'));
    guide(body);
  }
  function guide(body) {
    const items = [
      ['Balanced accuracy (BA) and BA loss', 'Mean of the four per-class recalls; chance is 25%. <i>Pooled</i>: over all trials of the split. <i>Subject mean</i>: per person, then averaged (each person weighs the same). BA loss = clean − intervened, in percentage points (pp); negative = accuracy went up.'],
      ['Margin recovery (causal tracing)', 'True-class margin = z[true class] − the strongest wrong logit (fixed: the clean run’s strongest wrong class). TE = margin(clean) − margin(corrupted); IE = margin(restored) − margin(corrupted). Recovery = mean IE / mean TE × 100 (draws → trials → people). Below 0% or above 100% are real outcomes and are never clipped; recovery is undefined when TE < 0.1 logit.'],
      ['Normalized transfer (activation patching)', 'm(z) = z[source class] − z[base class]. Gap = m(clean source) − m(clean base); transfer = m(patched base) − m(clean base). Pooled = Σ transfer / Σ gap; subject-balanced = ratio of equally weighted subject means.'],
      ['Source-class flips', 'Share of pairs whose patched base trial is classified as the source class. A decision count, not a margin.'],
      ['Same-class-adjusted transfer', 'Transfer minus the transfer obtained by copying from a donor of the base trial’s own class (same person and run; matched pairs only), normalized by the same gap.'],
      ['Paired subjects, CIs, p and q', 'Effects are computed within each person, then averaged; 95% CIs: percentile bootstrap over people (10,000 resamples, fixed seed). p: exact two-sided sign-flip test over people. q: Benjamini–Hochberg within one predeclared test family; the head-group supplement is its own family. Validation p values are exploratory; the test split checks predeclared findings.'],
      ['Validation versus test', 'Significant = q < 0.05. Replicated = significant on both splits with the same sign. Agreement per family: Pearson r, same-sign share, share of test values inside the validation 95% CI.'],
      ['Illustration', '<span class="badge illus-b">illustrative</span> marks schematic activations and matrices: their values are made up to show the operation and are not data.'],
    ];
    for (const [k, v] of items) body.append(h('h3', {}, k), h('p', { class: 'small', html: v }));
  }
})();
