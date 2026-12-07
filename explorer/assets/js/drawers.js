/* Secondary views (right-hand drawer): how the models are built, all result files, verification and definitions. */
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
    const titles = { intro: 'How the models are built', library: 'All result files', verify: 'Verification, coverage and definitions' };
    el.appendChild(h('div', { class: 'drawer-head' }, h('h2', {}, titles[name]), h('button', { class: 'btn small', onclick: D.close, 'aria-label': 'close' }, 'Close')));
    const body = h('div', {});
    el.appendChild(body);
    ({ intro, library, verify })[name](body, opts);
    el.focus && el.setAttribute('tabindex', '-1');
  };
  D.close = function () { document.getElementById('drawer').hidden = true; current = null; EX.$$('[data-drawer]').forEach((b) => b.classList.remove('on')); };
  D.toggle = (name) => (current === name ? D.close() : D.open(name));

  // ---- input and architecture --------------------------------------------------------------------------------------------
  async function intro(body) {
    const C = EX.core, meta = await EX.localMeta();
    body.appendChild(h('p', {}, EX.esc(C.arch.input), '. Both models read exactly the same validation trials; the trial manifest is identical in both studies.'));
    if (meta) {
      const id = meta.presets.trial_correct, ti = EX.UI.trialInfo(id);
      const eeg = await EX.load('eeg:' + id).catch(() => null);
      if (eeg) {
        const el = h('div', {}); body.appendChild(el);
        EX.chart.eeg(el, { title: `Actual input of trial ${id} (${C.class_short[ti.label]}), all 64 electrodes`, data: EX.f32(eeg), channels: EX.range(64), names: C.electrodes, laneH: 9, exportName: `eeg_${id}_all64` });
      }
    } else body.appendChild(UI.notice('info', 'The EEG of an example trial is part of the local presentation build.'));
    for (const m of ['cbramod', 'labram']) {
      const a = C.arch[m];
      body.appendChild(h('h3', { style: 'margin-top:18px;font:600 13px var(--sans)' }, `${a.name} (${a.checkpoint})`));
      const box = h('div', { class: 'arch-rows' }); body.appendChild(box);
      const row = EX.arch.row(m, { measured: new Map(), selectable: false, unmeasuredText: 'explanatory diagram' });
      box.appendChild(row.svg);
      body.appendChild(UI.kv([['encoder', EX.esc(a.encoder)], ['attention', EX.esc(a.attention)], ['blocks', `${a.layers} · ${EX.esc(a.norm)}; FFN ${a.d_model} → ${a.d_ffn} → ${a.d_model}`],
        ['tokens', EX.esc(a.token_layout)], ['head intervention site', EX.esc(a.head_site)], ['FFN intervention site', EX.esc(a.ffn_site)], ['noise site (tracing)', EX.esc(a.noise_site)], ['residual depths (patching)', EX.esc(a.residual)], ['pretraining', EX.esc(a.pretraining)]]));
    }
    body.appendChild(h('p', {}, h('b', {}, 'Classifier. '), EX.esc(C.arch.classifier)));
    // schematic connectivity
    const g = h('div', { class: 'grid-2e', style: 'margin-top:12px' });
    body.appendChild(g);
    g.append(connectivity('cbramod'), connectivity('labram'));
    body.appendChild(UI.notice('', 'Equal width is not equal function: a CBraMod branch and a LaBraM half both have 100 features per token (4 × 25 versus 5 × 20), but CBraMod’s branches are genuinely spatial and temporal while LaBraM’s groups A / B are fixed, arbitrary halves of full-attention heads. The encoders and pretraining also differ.'));
    // GPT-2 small: the language-model reference (notebooks/gpt2/01_gpt2_ioi_comparison.ipynb)
    const G = C.gpt2, P = EX.ioiPair(0);
    body.appendChild(h('h3', { style: 'margin-top:26px;font:600 13px var(--sans)' }, `GPT-2 small (language-model reference; ${G.model} @ ${G.revision})`));
    const gbox = h('div', { class: 'arch-rows' }); body.appendChild(gbox);
    const grow = EX.arch.row('gpt2', { measured: new Map(), selectable: false });
    gbox.appendChild(grow.svg);
    grow.setInput({ tokens: P.base, changed: 9, answer: P.n2 });
    body.appendChild(UI.kv([['blocks', `${G.layers} layers (numbered 0–${G.layers - 1}) · pre-LayerNorm: x + attn(ln_1(x)), then x + mlp(ln_2(x)); final ln_f`],
      ['attention', `${G.heads} causal heads × ${G.d_head} per layer (d_model ${G.d_model}); each token sees only itself and earlier tokens; heads concatenated → c_proj`],
      ['FFN (MLP)', `${G.d_model} → ${G.d_mlp} → GELU → ${G.d_model}`], ['input', `token embedding (vocabulary ${EX.f.int(G.vocab)}) + learned position embedding (${EX.f.int(G.n_ctx)} positions)`],
      ['output', 'LM head (unembedding tied to the token embedding): next-token scores at the last position; IOI reads the two names'],
      ['task', `${EX.esc(G.task)}; ${G.pairs.length} prompt pairs of ${G.pos_labels.length} tokens from 4 templates`],
      ['intervention sites', 'head output z before c_proj (single heads; zero ablation of all heads keeps the c_proj bias); attention block output; MLP output; residual stream per position; attention pattern and values (top-3 heads)'],
      ['pretraining', 'web text (OpenAI GPT-2); not fine-tuned for this task']]));
    body.appendChild(h('div', { class: 'grid-2e', style: 'margin-top:12px' }, connectivity('gpt2'), h('div', {})));
  }
  function connectivity(model) {
    const W = 360, H = 230, svg = s('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto' });
    if (model === 'gpt2') {                                  // causal attention over the 14 prompt tokens: a lower-triangular mask
      const n = 14, c = 11, gx = 150, gy = 34, toks = EX.ioiPair(0).base.map((t) => t.trim());
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) svg.appendChild(s('rect', { x: gx + j * c, y: gy + i * c, width: c - 1.5, height: c - 1.5, fill: j <= i ? (i === n - 1 ? '#8CA8BC' : '#D9E3E9') : '#F4F2ED', stroke: '#E3E0D9', 'stroke-width': 0.5 }));
      toks.forEach((t, i) => svg.appendChild(s('text', { x: gx - 5, y: gy + i * c + 8.5, 'text-anchor': 'end', style: `font-size:8.5px;fill:${i === 9 ? '#8A6650' : '#66737A'}` }, `${i} ${t}`)));
      svg.appendChild(s('text', { x: gx + (n * c) / 2, y: gy - 8, 'text-anchor': 'middle', style: 'font-size:9.5px;fill:#66737A' }, 'attends to positions 0 → 13'));
      svg.appendChild(s('text', { x: 8, y: H - 12, style: 'font-size:10.5px;fill:#47555C' }, 'last row: the final token can read every earlier token'));
      svg.appendChild(s('text', { x: 8, y: 14, style: 'font: 600 11px var(--sans);fill:#2A363D' }, 'GPT-2 small: which tokens each token can attend to (causal)'));
      return h('div', {}, svg, h('div', { class: 'small muted' }, UI.badge('schematic', 'schematic'), ' connectivity only, not measured attention weights'));
    }
    const gx = 70, gy = 34, cw = 52, ch = 20, rows = 6;
    for (let i = 0; i < rows; i++) for (let j = 0; j < 4; j++) svg.appendChild(s('rect', { x: gx + j * cw, y: gy + i * ch, width: cw - 4, height: ch - 4, fill: '#ECE9E2', stroke: '#CFCCC4' }));
    for (let j = 0; j < 4; j++) svg.appendChild(s('text', { x: gx + j * cw + cw / 2 - 2, y: gy - 8, 'text-anchor': 'middle', style: 'font-size:10px;fill:#66737A' }, `${j}–${j + 1} s`));
    for (let i = 0; i < rows; i++) svg.appendChild(s('text', { x: gx - 6, y: gy + i * ch + 13, 'text-anchor': 'end', style: 'font-size:9.5px;fill:#66737A' }, ['FC3', 'C3', 'Cz', 'C4', 'CP4', '…'][i]));
    const q = { i: 2, j: 1 }, qx = gx + q.j * cw + (cw - 4) / 2, qy = gy + q.i * ch + (ch - 4) / 2;
    const line = (i, j, col, dash) => svg.appendChild(s('line', { x1: qx, y1: qy, x2: gx + j * cw + (cw - 4) / 2, y2: gy + i * ch + (ch - 4) / 2, stroke: col, 'stroke-width': 1.2, 'stroke-dasharray': dash || null, opacity: 0.85 }));
    if (model === 'cbramod') {
      for (let i = 0; i < rows; i++) if (i !== q.i) line(i, q.j, '#3B5C72');
      for (let j = 0; j < 4; j++) if (j !== q.j) line(q.i, j, '#4B6744', '3 2');
      svg.appendChild(s('text', { x: 8, y: H - 26, style: 'font-size:10.5px;fill:#3B5C72' }, 'spatial heads: other electrodes, same second'));
      svg.appendChild(s('text', { x: 8, y: H - 12, style: 'font-size:10.5px;fill:#4B6744' }, 'temporal heads: other seconds, same electrode'));
    } else {
      for (let i = 0; i < rows; i++) for (let j = 0; j < 4; j++) if (i !== q.i || j !== q.j) line(i, j, (i + j) % 2 ? '#3B5C72' : '#4B6744');
      svg.appendChild(s('rect', { x: gx + 4 * cw + 8, y: gy + 2 * ch, width: 30, height: ch - 4, fill: '#E3E0D9', stroke: '#CFCCC4' }));
      svg.appendChild(s('text', { x: gx + 4 * cw + 23, y: gy + 2 * ch - 4, 'text-anchor': 'middle', style: 'font-size:9.5px;fill:#66737A' }, 'CLS'));
      line(2, 4.15, '#89979D', '2 2');
      svg.appendChild(s('text', { x: 8, y: H - 26, style: 'font-size:10.5px;fill:#47555C' }, 'every head attends to all 257 tokens'));
      svg.appendChild(s('text', { x: 8, y: H - 12, style: 'font-size:10.5px;fill:#47555C' }, '(groups A / B use the same connectivity)'));
    }
    svg.appendChild(s('rect', { x: qx - (cw - 4) / 2, y: qy - (ch - 4) / 2, width: cw - 4, height: ch - 4, fill: 'none', stroke: '#2A363D', 'stroke-width': 1.8 }));
    svg.appendChild(s('text', { x: 8, y: 14, style: 'font: 600 11px var(--sans);fill:#2A363D' }, `${EX.MODELS[model]}: which tokens one query token can attend to`));
    return h('div', {}, svg, h('div', { class: 'small muted' }, UI.badge('schematic', 'schematic'), ' connectivity only, not measured attention weights'));
  }

  // ---- data library ---------------------------------------------------------------------------------------------------------
  function library(body, opts) {
    const cat = EX.core.catalog;
    body.appendChild(h('p', { class: 'small' }, `${cat.length} files of the Git-tracked results/ folder (${f.n(cat.reduce((a, b) => a + b.bytes, 0) / 2 ** 20, 1)} MiB), each with its SHA-256. Every CSV is browsable with every original column; values are shown exactly as stored. `,
      `Study index built from results/manifest.csv with SHA-256 ${EX.esc(EX.core.meta.results_manifest_sha256.slice(0, 16))}…`));
    const q = h('input', { type: 'search', placeholder: 'filter files (path, description, model…)', style: 'width:100%;margin:6px 0' });
    const list = h('div', { class: 'tablewrap', style: 'max-height:300px' });
    const view = h('div', { style: 'margin-top:14px' });
    body.append(q, list, view);
    const draw = () => {
      const k = q.value.toLowerCase();
      const t = h('table', { class: 'dt' });
      t.appendChild(h('tr', {}, ...['file', 'study', 'rows × cols', 'description'].map((x) => h('th', {}, x))));
      cat.filter((e) => !k || `${e.path} ${e.description} ${e.study} ${e.model}`.toLowerCase().includes(k)).forEach((e) => {
        const tr = h('tr', { style: 'cursor:pointer', onclick: () => show(e) }, h('td', {}, h('code', {}, e.path)), h('td', {}, e.study), h('td', { class: 'n' }, e.rows !== undefined ? `${f.int(e.rows)} × ${e.columns.length}` : e.kind), h('td', { style: 'white-space:normal' }, e.description));
        t.appendChild(tr);
      });
      EX.clear(list).appendChild(t);
    };
    const show = async (e) => {
      EX.clear(view);
      view.appendChild(h('div', { class: 'small' }, h('b', {}, e.path), ` · ${f.int(e.bytes)} bytes · SHA-256 `, h('code', {}, e.sha256)));
      if (e.kind === 'csv') { const t = await EX.table(e.path); const box = h('div', {}); view.appendChild(box); UI.table(box, t, { name: e.path.replace(/\//g, '_'), source: 'results/' + e.path }); }
      else if (e.kind === 'png') view.appendChild(h('img', { src: EX.rawURL(e.path), alt: e.path, style: 'max-width:100%;border:1px solid var(--rule)' }));
      else if (e.kind === 'xlsx') view.appendChild(h('a', { href: EX.rawURL(e.path), download: e.path.split('/').pop() }, 'download workbook'));
      else {
        const text = await EX.text(e.path);
        let shown = text;
        if (e.kind === 'json') { try { shown = JSON.stringify(JSON.parse(text), null, 2); } catch (err) { /* keep */ } }
        view.appendChild(h('div', {}, h('button', { class: 'btn small', onclick: () => EX.download(e.path.split('/').pop(), text, 'text/plain') }, 'download')));
        view.appendChild(h('pre', { style: 'white-space:pre-wrap;font:12px/1.45 var(--mono);background:var(--white);border:1px solid var(--rule);padding:10px;max-height:520px;overflow:auto' }, shown));
      }
    };
    q.addEventListener('input', EX.debounce(draw, 150));
    draw();
    if (opts.file) { q.value = opts.file; draw(); const e = cat.find((x) => x.path === opts.file); if (e) show(e); }
  }

  // ---- verification -----------------------------------------------------------------------------------------------------------
  async function verify(body) {
    const C = EX.core, R = C.registry, meta = await EX.localMeta();
    body.appendChild(h('p', {}, `Target conditions counted from the result manifests (not a hand-written list): `, h('b', {}, f.int(R.totals.total)),
      ` = CBraMod ${f.int(R.totals.cbramod)} + LaBraM-Base ${f.int(R.totals.labram_original)} (original) + ${f.int(R.totals.labram_supplement)} (head-group supplement) + GPT-2 small ${f.int(R.totals.gpt2)} (language-model reference). `
      + 'Counts include measured directions, noise levels and the 13 tracing positive controls per α of the original studies; the supplement’s re-run controls are excluded (bit-identical to the originals). '
      + 'GPT-2 (results/gpt2/, no coverage table): 4 zero ablations + 144 heads + 24 blocks + 182 residual positions + 9 top-3-head variants, counted from the exported tables; its calibration (printed by the notebook) is shown but not counted.'));
    const t = h('table', { class: 'dt' });
    t.appendChild(h('tr', {}, ...['model', 'study', 'method', 'family', 'α', 'directions', 'targets', 'conditions', 'not complete', 'source'].map((x) => h('th', {}, x))));
    R.sets.forEach((st) => t.appendChild(h('tr', {}, h('td', {}, EX.MODELS[st.model]), h('td', {}, st.study), h('td', {}, st.method), h('td', {}, st.family), h('td', { class: 'n' }, st.alpha ?? ''),
      h('td', { class: 'n' }, st.directions ? st.directions.length : ''), h('td', { class: 'n' }, st.targets.length), h('td', { class: 'n' }, f.int(st.n)), h('td', { class: 'n' }, Object.keys(st.status || {}).length), h('td', {}, h('code', {}, st.source)))));
    body.appendChild(h('div', { class: 'tablewrap', style: 'max-height:320px' }, t));
    body.appendChild(h('h3', { class: 'label', style: 'margin-top:16px' }, 'Builder checks (count reconciliation)'));
    body.appendChild(h('ul', { class: 'small' }, ...R.checks.map((c) => h('li', {}, `${c.passed ? 'PASS' : 'FAIL'} · ${c.name} (${c.detail})`))));
    body.appendChild(h('h3', { class: 'label', style: 'margin-top:16px' }, 'Original verification of the studies'));
    const cf = C.configs;
    body.appendChild(UI.kv([
      ['CBraMod three methods', `${EX.esc(cf.cbramod.final.status || '')}; independent recomputation passed: ${cf.cbramod.final.verification_passed}`],
      ['LaBraM-Base three methods', `${EX.esc(cf.labram.final.status || '')}; independent recomputation passed: ${cf.labram.final.verification_passed}`],
      ['CBraMod activation patching', `${EX.esc(cf.cbramod.patching_final.status || '')}; verification passed: ${cf.cbramod.patching_verification.passed} (${cf.cbramod.patching_verification.n_checks} checks)`],
      ['LaBraM-Base activation patching', `${EX.esc(cf.labram.patching_final.status || '')}; verification passed: ${cf.labram.patching_verification.passed} (${cf.labram.patching_verification.n_checks} checks)`],
      ['head-group supplement', `${EX.esc(cf.labram_supplement.final.status || '')}; ${cf.labram_supplement.final.n_checks} notebook checks; independent recomputation passed: ${cf.labram_supplement.verification.passed} (${cf.labram_supplement.verification.n_checks} checks)`],
      ['reports', 'results/*/verification.txt, results/*/activation_patching/verification.txt, results/labram/head_group_supplement/verification.txt (Data library)']]));
    body.appendChild(h('h3', { class: 'label', style: 'margin-top:16px' }, 'Explorer data integrity (this build)'));
    const out = h('div', {});
    body.appendChild(h('p', {}, h('button', { class: 'btn', onclick: async (e) => { e.target.disabled = true; EX.clear(out).appendChild(h('p', { class: 'muted' }, 'running…')); const r = await EX.verify.run();
      EX.clear(out).appendChild(h('p', {}, h('b', {}, r.all_passed ? 'All checks passed' : 'FAILURES'), ` · ${r.checks.length} checks · ${r.seconds} s`));
      out.appendChild(h('ul', { class: 'small' }, ...r.checks.map((c) => h('li', {}, `${c.passed ? 'PASS' : 'FAIL'} · ${c.name}${c.detail ? ' (' + c.detail + ')' : ''}`)))); e.target.disabled = false; } }, 'Run the in-browser checks'),
      ' ', h('span', { class: 'muted small' }, 'resolves every registered condition to its recorded row, checks selectors, numerical mappings and trial-level files')));
    body.appendChild(out);
    if (meta) body.appendChild(h('p', { class: 'small' }, h('b', {}, 'Example selection rules (illustrative, not evidence). '), `trial ${meta.presets.trial_correct}: ${EX.esc(meta.presets.rules.trial_correct)}; trial ${meta.presets.trial_incorrect}: ${EX.esc(meta.presets.rules.trial_incorrect)}; pair ${meta.presets.pair}: ${EX.esc(meta.presets.rules.pair)}.`));
    body.appendChild(h('p', { class: 'small muted' }, 'Original verification (studies) and explorer integrity (this build) are separate: the first recomputed every statistic from the saved logits; the second checks that this explorer shows exactly the recorded rows.'));
    body.appendChild(h('h3', { class: 'label', style: 'margin-top:16px' }, 'How the numbers are defined'));
    guide(body);
  }

  // ---- metric definitions (shown inside the verification view) ---------------------------------------------------------------
  function guide(body) {
    const items = [
      ['Balanced accuracy (BA)', 'Mean of the four per-class recalls; chance is 25%. <i>Pooled</i>: computed over all 1,734 trials. <i>Subject mean</i>: computed per subject, then averaged over the 19 subjects (each subject weighs the same). BA loss = clean − intervened, in percentage points (pp).'],
      ["Cohen's kappa, weighted F1", 'Pooled agreement beyond chance (kappa, a decimal) and the class-weighted F1 (fraction or %). Shown as recorded; losses are clean − intervened.'],
      ['True-class margin', 'z[true class] − the largest other logit. A margin drop is clean − intervened; the absolute change ignores sign. Logit units, not probabilities.'],
      ['Signed versus absolute effects', 'Signed effects can cancel across trials or subjects; absolute changes cannot. Negative BA loss means the intervention improved accuracy on these data.'],
      ['Paired subjects, CIs', 'Every effect is first computed within each subject, then averaged; the 95% interval is a percentile bootstrap over the 19 subjects (10,000 resamples, fixed seed). Overlapping intervals are not a paired test.'],
      ['p and q', 'p: exact two-sided sign-flip test over subjects (all 2^19 sign patterns). q: Benjamini–Hochberg within one predeclared test family (e.g. all single heads of a model and method); families are never pooled, and the LaBraM head-group supplement is its own family. Validation-only: exploratory.'],
      ['Causal tracing: TE, IE, recovery', 'TE = margin(clean) − margin(corrupted); IE = margin(restored) − margin(corrupted). Recovery = mean IE / mean TE × 100 (draws → trials → subjects). Fixed margin uses the clean run’s strongest wrong class for every run; dynamic uses each run’s own. Values below 0 or above 100% are real outcomes and are never clipped; recovery is undefined when TE < 0.1 logit.'],
      ['Activation patching: transfer', 'm(z) = z[source class] − z[base class]. Gap = m(clean source) − m(clean base); transfer = m(patched base) − m(clean base). Normalized (pooled) = Σ transfer / Σ gap; subject-balanced = ratio of equally weighted subject means. Control-adjusted subtracts the transfer from a matched donor of the base’s own class (matched pairs only).'],
      ['Illustration', '<span class="badge schematic">illustrative</span> If a base trial has m = −3 and its source m = +4 (gap 7), and patching a target makes the base m = +0.5, the transfer is 3.5 logits = 50% of the gap. These numbers are made up for the example and are not data.'],
    ];
    for (const [k, v] of items) body.append(h('h3', { style: 'font:600 14px var(--sans);margin:14px 0 4px' }, k), h('p', { class: 'small', html: v }));
  }
})();
