/* Page 05: Findings. The eight predeclared findings F1-F8, checked on the validation split (where they were found) and once on the
   held-out test split, read from results_test/validation_vs_test/findings.csv, each with one chart in a single unit drawn from the
   recorded tables, plus what differs between the splits. No number is typed in by hand. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, f = EX.f, UI = EX.UI, S = EX.store, CH = EX.chart;
  const M2 = ['cbramod', 'labram'], KEY = { validation: 'val', test: 'test' }, pad = EX.pad;

  const F = [
    { id: 'F1', title: 'Both models rely most on their feed-forward networks', link: ['zero', { model: 'labram', target: 'ALL-FFN' }],
      text: 'Switching off (zero) or averaging (mean) all 12 FFNs costs far more balanced accuracy than doing the same to all attention heads, in both models.' },
    { id: 'F2', title: 'LaBraM-Base depends more on attention than CBraMod', link: ['patching', { model: 'labram', target: 'ALL-HEADS' }],
      text: 'Copying all heads from a trial of another movement moves about half of the class gap in LaBraM-Base and almost none in CBraMod; switching all heads off also costs LaBraM-Base more.' },
    { id: 'F3', title: 'CBraMod funnels the class difference through its first FFN', link: ['patching', { model: 'cbramod', target: 'L01-FFN' }],
      text: 'Copying only the layer-1 FFN moves nearly the whole class gap in CBraMod but little in LaBraM-Base; restoring it under noise shows the same contrast.' },
    { id: 'F4', title: 'LaBraM-Base’s heads act collectively', link: ['zero', { model: 'labram', target: 'ALL-HEADS-A' }],
      text: 'All heads together do more than the sum of the two fixed halves A and B (zero ablation and patching), and restore less than the sum under noise. Groups A / B are arbitrary halves, so this shows that the effect is collective, not how it arises.' },
    { id: 'F5', title: 'The first second of the trial carries the class difference', link: ['patching', { model: 'labram', res: 'D06-T1' }],
      text: 'Copying only the first second of the residual stream (all 64 electrodes) moves most of the class gap at every depth, in both models; the other seconds move far less. Token positions are model positions, not brain sources.' },
    { id: 'F6', title: 'No single head matters much', link: ['patching', { model: 'labram', target: 'L05-H03' }],
      text: 'The strongest single head moves less than 10% of the class gap in either model (criterion: below 10%).' },
    { id: 'F7', title: 'Selected heads pass on what they read, not where they look', link: ['patching', { model: 'labram', sh: 'L05-H03/value' }],
      text: 'For each of the three selected heads per model, copying only the attention pattern moves almost nothing and copying only the values reproduces the whole head (criterion: both within 1 point of the gap).' },
    { id: 'F8', title: 'Restoring all FFNs recovers more than restoring all heads', link: ['tracing', { model: 'cbramod', target: 'ALL-FFN' }],
      text: 'Under noise, putting back all 12 clean FFN outputs raises the true-class margin more than putting back all heads, in both models and at both noise levels (difference intervals above 0).' },
  ];
  const unitOf = (part) => (/pp BA loss/.test(part) ? 'pp' : /points of the gap/.test(part) ? 'points' : /logit/.test(part) ? 'logit' : /% of TE/.test(part) ? 'pctTE' : /zero \(expected/.test(part) ? 'pp' : /activation_patching \(expected|normalized transfer/.test(part) ? 'frac' : /tracing, alpha/.test(part) ? 'logit' : 'frac');
  const FMT = { pp: (v) => f.n(v, 2) + ' pp', points: (v) => f.n(v, 3) + ' pts', logit: (v) => f.n(v, 3) + ' logit', pctTE: (v) => f.n(v, 1) + ' %TE', frac: (v) => f.n(100 * v, 1) + '%' };

  class Findings {
    constructor(params) { this.p = params || {}; }
    get mode() { return EX.shared.split; }
    update() { this.render(); return true; }
    async mount(root) {
      EX.busy();
      try { this.root = root; await this.render(); } finally { EX.done(); }
    }
    async render() {
      EX.busy();
      try {
        const sps = S.splitsFor(this.mode);
        await S.ready([['findings'], ...sps.flatMap((sp) => [['patching', sp, 'main_primary'], ['patching', sp, 'residual'], ['collective', sp], ['ablation', sp, 'zero']])]);
        this.build(EX.clear(this.root));
        EX.go('findings', { split: this.mode !== 'validation' ? this.mode : undefined }, true, true);
      } finally { EX.done(); }
    }
    build(root) {
      const T = S.cache.findings, mode = this.mode, sps = S.splitsFor(mode), cmp = mode === 'comparison';
      const art = h('article', { class: 'findings stepped' });
      root.appendChild(art);
      const base = (sp, m) => EX.core.splits[sp].baseline[m].ba_pooled_frac;
      art.appendChild(h('header', { class: 'page-head keep', 'data-step': 0 }, h('div', {}, h('div', { class: 'page-num' }, '05'), h('h1', {}, 'Findings'),
        h('p', { class: 'lede' }, `Two EEG foundation models fine-tuned on the same four-class motor-imagery task reach similar accuracy (validation ${f.pct(base('validation', 'cbramod'))} and ${f.pct(base('validation', 'labram'))}; held-out test ${f.pct(base('test', 'cbramod'))} and ${f.pct(base('test', 'labram'))}). Eight findings were stated on the validation split before the held-out test split was run once with identical settings.`)),
        h('div', { class: 'split-note', html: cmp ? '<b>Validation vs test</b>: both verdicts shown.' : `<b>${mode === 'test' ? 'Held-out test split' : 'Validation split'}</b> values; switch to Compare for both.` })));
      const R = EX.core.splits;
      art.appendChild(h('div', { class: 'studymap keep', 'data-step': 0 },
        h('div', {}, h('b', {}, `${f.int(R.validation.n_trials)} / ${f.int(R.test.n_trials)}`), h('span', {}, `validation / test trials, ${R.validation.subjects.length} / ${R.test.subjects.length} people, 4 movements`)),
        h('div', {}, h('b', {}, '2'), h('span', {}, 'models: CBraMod and LaBraM-Base')),
        h('div', {}, h('b', {}, '4'), h('span', {}, 'methods: zero and mean ablation, causal tracing, activation patching')),
        h('div', {}, h('b', {}, `${f.int(R.validation.registry.totals.total)} × 2`), h('span', {}, 'measured conditions, on each split'))));
      // verdict table
      const parts = T.where(() => true);
      const n8 = F.map((x) => parts.filter((i) => T.raw(i, 'finding') === x.id));
      const ok = (sp) => parts.every((i) => T.raw(i, `verdict_${sp}`) === 'reproduces');
      const sumBox = h('section', { class: 'keep', 'data-step': 0, style: 'padding:18px 0 6px' },
        h('div', { class: 'label' }, 'Predeclared criteria'),
        h('p', { style: 'margin:4px 0 8px;font-size:16px', html: sps.map((sp) => `${EX.SPLIT_LABEL[sp]}: <b>${parts.filter((i) => T.raw(i, `verdict_${sp}`) === 'reproduces').length} of ${parts.length}</b> parts meet their criterion${ok(sp) ? '' : ''}`).join(' · ') + (cmp ? ` · overall verdict on test: <b>${F.filter((x, k) => n8[k].every((i) => T.raw(i, 'overall_test_verdict') === 'reproduces')).length} of 8 findings reproduce</b>` : '') }));
      const tab = h('table', { class: 'findings-table' });
      tab.appendChild(h('tr', {}, h('th', {}, 'Finding'), h('th', {}, 'Part'), ...sps.flatMap((sp) => [h('th', { style: 'text-align:right' }, EX.SPLIT_LABEL[sp]), h('th', {}, '')])));
      F.forEach((x, k) => n8[k].forEach((i, j) => {
        const u = unitOf(T.raw(i, 'part'));
        tab.appendChild(h('tr', { class: j === 0 ? 'f-first' : '' }, j === 0 ? h('td', { class: 'stmt', rowspan: n8[k].length }, `${x.id} · ${x.title}`) : null, h('td', {}, T.raw(i, 'part')),
          ...sps.flatMap((sp) => { const v = T.num(i, `value_${sp}`), lo = T.num(i, `ci_low_${sp}`), hi = T.num(i, `ci_high_${sp}`), vd = T.raw(i, `verdict_${sp}`);
            return [h('td', { style: 'text-align:right;white-space:nowrap', 'data-fvalue': T.raw(i, `value_${sp}`) }, FMT[u](v), isFinite(lo) ? h('div', { class: 'muted small' }, `[${FMT[u](lo)}, ${FMT[u](hi)}]`) : null),
              h('td', {}, h('span', { class: 'verdict ' + (vd === 'reproduces' ? 'ok' : 'no') }, vd === 'reproduces' ? (sp === 'validation' ? 'meets criterion' : 'reproduces') : vd))]; })));
      }));
      sumBox.appendChild(h('div', { style: 'overflow-x:auto' }, tab));
      sumBox.appendChild(h('p', { class: 'small muted', style: 'margin:8px 0 0' }, 'Each part has a predeclared direction or threshold (stated in notebooks/test_split/README.md before any test run). Values without an interval are point criteria. Source: results_test/validation_vs_test/findings.csv.'));
      art.appendChild(sumBox);
      // one chart per finding
      F.forEach((x, k) => {
        const sec = h('section', { class: 'finding', 'data-step': k + 1 });
        const chart = h('div', { class: 'plot' });
        const verd = sps.map((sp) => h('span', { class: 'verdict ' + (n8[k].every((i) => T.raw(i, `verdict_${sp}`) === 'reproduces') ? 'ok' : 'no'), style: 'margin-right:12px' },
          `${EX.SPLIT_LABEL[sp]}: ${n8[k].every((i) => T.raw(i, `verdict_${sp}`) === 'reproduces') ? (sp === 'validation' ? 'meets criterion' : 'reproduces') : 'does not'}`));
        sec.append(h('div', {}, h('div', { class: 'f-num' }, x.id), h('h2', {}, x.title), h('p', {}, x.text), h('p', {}, ...verd),
          h('a', { href: EX.hashFor(x.link[0], Object.assign({ split: mode !== 'validation' ? mode : undefined }, x.link[1])) }, 'Open the experiment →')), chart);
        art.appendChild(sec);
        this.chart(x.id, chart, sps, n8[k]);
      });
      art.appendChild(this.differences(sps));
      art.appendChild(h('p', { class: 'ref-note' }, 'Reference: the same tools on GPT-2 small, a language model with a known attention circuit, where a few heads do carry the answer → ',
        h('a', { href: '#/gpt2' }, 'GPT-2 reference')));
      const lim = h('details', { class: 'more keep' }, h('summary', {}, 'What these results do not show'));
      lim.appendChild(h('ul', { class: 'small' }, ...['One trained checkpoint per model. The findings were found on validation and checked once on the held-out test split with every setting, head selection, training mean and noise level fixed in advance.',
        'LaBraM’s pretraining corpus includes the EEG Motor Movement/Imagery Dataset, so its test subjects are held out from fine-tuning and analysis but not from pretraining.',
        'Patching uses pairs whose trials both models classify correctly with a clear margin; test pairs are different trials built with the same rules. Ablated, restored and patched runs are hybrid states (the controls bound but do not remove this).',
        'The same noise multipliers damage LaBraM more than CBraMod; restoration is measured relative to each model’s own damage.',
        'No complete circuit is identified; attention is not shown to be useless; LaBraM’s groups A and B are arbitrary halves, not spatial or temporal heads.'].map((t) => h('li', {}, t))));
      art.appendChild(lim);
    }
    chart(id, el, sps, rows) {
      const cmp = sps.length > 1, T = S.cache.findings;
      const leg = () => cmp && el.appendChild(CH.legend([{ key: 'val', label: 'validation' }, { key: 'test', label: 'test' }]));
      const partsChart = (title, sub, filter) => {
        const rr = rows.filter((i) => !filter || filter(T.raw(i, 'part')));
        const u = unitOf(T.raw(rr[0], 'part'));
        el.append(h('div', { class: 'plot-title' }, title), h('div', { class: 'plot-sub' }, sub));
        leg();
        const g = h('div', {}); el.appendChild(g);
        CH.rows(g, { bars: !cmp, fmt: FMT[u], tickFmt: u === 'frac' ? (v) => f.n(100 * v, 0) + '%' : (v) => f.n(v, Math.abs(v) < 2 && v % 1 ? 1 : 0), labelW: 230,
          rows: rr.map((i) => ({ label: T.raw(i, 'part').replace(/ \((pp BA loss|normalized transfer|points of the gap|fixed-margin IE, logit)\)/, '').replace(': |pattern| and |value - whole head|', '').replace('first one-second position, minimum over the 13 depths', 'first second, lowest depth'),
            tipLabel: T.raw(i, 'part'), series: sps.map((sp) => ({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: T.num(i, `value_${sp}`), lo: T.num(i, `ci_low_${sp}`), hi: T.num(i, `ci_high_${sp}`), tip: T.raw(i, `detail_${sp}`) || '' })) })) });
      };
      if (id === 'F1') return partsChart('All FFNs minus all heads', 'difference in balanced-accuracy loss (pp), paired over people, 95% CI; criterion: above 0');
      if (id === 'F6') return partsChart('Strongest single head', 'normalized transfer of the best single head (4 primary directions); criterion: below 10%');
      if (id === 'F7') return partsChart('Selected heads: the larger of |pattern| and |value − whole head|', 'points of the class gap; criterion: below 1 point');
      if (id === 'F8') return partsChart('All FFNs minus all heads, restored under noise', 'difference in the indirect effect IE (logit), 95% CI; criterion: above 0');
      if (id === 'F2') {
        el.append(h('div', { class: 'plot-title' }, 'Copy all heads from another movement'), h('div', { class: 'plot-sub' }, 'normalized transfer (4 primary directions), 95% CI'));
        leg();
        const g = h('div', {}); el.appendChild(g);
        CH.rows(g, { bars: !cmp, fmt: (v) => f.n(100 * v, 1) + '%', tickFmt: (v) => f.n(100 * v, 0) + '%', labelW: 130, min: 0,
          rows: M2.map((m) => ({ label: EX.MODELS[m], series: sps.map((sp) => { const r = S.pat(sp, m, 'ALL-HEADS', 'agg'); return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: r.t.num(r.i, 'normalized_transfer_pooled'), lo: r.t.num(r.i, 'normalized_transfer_pooled_ci_low'), hi: r.t.num(r.i, 'normalized_transfer_pooled_ci_high'), color: m === 'labram' ? '#5E86A3' : '#929DA3' }; }) })) });
        return;
      }
      if (id === 'F3' || id === 'F5') {
        const two = h('div', { class: 'two', style: 'gap:18px' });
        el.append(h('div', { class: 'plot-title' }, id === 'F3' ? 'Copy one FFN at a time, layer 1 to 12' : 'Copy only the first second, at each depth'),
          h('div', { class: 'plot-sub' }, id === 'F3' ? 'normalized transfer (4 primary directions)' : 'normalized transfer of 0–1 s (bold) and of the other seconds (faint), 4 primary directions'));
        leg();
        el.appendChild(two);
        for (const m of M2) {
          const c = h('div', {}, h('div', { class: 'small', style: 'font-weight:600' }, EX.MODELS[m])), g = h('div', {});
          c.appendChild(g); two.appendChild(c);
          if (id === 'F3') CH.profile(g, { x: EX.range(12).map((i) => String(i + 1)), fmt: (v) => f.n(100 * v, 1) + '%', tickFmt: (v) => f.n(100 * v, 0) + '%', min: 0, max: 1, height: 170, xEvery: 1,
            series: sps.map((sp) => ({ key: KEY[sp], name: EX.SPLIT_LABEL[sp], values: EX.range(12).map((i) => { const r = S.pat(sp, m, `L${pad(i + 1)}-FFN`, 'agg'); return { v: r.t.num(r.i, 'normalized_transfer_pooled'), lo: r.t.num(r.i, 'normalized_transfer_pooled_ci_low'), hi: r.t.num(r.i, 'normalized_transfer_pooled_ci_high') }; }) })) });
          else CH.profile(g, { x: EX.range(13).map((d) => (d ? String(d) : 'in')), fmt: (v) => f.n(100 * v, 1) + '%', tickFmt: (v) => f.n(100 * v, 0) + '%', min: 0, max: 1, height: 170, xEvery: 2,
            series: sps.flatMap((sp) => [1, 2, 3, 4].map((t) => ({ key: KEY[sp], name: `${EX.SPLIT_LABEL[sp]} · ${t - 1}–${t} s`, faint: t !== 1, noCI: true, color: sp === 'test' ? '#5E86A3' : '#34434B', markSel: false,
              values: EX.range(13).map((d) => { const r = S.pat(sp, m, `D${pad(d)}-T${t}`, 'agg'); return { v: r ? r.t.num(r.i, 'normalized_transfer_pooled') : NaN }; }) }))).filter((x) => !cmp || !x.faint) });
        }
        return;
      }
      if (id === 'F4') {
        el.append(h('div', { class: 'plot-title' }, 'LaBraM-Base: switch heads off'), h('div', { class: 'plot-sub' }, 'balanced-accuracy loss (pp), mean over people'));
        leg();
        const g = h('div', {}); el.appendChild(g);
        const rowOf = (sp) => { const t = S.cache[`collective|${sp}`]; const i = t.where((k) => t.raw(k, 'model') === 'LaBraM-Base' && t.raw(k, 'scope') === 'network' && t.raw(k, 'method') === 'zero')[0]; return { t, i }; };
        CH.rows(g, { bars: !cmp, fmt: (v) => f.n(v, 1) + ' pp', labelW: 200, min: 0,
          rows: [['half_1', 'group A off (heads 1–5)'], ['half_2', 'group B off (heads 6–10)'], ['sum_of_halves', 'A + B, added up'], ['collective', 'all 120 heads off together']].map(([c, label]) => ({ label, sel: c === 'collective',
            series: sps.map((sp) => { const r = rowOf(sp); return { key: KEY[sp], name: EX.SPLIT_LABEL[sp], v: r.t.num(r.i, c), color: c === 'collective' ? '#C28D7C' : c === 'sum_of_halves' ? '#B7C0C5' : '#5E86A3' }; }) })) });
      }
    }
    differences(sps) {
      const sec = h('section', { class: 'section keep', 'data-step': 9 }, h('header', {}, h('div', {}, h('div', { class: 'label' }, 'Validation versus test'), h('h2', {}, 'What differs between the splits'),
        h('p', { class: 'intro' }, 'The findings reproduce; these are the differences worth knowing about. Details in results_test/README.md.'))));
      const body = h('div', { class: 'three' });
      sec.appendChild(body);
      const add = (title, html) => body.appendChild(h('div', {}, h('div', { class: 'plot-title' }, title), h('p', { class: 'small', style: 'margin:4px 0 0', html })));
      const B = EX.core.splits;
      add('Clean accuracy is higher on test', M2.map((m) => `${EX.MODELS[m]}: ${f.pct(B.validation.baseline[m].ba_pooled_frac)} → <b>${f.pct(B.test.baseline[m].ba_pooled_frac)}</b>`).join('<br>') + '<br><span class="muted">pooled balanced accuracy, validation → test</span>');
      const sigText = h('div', {});
      body.appendChild(sigText);
      EX.busy();
      S.ready([['agreement'], ['comparison']]).then(() => {
        const t = S.cache.comparison, n = t.n, vs = t.where((i) => t.raw(i, 'validation_significant') === 'True').length, rep = t.where((i) => t.raw(i, 'replicated') === 'True').length;
        const opp = t.where((i) => t.raw(i, 'validation_significant') === 'True' && t.raw(i, 'test_significant') === 'True' && t.raw(i, 'same_sign') !== 'True').length;
        sigText.append(h('div', { class: 'plot-title' }, 'Single conditions agree closely'), h('p', { class: 'small', style: 'margin:4px 0 0', html: `${f.int(n)} conditions compared. Of the ${f.int(vs)} significant on validation, <b>${f.int(rep)} (${f.pct(rep / vs, 0)})</b> are significant on test with the same sign. ${f.int(opp)} are significant on both with opposite signs, all small patching effects.<br><span class="muted">significant = q < 0.05 in its test family</span>` }));
      }).finally(() => EX.done());
      add('The same noise damages more on test', 'With identical noise (same σ from training data), the corrupted runs lose more accuracy on test; the predeclared pause rule holds on both splits. Recovery is always relative to each split’s own damage.');
      return sec;
    }
  }
  EX.pages = EX.pages || {};
  EX.pages.findings = (params) => new Findings(params);
})();
