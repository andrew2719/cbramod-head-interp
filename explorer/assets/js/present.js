/* Presenter: the live page in fullscreen, stepped through a short script. Each step sets the page (model, component, noise level,
   direction, split) and, if given, scrolls to one section; on the Findings and GPT-2 pages each step shows one finding or section.
   Keys: right / space next, left back, R restart, F fullscreen, Esc exit. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h;
  const P = (EX.present = {});
  const SCRIPT = {
    zero: [
      { split: 'validation', model: 'labram', target: 'ALL-HEADS', say: 'LaBraM-Base: switch off all 120 attention heads at once.' },
      { model: 'cbramod', target: 'ALL-HEADS', say: 'CBraMod: the same for its 96 heads. Much less is lost.' },
      { model: 'cbramod', target: 'ALL-FFN', say: 'CBraMod: switch off the 12 FFNs instead.' },
      { model: 'labram', target: 'ALL-FFN', say: 'LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs.' },
      { model: 'cbramod', target: 'L01-FFN', say: 'CBraMod: only the FFN of layer 1.' },
      { model: 'labram', target: 'ALL-HEADS-A', say: 'LaBraM-Base: only head group A, in every layer. Far less than all heads together.' },
      { split: 'comparison', model: 'labram', target: 'ALL-FFN', say: 'The held-out test split, run once with the same settings: the same picture.' },
    ],
    mean: [
      { split: 'validation', model: 'labram', target: 'ALL-HEADS', say: 'LaBraM-Base: replace all heads by their training average.' },
      { model: 'labram', target: 'ALL-FFN', say: 'LaBraM-Base: all FFNs by their average.' },
      { model: 'cbramod', target: 'L01-FFN', say: 'CBraMod: the FFN of layer 1 by its average.' },
      { model: 'cbramod', target: 'L01-FFN', dsite: 'input', dmask: 'patch0', scroll: 'diagnostics', say: 'Earlier diagnostic: averaging only the first second of the raw input.' },
    ],
    tracing: [
      { split: 'validation', model: 'cbramod', target: 'L01-FFN', alpha: 3, say: 'CBraMod with noise: restore only the FFN of layer 1.' },
      { model: 'labram', target: 'L01-FFN', alpha: 3, say: 'LaBraM-Base: the same component brings back little.' },
      { model: 'labram', target: 'ALL-HEADS', alpha: 3, say: 'LaBraM-Base: restoring all heads brings back part of the damage.' },
      { model: 'labram', target: 'ALL-FFN', alpha: 3, say: 'Restoring all FFNs brings back more than all heads.' },
      { model: 'labram', target: 'ALL-FFN', alpha: 3, depth: 6, scroll: 'depth', say: 'Check: restoring the whole residual stream at any depth brings everything back.' },
    ],
    patching: [
      { split: 'validation', model: 'labram', target: 'ALL-HEADS', direction: 'agg', donor: 'source', say: 'LaBraM-Base: copy all attention heads from a trial of another movement.' },
      { model: 'cbramod', target: 'ALL-HEADS', direction: 'agg', donor: 'source', say: 'CBraMod: the same copy moves very little.' },
      { model: 'cbramod', target: 'L01-FFN', direction: 'agg', donor: 'source', say: 'CBraMod: copying only the FFN of layer 1 moves almost everything.' },
      { model: 'cbramod', target: 'L01-FFN', direction: 'agg', donor: 'control', say: 'Control: copy from a trial of the base’s own class instead. Almost nothing moves.' },
      { model: 'labram', target: 'ALL-HEADS', direction: 'agg', donor: 'source', res: 'D06-T1', scroll: 'residual', say: 'Copy only the first second of the residual stream, after layer 6.' },
      { model: 'labram', target: 'ALL-HEADS', direction: 'agg', donor: 'source', sh: 'L05-H03/value', scroll: 'selected', say: 'A selected head: what it reads carries the difference, not where it looks.' },
    ],
    findings: EX.range(10).map((k) => ({ step: k })),
    gpt2: EX.range(7).map((k) => ({ step: k })),
  };
  // pages stepped section by section (their sections carry data-step; caption = the section heading, or this text for step 0)
  const STEPPED = { findings: 'Eight predeclared findings, checked on validation and once on the held-out test split',
    gpt2: 'GPT-2 small on a language task: the same tools on a model with a known attention circuit' };
  let st = null, bar = null, busy = false;

  function ensureBar() {
    if (bar) return bar;
    bar = h('div', { id: 'presenter', hidden: true, role: 'region', 'aria-label': 'presentation controls' },
      h('button', { class: 'btn', onclick: () => P.back(), 'aria-label': 'previous step' }, '←'),
      h('div', { class: 'p-say' }),
      h('span', { class: 'p-count' }),
      h('button', { class: 'btn primary', onclick: () => P.next(), 'aria-label': 'next step' }, 'Next →'),
      h('button', { class: 'btn', onclick: () => P.close() }, 'Exit'));
    document.body.appendChild(bar);
    return bar;
  }
  P.open = async function () {
    const cur = EX.currentPage && EX.currentPage();
    if (!cur) return;
    st = { name: cur.name, page: cur.page, list: SCRIPT[cur.name] || [], i: 0 };
    ensureBar().hidden = false;
    document.body.classList.add('presenting');
    if (!EX.noFullscreen && document.documentElement.requestFullscreen && !document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
    document.addEventListener('keydown', onKey);
    await P.goto(0);
  };
  P.close = function () {
    if (!st) return;
    document.body.classList.remove('presenting');
    EX.$$('.stepped .current').forEach((e) => e.classList.remove('current'));
    if (bar) bar.hidden = true;
    document.removeEventListener('keydown', onKey);
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    st = null;
    window.dispatchEvent(new Event('resize'));
  };
  P.goto = async function (i) {
    if (!st || !st.list.length) return;
    EX.busy();
    busy = true;
    try {
      st.i = Math.max(0, Math.min(st.list.length - 1, i));
      const step = st.list[st.i];
      EX.$('.p-count', bar).textContent = `${st.i + 1} / ${st.list.length}`;
      if (STEPPED[st.name]) {
        EX.$$('.stepped > *').forEach((e) => e.classList.toggle('current', e.dataset.step !== undefined && +e.dataset.step === step.step));
        const sec = EX.$(`.stepped [data-step="${step.step}"]`);
        EX.$('.p-say', bar).textContent = step.step === 0 ? STEPPED[st.name] : sec ? (EX.$('h2', sec) || EX.$('.label', sec)).textContent : '';
        window.scrollTo(0, 0);
        window.dispatchEvent(new Event('resize'));
      } else {
        EX.$('.p-say', bar).textContent = step.say;
        const p = Object.assign({}, step);
        delete p.say; delete p.scroll;
        if (p.split) { EX.shared.split = p.split; delete p.split; EX.renderSplit && EX.renderSplit(); }
        await st.page.apply(p);
        const el = step.scroll ? document.getElementById(step.scroll) : null;
        if (el) el.scrollIntoView({ block: 'start', behavior: EX.reducedMotion() ? 'auto' : 'smooth' });
        else window.scrollTo(0, 0);
      }
    } finally { busy = false; EX.done(); }
  };
  P.next = () => (st && st.i < st.list.length - 1 ? P.goto(st.i + 1) : null);
  P.back = () => (st && st.i > 0 ? P.goto(st.i - 1) : null);
  P.active = () => !!st;
  P.busy = () => busy;
  P.count = () => (st ? st.list.length : 0);
  /** For the browser verification: the current step's caption and whether the page is in presentation mode. */
  P.state = () => ({ presenting: document.body.classList.contains('presenting'), step: st ? st.i : -1, caption: bar ? EX.$('.p-say', bar).textContent : '' });
  function onKey(e) {
    if (!st) return;
    if (['ArrowRight', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); P.next(); }
    else if (['ArrowLeft', 'PageUp'].includes(e.key)) { e.preventDefault(); P.back(); }
    else if (e.key === 'Escape') P.close();
    else if (e.key === 'r') P.goto(0);
    else if (e.key === 'f') { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {}); }
  }
})();
