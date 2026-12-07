/* Presenter: the live page in fullscreen, stepped through a short script. Each step sets the demo (model, part, noise level)
   and replays the intervention; on the Findings page each step shows one finding. Keys: right / space next, left back,
   R restart, F fullscreen, Esc exit. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h;
  const P = (EX.present = {});
  const SCRIPT = {
    zero: [
      { model: 'labram', target: 'ALL-HEADS', say: 'LaBraM-Base: switch off all 120 attention heads at once.' },
      { model: 'cbramod', target: 'ALL-HEADS', say: 'CBraMod: the same for its 96 heads. Much less is lost.' },
      { model: 'cbramod', target: 'ALL-FFN', say: 'CBraMod: switch off the 12 FFNs instead.' },
      { model: 'labram', target: 'ALL-FFN', say: 'LaBraM-Base: its 12 FFNs. Both models depend most on their FFNs.' },
      { model: 'cbramod', target: 'L01-FFN', say: 'CBraMod: only the FFN of block 1.' },
      { model: 'labram', target: 'ALL-HEADS-A', say: 'LaBraM-Base: only half of the heads (group A). Far less than all of them together.' },
      { model: 'gpt2', target: 'ALL-HEADS', say: 'GPT-2 (language reference): without its heads it is exactly at chance, 50%.' },
      { model: 'gpt2', target: 'ffn0', say: 'GPT-2: only its first FFN. Accuracy falls below chance.' },
    ],
    mean: [
      { model: 'labram', target: 'ALL-HEADS', say: 'LaBraM-Base: replace all heads by their training average.' },
      { model: 'labram', target: 'ALL-FFN', say: 'LaBraM-Base: all FFNs by their average.' },
      { model: 'cbramod', target: 'L01-FFN', say: 'CBraMod: the FFN of block 1 by its average.' },
    ],
    tracing: [
      { model: 'cbramod', target: 'L01-FFN', alpha: 3, say: 'CBraMod with noise: restore only the FFN of block 1.' },
      { model: 'labram', target: 'L01-FFN', alpha: 3, say: 'LaBraM-Base: the same part brings back little.' },
      { model: 'labram', target: 'ALL-HEADS', alpha: 3, say: 'LaBraM-Base: restoring all heads brings back about a third.' },
      { model: 'cbramod', target: 'ALL-HEADS', alpha: 3, say: 'CBraMod: restoring all heads alone makes it worse.' },
      { model: 'labram', target: 'ALL-FFN', alpha: 3, say: 'Restoring all FFNs brings back nearly everything.' },
    ],
    patching: [
      { model: 'labram', target: 'ALL-HEADS', direction: 'agg', pair: null, say: 'LaBraM-Base: copy all attention heads from a trial of another movement.' },
      { model: 'cbramod', target: 'ALL-HEADS', direction: 'agg', pair: null, say: 'CBraMod: the same copy moves very little.' },
      { model: 'cbramod', target: 'L01-FFN', direction: 'agg', pair: null, say: 'CBraMod: copying only the FFN of block 1 moves almost everything.' },
      { model: 'labram', target: 'D06-T1', direction: 'agg', pair: null, say: 'Copy only the first second of the signal after block 6.' },
      { model: 'cbramod', target: 'D06-T1', direction: 'agg', pair: null, say: 'CBraMod: the first second carries the difference here too.' },
      { model: 'gpt2', target: 'L5H5', say: 'GPT-2: one head (L5H5) alone moves a third of the gap.' },
      { model: 'gpt2', target: 'L5H5|pattern', say: 'GPT-2 L5H5: copying only where it looks reproduces all of it.' },
      { model: 'gpt2', target: 'r4.pos9', say: 'GPT-2: the difference sits on the changed name in early layers…' },
      { model: 'gpt2', target: 'r10.pos13', say: '…and later on the last token, the only place it can answer from.' },
    ],
    findings: [0, 1, 2, 3, 4, 5, 6, 7, 8].map((k) => ({ step: k })),
  };
  let st = null, bar = null;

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
    EX.$$('.findings .current').forEach((e) => e.classList.remove('current'));
    if (bar) bar.hidden = true;
    document.removeEventListener('keydown', onKey);
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    st = null;
    window.dispatchEvent(new Event('resize'));
  };
  P.goto = async function (i) {
    if (!st || !st.list.length) return;
    EX.busy();
    try {
      st.i = Math.max(0, Math.min(st.list.length - 1, i));
      const step = st.list[st.i];
      EX.$('.p-count', bar).textContent = `${st.i + 1} / ${st.list.length}`;
      window.scrollTo(0, 0);
      if (st.name === 'findings') {
        EX.$$('.findings > *').forEach((e) => e.classList.toggle('current', e.dataset.step !== undefined && +e.dataset.step === step.step));
        const sec = EX.$(`.findings [data-step="${step.step}"]`);
        EX.$('.p-say', bar).textContent = step.step === 0 ? `Two EEG models and a language-model reference: ${EX.f.int(EX.core.registry.totals.total)} measured conditions`
          : sec ? (EX.$('h2', sec) || EX.$('.label', sec)).textContent : '';
        window.dispatchEvent(new Event('resize'));
      } else {
        EX.$('.p-say', bar).textContent = step.say;
        const p = Object.assign({}, step);
        delete p.say;
        await st.page.apply(p);
      }
    } finally { EX.done(); }
  };
  P.next = () => (st && st.i < st.list.length - 1 ? P.goto(st.i + 1) : null);
  P.back = () => (st && st.i > 0 ? P.goto(st.i - 1) : null);
  P.active = () => !!st;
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
