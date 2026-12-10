/* Boot: load the study index, route between the five pages and the GPT-2 reference, keep the global split (validation / test /
   comparison), open the secondary views. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, UI = EX.UI;
  let current = null;
  EX.currentPage = () => current;

  const renderSplit = (EX.renderSplit = function () {
    const box = document.getElementById('split-ctl');
    if (!box) return;
    EX.clear(box).append(h('span', { class: 'label' }, 'Results'),
      UI.seg([{ value: 'validation', label: 'Validation', title: 'validation split: where the analysis was developed' }, { value: 'test', label: 'Test', title: 'held-out test split: run once with the validation settings' },
        { value: 'comparison', label: 'Compare', title: 'both splits side by side, with replication' }], EX.shared.split, (v) => EX.setSplit(v), 'results split'));
  });
  /** Switch the split everywhere (keeps the page and its selection). */
  EX.setSplit = function (v) {
    if (!['validation', 'test', 'comparison'].includes(v)) return;
    EX.shared.split = v;
    renderSplit();
    const { page, params } = EX.parseHash();
    params.split = v === 'validation' ? '' : v;
    EX.go(page, params, false);
  };

  async function route() {
    const { page, params } = EX.parseHash();
    const name = EX.pages[page] ? page : 'zero';
    const sp = ['test', 'comparison'].includes(params.split) ? params.split : 'validation';
    if (sp !== EX.shared.split) { EX.shared.split = sp; renderSplit(); }
    if (params.model === 'cbramod' || params.model === 'labram') EX.shared.model = params.model;
    document.body.dataset.page = name;                                   // e.g. dims the split switch on the GPT-2 page (no splits there)
    EX.$$('.chapters a').forEach((a) => { a.classList.toggle('on', a.dataset.page === name); a.href = EX.hashFor(a.dataset.page, { split: sp !== 'validation' ? sp : undefined }); });
    if (EX.present && EX.present.active && EX.present.active() && !EX.present.busy()) EX.present.close();
    if (current && current.name === name && current.page.update && current.page.update(params)) return;
    if (current && current.page.destroy) current.page.destroy();
    EX.tip.hide();
    const root = EX.clear(document.getElementById('page'));
    const inst = EX.pages[name](params);
    current = { name, page: inst };
    window.scrollTo(0, 0);
    try {
      await inst.mount(root);
    } catch (err) {
      console.error(err);
      root.appendChild(EX.UI.notice('warn', `This view could not be drawn: ${EX.esc(err.message)}`));
      EX.done(true);
    }
  }

  function stop(html) {
    EX.clear(document.getElementById('page')).appendChild(h('div', { class: 'notice warn', style: 'margin:40px 0;font-size:15px', html }));
    EX.done();
  }
  async function boot() {
    try {
      EX.core = await EX.load('core');
    } catch (e) {
      stop('<b>The study index explorer/data/core.js is missing.</b> Rebuild it from the repository root with <code>python explorer/build.py</code> (conda env <code>ml</code>), then reload this page.');
      return;
    }
    if (EX.dataMode() === 'payload') {
      // opened from disk: browsers block reading files with fetch(), so the result tables must exist as script copies
      try { await EX.load('file:results/manifest.csv'); } catch (e) {
        stop('<b>Open this page through a web server.</b> A page opened from disk cannot read the result tables. In the repository folder run ' +
          '<code>python -m http.server 8000</code> and open <a href="http://127.0.0.1:8000/explorer/">http://127.0.0.1:8000/explorer/</a>, use the GitHub Pages site, ' +
          'or build the offline copies with <code>python explorer/build.py</code> (or the offline bundle with <code>--share</code>).');
        return;
      }
    }
    const top = await EX.localMeta();
    const flag = document.getElementById('build-flag');
    if (flag) flag.textContent = top ? 'Local presentation build' : 'Complete recorded results of both splits';
    renderSplit();
    EX.$$('[data-drawer]').forEach((b) => b.addEventListener('click', () => EX.drawer.toggle(b.dataset.drawer)));
    document.getElementById('present-btn').addEventListener('click', () => EX.present.open());
    window.addEventListener('hashchange', route);
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !document.getElementById('drawer').hidden) EX.drawer.close(); });
    if (!location.hash) history.replaceState(null, '', '#/zero');
    await route();
  }
  document.addEventListener('DOMContentLoaded', boot);
})();
