/* Boot: load the study data, route between the five pages, open the secondary views. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h;
  let current = null;
  EX.currentPage = () => current;

  async function route() {
    const { page, params } = EX.parseHash();
    const name = EX.pages[page] ? page : 'zero';
    EX.$$('.chapters a').forEach((a) => a.classList.toggle('on', a.dataset.page === name));
    if (EX.present && EX.present.active && EX.present.active()) EX.present.close();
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

  async function boot() {
    try {
      EX.core = await EX.load('core');
    } catch (e) {
      EX.clear(document.getElementById('page')).appendChild(h('div', { class: 'notice warn', style: 'margin:40px 0', html:
        '<b>The data files are missing.</b> Build them from the repository root with <code>python explorer/build.py</code> (conda env <code>ml</code>), then reload this page. ' +
        'The shareable bundle is built with <code>python explorer/build.py --share</code>.' }));
      EX.done();
      return;
    }
    const meta = await EX.localMeta();
    const flag = document.getElementById('build-flag');
    if (flag) flag.textContent = meta ? 'Local presentation build (with example trials)' : 'Shareable build: complete results; example trials are not included';
    EX.$$('[data-drawer]').forEach((b) => b.addEventListener('click', () => EX.drawer.toggle(b.dataset.drawer)));
    document.getElementById('present-btn').addEventListener('click', () => EX.present.open());
    window.addEventListener('hashchange', route);
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !document.getElementById('drawer').hidden) EX.drawer.close(); });
    if (!location.hash) history.replaceState(null, '', '#/zero');
    await route();
  }
  document.addEventListener('DOMContentLoaded', boot);
})();
