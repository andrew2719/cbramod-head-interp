/* Shared UI widgets and access to the local (trial-level) build. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h, f = EX.f;
  const UI = (EX.UI = {});

  UI.section = function (title, sub, cls) {
    const body = h('div', { class: 'section-body' });
    const el = h('section', { class: 'section ' + (cls || '') }, h('div', { class: 'section-head' }, h('h2', {}, title), sub ? h('span', { class: 'sub', html: sub }) : null), body);
    return { el, body };
  };
  UI.field = (label, ...ctrl) => h('div', { class: 'field' }, h('span', { class: 'label' }, label), h('div', { class: 'value' }, ...ctrl));
  UI.seg = function (options, value, onChange, aria) {
    const el = h('div', { class: 'seg', role: 'group', 'aria-label': aria || '' });
    for (const o of options) {
      el.appendChild(h('button', { class: o.value === value ? 'on' : '', disabled: !!o.disabled, title: o.title || '', 'aria-pressed': String(o.value === value),
        onclick: () => !o.disabled && o.value !== value && onChange(o.value) }, o.label));
    }
    return el;
  };
  UI.select = function (options, value, onChange, attrs) {
    const el = h('select', Object.assign({ onchange: (e) => onChange(e.target.value) }, attrs || {}));
    for (const o of options) {
      if (o.group) { const g = h('optgroup', { label: o.group }); o.options.forEach((p) => g.appendChild(h('option', { value: p.value, selected: p.value === value, disabled: !!p.disabled }, p.label))); el.appendChild(g); }
      else el.appendChild(h('option', { value: o.value, selected: o.value === value, disabled: !!o.disabled }, o.label));
    }
    return el;
  };
  UI.stat = function (label, value, opts = {}) {
    return h('div', { class: 'stat' + (opts.minor ? ' minor' : '') },
      h('div', { class: 'v' }, value, opts.unit ? h('small', {}, opts.unit) : null),
      opts.ci ? h('div', { class: 'ci' }, opts.ci) : null,
      h('div', { class: 'k', html: label }));
  };
  UI.kv = function (pairs) {
    const dl = h('dl', { class: 'kv' });
    for (const [k, v] of pairs) { dl.appendChild(h('dt', {}, k)); dl.appendChild(h('dd', typeof v === 'string' ? { html: v } : {}, typeof v === 'string' ? null : v)); }
    return dl;
  };
  UI.badge = (cls, text, title) => h('span', { class: 'badge ' + cls, title: title || '' }, text);
  UI.notice = (cls, html) => h('div', { class: 'notice ' + (cls || ''), html });

  /** Full table (raw strings, never rounded): search, sort, pagination, download, optional row subset / highlight. */
  UI.table = function (container, src, o = {}) {
    EX.clear(container);
    const columns = src.columns, rowsAll = o.rows ? o.rows.map((i) => src.rows[i]) : src.rows;
    let rows = rowsAll, page = 0, sortCol = -1, sortDir = 1, query = '';
    const per = o.per || 50;
    const info = h('span', {});
    const search = h('input', { type: 'search', placeholder: 'search all columns', 'aria-label': 'search table',
      oninput: EX.debounce((e) => { query = e.target.value.toLowerCase(); page = 0; refilter(); }, 180) });
    const tools = h('div', { class: 'tabletools' }, search, info,
      h('span', { class: 'pager' }, h('button', { onclick: () => { page = Math.max(0, page - 1); draw(); } }, '‹'), ' ', h('button', { onclick: () => { page = Math.min(Math.ceil(rows.length / per) - 1, page + 1); draw(); } }, '›')),
      h('button', { class: 'btn small', onclick: () => EX.download((o.name || 'table') + '.csv', EX.toCSV(columns, rows)) }, 'Download CSV'),
      o.source ? h('span', { class: 'muted' }, 'source: ', h('code', {}, o.source)) : null);
    const wrap = h('div', { class: 'tablewrap', style: o.maxHeight ? `max-height:${o.maxHeight}px` : '' });
    container.append(tools, wrap);
    const numeric = columns.map((c, k) => rowsAll.slice(0, 50).every((r) => r[k] === '' || isFinite(+r[k])));
    function refilter() {
      rows = query ? rowsAll.filter((r) => r.some((v) => v.toLowerCase().includes(query))) : rowsAll;
      if (sortCol >= 0) rows = rows.slice().sort((a, b) => (numeric[sortCol] ? ((+a[sortCol] || 0) - (+b[sortCol] || 0)) : a[sortCol].localeCompare(b[sortCol])) * sortDir);
      draw();
    }
    function draw() {
      const n = rows.length, pages = Math.max(1, Math.ceil(n / per));
      page = Math.min(page, pages - 1);
      info.textContent = `${n.toLocaleString('en-US')} rows · ${columns.length} columns · page ${page + 1} of ${pages}`;
      const t = h('table', { class: 'dt' });
      const tr = h('tr', {});
      columns.forEach((c, k) => tr.appendChild(h('th', { title: 'sort by ' + c, onclick: () => { sortDir = sortCol === k ? -sortDir : 1; sortCol = k; refilter(); } }, c + (sortCol === k ? (sortDir > 0 ? ' ↑' : ' ↓') : ''))));
      t.appendChild(h('thead', {}, tr));
      const tb = h('tbody', {});
      rows.slice(page * per, page * per + per).forEach((r) => {
        const row = h('tr', { class: o.highlight && o.highlight(r) ? 'sel' : '' });
        r.forEach((v, k) => row.appendChild(h('td', { class: numeric[k] ? 'n' : '' }, v)));
        if (o.onRow) { row.style.cursor = 'pointer'; row.addEventListener('click', () => o.onRow(r)); }
        tb.appendChild(row);
      });
      t.appendChild(tb);
      EX.clear(wrap).appendChild(t);
    }
    refilter();
  };

  UI.trialInfo = function (id) {
    const T = EX.core.trials, i = T.trial_id.indexOf(id);
    return i < 0 ? null : { i, id, subject: T.subject_id[i], run: T.run[i], label: T.label_id[i], name: EX.core.classes[T.label_id[i]] };
  };

  /** Local (presentation) build: trial-level arrays. */
  EX.local = { meta: null, tried: false };
  EX.localMeta = async function () {
    if (EX.local.tried) return EX.local.meta;
    EX.local.tried = true;
    // trial-level data exist only in a local build (opened from disk or served on this computer); never on GitHub Pages or in the bundle
    const here = location.protocol === 'file:' || /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
    if (!here || (EX.core && EX.core.meta.bundle === 'share')) return (EX.local.meta = null);
    try { EX.local.meta = await EX.load('local:meta'); } catch (e) { EX.local.meta = null; }
    return EX.local.meta;
  };
  EX.trialRow = (meta, model, key, i, width = 4) => { const a = EX.f32(meta.models[model][key]); return a ? Array.from(a.subarray(i * width, i * width + width)) : null; };
})();
