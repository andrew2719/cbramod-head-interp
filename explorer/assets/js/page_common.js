/* Shared UI widgets and access to the local (trial-level) build. */
(function () {
  'use strict';
  const EX = window.EX, h = EX.h;
  const UI = (EX.UI = {});

  /** Segmented control. options: [{value, label, title?, disabled?}] */
  UI.seg = function (options, value, onChange, aria) {
    const el = h('div', { class: 'seg', role: 'group', 'aria-label': aria || '' });
    for (const o of options) {
      el.appendChild(h('button', { type: 'button', class: String(o.value) === String(value) ? 'on' : '', disabled: !!o.disabled, title: o.title || '',
        'aria-pressed': String(String(o.value) === String(value)), 'data-value': String(o.value),
        onclick: () => !o.disabled && String(o.value) !== String(value) && onChange(o.value) }, o.label));
    }
    return el;
  };
  UI.select = function (options, value, onChange, attrs) {
    const el = h('select', Object.assign({ class: 'sel', onchange: (e) => onChange(e.target.value) }, attrs || {}));
    for (const o of options) {
      if (o.group) { const g = h('optgroup', { label: o.group }); o.options.forEach((p) => g.appendChild(h('option', { value: p.value, selected: String(p.value) === String(value), disabled: !!p.disabled }, p.label))); el.appendChild(g); }
      else el.appendChild(h('option', { value: o.value, selected: String(o.value) === String(value), disabled: !!o.disabled }, o.label));
    }
    return el;
  };
  UI.ctl = (label, ...ctrl) => h('div', { class: 'ctl' }, label ? h('span', { class: 'label' }, label) : null, ...ctrl);
  UI.toggle = function (label, on, onChange, title) {
    return h('button', { type: 'button', class: 'switch' + (on ? ' on' : ''), 'aria-pressed': String(!!on), title: title || '', onclick: () => onChange(!on) }, h('i', {}), label);
  };
  UI.badge = (cls, text, title) => h('span', { class: 'badge ' + cls, title: title || '' }, text);
  UI.notice = (cls, html) => h('div', { class: 'notice ' + (cls || ''), html });
  UI.kvTable = function (pairs) {
    const t = h('table', { class: 'dt kv' });
    for (const [k, v] of pairs) t.appendChild(h('tr', {}, h('td', {}, k), h('td', typeof v === 'string' ? { html: v } : {}, typeof v === 'string' ? null : v)));
    return h('div', { class: 'tablewrap', style: 'max-height:none' }, t);
  };
  UI.section = function (o) {
    const body = h('div', { class: 'sec-body' });
    const el = h('section', { class: 'section', id: o.id || null, 'data-section': o.id || '' },
      h('header', {}, h('div', {}, o.kicker ? h('div', { class: 'label' }, o.kicker) : null, h('h2', {}, o.title), o.intro ? h('p', { class: 'intro', html: o.intro }) : null), o.right || null), body);
    return { el, body };
  };
  UI.splitBadge = (split) => UI.badge(split === 'test' ? 'test' : 'val', split === 'test' ? 'test split' : 'validation split');

  /** Full table (raw strings, never rounded): search, sort, pagination, download, optional row subset / highlight. */
  UI.table = function (container, src, o = {}) {
    EX.clear(container);
    const columns = src.columns, rowsAll = o.rows ? o.rows.map((i) => src.rows[i]) : src.rows;
    let rows = rowsAll, page = 0, sortCol = -1, sortDir = 1, query = '';
    const per = o.per || 50;
    const info = h('span', { class: 'muted small' });
    const search = h('input', { type: 'search', placeholder: 'search all columns', 'aria-label': 'search table',
      oninput: EX.debounce((e) => { query = e.target.value.toLowerCase(); page = 0; refilter(); }, 180) });
    const tools = h('div', { style: 'display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:6px 0' }, search, info,
      h('button', { class: 'btn small', onclick: () => { page = Math.max(0, page - 1); draw(); } }, '‹'), h('button', { class: 'btn small', onclick: () => { page = Math.min(Math.ceil(rows.length / per) - 1, page + 1); draw(); } }, '›'),
      h('button', { class: 'btn small', onclick: () => EX.download((o.name || 'table') + '.csv', EX.toCSV(columns, rows)) }, 'Download CSV'),
      o.source ? h('span', { class: 'muted small' }, 'source: ', h('code', {}, o.source)) : null);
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
      columns.forEach((c, k) => tr.appendChild(h('th', { title: 'sort by ' + c, style: 'cursor:pointer', onclick: () => { sortDir = sortCol === k ? -sortDir : 1; sortCol = k; refilter(); } }, c + (sortCol === k ? (sortDir > 0 ? ' ↑' : ' ↓') : ''))));
      t.appendChild(h('thead', {}, tr));
      const tb = h('tbody', {});
      rows.slice(page * per, page * per + per).forEach((r) => {
        const row = h('tr', { class: o.highlight && o.highlight(r) ? 'sel' : '' });
        r.forEach((v, k) => row.appendChild(h('td', { class: numeric[k] ? 'n' : '' }, v)));
        tb.appendChild(row);
      });
      t.appendChild(tb);
      EX.clear(wrap).appendChild(t);
    }
    refilter();
  };

  UI.trialInfo = function (split, id) {
    const T = EX.core.splits[split].trials, i = T.trial_id.indexOf(id);
    return i < 0 ? null : { i, id, subject: T.subject_id[i], label: T.label_id[i], name: EX.core.classes[T.label_id[i]] };
  };

  /** Local (presentation) build: trial-level arrays of each split. */
  EX.local = { top: undefined, splits: {} };
  EX.localMeta = async function (split) {
    if (EX.local.top === undefined) {
      // trial-level data exist only in a local build (opened from disk or served on this computer); never on GitHub Pages or in the bundle
      const here = location.protocol === 'file:' || /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
      EX.local.top = null;
      if (here && !(EX.core && EX.core.meta.bundle === 'share')) { try { EX.local.top = await EX.load('local:meta'); } catch (e) { EX.local.top = null; } }
    }
    const top = EX.local.top;
    if (!top || !split) return top;
    if (!top.splits.includes(split)) return null;
    if (!(split in EX.local.splits)) { try { EX.local.splits[split] = await EX.load('local:' + split); } catch (e) { EX.local.splits[split] = null; } }
    return EX.local.splits[split];
  };
  EX.trialRow = (meta, model, key, i, width = 4) => { const a = EX.f32(meta.models[model][key]); return a ? Array.from(a.subarray(i * width, i * width + width)) : null; };
})();
