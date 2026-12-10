"""Browser verification of the research explorer: headless Firefox driven over WebDriver BiDi (no extra packages).

    python explorer/verify_explorer.py --pages         # what GitHub Pages serves: the files Git tracks, copied to a temporary folder
    python explorer/verify_explorer.py                 # local presentation build (repository folder, with trial-level examples)
    python explorer/verify_explorer.py --share         # offline bundle (explorer/dist/cbramod-labram-explorer/)
    python explorer/verify_explorer.py --shots-only    # screenshots without the full condition sweep

Serves the site with `python -m http.server` on 127.0.0.1, opens the explorer (explorer/index.html) in headless Firefox, runs the
in-page checks
(EX.verify, both splits: every registered condition resolved to its recorded row, selector reachability, rendered numbers,
comparison rows, findings, diagnostics, the GPT-2 reference, trial-level replay), steps through presentation mode, opens the page
from disk (file://),
takes screenshots at laptop (1440 x 900) and projector (1920 x 1080) sizes and collects console errors. Also checks the website
around it: the front page at the root (index.html, the animated summary poster: its numbers load, every panel draws and animates),
the project page (project/index.html: its figures load), the links between the three pages, and the addresses of earlier layouts
(explorer routes and the project page's section links at the root) redirect; that every file the pages reference exists, that the
front page's numbers (poster/data.js) are what poster/build_data.py gives from the result files; and that the
result folders the site reads (results/ = validation, results_test/ = held-out test)
are indexed with their SHA-256 (including the GPT-2 language-model reference, results/gpt2/, shown on its own page).
Writes explorer/verification/report_<build>.json, VERIFICATION.md and screenshots/<build>/*.jpg. Exit code 0 only if every
check passed.
"""
import argparse
import base64
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import websocket

HERE = Path(__file__).resolve().parent          # explorer/
ROOT = HERE.parent                               # repository root: the website's front page (index.html) lives here
OUT = HERE / 'verification'
PAGE = 'explorer/index.html'                     # the explorer, relative to the site root (repository, Pages replica or bundle)
PROJECT = 'project/index.html'                  # the project page (web poster); the front page (index.html) is the animated summary poster


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Browser:
    """Minimal WebDriver BiDi client for headless Firefox."""

    def __init__(self, width=1440, height=900):
        snap = Path.home() / 'snap' / 'firefox' / 'common'
        self.profile = Path(tempfile.mkdtemp(prefix='explorer-ff-', dir=snap if snap.is_dir() else None))
        self.port = free_port()
        self.proc = subprocess.Popen(['firefox', '--headless', f'--remote-debugging-port={self.port}', '--profile', str(self.profile), '--no-remote',
                                      'about:blank'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ws, self.n, self.logs = None, 0, []
        for _ in range(120):
            try:
                self.ws = websocket.create_connection(f'ws://127.0.0.1:{self.port}/session', timeout=600, suppress_origin=True)
                break
            except OSError:
                time.sleep(0.5)
        if self.ws is None:
            raise RuntimeError('Firefox WebDriver BiDi did not start')
        self.cmd('session.new', {'capabilities': {}})
        self.cmd('session.subscribe', {'events': ['log.entryAdded']})
        self.ctx = self.cmd('browsingContext.getTree', {})['contexts'][0]['context']
        self.viewport(width, height)

    def cmd(self, method, params):
        self.n += 1
        self.ws.send(json.dumps(dict(id=self.n, method=method, params=params)))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get('method') == 'log.entryAdded':
                e = msg['params']
                self.logs.append(dict(level=e.get('level'), text=e.get('text'), source=e.get('source', {}).get('realm', '')))
                continue
            if msg.get('id') == self.n:
                if msg.get('type') == 'error':
                    raise RuntimeError(f'{method}: {msg.get("error")}: {msg.get("message")}')
                return msg['result']

    def viewport(self, width, height):
        self.cmd('browsingContext.setViewport', {'context': self.ctx, 'viewport': {'width': width, 'height': height}})

    def go(self, url, fresh=True):
        # a fresh document per scene: navigating between URLs that differ only in the fragment would not reload the page
        if fresh:
            self.cmd('browsingContext.navigate', {'context': self.ctx, 'url': 'about:blank', 'wait': 'complete'})
        self.cmd('browsingContext.navigate', {'context': self.ctx, 'url': url, 'wait': 'complete'})

    def settle(self, expression='EX.ready()', seconds=90):
        """Wait for the page's readiness promise, bounded; returns False on a timeout instead of hanging."""
        return self.js(f"Promise.race([Promise.resolve({expression}).then(() => true), new Promise((r) => setTimeout(() => r(false), {seconds * 1000}))])")

    def js(self, expression, timeout=None):
        r = self.cmd('script.evaluate', {'expression': expression, 'target': {'context': self.ctx}, 'awaitPromise': True,
                                         'resultOwnership': 'none', 'serializationOptions': {'maxObjectDepth': 0}})
        if r.get('type') == 'exception':
            raise RuntimeError(f'JS exception: {r["exceptionDetails"].get("text")}')
        return r['result'].get('value')

    def json(self, expression):
        """Evaluate an expression and return its JSON-serialised value."""
        return json.loads(self.js(f'(async () => JSON.stringify(await ({expression})))()'))

    def shot(self, path):
        fmt = {'type': 'image/jpeg', 'quality': 0.82} if str(path).endswith('.jpg') else {'type': 'image/png'}
        data = self.cmd('browsingContext.captureScreenshot', {'context': self.ctx, 'format': fmt})['data']
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(base64.b64decode(data))

    def close(self):
        with contextlib.suppress(Exception):
            self.ws.close()
        self.proc.terminate()
        with contextlib.suppress(Exception):
            self.proc.wait(10)
        shutil.rmtree(self.profile, ignore_errors=True)


class Server:
    def __init__(self, root):
        self.port = free_port()
        self.proc = subprocess.Popen([sys.executable, '-m', 'http.server', str(self.port), '--bind', '127.0.0.1', '--directory', str(root)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            with contextlib.suppress(OSError), socket.create_connection(('127.0.0.1', self.port), timeout=0.2):
                break
            time.sleep(0.1)
        self.url = f'http://127.0.0.1:{self.port}/'

    def close(self):
        self.proc.terminate()


def payload(path):
    """Decode a data payload file: EX.register(key, value);"""
    text = Path(path).read_text()
    head = text.index(', ')
    return json.loads(text[head + 2:text.rindex(')')])


def html_references(root, page=PAGE):
    """Every local file a page links to (stylesheets, scripts, figures, other pages), as paths relative to the site root."""
    import posixpath
    import re
    html = (root / page).read_text()
    refs = [ref for ref in re.findall(r'(?:src|href)="([^"#:]+)"', html) if not ref.startswith(('http', 'data:', '//'))]
    return [posixpath.normpath(posixpath.join(posixpath.dirname(page), ref)) for ref in refs]


SPLIT_DIRS = {'validation': 'results', 'test': 'results_test'}
GPT2 = 'results/gpt2/'                                       # GPT-2 reference: catalog split 'reference'


def site_files():
    """Every file of the result folders the website indexes (repository-relative)."""
    out = []
    for base in SPLIT_DIRS.values():
        for x in sorted((ROOT / base).rglob('*')):
            rel = x.relative_to(ROOT).as_posix()
            if x.is_file() and '__pycache__' not in x.parts:
                out.append(rel)
    return out


def data_integrity(root, label):
    """Python-side checks of the site against the sources: every index.html reference exists; the study index lists every file of
    results/ and results_test/ (the GPT-2 reference included) with its SHA-256; the files the site reads (the folders over HTTP, or the
    script copies) are identical to the sources; condition counts recounted from the CSVs of both splits; sampled trial-level
    payloads of both splits bit-identical to the saved arrays and to the LMDB EEG."""
    import gzip
    import hashlib
    import numpy as np
    import pandas as pd
    repo = ROOT
    checks = []
    add = lambda name, ok, detail='': checks.append(dict(name=name, passed=bool(ok), detail=str(detail)))
    refs = html_references(root)
    missing = [r for r in refs if not (root / r).is_file()]
    add('every file the explorer page (explorer/index.html) references exists at its relative path (stylesheets, scripts, the project website)',
        refs and not missing and 'index.html' in refs, f'{len(refs)} references' + (f'; missing {missing}' if missing else ''))
    front = html_references(root, 'index.html')
    missing = [r for r in front if not (root / r).is_file()]
    add('every file the front page (index.html at the root, the animated summary poster) references exists (its numbers, fonts, the explorer, the project page)',
        front and not missing and {PAGE, PROJECT, 'poster/data.js'} <= set(front), f'{len(front)} references' + (f'; missing {missing}' if missing else ''))
    proj = html_references(root, PROJECT)
    missing = [r for r in proj if not (root / r).is_file()]
    add('every file the project page (project/index.html) references exists (its figures in project/images/, the explorer, the front page)',
        proj and not missing and PAGE in proj and 'index.html' in proj and sum(r.startswith('project/images/') for r in proj) >= 5, f'{len(proj)} references' + (f'; missing {missing}' if missing else ''))
    sys.path.insert(0, str(ROOT / 'poster'))
    import build_data                                           # poster/build_data.py: the front page's numbers from the result files
    sys.path.pop(0)
    add("the front page's numbers (poster/data.js) are what poster/build_data.py gives from the result files",
        (root / 'poster' / 'data.js').read_text() == build_data.build(), 'poster/data.js')
    site = root / 'explorer' / 'data'
    core = payload(site / 'core.js')
    if label == 'pages':
        add('GitHub Pages: .nojekyll at the root (files served as they are) and no generated copies or trial-level data published',
            (root / '.nojekyll').is_file() and not (site / 'files').exists() and not (root / 'explorer' / 'local').exists(), 'core.js only')
    bad = []
    for e in core['catalog']:
        src = ROOT / e['path']
        if hashlib.sha256(src.read_bytes()).hexdigest() != e['sha256']:
            bad.append(e['path'])
        elif label == 'pages':                                   # the site fetches results/ and results_test/ directly
            served = root / e['path']
            if not served.is_file() or hashlib.sha256(served.read_bytes()).hexdigest() != e['sha256']:
                bad.append(e['path'] + ' (not published)')
        elif e['kind'] == 'csv.gz':                              # script copy holds the decompressed text
            if payload(site / 'files' / (e['path'] + '.js')) != gzip.decompress(src.read_bytes()).decode():
                bad.append(e['path'] + ' (script copy)')
        elif e['kind'] in ('csv', 'json', 'txt', 'md', 'py'):    # pages opened from disk / offline bundle read the script copies
            if payload(site / 'files' / (e['path'] + '.js')) != src.read_text():
                bad.append(e['path'] + ' (script copy)')
        elif hashlib.sha256((site / 'raw' / e['path']).read_bytes()).hexdigest() != e['sha256']:
            bad.append(e['path'] + ' (raw copy)')
    expected = site_files()
    how = 'published at its path' if label == 'pages' else 'script / raw copies identical'
    add(f'every file of results/ and results_test/ is in the study index with its SHA-256 and {how}', not bad and sorted(e['path'] for e in core['catalog']) == expected,
        f"{len(core['catalog'])} files ({sum(e['split'] == 'validation' for e in core['catalog'])} validation, {sum(e['split'] == 'test' for e in core['catalog'])} test, "
        f"{sum(e['split'] == 'comparison' for e in core['catalog'])} comparison, {sum(e['split'] == 'reference' for e in core['catalog'])} GPT-2 reference)"
        f"{'; differ: ' + ', '.join(bad[:5]) if bad else ''}")
    gpt = sorted(x.relative_to(ROOT).as_posix() for x in (ROOT / GPT2).rglob('*') if x.is_file()) if (ROOT / GPT2).is_dir() else []
    add('GPT-2 reference: every file of results/gpt2/ is indexed as split "reference" (and nothing else is), with the prompt pairs checked by the builder',
        gpt and sorted(e['path'] for e in core['catalog'] if e['split'] == 'reference') == gpt and all(c['passed'] for c in core['gpt2']['checks']), f'{len(gpt)} files')
    for split, base in SPLIT_DIRS.items():
        results = ROOT / base
        n = 0
        for m in ('cbramod', 'labram'):
            for f in ('zero_ablation', 'mean_ablation'):
                n += len(pd.read_csv(results / m / f / 'summary.csv'))
            n += len(pd.read_csv(results / m / 'causal_tracing' / 'summary.csv'))
            n += len(pd.read_csv(results / m / 'activation_patching' / 'conditions.csv'))
        sup = results / 'labram' / 'head_group_supplement'
        n += sum(len(pd.read_csv(sup / f / 'summary.csv')) for f in ('zero_ablation', 'mean_ablation'))
        t = pd.read_csv(sup / 'causal_tracing' / 'summary.csv')
        n += int((t.is_control.astype(str) != 'True').sum()) + len(pd.read_csv(sup / 'activation_patching' / 'conditions.csv'))
        add(f'{split}: target conditions recounted from the {base}/ CSVs (independent of the builder) = 14,492 = registry total', n == 14492 == core['splits'][split]['registry']['totals']['total'], n)
    local = root / 'explorer' / 'local'
    if not (local / 'meta.js').is_file():
        add('trial-level data: not part of this build (GitHub Pages / offline bundle)', not local.exists() or not any(local.iterdir()), 'aggregate only')
        return checks
    rng = np.random.default_rng(0)
    study = {'cbramod': repo / 'CBraMod-MI' / 'results', 'labram': repo / 'LaBraM-MI' / 'results'}
    b64 = __import__('base64').b64decode
    arr = (lambda p2: np.frombuffer(b64(p2['b64']), '<f4').reshape(p2['shape']))
    safe = (lambda t: t.replace('/', '__').replace('+', '_plus_'))
    def same(a, b):
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    for split, sub in (('validation', 'validation'), ('test', 'test')):
        L = local / split
        dev, count = 0.0, 0
        for m in study:
            three, patch = study[m] / 'final_three_methods/seed_3407' / sub, study[m] / 'activation_patching/seed_3407' / sub
            for method in ('zero', 'mean'):
                with np.load(three / method / 'logits.npz') as z:
                    for k in rng.choice(len(z['target_ids']), 4, replace=False):
                        count += 1; dev += 0 if same(arr(payload(L / 'logits' / m / method / (safe(str(z['target_ids'][k])) + '.js'))), z['logits'][k]) else 1
            with np.load(three / 'tracing' / 'restored_logits.npz') as z:
                for k in rng.choice(len(z['target_ids']), 4, replace=False):
                    count += 1; dev += 0 if same(arr(payload(L / 'logits' / m / 'tracing' / f"alpha{z['alphas'][k]:g}" / (safe(str(z['target_ids'][k])) + '.js'))), z['logits'][k]) else 1
            for fam in ('main_primary', 'main_exploratory', 'residual', 'selected_heads'):
                with np.load(patch / 'logits' / f'{fam}.npz') as z:
                    for k in rng.choice(len(z['target_ids']), 3, replace=False):
                        p2 = payload(L / 'logits' / m / 'patching' / fam / (safe(str(z['target_ids'][k])) + '.js'))
                        for key in ('real', 'control'):
                            count += 1; dev += 0 if same(arr(p2[key]), z[key][k]) else 1
        supp = study['labram'] / 'head_group_supplement/seed_3407' / sub
        with np.load(supp / 'zero' / 'logits.npz') as z:
            for k in (0, 25):
                count += 1; dev += 0 if same(arr(payload(L / 'logits' / 'labram' / 'zero' / (str(z['target_ids'][k]) + '.js'))), z['logits'][k]) else 1
        with np.load(supp / 'activation_patching' / 'logits' / 'main_exploratory.npz') as z:
            count += 1; dev += 0 if same(arr(payload(L / 'logits' / 'labram' / 'patching' / 'main_exploratory' / (str(z['target_ids'][3]) + '.js'))['real']), z['real'][3]) else 1
        add(f'{split}: sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement)', dev == 0, f'{count} arrays, {int(dev)} differ')
    try:
        import lmdb, pickle
        env = lmdb.open(str(repo / 'CBraMod-MI/data/physionet_mi/processed_average'), readonly=True, lock=False, readahead=False, meminit=False)
        ok, tot = 0, 0
        with env.begin(write=False) as txn:
            for split in SPLIT_DIRS:
                ids = core['splits'][split]['trials']['trial_id']
                for tid in [ids[i] for i in rng.choice(len(ids), 4, replace=False)]:
                    x = (np.asarray(pickle.loads(txn.get(tid.encode()))['sample'], dtype=np.float64) / 100).astype(np.float32)
                    tot += 1; ok += np.array_equal(arr(payload(local / 'eeg' / (tid + '.js'))).reshape(64, 4, 200), x)
        env.close()
        add('sampled EEG payloads (both splits) bit-identical to the LMDB trials through the loader transform (sample / 100, float32)', ok == tot, f'{ok} of {tot}')
    except Exception as exc:
        add('EEG payloads against the LMDB', False, repr(exc))
    return checks


TITLES = {'pages': 'GitHub Pages version (the files Git tracks; tables read from `results/`)',
          'local': 'Local presentation build (repository folder, with trial-level examples)',
          'share': 'Offline bundle (`explorer/dist/cbramod-labram-explorer/`)'}


def write_markdown():
    """VERIFICATION.md from whichever reports exist."""
    lines = ['# Explorer verification', '',
             'Written by `python explorer/verify_explorer.py --pages` (what GitHub Pages serves: the tracked files, copied to a temporary',
             'folder), `python explorer/verify_explorer.py` (local presentation build) and `--share` (offline bundle). Each version is served',
             'with `python -m http.server` on 127.0.0.1 and the explorer (`explorer/index.html`) is opened in headless Firefox (WebDriver BiDi),',
             'together with the front page at the root (the animated summary poster), the project page (`project/index.html`) and the old',
             'addresses that redirect. Data-integrity checks',
             'run in Python against `results/`, the saved logits and the EEG LMDB; the in-browser checks (`EX.verify.run()`) resolve every',
             'registered condition, selector and rendered number on the page itself.', '']
    for label, title in TITLES.items():
        f = OUT / f'report_{label}.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        errors = [e for e in r['console'] if e['level'] == 'error']
        checks = (r.get('checks') or {}).get('checks', [])
        ok = (not errors and all(c['passed'] for c in r['data_integrity']) and all(c['passed'] for c in checks) and all(sc.get('settled', True) for sc in r['scenes'])
              and all(p['passed'] for p in r.get('presenter', [])) and all(c['passed'] for c in r.get('site', [])) and r.get('file_url', {}).get('passed', True))
        lines += [f'## {title}: {"all checks passed" if ok else "FAILURES"}', '', f'Run {r["started_utc"]} to {r["finished_utc"]} (UTC). Console errors: {len(errors)}; warnings: {len(r["console"]) - len(errors)}.', '',
                  f'**Data integrity** ({sum(c["passed"] for c in r["data_integrity"])} of {len(r["data_integrity"])} passed)', '']
        lines += [f'- {"PASS" if c["passed"] else "FAIL"} {c["name"]} ({c["detail"]})' for c in r['data_integrity']]
        if checks:
            lines += ['', f'**In the browser** ({sum(c["passed"] for c in checks)} of {len(checks)} passed, {r["checks"]["seconds"]} s)', '']
            lines += [f'- {"PASS" if c["passed"] else "FAIL"} {c["name"]}' + (f' ({c["detail"]})' if c.get('detail') else '') for c in checks]
        if r.get('presenter'):
            lines += ['', '**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)', '']
            lines += [f'- {"PASS" if p["passed"] else "FAIL"} {p["page"]}: {len(p["steps"])} steps · ' + ' / '.join(x['caption'] for x in p['steps']) for p in r['presenter']]
        if r.get('site'):
            lines += ['', f'**Website and old addresses** ({sum(c["passed"] for c in r["site"])} of {len(r["site"])} passed)', '']
            lines += [f'- {"PASS" if c["passed"] else "FAIL"} {c["name"]} ({c["detail"]})' for c in r['site']]
        if r.get('file_url'):
            fu = r['file_url']
            lines += ['', f'**Opened from disk (file://)**: {"PASS" if fu["passed"] else "FAIL"} {fu["name"]} ({fu["detail"]})']
        if label == 'pages':
            lines += ['', '**Screenshots** (tracked in Git): laptop 1440 x 900 and projector 1920 x 1080', '']
            lines += [f'- {sc["name"]} ({sc["size"]}): `{sc["route"]}` → [{Path(sc["screenshot"]).name}]({Path(sc["screenshot"]).relative_to("verification").as_posix()})'
                      + ('' if sc.get('settled', True) else ' **not settled**') for sc in r['scenes']]
        else:
            why = 'they show trial-level EEG and outputs' if label == 'local' else 'same pages as the GitHub Pages version'
            lines += ['', f'**Screenshots**: {len(r["scenes"])} views and {len(r.get("presenter", []))} presenter pages in `verification/screenshots/{label}/` (not tracked in Git: {why}).']
        lines.append('')
    (OUT / 'VERIFICATION.md').write_text('\n'.join(lines))


# scenes: (name, hash route, settle expression run before the screenshot)
SCENES = [
    ('01_zero', '#/zero?model=labram&target=ALL-HEADS', 'EX.ready()'),
    ('02_mean', '#/mean?model=cbramod&target=L01-FFN', 'EX.ready()'),
    ('03_tracing', '#/tracing?model=cbramod&target=L01-FFN&alpha=3', 'EX.ready()'),
    ('04_patching', '#/patching?model=labram&target=ALL-HEADS', 'EX.ready()'),
    ('05_findings', '#/findings?split=comparison', 'EX.ready()'),
    ('06_zero_test', '#/zero?model=cbramod&target=L01-FFN&split=test', 'EX.ready()'),
    ('07_patching_compare', '#/patching?model=cbramod&target=L01-FFN&split=comparison&direction=left_fist<-right_fist', 'EX.ready()'),
    ('08_tracing_compare', '#/tracing?model=labram&target=ALL-HEADS&alpha=5&split=comparison', 'EX.ready()'),
    ('09_gpt2', '#/gpt2', 'EX.ready()'),
    ('10_gpt2_heads', '#/gpt2?sec=heads', 'EX.ready()'),
]


def pages_replica():
    """What GitHub Pages serves from the main branch: every file Git tracks or would track (not ignored), in a temporary folder."""
    # inside the (ignored) explorer/dist/: a snap-packaged Firefox cannot open file:// pages under /tmp
    (HERE / 'dist').mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='pages-replica-', dir=HERE / 'dist'))
    files = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT, capture_output=True, check=True).stdout.decode().split('\0')
    for rel in filter(None, files):
        src = ROOT / rel
        if src.is_file():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / rel)
    return out


def site_checks(browser, base, label):
    """The website around the explorer, in the browser: the front page at the root (the animated summary poster: its numbers load,
    every panel draws and animates), the project page under project/ (every figure loads), the links between the three pages, and
    the addresses of earlier layouts (explorer routes and the project page's section links at the root)."""
    out = []
    add = lambda name, ok, detail='': out.append(dict(name=name, passed=bool(ok), detail=str(detail)))
    def visit(url):
        try:
            browser.go(url)
        except Exception:                                          # a page that redirects while loading may cut the navigation short
            pass
    def where(test, seconds=20):
        """The address once test(address) holds (after any redirect), or the last address seen."""
        href = ''
        for _ in range(int(seconds / 0.25)):
            try:
                href = browser.js('location.href') or ''
            except Exception:                                      # navigating while the script ran
                href = ''
            if test(href):
                break
            time.sleep(0.25)
        return href
    def click(selector):
        try:
            browser.js(f"document.querySelector({json.dumps(selector)}).click()")
        except Exception:                                          # the click navigates away while the script returns
            pass
    state = ("(() => { const p = EX.currentPage(); return JSON.stringify({ page: p && p.name, model: p && p.page.st ? p.page.st.model : null, "
             "target: p && p.page.st ? p.page.st.target : null, h1: (document.querySelector('#page h1') || {}).textContent || '' }); })()")
    explorer, project = base + PAGE, base + PROJECT
    def explorer_first_page(href):
        arrived = href.startswith(explorer)
        settled = arrived and browser.settle(seconds=60)
        return arrived, (json.loads(browser.js(state)) if settled else {})
    def project_page():
        """h1, figures (lazy ones forced to load) and the explorer link of the project page that is open. Waits for its fonts too:
        leaving the page while they download would abort them and log an error."""
        return json.loads(browser.js("Promise.race([new Promise((r) => setTimeout(() => r(null), 30000)), (async () => { const imgs = [...document.images]; "
                                     "imgs.forEach((i) => { i.loading = 'eager'; }); await Promise.all(imgs.map((i) => (i.complete && i.naturalWidth ? 0 : new Promise((r) => { i.onload = i.onerror = r; })))); "
                                     "await document.fonts.ready; "
                                     "return { h1: (document.querySelector('h1') || {}).textContent || '', n: imgs.length, broken: imgs.filter((i) => !i.naturalWidth).map((i) => i.getAttribute('src')), "
                                     "link: !!document.querySelector('a[href=\"../explorer/index.html\"]'), home: !!document.querySelector('a[href=\"../index.html\"]'), "
                                     "gpt2: !!document.getElementById('gpt2') }; })()]).then((x) => JSON.stringify(x))"))

    # 1. the front page: no redirect; its numbers (poster/data.js) load, every number slot is filled, all 7 panels draw and animate
    visit(base)
    time.sleep(1.0)
    href = where(lambda u: u == base, 3)
    front = json.loads(browser.js("(async () => { const wait = (ms) => new Promise((r) => setTimeout(r, ms)); await document.fonts.ready; "
                                  "const svg = document.querySelector('#task svg'), a = svg ? svg.innerHTML : ''; await wait(800); "
                                  "return JSON.stringify({ h1: (document.querySelector('h1') || {}).textContent || '', data: !!window.POSTER_DATA, "
                                  "scenes: window.POSTER ? POSTER.scenes.length : 0, empty: [...document.querySelectorAll('[data-k],[data-cap]')].filter((n) => !n.textContent.trim()).length, "
                                  "marks: document.querySelectorAll('#where svg circle').length, moving: !!svg && svg.innerHTML !== a, "
                                  "fonts: [...document.fonts].some((f) => f.family.includes('Source Serif 4') && f.status === 'loaded'), "
                                  f"links: [{json.dumps(PAGE)}, {json.dumps(PROJECT)}].every((h) => document.querySelector(`a[href=\"${{h}}\"]`)) }}); }})()"))
    add('the front page (the animated summary poster) opens at the root (no redirect), loads its numbers and draws all 7 panels, animated',
        href == base and front['data'] and front['scenes'] == 7 and not front['empty'] and front['marks'] > 300 and front['moving'] and front['fonts'] and front['links'],
        f"{front['h1']}; {front['scenes']} panels, {front['marks']} marks" + ('' if front['moving'] else '; NOT animating') + ('' if front['fonts'] else '; fonts missing')
        + (f"; {front['empty']} empty number slots" if front['empty'] else ''))
    # 2./3. front page -> explorer -> back
    click(f'a[href="{PAGE}"]')
    arrived, st = explorer_first_page(where(lambda u: u.startswith(explorer + '#/')))
    add('its "Interactive explorer" link opens the explorer (explorer/index.html), which draws its first page', arrived and st.get('page') == 'zero' and st.get('h1'),
        f"{browser.js('location.href').replace(base, '/')} · {st.get('h1')}")
    home = browser.js("(document.querySelector('a[data-home]') || {}).href || ''") if arrived else ''
    add('the explorer links back to the front page', home == base + 'index.html', home.replace(base, '/'))
    # 4./5. front page -> project page (figures) -> explorer
    visit(base)
    where(lambda u: u == base, 5)
    click(f'a[href="{PROJECT}"]')
    href = where(lambda u: u == project)
    proj = project_page() if href == project else None
    add('its "Project page" link opens the project page (project/index.html) and every figure on it loads',
        href == project and proj and proj['h1'] and proj['n'] >= 5 and not proj['broken'],
        f"{href.replace(base, '/')} · {proj and proj['h1']}; {proj and proj['n']} figures" + (f"; broken {proj['broken']}" if proj and proj['broken'] else ''))
    click('a[href="../explorer/index.html"]')
    arrived, st = explorer_first_page(where(lambda u: u.startswith(explorer + '#/')))
    add('the project page\'s "Interactive explorer" link opens the explorer', bool(proj and proj['link']) and arrived and st.get('page') == 'zero', f"→ {browser.js('location.href').replace(base, '/')}")
    # 6./7. old explorer addresses at the root (with or without index.html) still reach the same route of the explorer
    for url, page, model, target in ((base + '#/patching?model=cbramod&target=L01-FFN', 'patching', 'cbramod', 'L01-FFN'), (base + 'index.html#/gpt2', 'gpt2', None, None)):
        visit(url)
        href = where(lambda u: u.startswith(explorer + '#/' + page))
        arrived, st = explorer_first_page(href)
        add(f'an old explorer address at the root ({url.replace(base, "/")}) redirects to the same route of the explorer',
            arrived and st.get('page') == page and (model is None or (st.get('model') == model and st.get('target') == target)), f"→ {href.replace(base, '/')}")
    # 8. a section link of the project page from when it was the front page (/#findings) goes to that section under project/
    visit(base + '#findings')
    href = where(lambda u: u == project + '#findings')
    h1 = browser.js("(document.querySelector('h1') || {}).textContent || ''") if href == project + '#findings' else ''
    add('an old section link of the project page at the root (/#findings) redirects to the project page, keeping its anchor',
        href == project + '#findings' and h1 and h1 == (proj or {}).get('h1') and browser.js("!!document.getElementById('findings')"), f"→ {href.replace(base, '/')}")
    # 9. the project page's own address (/project/#gpt2): the page itself, at its GPT-2 section, no redirect
    visit(base + 'project/#gpt2')
    time.sleep(1.0)
    href = where(lambda u: u == base + 'project/#gpt2', 3)
    here = project_page() if href == base + 'project/#gpt2' else None
    add('the project page\'s address (/project/#gpt2) opens it at its GPT-2 section, with every figure',
        here and here['h1'] == (proj or {}).get('h1') and here['gpt2'] and not here['broken'], f"{href.replace(base, '/')}")
    # 10. the project page's "Summary poster" button leads back to the front page
    click('a[href="../index.html"]')
    href = where(lambda u: u == base + 'index.html')
    back = browser.js("Promise.race([new Promise((r) => setTimeout(() => r(0), 20000)), (async () => { while (!(window.POSTER && POSTER.scenes)) "
                      "await new Promise((r) => setTimeout(r, 100)); return POSTER.scenes.length; })()])") if href == base + 'index.html' else 0
    add('the project page\'s "Summary poster" button leads back to the front page', bool(here and here['home']) and back == 7, f"→ {href.replace(base, '/')}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--pages', action='store_true', help='the tracked files, as GitHub Pages serves them')
    mode.add_argument('--share', action='store_true', help='the offline bundle in explorer/dist/')
    ap.add_argument('--shots-only', action='store_true')
    ap.add_argument('--route', action='append', default=[], help='extra route(s) to screenshot (name=route)')
    args = ap.parse_args()
    label = 'pages' if args.pages else 'share' if args.share else 'local'
    root = pages_replica() if args.pages else HERE / 'dist' / 'cbramod-labram-explorer' if args.share else ROOT
    shots = OUT / 'screenshots' / label
    if shots.exists():
        shutil.rmtree(shots)
    integrity = data_integrity(root, label)
    for c in integrity:
        print(f'{"PASS" if c["passed"] else "FAIL"}  data: {c["name"]}  ({c["detail"]})', flush=True)
    server, browser = Server(root), Browser()
    report = dict(build=label, started_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), scenes=[], checks=None, data_integrity=integrity)
    try:
        extra = [tuple(r.split('=', 1)) + ('EX.ready()',) for r in args.route]
        for width, height, size in ((1440, 900, 'laptop'), (1920, 1080, 'projector')):
            browser.viewport(width, height)
            for name, route, settle in SCENES + extra:
                browser.go(server.url + PAGE + route)
                settled = browser.settle(settle)
                time.sleep(0.4)                                            # let the last transition frame paint
                path = shots / f'{name}_{size}.jpg'
                browser.shot(path)
                report['scenes'].append(dict(name=name, size=size, route=route, settled=settled, screenshot=str(path.relative_to(HERE))))
                print(f'screenshot {path.relative_to(HERE)}' + ('' if settled else '  (NOT SETTLED within 90 s)'), flush=True)
        # presentation mode at projector size: every scripted step of every page must render (fullscreen itself is
        # requested by a user gesture in a real browser; headless runs set EX.noFullscreen and check the same layout)
        browser.viewport(1920, 1080)
        report['presenter'] = []
        for page in ('zero', 'mean', 'tracing', 'patching', 'findings', 'gpt2'):
            browser.go(server.url + f'{PAGE}#/{page}')
            browser.settle()
            browser.js('EX.noFullscreen = true')
            n = browser.js('Promise.race([EX.present.open().then(() => EX.present.count()), new Promise((r) => setTimeout(() => r(-1), 60000))])')
            steps = []
            for k in range(max(0, n)):
                done = browser.js(f'Promise.race([EX.present.goto({k}).then(() => true), new Promise((r) => setTimeout(() => r(false), 60000))])')
                time.sleep(1.6)
                state = browser.json('EX.present.state()')
                steps.append(dict(step=k, rendered=bool(done), presenting=state['presenting'], caption=state['caption']))
            path = shots / f'present_{page}_last_projector.jpg'
            browser.shot(path)
            browser.js('EX.present.close()')
            ok_page = n > 0 and all(x['rendered'] and x['presenting'] and x['caption'] for x in steps)
            report['presenter'].append(dict(page=page, steps=steps, n=n, passed=ok_page, screenshot=str(path.relative_to(HERE))))
            print(f'{"PASS" if ok_page else "FAIL"}  presenter {page}: {len(steps)} steps rendered in presentation mode  ({path.relative_to(HERE)})', flush=True)
        if not args.shots_only:
            browser.viewport(1440, 900)
            browser.go(server.url + PAGE + '#/zero')
            browser.settle()
            report['checks'] = browser.json('EX.verify.run()')
            for c in report['checks']['checks']:
                print(f'{"PASS" if c["passed"] else "FAIL"}  {c["name"]}' + (f'  ({c.get("detail", "")})' if c.get('detail') else ''), flush=True)
        # the website around the explorer (front page, project page, links, old addresses)
        report['site'] = site_checks(browser, server.url, label)
        for c in report['site']:
            print(f'{"PASS" if c["passed"] else "FAIL"}  site: {c["name"]}  ({c["detail"]})', flush=True)
        # opened from disk (double-click): browsers block fetch() there, so the page needs the script copies of results/;
        # without them (a plain clone, i.e. the GitHub Pages files) it must say how to open it instead of failing silently
        browser.go((root / PAGE).as_uri() + '#/findings?split=comparison')
        settled = browser.settle(seconds=60)
        state = browser.json("({ h1: (document.querySelector('#page h1') || {}).textContent || '', svgs: document.querySelectorAll('#page svg').length, "
                             "notice: (document.querySelector('#page .notice') || {}).textContent || '' })")
        if label == 'pages':
            passed = settled and 'web server' in state['notice'] and not state['h1']
            report['file_url'] = dict(name='a plain clone opened from disk explains how to open it (python -m http.server or GitHub Pages)', passed=passed, detail=state['notice'][:90])
        else:
            passed = settled and state['h1'].endswith('Findings') and state['svgs'] > 0 and not state['notice']
            report['file_url'] = dict(name='the page opened from disk renders from the script copies', passed=passed, detail=f"{state['h1']}, {state['svgs']} charts")
        print(f'{"PASS" if passed else "FAIL"}  file:// {report["file_url"]["name"]}  ({report["file_url"]["detail"]})', flush=True)
    finally:
        report['console'] = [e for e in browser.logs if e['level'] in ('error', 'warn')]
        browser.close()
        server.close()
        if args.pages:
            shutil.rmtree(root, ignore_errors=True)
    report['finished_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    errors = [e for e in report['console'] if e['level'] == 'error']
    ok = (not errors and (report['checks'] is None or report['checks']['all_passed']) and all(c['passed'] for c in integrity)
          and all(sc['settled'] for sc in report['scenes']) and all(p['passed'] for p in report.get('presenter', []))
          and all(c['passed'] for c in report.get('site', [])) and report.get('file_url', {}).get('passed', False))
    OUT.mkdir(exist_ok=True)
    (OUT / f'report_{label}.json').write_text(json.dumps(report, indent=2))
    write_markdown()
    print(f'console errors: {len(errors)}; {"all checks passed" if ok else "FAILURES"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
