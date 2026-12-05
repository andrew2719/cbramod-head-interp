"""Browser verification of the research explorer: headless Firefox driven over WebDriver BiDi (no extra packages).

    python explorer/verify_explorer.py                 # local presentation build (explorer/)
    python explorer/verify_explorer.py --share         # shareable aggregate-only bundle (explorer/dist/cbramod-labram-explorer/)
    python explorer/verify_explorer.py --shots-only    # screenshots without the full condition sweep

Serves the build with `python -m http.server` on 127.0.0.1, opens it in headless Firefox, runs the in-page checks
(EX.verify: every registered condition resolved to its recorded row, selectors, numerical mappings, trial-level replay,
coverage), takes screenshots at laptop (1440 x 900) and projector (1920 x 1080) sizes and collects console errors.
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

HERE = Path(__file__).resolve().parent
OUT = HERE / 'verification'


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


def data_integrity(root):
    """Python-side checks of the built data against the sources: mirrored files byte-identical in content and hash, condition
    count recounted from the CSVs, sampled trial-level payloads bit-identical to the saved arrays and to the LMDB EEG."""
    import hashlib
    import numpy as np
    import pandas as pd
    repo, results = HERE.parent, HERE.parent / 'results'
    checks = []
    add = lambda name, ok, detail='': checks.append(dict(name=name, passed=bool(ok), detail=str(detail)))
    core = payload(root / 'data' / 'core.js')
    bad = []
    for e in core['catalog']:
        src = results / e['path']
        if hashlib.sha256(src.read_bytes()).hexdigest() != e['sha256']:
            bad.append(e['path'])
        elif e['kind'] in ('csv', 'json', 'txt', 'md', 'py') and payload(root / 'data' / 'files' / (e['path'] + '.js')) != src.read_text():
            bad.append(e['path'] + ' (payload text)')
    add('every mirrored results file: SHA-256 equal to results/ and payload text identical', not bad and len(core['catalog']) == sum(1 for x in results.rglob('*') if x.is_file() and '__pycache__' not in x.parts),
        f"{len(core['catalog'])} files{'; differ: ' + ', '.join(bad[:5]) if bad else ''}")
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
    add('target conditions recounted from the CSVs (independent of the builder) = 14,492 = registry total', n == 14492 == core['registry']['totals']['total'], n)
    local = root / 'local'
    if not (local / 'meta.js').is_file():
        add('trial-level data: not part of this build (shareable bundle)', not local.exists() or not any(local.iterdir()), 'aggregate only')
        return checks
    rng = np.random.default_rng(0)
    study = {'cbramod': repo / 'CBraMod-MI' / 'results', 'labram': repo / 'LaBraM-MI' / 'results'}
    dev, count = 0.0, 0
    def same(a, b):
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    for m in study:
        three, patch = study[m] / 'final_three_methods/seed_3407/validation', study[m] / 'activation_patching/seed_3407/validation'
        for method in ('zero', 'mean'):
            with np.load(three / method / 'logits.npz') as z:
                for k in rng.choice(len(z['target_ids']), 6, replace=False):
                    tid = str(z['target_ids'][k])
                    p2 = payload(local / 'logits' / m / method / (tid.replace('/', '__').replace('+', '_plus_') + '.js'))
                    a = np.frombuffer(__import__('base64').b64decode(p2['b64']), '<f4').reshape(p2['shape'])
                    count += 1; dev += 0 if same(a, z['logits'][k]) else 1
        with np.load(three / 'tracing' / 'restored_logits.npz') as z:
            for k in rng.choice(len(z['target_ids']), 6, replace=False):
                tid, a0 = str(z['target_ids'][k]), z['alphas'][k]
                p2 = payload(local / 'logits' / m / 'tracing' / f'alpha{a0:g}' / (tid.replace('+', '_plus_') + '.js'))
                a = np.frombuffer(__import__('base64').b64decode(p2['b64']), '<f4').reshape(p2['shape'])
                count += 1; dev += 0 if same(a, z['logits'][k]) else 1
        for fam in ('main_primary', 'main_exploratory', 'residual', 'selected_heads'):
            with np.load(patch / 'logits' / f'{fam}.npz') as z:
                for k in rng.choice(len(z['target_ids']), 4, replace=False):
                    tid = str(z['target_ids'][k])
                    p2 = payload(local / 'logits' / m / 'patching' / fam / (tid.replace('/', '__').replace('+', '_plus_') + '.js'))
                    for key in ('real', 'control'):
                        a = np.frombuffer(__import__('base64').b64decode(p2[key]['b64']), '<f4').reshape(p2[key]['shape'])
                        count += 1; dev += 0 if same(a, z[key][k]) else 1
    supp = study['labram'] / 'head_group_supplement/seed_3407/validation'
    with np.load(supp / 'zero' / 'logits.npz') as z:
        for k in (0, 25):
            p2 = payload(local / 'logits' / 'labram' / 'zero' / (str(z['target_ids'][k]) + '.js'))
            count += 1; dev += 0 if same(np.frombuffer(__import__('base64').b64decode(p2['b64']), '<f4').reshape(p2['shape']), z['logits'][k]) else 1
    with np.load(supp / 'activation_patching' / 'logits' / 'main_exploratory.npz') as z:
        p2 = payload(local / 'logits' / 'labram' / 'patching' / 'main_exploratory' / (str(z['target_ids'][3]) + '.js'))
        count += 1; dev += 0 if same(np.frombuffer(__import__('base64').b64decode(p2['real']['b64']), '<f4').reshape(p2['real']['shape']), z['real'][3]) else 1
    add('sampled trial-level logits payloads bit-identical to the saved arrays (zero, mean, tracing, 4 patching families, supplement)', dev == 0, f'{count} arrays, {int(dev)} differ')
    try:
        import lmdb, pickle
        env = lmdb.open(str(repo / 'CBraMod-MI/data/physionet_mi/processed_average'), readonly=True, lock=False, readahead=False, meminit=False)
        ids = core['trials']['trial_id']
        ok = 0
        with env.begin(write=False) as txn:
            for tid in [ids[i] for i in rng.choice(len(ids), 5, replace=False)]:
                x = (np.asarray(pickle.loads(txn.get(tid.encode()))['sample'], dtype=np.float64) / 100).astype(np.float32)
                p2 = payload(local / 'eeg' / (tid + '.js'))
                ok += np.array_equal(np.frombuffer(__import__('base64').b64decode(p2['b64']), '<f4').reshape(64, 4, 200), x)
        env.close()
        add('sampled EEG payloads bit-identical to the LMDB validation trials through the loader transform (sample / 100, float32)', ok == 5, f'{ok} of 5')
    except Exception as exc:
        add('EEG payloads against the LMDB', False, repr(exc))
    return checks


def write_markdown():
    """VERIFICATION.md from whichever reports exist (local and / or shareable build)."""
    lines = ['# Explorer verification', '',
             'Written by `python explorer/verify_explorer.py` (local presentation build) and `python explorer/verify_explorer.py --share`',
             '(shareable aggregate-only bundle): each build is served with `python -m http.server` on 127.0.0.1 and opened in headless',
             'Firefox (WebDriver BiDi). Data-integrity checks run in Python against `results/`, the saved logits and the EEG LMDB; the',
             'in-browser checks (`EX.verify.run()`) resolve every registered condition, selector and rendered number on the page itself.', '']
    for label, title in (('local', 'Local presentation build (`explorer/`)'), ('share', 'Shareable aggregate-only build (`explorer/dist/cbramod-labram-explorer/`)')):
        f = OUT / f'report_{label}.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        errors = [e for e in r['console'] if e['level'] == 'error']
        checks = (r.get('checks') or {}).get('checks', [])
        ok = (not errors and all(c['passed'] for c in r['data_integrity']) and all(c['passed'] for c in checks) and all(sc.get('settled', True) for sc in r['scenes'])
              and all(p['passed'] for p in r.get('presenter', [])))
        lines += [f'## {title}: {"all checks passed" if ok else "FAILURES"}', '', f'Run {r["started_utc"]} to {r["finished_utc"]} (UTC). Console errors: {len(errors)}; warnings: {len(r["console"]) - len(errors)}.', '',
                  f'**Data integrity** ({sum(c["passed"] for c in r["data_integrity"])} of {len(r["data_integrity"])} passed)', '']
        lines += [f'- {"PASS" if c["passed"] else "FAIL"} {c["name"]} ({c["detail"]})' for c in r['data_integrity']]
        if checks:
            lines += ['', f'**In the browser** ({sum(c["passed"] for c in checks)} of {len(checks)} passed, {r["checks"]["seconds"]} s)', '']
            lines += [f'- {"PASS" if c["passed"] else "FAIL"} {c["name"]}' + (f' ({c["detail"]})' if c.get('detail') else '') for c in checks]
        if r.get('presenter'):
            lines += ['', '**Presentation mode** (projector 1920 x 1080; every scripted step rendered in presentation mode with its caption)', '']
            lines += [f'- {"PASS" if p["passed"] else "FAIL"} {p["page"]}: {len(p["steps"])} steps · ' + ' / '.join(x['caption'] for x in p['steps']) for p in r['presenter']]
        note = ' (kept out of Git: they show trial-level EEG and logits)' if label == 'local' else ''
        lines += ['', f'**Screenshots**{note}: laptop 1440 x 900 and projector 1920 x 1080', '']
        lines += [f'- {sc["name"]} ({sc["size"]}): `{sc["route"]}` → [{Path(sc["screenshot"]).name}]({Path(sc["screenshot"]).relative_to("verification").as_posix()})'
                  + ('' if sc.get('settled', True) else ' **not settled**') for sc in r['scenes']]
        lines.append('')
    (OUT / 'VERIFICATION.md').write_text('\n'.join(lines))


# scenes: (name, hash route, settle expression run before the screenshot)
SCENES = [
    ('01_zero', '#/zero?model=labram&target=ALL-HEADS-A', 'EX.ready()'),
    ('02_mean', '#/mean?model=cbramod&target=L01-FFN', 'EX.ready()'),
    ('03_tracing', '#/tracing?model=labram&target=L01-FFN&alpha=3', 'EX.ready()'),
    ('04_patching', '#/patching?model=labram&target=ALL-HEADS&direction=left_fist<-right_fist', 'EX.ready()'),
    ('05_findings', '#/findings', 'EX.ready()'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--share', action='store_true')
    ap.add_argument('--shots-only', action='store_true')
    ap.add_argument('--route', action='append', default=[], help='extra route(s) to screenshot (name=route)')
    args = ap.parse_args()
    root = HERE / 'dist' / 'cbramod-labram-explorer' if args.share else HERE
    label = 'share' if args.share else 'local'
    shots = OUT / 'screenshots' / label
    integrity = data_integrity(root)
    for c in integrity:
        print(f'{"PASS" if c["passed"] else "FAIL"}  data: {c["name"]}  ({c["detail"]})', flush=True)
    server, browser = Server(root), Browser()
    report = dict(build=label, started_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), url=server.url, scenes=[], checks=None, data_integrity=integrity)
    try:
        extra = [tuple(r.split('=', 1)) + ('EX.ready()',) for r in args.route]
        for width, height, size in ((1440, 900, 'laptop'), (1920, 1080, 'projector')):
            browser.viewport(width, height)
            for name, route, settle in SCENES + extra:
                browser.go(server.url + 'index.html' + route)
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
        for page in ('zero', 'mean', 'tracing', 'patching', 'findings'):
            browser.go(server.url + f'index.html#/{page}')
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
            browser.go(server.url + 'index.html#/zero')
            browser.settle()
            report['checks'] = browser.json('EX.verify.run()')
            for c in report['checks']['checks']:
                print(f'{"PASS" if c["passed"] else "FAIL"}  {c["name"]}' + (f'  ({c.get("detail", "")})' if c.get('detail') else ''), flush=True)
    finally:
        report['console'] = [e for e in browser.logs if e['level'] in ('error', 'warn')]
        browser.close()
        server.close()
    report['finished_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    errors = [e for e in report['console'] if e['level'] == 'error']
    ok = (not errors and (report['checks'] is None or report['checks']['all_passed']) and all(c['passed'] for c in integrity)
          and all(sc['settled'] for sc in report['scenes']) and all(p['passed'] for p in report.get('presenter', [])))
    OUT.mkdir(exist_ok=True)
    (OUT / f'report_{label}.json').write_text(json.dumps(report, indent=2))
    write_markdown()
    print(f'console errors: {len(errors)}; {"all checks passed" if ok else "FAILURES"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
