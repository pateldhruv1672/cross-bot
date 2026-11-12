#!/usr/bin/env python3
"""Accept one episode from the inbox: verify every file against manifest.json (SHA-256 + size), then move it to
datasets/raw/<episode> (or datasets/quarantine/<episode> on any mismatch). Prints one JSON line."""
import hashlib, json, shutil, sys, time
from pathlib import Path
cfg = json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())['spark']
name = sys.argv[1]; src = Path(cfg['inbox']) / name
res = {'episode': name, 'ok': False, 'checked': 0, 'bad': [], 'missing': [], 'host': 'spark', 'time': time.time()}
try:
    man = json.loads((src / 'manifest.json').read_text())
    for rel, info in man['files'].items():
        p = src / rel
        if not p.exists(): res['missing'].append(rel); continue
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)
        if h.hexdigest() != info['sha256'] or p.stat().st_size != info['bytes']: res['bad'].append(rel)
        res['checked'] += 1
    res['frames'] = man.get('frames'); res['total_bytes'] = man.get('total_bytes'); res['ok'] = not res['bad'] and not res['missing']
except Exception as e:
    res['error'] = repr(e)
dst = Path(cfg['datasets']) / ('raw' if res['ok'] else 'quarantine') / name
if dst.exists(): shutil.rmtree(dst)
dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(src), str(dst)); res['stored'] = str(dst)
(dst / 'ingest.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res))
