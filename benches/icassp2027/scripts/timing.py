"""Chronometrage 1 coeur : echantillon de recadrages M1/M2/M2b (1 sur 12 des enregistrements bruts), 1 passage. args: img_dir raw_all.json out.json"""
import sys, json
sys.dont_write_bytecode = True
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from pathlib import Path
R = json.load(open(sys.argv[2]))
res = {}
cache = {}
for m in ('M1', 'M2', 'M2b'):
    rs = [r for r in R if r['measure'] == m][::12]
    ts = []; agree = 0
    for r in rs:
        if r['image'] not in cache:
            cache.clear(); cache[r['image']] = load_enc(Path(sys.argv[1]) / r['image'])
        crop = cache[r['image']][r['y0']:r['y0']+r['ch'], r['x0']:r['x0']+r['cw']]
        t = time.perf_counter(); x = sv.scan_verify(crop); ts.append((time.perf_counter() - t) * 1000)
        agree += ([list(q) for q in sorted((t_.tx, t_.ty) for t_ in x.tiles if t_.status == TileStatus.GREEN)] == r["green"])
    a = np.array(ts); res[m] = dict(n=len(rs), mean_ms=float(a.mean()), median_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)), same_green_as_sweep=agree)
json.dump(res, open(sys.argv[3], 'w'), indent=1); print(json.dumps(res, indent=1))
