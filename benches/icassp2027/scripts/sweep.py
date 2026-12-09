"""Echelle: M1 / M2 / M2b par image. args: img_dir out_jsonl shard nshards
M1 seed=sha256(name)[:4] 0.40-0.70 ; M2 tag M2extreme 0.10-0.20 ; M2b tag M2b 0.20-0.40. 8 crops each."""
import sys, json, time
sys.dont_write_bytecode = True
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
img_dir, out, shard, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
files = list_images(img_dir)
SETS = [('M1', None, 0.4, 0.7), ('M2', 'M2extreme', 0.10, 0.20), ('M2b', 'M2b', 0.20, 0.40)]

def rect(tx, ty, W, H, cols, rows, tw, th):
    return (tx*tw, (tx+1)*tw if tx < cols-1 else W, ty*th, (ty+1)*th if ty < rows-1 else H)

with open(out, 'w') as f:
    for i, p in enumerate(files):
        if i % nsh != shard: continue
        enc = load_enc(p)
        if enc is None:
            f.write(json.dumps(dict(measure='skip', image=p.name)) + '\n'); continue
        H, W = enc.shape[:2]
        cols, rows, tw, th = compute_grid(W, H)
        for meas, tag, lo, hi in SETS:
            rng = np.random.default_rng(seed_for(p.name, tag or ''))
            for k in range(8):
                x0, y0, cw, ch = crop_m1(rng, W, H, lo, hi)
                crop = enc[y0:y0+ch, x0:x0+cw]
                gts = gt_set(W, H, cols, rows, tw, th, x0, y0, x0+cw, y0+ch)
                assert len(gts) == ground_truth(W, H, cols, rows, tw, th, x0, y0, x0+cw, y0+ch)
                std = verify(crop).green_count if meas == 'M1' else None
                t0 = time.perf_counter(); r = sv.scan_verify(crop); dt = time.perf_counter() - t0
                g = r.geometry
                green = sorted((t.tx, t.ty) for t in r.tiles if t.status == TileStatus.GREEN)
                exact = bool(g is not None and g.tile_w == tw and g.tile_h == th and g.base_x == -x0 and g.base_y == -y0)
                extra = []
                for (tx, ty) in green:
                    if (tx, ty) in gts: continue
                    # original tile extent vs crop
                    if 0 <= tx < cols and 0 <= ty < rows:
                        ex0, ex1, ey0, ey1 = rect(tx, ty, W, H, cols, rows, tw, th)
                        ix0, ix1, iy0, iy1 = max(ex0, x0), min(ex1, x0+cw), max(ey0, y0), min(ey1, y0+ch)
                        inter = ix1 > ix0 and iy1 > iy0
                        miss_w = (ex1-ex0) - max(0, ix1-ix0); miss_h = (ey1-ey0) - max(0, iy1-iy0)
                        extra.append(dict(tx=tx, ty=ty, in_grid=True, intersects=bool(inter), miss_w=miss_w, miss_h=miss_h, geo_exact=exact))
                    else:
                        extra.append(dict(tx=tx, ty=ty, in_grid=False, intersects=False, miss_w=None, miss_h=None, geo_exact=exact))
                f.write(json.dumps(dict(measure=meas, image=p.name, W=W, H=H, cols=cols, rows=rows, tw=tw, th=th, k=k,
                    x0=x0, y0=y0, cw=cw, ch=ch, n_gt=len(gts), gt=sorted(gts), std=std, green=green,
                    n_green=len(green), green_in_gt=len(set(green) & gts), gt_missed=len(gts - set(green)),
                    green_extra=extra, geo=None if g is None else [g.tile_w, g.tile_h, g.base_x, g.base_y, g.votes],
                    geo_exact=exact, conflicts=len(r.conflicts), t=dt)) + '\n')
        f.flush()
