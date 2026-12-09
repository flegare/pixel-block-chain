"""Shared helpers for measures M1-M8. Does NOT modify the repo (bytecode off)."""
import sys, os, hashlib, time
sys.dont_write_bytecode = True
CODE = os.environ.get('PBC_CODE') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, CODE)
import numpy as np
from collections import Counter, defaultdict
from PIL import Image
from pbc import OpCode, compute_grid, PIXELS_PER_BLOCK
from pbc.encoder import encode
from pbc.decoder import verify, TileStatus
from tools import scan_verify as sv
from tools.crop_sweep import ground_truth, EXTS

def list_images(d):
    from pathlib import Path
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in EXTS)

def load_enc(p):
    img = np.array(Image.open(p).convert('RGB'))
    H, W = img.shape[:2]
    if min(H, W) < 200:
        return None
    enc = encode(img, originator="SweepTest", opcode=OpCode.CAMERA_ISP, timestamp=1758000000)
    return enc

def seed_for(name, tag=''):
    s = name if not tag else f"{tag}:{name}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'big')

def gt_set(W, H, cols, rows, tw, th, x0, y0, x1, y1):
    """Verbatim loop of crop_sweep.ground_truth, returning the set."""
    out = set()
    for ty in range(rows):
        for tx in range(cols):
            ex0, ex1 = tx * tw, ((tx + 1) * tw if tx < cols - 1 else W)
            ey0, ey1 = ty * th, ((ty + 1) * th if ty < rows - 1 else H)
            if ex0 >= x0 and ex1 <= x1 and ey0 >= y0 and ey1 <= y1:
                out.add((tx, ty))
    return out

def crop_m1(rng, W, H, lo=0.4, hi=0.7):
    fw, fh = rng.uniform(lo, hi), rng.uniform(lo, hi)
    cw, ch = int(W * fw), int(H * fh)
    x0 = int(rng.integers(1, max(2, W - cw)))
    y0 = int(rng.integers(1, max(2, H - ch)))
    return x0, y0, cw, ch

def crop_m4b(rng, W, H, cols, rows, tw, th):
    """Supplementary (outside spec): vertical band = exactly one interior tile row."""
    fw = rng.uniform(0.4, 0.7)
    cw = int(W * fw)
    x0 = int(rng.integers(1, max(2, W - cw)))
    ty = int(rng.integers(0, max(1, rows - 1))) if rows > 1 else 0
    y0 = ty * th
    ch = th
    return x0, y0, cw, ch, ty

def crop_m4(rng, W, H, cols, rows, tw, th):
    fw = rng.uniform(0.4, 0.7)
    cw = int(W * fw)
    x0 = int(rng.integers(1, max(2, W - cw)))
    ext = [(ty * th, (ty + 1) * th if ty < rows - 1 else H) for ty in range(rows)]
    elig = [i for i, (a, b) in enumerate(ext) if b - a >= 25]
    if not elig:
        return None
    ty = elig[int(rng.integers(0, len(elig)))]
    ys, ye = ext[ty]
    chmax = min(100, ye - ys)
    ch = int(rng.integers(25, chmax + 1))
    y0 = int(rng.integers(ys, ye - ch + 1))
    return x0, y0, cw, ch, ty

# ---------- M7: instrumented copy of solve_geometry (validated against the original) ----------
def top(c):
    """(top_count, n_values_at_top, n_distinct)"""
    if not c: return (0, 0, 0)
    m = max(c.values())
    return (m, sum(1 for v in c.values() if v == m), len(c))

def inst_solve(hits):
    info = {}
    clusters = defaultdict(list)
    for h in hits:
        clusters[(h.tile_x, h.tile_y)].append(h)
    info['n_clusters'] = len(clusters)
    w_votes = Counter()
    inner_pairs_total = 0
    inner_ties = 0
    inner_by_cluster = {}
    for key, cl in clusters.items():
        votes = Counter()
        n = len(cl)
        npairs_dy = 0
        for i in range(n):
            for j in range(i + 1, n):
                a, b = cl[i], cl[j]
                db, dy, dx = (b.block_index - a.block_index, b.y - a.y, b.x - a.x)
                if dy == 0: continue
                npairs_dy += 1
                num = PIXELS_PER_BLOCK * db - dx
                if num % dy: continue
                w = num // dy
                if 32 <= w <= 1024: votes[w] += 1
        inner_pairs_total += npairs_dy
        inner_by_cluster[key] = votes
        if votes:
            if top(votes)[1] > 1: inner_ties += 1
            w = votes.most_common(1)[0][0]
            if w: w_votes[w] += len(cl)
    info['pairs_dy_nonzero'] = inner_pairs_total
    info['inner_w_tie_clusters'] = inner_ties
    if not w_votes:
        info['geo'] = None
        return None, info
    t = top(w_votes)
    info['w_top'] = t[0]; info['w_tie'] = t[1] > 1; info['w_distinct'] = t[2]
    tile_w = w_votes.most_common(1)[0][0]
    # support of winning w in terms of pairs (sum of inner counts for tile_w)
    info['w_pairs_support'] = sum(v.get(tile_w, 0) for v in inner_by_cluster.values())
    info['w_n_clusters_contrib'] = sum(1 for v in inner_by_cluster.values() if v)
    origins = {}
    og_ties = 0
    for key, cl in clusters.items():
        ox = Counter(); oy = Counter()
        for h in cl:
            off = PIXELS_PER_BLOCK * h.block_index
            ox[h.x - off % tile_w] += 1
            oy[h.y - off // tile_w] += 1
        if top(ox)[1] > 1 or top(oy)[1] > 1: og_ties += 1
        origins[key] = (ox.most_common(1)[0][0], oy.most_common(1)[0][0])
    info['origin_tie_clusters'] = og_ties
    h_votes = Counter()
    for (tx, ty), (x0, y0) in origins.items():
        for (tx2, ty2), (x2, y2) in origins.items():
            if tx2 == tx and ty2 > ty:
                d = y2 - y0
                if d % (ty2 - ty) == 0 and d > 0:
                    h_votes[d // (ty2 - ty)] += 1
    th_ = top(h_votes)
    info['h_empty'] = (th_[0] == 0)
    info['h_top'] = th_[0]; info['h_tie'] = th_[1] > 1; info['h_distinct'] = th_[2]
    tile_h = h_votes.most_common(1)[0][0] if h_votes else tile_w
    bx = Counter(); by = Counter()
    for (tx, ty), (x0, y0) in origins.items():
        bx[x0 - tx * tile_w] += 1
        by[y0 - ty * tile_h] += 1
    tb, tby = top(bx), top(by)
    info['bx_top'] = tb[0]; info['bx_tie'] = tb[1] > 1; info['bx_distinct'] = tb[2]
    info['by_top'] = tby[0]; info['by_tie'] = tby[1] > 1; info['by_distinct'] = tby[2]
    base_x = bx.most_common(1)[0][0]; base_y = by.most_common(1)[0][0]
    votes = sum(len(c) for c in clusters.values())
    g = sv.Geometry(tile_w=tile_w, tile_h=tile_h, base_x=base_x, base_y=base_y, votes=votes)
    return g, info
