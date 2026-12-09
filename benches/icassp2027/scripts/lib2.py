"""Helpers for the size, offset and random-crop benches. Does not write into the repository tree except the output directory; bytecode off."""
import sys, os, hashlib, time, json, math
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
HERE = os.environ.get('PBC_BENCH_HOME') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.environ.get('PBC_CODE') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.makedirs(HERE + '/out', exist_ok=True)
IMGDIR = os.environ.get('PBC_IMGDIR') or HERE + '/images'
sys.path.insert(0, CODE)
import numpy as np
from collections import Counter
from PIL import Image
from pbc import OpCode, compute_grid, PIXELS_PER_BLOCK
from pbc.encoder import encode
from pbc.decoder import verify, TileStatus
from tools.scan_verify import scan_verify

def seed32(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'big')

def enc_img(arr):
    return encode(arr, originator="SweepTest", opcode=OpCode.CAMERA_ISP, timestamp=1758000000)

def load_rgb(p):
    return np.array(Image.open(p).convert('RGB'))

def tile_rects(W, H):
    cols, rows, tw, th = compute_grid(W, H)
    d = {}
    for ty in range(rows):
        for tx in range(cols):
            ex0, ex1 = tx*tw, ((tx+1)*tw if tx < cols-1 else W)
            ey0, ey1 = ty*th, ((ty+1)*th if ty < rows-1 else H)
            d[(tx, ty)] = (ex0, ey0, ex1, ey1)
    return d, (cols, rows, tw, th)

def measure(enc, x0, y0, cw, ch, rects=None, grid=None, crop=None):
    """Un recadrage -> dict. enc = image encodee; crop optionnel (sinon enc[y0:y0+ch, x0:x0+cw])."""
    H, W = enc.shape[:2]
    if rects is None:
        rects, grid = tile_rects(W, H)
    cols, rows, tw, th = grid
    x1, y1 = x0+cw, y0+ch
    if crop is None:
        crop = enc[y0:y0+ch, x0:x0+cw]
    gt = {k for k, (a, b, c, d) in rects.items() if a >= x0 and c <= x1 and b >= y0 and d <= y1}
    t0 = time.perf_counter()
    r = scan_verify(crop)
    dt = time.perf_counter() - t0
    green = {(t.tx, t.ty) for t in r.tiles if t.status == TileStatus.GREEN}
    full_blocks = {k: ((c-a)*(d-b))//PIXELS_PER_BLOCK for k, (a, b, c, d) in rects.items()}
    gblk = {(t.tx, t.ty): t.block_count for t in r.tiles if t.status == TileStatus.GREEN}
    found_gt = green & gt
    extra = green - gt
    # faux GREEN : tuile hors verite. 'tronquee' = tuile reelle chevauchant le recadrage partiellement
    # ET block_count < blocs complets ; 'reel' sinon (ou block_count == complet alors que hors GT, ou coords inexistantes)
    trunc, fake = [], []
    for k in extra:
        if k in rects and gblk[k] < full_blocks[k]:
            trunc.append(k)
        else:
            fake.append(k)
    st = {(t.tx, t.ty): t.status.name for t in r.tiles}
    miss = gt - green
    miss_status = Counter(st.get(k, 'NON_RAPPORTEE') for k in miss)
    g = r.geometry
    exact = None
    if g is not None:
        exact = (g.tile_w == tw and g.tile_h == th and g.base_x == -x0 and g.base_y == -y0)
    edge_gt = {k for k in gt if k[0] == cols-1 or k[1] == rows-1}
    return dict(x0=x0, y0=y0, cw=cw, ch=ch, W=W, H=H, gt=len(gt), found=len(found_gt),
                gt_edge=len(edge_gt), found_edge=len(found_gt & edge_gt),
                gt_interior=len(gt-edge_gt), found_interior=len(found_gt-edge_gt),
                green=len(green), extra_trunc=len(trunc), extra_fake=len(fake),
                extra_trunc_list=sorted(trunc), extra_fake_list=sorted(fake),
                missed_list=sorted(miss)[:20], miss_status=dict(miss_status),
                geom=None if g is None else [g.tile_w, g.tile_h, g.base_x, g.base_y],
                geom_exact=exact, geom_none=g is None, silence=(g is None and len(gt) > 0),
                conflicts=len(r.conflicts), hits=r.hits, ms=1000*dt,
                grid=[cols, rows, tw, th])

def summarize(recs):
    n = len(recs)
    s = lambda k: sum(r[k] for r in recs)
    out = dict(recadrages=n, gt=s('gt'), found=s('found'), gt_edge=s('gt_edge'), found_edge=s('found_edge'),
               gt_interior=s('gt_interior'), found_interior=s('found_interior'),
               green_total=s('green'), extra_trunc=s('extra_trunc'), extra_fake=s('extra_fake'),
               crops_with_extra_fake=sum(1 for r in recs if r['extra_fake'] > 0),
               crops_with_extra_trunc=sum(1 for r in recs if r['extra_trunc'] > 0),
               geom_none=sum(r['geom_none'] for r in recs),
               silence_gt_pos=sum(r['silence'] for r in recs),
               geom_inexact=sum(1 for r in recs if r['geom_exact'] is False),
               geom_inexact_with_gt=sum(1 for r in recs if r['geom_exact'] is False and r['gt'] > 0),
               inexact_with_false_green_noalert=sum(1 for r in recs if r['geom_exact'] is False and r['extra_fake'] > 0 and r['conflicts'] == 0),
               crops_missing_gt=sum(1 for r in recs if r['found'] < r['gt']),
               crops_missing_gt_silent=sum(1 for r in recs if r['found'] < r['gt'] and r['conflicts'] == 0),
               conflicts=s('conflicts'),
               ms_mean=sum(r['ms'] for r in recs)/max(1, n),
               ms_max=max((r['ms'] for r in recs), default=0))
    ms=Counter()
    for r in recs: ms.update(r.get('miss_status',{}))
    out['missed_status']=dict(ms)
    out['crops_with_wrong_verdict_on_gt']=sum(1 for r in recs if any(k in ('RED','YELLOW') for k in r.get('miss_status',{})))
    out['rec_pct'] = 100*out['found']/out['gt'] if out['gt'] else None
    return out
