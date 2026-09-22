#!/usr/bin/env python3
"""
Format-aware ENUMERATION baseline (co-author request): same beacon scan,
same verification, but the grid geometry is found by exhaustive search
over (tile_w, tile_h) scored by consensus support, instead of the
closed-form solution 86*db = dy*w + dx.

This isolates the contribution of Eq. (1): both methods share every other
stage, so the recovery sets must match and only the geometry-inference
cost differs.

Usage:
    python3 tools/baseline_enum.py --dir examples/img --crops 8
        (same seeds/crops as crop_sweep.py; compares both methods per crop)
    python3 tools/baseline_enum.py --dir examples/img --crops 8 --limit 10
        (first 10 images only, for a quick look)
"""
import argparse
import hashlib
import sys
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pbc import OpCode, compute_grid
from pbc.decoder import TileStatus
from pbc.encoder import encode
from tools import scan_verify as sv

W_MIN, W_MAX = 32, 1024
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def solve_geometry_enum(hits):
    """Exhaustive (w, h) search scored by consensus support over hits."""
    if not hits:
        return None
    x = np.array([h.x for h in hits]); y = np.array([h.y for h in hits])
    tx = np.array([h.tile_x for h in hits]); ty = np.array([h.tile_y for h in hits])
    off = np.array([86 * h.block_index for h in hits])

    best = None   # (score, w, h, bx, by)
    for w in range(W_MIN, W_MAX + 1):
        bx_all = x - off % w - tx * w
        vals, counts = np.unique(bx_all, return_counts=True)
        i = counts.argmax()
        bx, nbx = int(vals[i]), int(counts[i])
        if best is not None and nbx < best[0]:
            continue                      # cannot beat current best
        oy0 = y - off // w
        for h in range(W_MIN, W_MAX + 1):
            by_all = oy0 - ty * h
            vals, counts = np.unique(by_all, return_counts=True)
            j = counts.argmax()
            by, nby = int(vals[j]), int(counts[j])
            score = min(nbx, nby)
            if best is None or score > best[0]:
                best = (score, w, h, bx, by)
    if best is None:
        return None
    _, w, h, bx, by = best
    return sv.Geometry(tile_w=w, tile_h=h, base_x=bx, base_y=by,
                       votes=best[0])


def scan_verify_enum(image):
    """scan_verify with the enumeration solver swapped in."""
    orig = sv.solve_geometry
    sv.solve_geometry = solve_geometry_enum
    try:
        return sv.scan_verify(image)
    finally:
        sv.solve_geometry = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='examples/img')
    ap.add_argument('--crops', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.dir).iterdir()
                   if p.suffix.lower() in EXTS)
    if args.limit:
        files = files[:args.limit]

    n = mism = 0
    t_cf = t_en = 0.0
    g_cf = g_en = 0
    for p in files:
        try:
            img = np.array(Image.open(p).convert('RGB'))
        except Exception:
            continue
        H, W = img.shape[:2]
        if min(H, W) < 200:
            continue
        enc = encode(img, originator="SweepTest",
                     opcode=OpCode.CAMERA_ISP, timestamp=1758000000)
        seed = int.from_bytes(hashlib.sha256(p.name.encode()).digest()[:4], 'big')
        rng = np.random.default_rng(seed)
        for _ in range(args.crops):
            fw, fh = rng.uniform(0.4, 0.7), rng.uniform(0.4, 0.7)
            cw, ch = int(W * fw), int(H * fh)
            x0 = int(rng.integers(1, max(2, W - cw)))
            y0 = int(rng.integers(1, max(2, H - ch)))
            crop = enc[y0:y0 + ch, x0:x0 + cw]
            t0 = time.time(); r1 = sv.scan_verify(crop);  t_cf += time.time() - t0
            t0 = time.time(); r2 = scan_verify_enum(crop); t_en += time.time() - t0
            s1 = {(t.tx, t.ty, t.status) for t in r1.tiles}
            s2 = {(t.tx, t.ty, t.status) for t in r2.tiles}
            g_cf += sum(1 for t in r1.tiles if t.status == TileStatus.GREEN)
            g_en += sum(1 for t in r2.tiles if t.status == TileStatus.GREEN)
            n += 1
            if s1 != s2:
                mism += 1
                print(f"  MISMATCH {p.name} crop@({x0},{y0}): "
                      f"cf-only={s1-s2} enum-only={s2-s1}")
        print(f"{p.name:<28} done  (cumulative: closed-form "
              f"{1000*t_cf/n:.0f} ms/crop, enum {t_en/n:.1f} s/crop)")

    print('-' * 68)
    print(f"crops={n}  identical tile sets: {n-mism}/{n}  "
          f"GREEN closed-form={g_cf} enum={g_en}")
    print(f"mean per crop: closed-form {1000*t_cf/max(1,n):.0f} ms   "
          f"enumeration {t_en/max(1,n):.2f} s   "
          f"ratio x{t_en/max(t_cf,1e-9):.0f}")


if __name__ == '__main__':
    main()
