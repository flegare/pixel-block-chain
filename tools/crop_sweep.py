#!/usr/bin/env python3
"""
Crop-recovery sweep for the ICASSP table — run from the repo root.

For every image in --dir: encode (grid, k=1, fixed originator/timestamp),
apply --crops random non-aligned crops (40-70% per axis, seed derived from
the filename => fully reproducible), then compare:
  - standard verify   : GREEN tiles found (expected 0 on non-aligned crops)
  - scan_verify       : whole surviving tiles recovered GREEN
  - ground truth      : original tiles (edge tiles included) fully inside crop

Outputs: per-image lines, a CSV (results/crop_sweep.csv) and the aggregate
line for the paper.

Usage:
    python3 tools/crop_sweep.py --dir examples/img --crops 8
"""

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pbc import OpCode, compute_grid
from pbc.encoder import encode
from pbc.decoder import verify, TileStatus
from tools.scan_verify import scan_verify

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def ground_truth(W, H, cols, rows, tw, th, x0, y0, x1, y1):
    gt = 0
    for ty in range(rows):
        for tx in range(cols):
            ex0, ex1 = tx * tw, ((tx + 1) * tw if tx < cols - 1 else W)
            ey0, ey1 = ty * th, ((ty + 1) * th if ty < rows - 1 else H)
            if ex0 >= x0 and ex1 <= x1 and ey0 >= y0 and ey1 <= y1:
                gt += 1
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='examples/img')
    ap.add_argument('--crops', type=int, default=8)
    ap.add_argument('--out', default='results/crop_sweep.csv')
    args = ap.parse_args()

    files = sorted(p for p in Path(args.dir).iterdir()
                   if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no images in {args.dir}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows_csv = []
    tot_gt = tot_scan = tot_std = geo_fail = tot_confl = 0
    t_scan = 0.0
    n_crops = 0

    print(f"{len(files)} images · {args.crops} non-aligned crops each "
          f"(40-70%/axis, per-file seed)")
    print("-" * 72)
    for p in files:
        try:
            img = np.array(Image.open(p).convert('RGB'))
        except Exception as e:
            print(f"{p.name:<28} SKIP ({e})")
            continue
        H, W = img.shape[:2]
        if min(H, W) < 200:
            print(f"{p.name:<28} SKIP (too small: {W}x{H})")
            continue
        enc = encode(img, originator="SweepTest",
                     opcode=OpCode.CAMERA_ISP, timestamp=1758000000)
        cols, rows, tw, th = compute_grid(W, H)
        seed = int.from_bytes(hashlib.sha256(p.name.encode()).digest()[:4], 'big')
        rng = np.random.default_rng(seed)
        gt_s = scan_s = std_s = 0
        for _ in range(args.crops):
            fw, fh = rng.uniform(0.4, 0.7), rng.uniform(0.4, 0.7)
            cw, ch = int(W * fw), int(H * fh)
            x0 = int(rng.integers(1, max(2, W - cw)))
            y0 = int(rng.integers(1, max(2, H - ch)))
            crop = enc[y0:y0 + ch, x0:x0 + cw]
            gt = ground_truth(W, H, cols, rows, tw, th, x0, y0, x0 + cw, y0 + ch)
            std = verify(crop).green_count
            t0 = time.time()
            r = scan_verify(crop)
            t_scan += time.time() - t0
            n_crops += 1
            green = sum(1 for t in r.tiles if t.status == TileStatus.GREEN)
            tot_confl += len(r.conflicts)
            if gt > 0 and r.geometry is None:
                geo_fail += 1
            gt_s += gt; scan_s += green; std_s += std
        tot_gt += gt_s; tot_scan += scan_s; tot_std += std_s
        pct = 100 * scan_s / gt_s if gt_s else float('nan')
        flag = '' if scan_s == gt_s else '   <-- CHECK'
        print(f"{p.name:<28} {W}x{H:<5} grid {cols}x{rows}  "
              f"GT={gt_s:>3}  std={std_s:>2}  scan={scan_s:>3} ({pct:.0f}%){flag}")
        rows_csv.append([p.name, W, H, cols, rows, gt_s, std_s, scan_s])

    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'W', 'H', 'cols', 'rows',
                    'gt_tiles', 'std_green', 'scan_green'])
        w.writerows(rows_csv)

    print("-" * 72)
    pct = 100 * tot_scan / tot_gt if tot_gt else float('nan')
    print(f"TOTAL  images={len(rows_csv)}  crops={n_crops}  "
          f"GT={tot_gt}  standard={tot_std}  scan={tot_scan}  ({pct:.1f}%)")
    print(f"geometry failures: {geo_fail}   false anchor conflicts: {tot_confl}   "
          f"mean scan_verify time: {1000*t_scan/max(1,n_crops):.0f} ms/crop")
    print(f"CSV: {args.out}")


if __name__ == '__main__':
    main()
