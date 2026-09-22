#!/usr/bin/env python3
"""
Empirical false-positive measurement for the scan stage, on NEVER-ENCODED
natural images — validates the uniform-LSB / test-independence assumption
behind the false-positive analysis (reviewer objection: natural-image LSB
planes are structured, so the model needs empirical support).

For every image, every row window is a candidate block start. We count,
stage by stage:
  windows   : candidate 48-bit sync windows examined
  sync_pass : windows within Hamming distance 6 of the sync pattern
  crc_pass  : sync survivors whose CRC-16 over the first 24 bytes validates

Uniform model predictions:
  P(sync)          = sum_{i<=6} C(48,i) / 2^48  ~= 5.04e-8 per window
  P(crc | sync)    = 2^-16                      ~= 1.53e-5
  (genesis/chain adds 2^-48 per block; a false GREEN tile additionally
   requires a full consistent chain, so isolated survivors are harmless —
   they only add one stray vote to the geometry consensus.)

Usage:
    python3 tools/fp_scan.py --dir examples/img
    python3 tools/fp_scan.py --skimage        # bundled scikit-image photos
"""
import argparse
import os
import sys
from math import comb
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pbc import (BLOCK_BITS, CHANNELS, PIXELS_PER_BLOCK, SYNC_PATTERN,
                 SYNC_HAMMING_THRESHOLD, _crc16_ccitt)

_SYNC_BITS = np.unpackbits(np.frombuffer(SYNC_PATTERN, dtype=np.uint8))
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def scan_stages(image: np.ndarray, hamming: int = SYNC_HAMMING_THRESHOLD):
    """Return (windows, sync_pass, crc_pass) counts for one image."""
    H, W = image.shape[:2]
    windows = sync_pass = crc_pass = 0
    if W < PIXELS_PER_BLOCK:
        return 0, 0, 0
    max_x = W - PIXELS_PER_BLOCK
    for y in range(H):
        bits = (image[y].reshape(-1) & 1).astype(np.uint8)
        win = np.lib.stride_tricks.sliding_window_view(bits, 48)[::CHANNELS]
        dist = (win[:max_x + 1] ^ _SYNC_BITS).sum(axis=1)
        windows += max_x + 1
        for x in np.nonzero(dist <= hamming)[0]:
            sync_pass += 1
            block_bits = bits[x * CHANNELS: x * CHANNELS + BLOCK_BITS]
            raw = np.packbits(block_bits).tobytes()
            if _crc16_ccitt(raw[:24]) == ((raw[24] << 8) | raw[25]):
                crc_pass += 1
    return windows, sync_pass, crc_pass


def load_images(args):
    if args.skimage:
        from skimage import data as skdata
        names = ['astronaut', 'chelsea', 'coffee', 'rocket', 'cat',
                 'hubble_deep_field', 'immunohistochemistry', 'retina',
                 'skin', 'colorwheel']
        for n in names:
            try:
                img = getattr(skdata, n)()
            except Exception:
                continue
            if img.ndim == 3 and img.shape[2] >= 3:
                yield n, img[:, :, :3].astype(np.uint8)
    if args.dir:
        for p in sorted(Path(args.dir).iterdir()):
            if p.suffix.lower() in EXTS:
                try:
                    yield p.name, np.array(Image.open(p).convert('RGB'))
                except Exception:
                    continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=None)
    ap.add_argument('--skimage', action='store_true')
    args = ap.parse_args()
    if not args.dir and not args.skimage:
        args.dir = 'examples/img'

    p_sync = sum(comb(48, i) for i in range(7)) / 2 ** 48
    tot_w = tot_s = tot_c = 0
    print(f"{'image':<28} {'windows':>12} {'sync<=6':>8} {'CRC ok':>7}")
    print('-' * 60)
    for name, img in load_images(args):
        w, s, c = scan_stages(img)
        tot_w += w; tot_s += s; tot_c += c
        print(f"{name:<28} {w:>12,} {s:>8} {c:>7}")
    print('-' * 60)
    exp_s = tot_w * p_sync
    exp_c = tot_s * 2 ** -16
    print(f"{'TOTAL':<28} {tot_w:>12,} {tot_s:>8} {tot_c:>7}")
    print(f"\nuniform-model expectation: sync {exp_s:.1f}   "
          f"crc {exp_c:.4f}")
    if tot_s:
        print(f"measured/expected sync ratio: {tot_s / exp_s:.2f}")
    print(f"false CRC-valid blocks on never-encoded content: {tot_c}")


if __name__ == '__main__':
    main()
