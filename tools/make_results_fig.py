#!/usr/bin/env python3
"""
Results figure for the ICASSP paper: standard verify vs blind re-anchoring
on a real cropped image, with a recovered-ledger callout.

Run from repo root:  python3 tools/make_results_fig.py [--out fig_results.pdf]

Pipeline (fully reproducible, fixed seeds/timestamps):
  1. encode leo.jpg (grid, k=1) as camera capture
  2. compliant edit (EDIT_COLOR by a second originator) on one tile
  3. non-aligned crop (~65% of pixels removed)
  4. panel (a): the cropped input
     panel (b): standard verify overlay  -> everything ABSENT (gray)
     panel (c): scan-verify overlay      -> GREEN tiles + YELLOW edited tile,
                with the recovered ledger line printed under the panel
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from pbc import OpCode
from pbc.encoder import encode, encode_region
from pbc.decoder import verify, TileStatus
from tools.scan_verify import scan_verify, extract_edit_ledger

COL = {TileStatus.GREEN: '#27AE60', TileStatus.YELLOW: '#F2C94C',
       TileStatus.RED: '#EB5757', TileStatus.ABSENT: '#9AA7B6'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='examples/img/leo.jpg')
    ap.add_argument('--out', default='fig_results.pdf')
    args = ap.parse_args()

    img = np.array(Image.open(args.img).convert('RGB'))
    H, W = img.shape[:2]
    tw, th = 122, 135  # leo 978x678 grid; recomputed below if needed
    from pbc import compute_grid
    cols, rows, tw, th = compute_grid(W, H)

    # 1-2: encode + compliant edit on tile (3,2)
    enc = encode(img, originator="camera-fw-1.4",
                 opcode=OpCode.CAMERA_ISP, timestamp=1758000000)
    mask = np.zeros((H, W), dtype=bool)
    mask[2*th+20:2*th+90, 3*tw+20:3*tw+90] = True
    enc = encode_region(enc, mask, originator="editor-suite",
                        opcode=OpCode.EDIT_COLOR, timestamp=1758000500)

    # 3: non-aligned crop
    x0, y0 = 37, 51
    x1, y1 = x0 + int(W*0.60), y0 + int(H*0.58)
    crop = enc[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]

    r_std = verify(crop)
    r_scan = scan_verify(crop)

    # recovered ledger of the edited tile
    ledger_txt = ''
    for t in r_scan.tiles:
        if t.status == TileStatus.YELLOW:
            e = extract_edit_ledger(t)[-1]
            ledger_txt = (f"recovered ledger, tile ({t.tx},{t.ty}):\n"
                          f"{e.opcode_name} by 0x{e.originator_id:08X}")
            break

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.95))
    plt.subplots_adjust(wspace=0.04, left=0.005, right=0.995, top=0.84, bottom=0.16)

    axes[0].imshow(crop)
    axes[0].set_title('(a) cropped input\n(65% removed)', fontsize=11)

    # (b) standard verify: overlay its own grid, colored by verdict (all ABSENT)
    axes[1].imshow(crop)
    g = r_std
    bw, bh = cw / g.cols, ch / g.rows
    for t in g.all_tiles:
        axes[1].add_patch(Rectangle((t.tx*bw, t.ty*bh), bw, bh,
                          facecolor=COL[t.status], alpha=0.55,
                          edgecolor='white', lw=0.6))
    axes[1].set_title(f'(b) standard verify:\n{g.green_count} recovered',
                      fontsize=11)

    # (c) scan-verify: overlay recovered original tiles at re-anchored positions
    axes[2].imshow(crop)
    geo = r_scan.geometry
    for t in r_scan.tiles:
        rx = geo.base_x + t.tx * geo.tile_w
        ry = geo.base_y + t.ty * geo.tile_h
        axes[2].add_patch(Rectangle((rx, ry), geo.tile_w, geo.tile_h,
                          facecolor=COL[t.status], alpha=0.55,
                          edgecolor='white', lw=0.8))
        lab = {TileStatus.GREEN: 'G', TileStatus.YELLOW: 'Y',
               TileStatus.RED: 'R', TileStatus.ABSENT: 'A'}[t.status]
        axes[2].text(rx + geo.tile_w/2, ry + geo.tile_h/2, lab,
                     color='white', fontsize=10.5, weight='bold',
                     ha='center', va='center')
    n_ok = sum(1 for t in r_scan.tiles
               if t.status in (TileStatus.GREEN, TileStatus.YELLOW))
    axes[2].set_title(f'(c) blind re-anchoring:\n{n_ok} recovered', fontsize=11)
    if ledger_txt:
        axes[2].text(cw/2, ch*1.13, ledger_txt, fontsize=10.5,
                     ha='center', va='top', family='monospace')

    for ax in axes:
        ax.set_xlim(0, cw); ax.set_ylim(ch, 0); ax.axis('off')

    plt.savefig(args.out, bbox_inches='tight')
    plt.savefig(os.path.splitext(args.out)[0] + '.png', dpi=170,
                bbox_inches='tight')
    print(f"saved {args.out}")
    print(f"standard: {r_std.green_count} GREEN — scan: {n_ok} recovered")
    print(ledger_txt)


if __name__ == '__main__':
    main()
