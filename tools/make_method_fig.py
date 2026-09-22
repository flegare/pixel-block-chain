#!/usr/bin/env python3
"""Method figure (3-panel schematic) for the ICASSP paper.

(a) protected image: tile grid, one record annotated
(b) crop -> beacon scan: readable records at arbitrary offsets
(c) re-anchored verification: verdicts + ledger on whole tiles,
    at most a chain prefix on partial (hatched) tiles

Run from repo root:  python3 tools/make_method_fig.py [--out fig_method.pdf]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

BLUE = '#DEEAF6'; EDGE = '#5B84A8'; GREEN = '#27AE60'; YELLOW = '#F2C94C'
GRAY = '#9AA7B6'; RED_DOT = '#E74C3C'


def grid(ax, x0, y0, w, h, cols, rows, fc, ec, lw=1.0, ls='-', alpha=1.0):
    tw, th = w / cols, h / rows
    for i in range(cols):
        for j in range(rows):
            ax.add_patch(Rectangle((x0 + i*tw, y0 + j*th), tw, th,
                                   facecolor=fc, edgecolor=ec,
                                   lw=lw, ls=ls, alpha=alpha))
    return tw, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='fig_method.pdf')
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    plt.subplots_adjust(wspace=0.10, left=0.01, right=0.99, top=0.86, bottom=0.20)
    titles = ['(a) protected image', r'(b) crop $\rightarrow$ beacon scan',
              '(c) re-anchored verification']

    # ---- (a) grid + record annotation
    ax = axes[0]
    tw, th = grid(ax, 0.05, 0.28, 0.9, 0.62, 5, 4, BLUE, EDGE)
    ax.add_patch(Rectangle((0.05 + tw, 0.28 + 2*th), tw, th,
                           facecolor='#B8D4EE', edgecolor=EDGE, lw=1.2))
    ax.annotate('record: [sync | $t_x,t_y$ | $b$ | CRC | chain]',
                xy=(0.05 + 1.5*tw, 0.28 + 2.5*th), xytext=(0.5, 0.10),
                fontsize=7.5, ha='center',
                arrowprops=dict(arrowstyle='->', lw=0.8))

    # ---- (b) crop over dashed grid + scattered hits
    ax = axes[1]
    grid(ax, 0.02, 0.25, 0.96, 0.66, 5, 4, 'none', EDGE, lw=0.7, ls='--',
         alpha=0.7)
    cx0, cy0, cw, ch = 0.17, 0.33, 0.62, 0.46
    ax.add_patch(Rectangle((cx0, cy0), cw, ch, facecolor='none',
                           edgecolor='black', lw=2.0))
    rng = np.random.default_rng(7)
    ax.scatter(cx0 + rng.uniform(0.03, 0.97, 26) * cw,
               cy0 + rng.uniform(0.06, 0.94, 26) * ch,
               s=9, marker='D', color=RED_DOT, zorder=5)
    ax.text(0.5, 0.10, 'records readable at any offset;\n'
            r'$86\,\Delta b = \Delta y\,w + \Delta x$ solves $w$, '
            'votes fix the grid', fontsize=7.2, ha='center', va='center')

    # ---- (c) re-anchored verdicts
    ax = axes[2]
    x0, y0, W, H = 0.13, 0.30, 0.74, 0.56
    cols, rows = 4, 3
    tw, th = W / cols, H / rows
    for i in range(cols):
        for j in range(rows):
            partial = (i == 0 or j == 0)   # cut by the crop boundary
            if partial:
                ax.add_patch(Rectangle((x0 + i*tw, y0 + j*th), tw, th,
                             facecolor='white', edgecolor=GRAY,
                             hatch='///', lw=0.8))
            else:
                fc = YELLOW if (i, j) == (2, 1) else GREEN
                ax.add_patch(Rectangle((x0 + i*tw, y0 + j*th), tw, th,
                             facecolor=fc, edgecolor='white', lw=1.2))
                ax.text(x0 + (i+.5)*tw, y0 + (j+.5)*th,
                        'Y' if (i, j) == (2, 1) else 'G', color='white',
                        fontsize=8, weight='bold', ha='center', va='center')
    ax.text(0.5, 0.10, 'whole tiles: verdicts + edit ledger recovered;\n'
            'partial tiles (hatched): at most a chain prefix',
            fontsize=7.2, ha='center', va='center')

    for ax, t in zip(axes, titles):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
        ax.set_title(t, fontsize=9)

    plt.savefig(args.out)
    plt.savefig(args.out.replace('.pdf', '.png'), dpi=170)
    print(f"saved {args.out}")


if __name__ == '__main__':
    main()
