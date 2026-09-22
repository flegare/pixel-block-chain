#!/usr/bin/env python3
"""
Quantitative evaluation of the capture-root collage alert (Sec. IV case ii).

Rule under test: GREEN tiles must agree on their capture root
(originator_id, ts_delta of block 0). Two GREEN roots => collage alert.
Legitimate edits cannot trip it: encode_region re-encodes under the editor
identity with a genesis chained to prior content (YELLOW, never GREEN);
append_edit extends the chain above the original root (root unchanged).

Cases (crops are random, non-aligned, seeded; a case counts only when the
tile of interest fully survives the crop):
  A  cross-image transplant, different camera            -> alert expected
  A2 cross-image transplant, same camera, different shot -> alert expected
  B  compliant encode_region edit                        -> NO alert
  C  compliant append_edit (ledger append)               -> NO alert
  D  untouched single capture                            -> NO alert

Usage:  python3 tools/eval_collage_alert.py [--img examples/img/leo.jpg]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pbc import OpCode, compute_grid
from pbc.encoder import encode, encode_region, append_edit
from pbc.decoder import TileStatus
from tools.scan_verify import scan_verify

TILE = (2, 1)          # interior tile used for transplant / edit
N_CROPS = 24
SEED = 42


def crops_containing(W, H, tw, th, tx, ty, rng, n):
    """Yield non-aligned crops (40-70%/axis) that fully contain tile (tx,ty)."""
    rx0, ry0 = tx * tw, ty * th
    rx1, ry1 = rx0 + tw, ry0 + th
    out = []
    while len(out) < n:
        fw, fh = rng.uniform(0.4, 0.7), rng.uniform(0.4, 0.7)
        cw, ch = int(W * fw), int(H * fh)
        x0 = int(rng.integers(1, max(2, W - cw)))
        y0 = int(rng.integers(1, max(2, H - ch)))
        if x0 <= rx0 and y0 <= ry0 and x0 + cw >= rx1 and y0 + ch >= ry1:
            out.append((x0, y0, x0 + cw, y0 + ch))
    return out


def run_case(name, img_variant, expect_alert, crops, want_status=None):
    fired = 0
    status_ok = 0
    for (x0, y0, x1, y1) in crops:
        r = scan_verify(img_variant[y0:y1, x0:x1])
        alert = len(r.capture_roots()) > 1
        fired += alert
        if want_status is not None:
            st = {(t.tx, t.ty): t.status for t in r.tiles}.get(TILE)
            status_ok += (st == want_status)
    n = len(crops)
    verdict = 'OK' if (fired == n) == expect_alert and \
              (fired in (0, n)) else 'MIXED'
    extra = (f"  tile{TILE}={want_status.name} {status_ok}/{n}"
             if want_status is not None else "")
    print(f"{name:<44} alert {fired:>2}/{n}  "
          f"expected {'ALERT' if expect_alert else 'no alert'}  "
          f"[{verdict}]{extra}")
    return fired, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='examples/img/leo.jpg')
    args = ap.parse_args()

    img = np.array(Image.open(args.img).convert('RGB'))
    H, W = img.shape[:2]
    cols, rows, tw, th = compute_grid(W, H)
    tx, ty = TILE
    assert tx < cols - 1 and ty < rows - 1, "pick an interior tile"

    # captures
    A = encode(img, originator="cam-A", opcode=OpCode.CAMERA_ISP,
               timestamp=1758000000)
    B_img = np.ascontiguousarray(img[::-1, ::-1])        # same size, other shot
    B = encode(B_img, originator="cam-B", opcode=OpCode.CAMERA_ISP,
               timestamp=1758100000)
    A2 = encode(B_img, originator="cam-A", opcode=OpCode.CAMERA_ISP,
                timestamp=1758200000)                    # same camera, later

    sl = np.s_[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]

    transplant = A.copy(); transplant[sl] = B[sl]
    transplant2 = A.copy(); transplant2[sl] = A2[sl]

    mask = np.zeros((H, W), dtype=bool)
    mask[ty * th + 20:ty * th + 90, tx * tw + 20:tx * tw + 90] = True
    edited = encode_region(A, mask, originator="editor-suite",
                           opcode=OpCode.EDIT_COLOR, timestamp=1758000500)
    appended = append_edit(A, originator="editor-suite",
                           opcode=OpCode.EDIT_COLOR, timestamp=1758000500,
                           region_mask=mask)

    rng = np.random.default_rng(SEED)
    crops = crops_containing(W, H, tw, th, tx, ty, rng, N_CROPS)

    print(f"{args.img}: {W}x{H}, grid {cols}x{rows}, tile {tw}x{th}; "
          f"{N_CROPS} non-aligned crops containing tile {TILE}\n")
    run_case("A  transplant cam-B  -> crop", transplant, True, crops,
             TileStatus.GREEN)
    run_case("A2 transplant cam-A, later shot -> crop", transplant2, True,
             crops, TileStatus.GREEN)
    run_case("B  encode_region edit -> crop", edited, False, crops,
             TileStatus.YELLOW)
    run_case("C  append_edit ledger -> crop", appended, False, crops)
    run_case("D  untouched capture -> crop", A, False, crops,
             TileStatus.GREEN)

    # E: same-capture rearrangement (intra-image move), both consensus
    # directions.  The moved patch of tiles (4,2)-(5,3) sits on slots
    # (1,1)-(2,2).  Minority crop: only the 4 moved clusters + 2 original
    # clusters survive -> the transplant wins the grid vote and the losing
    # original anchors must surface as an explicit GEOMETRY CONFLICT.
    # Majority crop: sliver anchors keep the original grid -> the moved
    # tiles verify YELLOW (position mismatch) and are also flagged.
    src = A[2 * th:4 * th, 4 * tw:6 * tw].copy()
    T = A.copy()
    T[1 * th:3 * th, 1 * tw:3 * tw] = src
    for name, sl in [
        ("E1 rearrangement, transplant wins vote", np.s_[1*th:3*th, 1*tw-13:4*tw+17]),
        ("E2 rearrangement, original wins vote",   np.s_[1*th-9:3*th+11, 1*tw-13:4*tw+17]),
    ]:
        r = scan_verify(T[sl])
        yellow = sum(1 for t in r.tiles if t.status == TileStatus.YELLOW)
        clean = not r.conflicts and yellow == 0
        print(f"{name:<44} conflicts={len(r.conflicts)}  YELLOW={yellow}  "
              f"verifies clean: {clean}  [{'OK' if not clean else 'FAIL'}]")


if __name__ == '__main__':
    main()
