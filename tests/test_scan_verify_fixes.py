"""Regression tests for scan_verify fixes (A1 worst verdict, non-square tiles,
truncated prefixes).  Images are random RGB, encoded then altered/cropped."""
import numpy as np

from pbc import OpCode, compute_grid
from pbc.encoder import encode
from pbc.decoder import verify, TileStatus
from tools.scan_verify import scan_verify

TS = 1_758_000_000


def _enc(W, H, seed=1):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    return encode(img, originator="T", opcode=OpCode.CAMERA_ISP, timestamp=TS)


def _status(tiles, tx, ty):
    for t in tiles:
        if (t.tx, t.ty) == (tx, ty):
            return t.status
    return None


def test_a1_tamper_in_remainder_rows_of_bottom_edge_tile_is_red():
    # H=450 -> 4 rows of tile_h=112, last tile has 114 rows (2 remainder rows).
    W, H = 512, 450
    enc = _enc(W, H)
    cols, rows, tw, th = compute_grid(W, H)
    assert (rows, th) == (4, 112) and H - (rows - 1) * th == 114
    t = enc.copy()
    t[H - 1, tw:2 * tw, :] ^= 1          # remainder row of tile (1, 3) only
    # aligned verifier: RED
    assert verify(t).tile_results[3][1].status == TileStatus.RED
    # blind re-anchoring on a non-aligned crop that keeps the bottom edge
    r = scan_verify(t[7:, 13:])
    assert _status(r.tiles, 1, 3) == TileStatus.RED
    # untouched neighbours stay GREEN
    assert _status(r.tiles, 2, 3) == TileStatus.GREEN
    assert _status(r.tiles, 3, 3) == TileStatus.GREEN


def test_a1_taller_candidate_does_not_colour_tile_with_next_row_blocks():
    # W=257 -> edge column 129 wide; H=300 -> 2 tile rows of 150.  The
    # tallest candidate for tile (1, 0) also reads the first block of tile
    # (1, 1); that foreign block must not turn an untouched tile YELLOW.
    enc = _enc(257, 300, seed=5)
    assert compute_grid(257, 300) == (2, 2, 128, 150)
    r = scan_verify(enc[0:284, 14:])
    assert _status(r.tiles, 1, 0) == TileStatus.GREEN
    assert not r.divergent
