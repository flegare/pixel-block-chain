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


def test_nonsquare_tiles_single_row_strip_is_recovered_not_dropped():
    # 1024x100 -> one row of 8 tiles of 128x100 (tile_h < tile_w)
    W, H = 1024, 100
    enc = _enc(W, H, seed=2)
    assert compute_grid(W, H) == (8, 1, 128, 100)
    r = scan_verify(enc[:, 13:700])
    got = {(t.tx, t.ty): t.status for t in r.tiles}
    assert got == {(tx, 0): TileStatus.GREEN for tx in range(1, 5)}
    assert r.height_unverified          # said out loud, not silent
    assert not r.no_verdict


def test_nonsquare_strip_tamper_matches_aligned_verdict():
    W, H = 1024, 100
    enc = _enc(W, H, seed=2)
    t = enc.copy()
    t[50, 280:320, :] ^= 1              # inside tile column 2
    aligned = verify(t).tile_results[0][2].status
    assert aligned == TileStatus.RED
    r = scan_verify(t[:, 13:700])
    st = {(x.tx, x.ty): x.status for x in r.tiles}
    assert st[(2, 0)] == aligned
    assert st[(1, 0)] == TileStatus.GREEN


def test_nonsquare_multirow_tiles_still_recovered():
    W, H = 1024, 200                    # tiles 128x100, two rows
    enc = _enc(W, H, seed=3)
    r = scan_verify(enc[:, 13:700])
    assert len(r.tiles) == 8 and all(t.status == TileStatus.GREEN for t in r.tiles)
    assert not r.height_unverified


def test_prefix_edge_column_cut_by_crop_bottom_is_marked_incomplete():
    # W=1030 -> 8 columns, last one 134 wide; crop bottom cuts tile row 5.
    W, H = 1030, 768
    enc = _enc(W, H, seed=1)
    assert compute_grid(W, H) == (8, 6, 128, 128)
    r = scan_verify(enc[3:700, 13:])
    st = {(t.tx, t.ty): t.status for t in r.tiles}
    # colour unchanged (GREEN on the blocks read) ...
    assert st[(7, 5)] == TileStatus.GREEN
    # ... but flagged as covering a prefix only
    assert (7, 5) in r.incomplete
    assert "INCOMPLETE" in r.summary()
    # complete tiles are not flagged
    assert (7, 4) not in r.incomplete and (1, 4) not in r.incomplete


def test_prefix_whole_image_has_no_incomplete_tile():
    W, H = 1030, 768
    enc = _enc(W, H, seed=1)
    r = scan_verify(enc[3:, 13:])
    assert not r.incomplete
    assert all(t.status == TileStatus.GREEN for t in r.tiles)



def test_prefix_complete_nonsquare_multirow_has_no_incomplete():
    enc = _enc(1024, 200, seed=3)
    assert not scan_verify(enc[:, 13:700]).incomplete
