"""Regression tests for scan_verify fixes (A1 worst verdict, non-square tiles,
truncated prefixes).  Images are random RGB, encoded then altered/cropped."""
import numpy as np

from pbc import OpCode, compute_grid
from pbc.encoder import encode
from pbc.decoder import verify, TileStatus
from tools.scan_verify import (scan_verify, scan_hits, _try_tile,
                               _incomplete_reason)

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


# ---- review round: B1, B2, C1, C2, C3 ---------------------------------

def test_b1_intact_image_never_gets_red_or_yellow():
    # 512x450 intact: the old "down to the crop bottom" rectangle for tile
    # row 0 read the tiles below, misaligned, and raised RED.
    enc = _enc(512, 450, seed=1)
    for crop in [(0, 0), (0, 13), (7, 13), (0, 40)]:
        r = scan_verify(enc[crop[0]:, crop[1]:])
        bad = [(t.tx, t.ty, t.status.name) for t in r.tiles
               if t.status != TileStatus.GREEN]
        assert not bad, (crop, bad)


def test_b1_intact_random_images_and_crops_all_green():
    rng = np.random.default_rng(11)
    for i in range(12):
        W = int(rng.integers(250, 700)); H = int(rng.integers(250, 600))
        enc = _enc(W, H, seed=100 + i)
        x = int(rng.integers(0, 40))
        r = scan_verify(enc[:, x:])
        assert all(t.status == TileStatus.GREEN for t in r.tiles), (W, H, x)


def _tamper_foreign_tail(enc, W, H, with_garbage):
    cols, rows, tw, th = compute_grid(W, H)
    y0 = (rows - 1) * th
    hl = H - y0
    P = 86
    n_min = (th * tw) // P
    t = enc.copy()
    dst = t[y0:, tw:2 * tw].reshape(-1, 3).copy()
    src = enc[y0:, 2 * tw:3 * tw].reshape(-1, 3)
    s = (n_min + 1) * P
    dst[s:s + P] = src[s:s + P]            # valid block of the next tile
    if with_garbage:
        dst[s + P + 20:s + P + 60] ^= 1    # then an alteration
    t[y0:, tw:2 * tw] = dst.reshape(hl, tw, 3)
    return t


def test_b2_foreign_block_copied_in_remainder_rows_does_not_hide_tamper():
    W, H = 512, 450
    enc = _enc(W, H, seed=1)
    t = _tamper_foreign_tail(enc, W, H, with_garbage=True)
    assert verify(t).tile_results[3][1].status == TileStatus.RED
    r = scan_verify(t[7:, 13:])
    assert _status(r.tiles, 1, 3) == TileStatus.RED
    # copy alone: aligned verifier says not GREEN, so must the scan
    t2 = _tamper_foreign_tail(enc, W, H, with_garbage=False)
    assert verify(t2).tile_results[3][1].status != TileStatus.GREEN
    assert _status(scan_verify(t2[7:, 13:]).tiles, 1, 3) != TileStatus.GREEN


def test_c1_strip_tamper_read_red_by_full_rectangle_stays_red():
    # 1086x170 -> tiles 135x170 (tile_h > tile_w), single tile row: height
    # not measured.  Tamper in the last rows only the full rectangle reads.
    W, H = 1086, 170
    enc = _enc(W, H, seed=7)
    cols, rows, tw, th = compute_grid(W, H)
    assert (rows, tw, th) == (1, 135, 170)
    t = enc.copy()
    t[150, 2 * tw + 10:2 * tw + 60, :] ^= 1
    assert verify(t).tile_results[0][2].status == TileStatus.RED
    r = scan_verify(t[:, 13:700])
    assert _status(r.tiles, 2, 0) == TileStatus.RED
    assert (2, 0) in r.height_unverified
    intact = scan_verify(enc[:, 13:700])
    assert _status(intact.tiles, 2, 0) == TileStatus.GREEN


def test_c2_proof_b_chain_continues_below_rectangle():
    enc = _enc(1024, 300, seed=4)          # tiles 128x150, two rows
    cols, rows, tw, th = compute_grid(1024, 300)
    assert (tw, th) == (128, 150)
    from tools.scan_verify import solve_geometry, scan_hits
    geo = solve_geometry(scan_hits(enc))
    short = (0, 0, tw, 120)                # prefix: 120 < 150 rows
    tr = _try_tile(enc, 0, 0, *short, False)
    assert tr.status == TileStatus.GREEN
    geo.tile_h_known = False               # isolate proof (b) from proof (a)
    why = _incomplete_reason(enc, tr, short, geo)
    assert why and "chain continues" in why
    full = (0, 0, tw, 150)
    trf = _try_tile(enc, 0, 0, *full, False)
    assert _incomplete_reason(enc, trf, full, geo) is None


def test_c3_documents_a_limit_it_does_not_prove_a_marking():
    # LIMIT, NOT A FEATURE: this test documents that the unmeasured-height
    # path cannot mark a prefix as incomplete.  Its rectangle reaches the
    # crop's bottom edge, so proof (b) has no row below to read.  A
    # 106-row read of a 170-row tile therefore stays GREEN and unflagged in
    # `incomplete`; only `height_unverified` and the summary mention warn.
    W, H = 1086, 170
    enc = _enc(W, H, seed=7)
    full = scan_verify(enc[:, 13:700])
    assert not full.incomplete and full.height_unverified
    cut = scan_verify(enc[:106, 13:700])
    assert cut.tiles and cut.height_unverified
    assert all(t.status == TileStatus.GREEN for t in cut.tiles)
    assert not cut.incomplete               # the limit itself
    assert "height NOT measured" in cut.summary()


# ---- K1: each half of the tall-rectangle guard, separately -------------
# tile 128x129 (1024x387): 128*129 = 192 * 86, so the first block of the
# tile row below falls exactly on a block boundary of a taller rectangle.

def test_k1_guard_half_ty_is_ty_max():
    # Crop ends 1 row into tile row 2.  Tile row 1 (ty=1) is NOT the last
    # row seen (row 2 has readable anchors, ty_max=2); extra=1 <= ty=1, so
    # only `ty == ty_max` keeps the 130-row rectangle out.  Without it the
    # rectangle reads the next tile's valid first block -> false YELLOW.
    enc = _enc(1024, 387, seed=21)
    assert compute_grid(1024, 387) == (8, 3, 128, 129)
    r = scan_verify(enc[:259, 13:])
    row1 = [t for t in r.tiles if t.ty == 1]
    assert row1
    assert all(t.status == TileStatus.GREEN for t in r.tiles)


def test_k1_guard_half_extra_rows_le_ty():
    # Crop ends 2 rows into tile row 2, whose first blocks are damaged so
    # that row 2 has no readable anchor: ty_max=1 and tile row 1 is "last
    # seen".  extra=2 > ty=1, so only the bound `extra <= ty` keeps the
    # 131-row rectangle out.  Without it the damaged first block of the
    # next tile is read and tile row 1 is falsely RED.
    enc = _enc(1024, 387, seed=21)
    t = enc.copy()
    # damage every readable anchor of the 2 visible rows of tile row 2
    # (flip one payload bit -> CRC fails, so it is no longer a hit)
    for h in scan_hits(enc[:260, 13:]):
        if h.tile_y == 2:
            t[h.y, 13 + h.x + 10, 0] ^= 1
    r = scan_verify(t[:260, 13:])
    assert r.geometry.tile_h_known
    assert max(h.tile_y for h in scan_hits(t[:260, 13:])) == 1   # ty_max=1
    assert all(x.status == TileStatus.GREEN for x in r.tiles)
