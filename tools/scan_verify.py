#!/usr/bin/env python3
"""
PBC Scan-Verify — blind grid re-anchoring after cropping (PROTOTYPE).

Idea (F. Légaré, ICIP 2026 week): every grid block already carries a scannable
sync beacon plus its claimed tile coordinates (tile_x, tile_y) and block index.
After a non-aligned crop, a scanning verifier can therefore:

  1. row-scan the cropped image for sync beacons (blocks whose 86-pixel run
     lies inside one image row are readable without any alignment),
  2. from >=2 hits of the same tile, solve the original tile width w:
         86*(b2-b1) = (y2-y1)*w + (x2-x1)
     and the tile origin:  x0 = x - (86*b mod w),  y0 = y - (86*b // w),
  3. fit the global grid (origin + tile_w/tile_h) by consensus,
  4. re-run the REFERENCE tile verifier on every fully-surviving tile,
     using the claimed coordinates for the genesis check,
  5. return per-tile verdicts + the recovered edit ledger.

The reference implementation (pbc/) is used untouched as the oracle for
step 4 — this module only rediscovers the geometry.

Trust model: identical to Forest scanning — coordinates are claimed by the
block and authenticated by the genesis hash binding (oid, tx, ty, ts).

MIT License - Copyright (c) 2026 François Légaré
"""

import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pbc import (PBCBlock, BLOCK_BITS, CHANNELS, PIXELS_PER_BLOCK,
                 SYNC_PATTERN, SYNC_HAMMING_THRESHOLD, _crc16_ccitt)
from pbc.decoder import (_verify_tile, _aggregate_tile_status, TileResult,
                         TileStatus, extract_edit_ledger,
                         _extract_block_at)

_SYNC_BITS = np.unpackbits(np.frombuffer(SYNC_PATTERN, dtype=np.uint8))  # 48 bits


# ---------------------------------------------------------------------------
# Step 1 — row scan for readable blocks
# ---------------------------------------------------------------------------

@dataclass
class Hit:
    x: int              # pixel column of block start (in the cropped image)
    y: int              # pixel row
    tile_x: int         # claimed
    tile_y: int         # claimed
    block_index: int
    originator_id: int
    sync_dist: int


def _row_bits(image: np.ndarray, y: int) -> np.ndarray:
    """LSB bitstream of row y in channel order R,G,B (k=1)."""
    return (image[y].reshape(-1) & 1).astype(np.uint8)


def scan_hits(image: np.ndarray,
              hamming: int = SYNC_HAMMING_THRESHOLD) -> List[Hit]:
    """Find CRC-valid blocks readable inside single rows of the image."""
    H, W = image.shape[:2]
    hits: List[Hit] = []
    if W < PIXELS_PER_BLOCK:
        return hits

    for y in range(H):
        bits = _row_bits(image, y)                       # length 3W
        # candidate block starts: every pixel x with 86 px left in the row
        max_x = W - PIXELS_PER_BLOCK
        win = np.lib.stride_tricks.sliding_window_view(bits, 48)[::CHANNELS]
        dist = (win[:max_x + 1] ^ _SYNC_BITS).sum(axis=1)
        for x in np.nonzero(dist <= hamming)[0]:
            block_bits = bits[x * CHANNELS: x * CHANNELS + BLOCK_BITS]
            raw = np.packbits(block_bits).tobytes()
            stored_crc = (raw[24] << 8) | raw[25]
            if _crc16_ccitt(raw[:24]) != stored_crc:
                continue
            try:
                blk = PBCBlock.from_bits(raw)
            except Exception:
                continue
            hits.append(Hit(x=int(x), y=y,
                            tile_x=blk.tile_x, tile_y=blk.tile_y,
                            block_index=blk.block_index,
                            originator_id=blk.originator_id,
                            sync_dist=int(dist[x])))
    return hits


# ---------------------------------------------------------------------------
# Steps 2-3 — solve tile geometry from hits
# ---------------------------------------------------------------------------

@dataclass
class Geometry:
    tile_w: int
    tile_h: int
    # crop-frame position of the origin of tile (0,0) of the ORIGINAL grid
    # (may be negative / outside the crop)
    base_x: int
    base_y: int
    votes: int
    # False when tile_h could not be measured (no two tile rows with a
    # common column among the anchors): tile_h is then only the square
    # guess tile_h = tile_w, which is wrong for non-square tiles.
    tile_h_known: bool = True


def _solve_tile_width(cluster: List[Hit],
                      w_min: int = 32, w_max: int = 1024) -> Optional[int]:
    """Solve 86*db = dy*w + dx over hit pairs of one tile; majority vote."""
    votes = Counter()
    n = len(cluster)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = cluster[i], cluster[j]
            db, dy, dx = (b.block_index - a.block_index,
                          b.y - a.y, b.x - a.x)
            if dy == 0:
                # same tile row: 86*db == dx must hold; no width info
                continue
            num = PIXELS_PER_BLOCK * db - dx
            if num % dy:
                continue
            w = num // dy
            if w_min <= w <= w_max:
                votes[w] += 1
    if not votes:
        return None
    return votes.most_common(1)[0][0]


def solve_geometry(hits: List[Hit]) -> Optional[Geometry]:
    """Consensus grid geometry from all hits."""
    clusters: Dict[Tuple[int, int], List[Hit]] = defaultdict(list)
    for h in hits:
        clusters[(h.tile_x, h.tile_y)].append(h)

    # 1) tile_w consensus over per-cluster solutions
    w_votes = Counter()
    for cl in clusters.values():
        w = _solve_tile_width(cl)
        if w:
            w_votes[w] += len(cl)
    if not w_votes:
        return None
    tile_w = w_votes.most_common(1)[0][0]

    # 2) per-cluster origin under consensus width
    origins: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for key, cl in clusters.items():
        ox = Counter(); oy = Counter()
        for h in cl:
            off = PIXELS_PER_BLOCK * h.block_index
            ox[h.x - off % tile_w] += 1
            oy[h.y - off // tile_w] += 1
        origins[key] = (ox.most_common(1)[0][0], oy.most_common(1)[0][0])

    # 3) tile_h from vertical spacing between rows of tiles
    h_votes = Counter()
    for (tx, ty), (x0, y0) in origins.items():
        for (tx2, ty2), (x2, y2) in origins.items():
            if tx2 == tx and ty2 > ty:
                d = y2 - y0
                if d % (ty2 - ty) == 0 and d > 0:
                    h_votes[d // (ty2 - ty)] += 1
    tile_h_known = bool(h_votes)
    tile_h = h_votes.most_common(1)[0][0] if h_votes else tile_w

    # 4) global base (origin of tile (0,0)) by consensus
    bx = Counter(); by = Counter()
    for (tx, ty), (x0, y0) in origins.items():
        bx[x0 - tx * tile_w] += 1
        by[y0 - ty * tile_h] += 1
    base_x = bx.most_common(1)[0][0]
    base_y = by.most_common(1)[0][0]
    votes = sum(len(c) for c in clusters.values())
    return Geometry(tile_w=tile_w, tile_h=tile_h,
                    base_x=base_x, base_y=base_y, votes=votes,
                    tile_h_known=tile_h_known)


# ---------------------------------------------------------------------------
# Steps 4-5 — re-verify surviving tiles with the reference verifier
# ---------------------------------------------------------------------------

@dataclass
class ScanVerifyResult:
    geometry: Optional[Geometry]
    tiles: List[TileResult] = field(default_factory=list)
    hits: int = 0
    # claimed-coordinate clusters whose solved origin contradicts the
    # consensus grid: [(tile_x, tile_y, n_hits)].  Any readable anchor that
    # loses the geometry vote lands here instead of being silently dropped.
    conflicts: List[Tuple[int, int, int]] = field(default_factory=list)
    # tiles whose re-anchoring candidates disagreed: [(tx, ty, [statuses])];
    # the worst verdict was kept.
    divergent: List[Tuple[int, int, List[str]]] = field(default_factory=list)
    # tiles whose height was not measured (single tile row seen): the
    # rectangle height comes from the crop edge or the square guess.
    height_unverified: List[Tuple[int, int]] = field(default_factory=list)
    # tiles reported with the verdict of a PREFIX of the tile only:
    # {(tx, ty): reason}.  The colour of the verdict is unchanged; a GREEN
    # here certifies the blocks read, not the whole tile.
    incomplete: Dict[Tuple[int, int], str] = field(default_factory=dict)

    @property
    def counts(self):
        c = Counter(t.status for t in self.tiles)
        return {s: c.get(s, 0) for s in TileStatus}

    def capture_roots(self) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
        """Capture identity (originator_id, ts_delta) of block 0, per GREEN tile.

        Every tile of a single capture shares one (oid, ts) root by
        construction. Compliant edits either re-encode the tile under the
        editor's identity with a genesis chained to the prior content
        (-> YELLOW, never GREEN) or append ledger entries on top of the
        original root. Therefore two GREEN tiles with distinct roots cannot
        arise from any legitimate single-image history: they indicate a
        collage of independently captured content.
        """
        roots: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
        for t in self.tiles:
            if t.status != TileStatus.GREEN or not t.blocks:
                continue
            b0 = t.blocks[0].block
            if b0 is None:
                continue
            roots[(b0.originator_id, b0.timestamp_delta)].append((t.tx, t.ty))
        return dict(roots)

    def summary(self) -> str:
        if self.geometry is None:
            return "SCAN-VERIFY: no geometry recovered (no readable blocks)."
        g = self.geometry
        c = self.counts
        lines = [
            "PBC Scan-Verify Report (blind re-anchoring)",
            "=" * 50,
            f"Beacon hits          : {self.hits}",
            f"Recovered geometry   : tile {g.tile_w}x{g.tile_h}"
            f"{'' if g.tile_h_known else ' (height NOT measured: square guess)'}, "
            f"grid base at ({g.base_x},{g.base_y}) in crop frame",
            f"Whole tiles in crop  : {len(self.tiles)}",
            f"  GREEN  {c[TileStatus.GREEN]:>4}   YELLOW {c[TileStatus.YELLOW]:>4}   "
            f"RED {c[TileStatus.RED]:>4}   ABSENT {c[TileStatus.ABSENT]:>4}",
        ]
        if self.conflicts:
            det = ", ".join(f"({tx},{ty})x{n}" for tx, ty, n in self.conflicts)
            lines.append(
                f"  GEOMETRY CONFLICT: {len(self.conflicts)} anchor "
                f"cluster(s) inconsistent with the consensus grid [{det}] "
                f"— possible rearrangement or collage; the fragment does "
                f"NOT verify clean.")
        if self.incomplete:
            n_inc_g = sum(1 for t in self.tiles
                          if (t.tx, t.ty) in self.incomplete
                          and t.status == TileStatus.GREEN)
            det = ", ".join(f"({tx},{ty})" for tx, ty in sorted(self.incomplete))
            lines.append(
                f"  INCOMPLETE TILES: {len(self.incomplete)} tile(s) "
                f"[{det}] verified on a prefix only ({n_inc_g} GREEN): "
                f"the verdict covers the blocks read, not the whole tile.")
        if self.height_unverified:
            det = ", ".join(f"({tx},{ty})" for tx, ty in self.height_unverified)
            lines.append(
                f"  note: tile height not established (single tile row "
                f"seen) for [{det}]; height taken from the crop edge or "
                f"the square guess, completeness unverified.")
        if self.divergent:
            det = ", ".join(f"({tx},{ty}):{'/'.join(st)}"
                            for tx, ty, st in self.divergent)
            lines.append(
                f"  note: re-anchoring candidates disagreed on "
                f"{len(self.divergent)} tile(s) [{det}]; worst verdict kept.")
        roots = self.capture_roots()
        if len(roots) > 1:
            det = "; ".join(
                f"0x{oid:08X}/ts{ts}: tiles {tiles}"
                for (oid, ts), tiles in sorted(roots.items()))
            lines.append(
                f"  COLLAGE ALERT: {len(roots)} distinct capture roots "
                f"among GREEN tiles ({det}). A legitimate edit re-encodes "
                f"(YELLOW) or extends the original root; two GREEN capture "
                f"identities cannot come from one capture.")
        oids = {t.originator_id for t in self.tiles if t.originator_id}
        if len(oids) > 1 and len(roots) <= 1:
            lines.append(
                f"  note: {len(oids)} originators across tiles "
                f"(edit history present — see per-tile ledgers).")
        return "\n".join(lines)


def _try_tile(image, tx, ty, x0, y0, w, h, strict):
    """Attempt reference verification of one tile rectangle; None if outside."""
    H, W = image.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H or w <= 0 or h <= 0:
        return None
    tile_flat = image[y0:y0 + h, x0:x0 + w].reshape(-1, 3)
    num_blocks = tile_flat.shape[0] // PIXELS_PER_BLOCK
    if num_blocks == 0:
        return None
    block_results, first_oid = _verify_tile(
        tile_flat, num_blocks, strict, tx, ty,
        pixels_per_block=PIXELS_PER_BLOCK, k=1)
    status = _aggregate_tile_status(block_results)
    return TileResult(tx=tx, ty=ty, status=status,
                      block_count=len(block_results),
                      blocks=block_results, originator_id=first_oid)


def _incomplete_reason(image, tr, rect, geo) -> Optional[str]:
    """Prove, when possible, that `rect` covers only a prefix of the tile.

    Two proofs: (a) the rectangle is shorter than the nominal tile height
    (every original tile is at least tile_h tall); (b) the block that would
    follow the last block read is readable inside the crop, CRC-valid, and
    claims this tile and the next chain index.  Not provable (so not
    flagged): a rectangle that stops exactly at the crop's bottom edge and
    is at least tile_h tall.
    """
    cx, cy, cw, ch = rect
    H = image.shape[0]
    if geo.tile_h_known and ch < geo.tile_h:
        return f"rectangle {cw}x{ch} shorter than nominal tile height {geo.tile_h}"
    n = tr.block_count
    need = -(-(n + 1) * PIXELS_PER_BLOCK // cw)         # rows to hold block n
    if cy + need > H or need <= 0:
        return None
    flat = image[cy:cy + need, cx:cx + cw].reshape(-1, 3)
    if flat.shape[0] < (n + 1) * PIXELS_PER_BLOCK:
        return None
    raw = _extract_block_at(flat, n * PIXELS_PER_BLOCK)
    if len(raw) < 26 or _crc16_ccitt(raw[:24]) != ((raw[24] << 8) | raw[25]):
        return None
    try:
        blk = PBCBlock.from_bits(raw)
    except Exception:
        return None
    if (blk.tile_x, blk.tile_y, blk.block_index) == (tr.tx, tr.ty, n):
        return f"chain continues below the rectangle (block {n} readable)"
    return None


def scan_verify(image: np.ndarray, strict: bool = False) -> ScanVerifyResult:
    """Blind re-anchoring verify of a (possibly cropped) grid-mode image.

    Interior tiles use the consensus geometry.  Original EDGE tiles (last
    column/row absorb the remainder, so they are wider/taller) are handled by
    per-cluster width solving plus candidate rectangles extending to the crop
    boundary; a wrong candidate fails sync/CRC/genesis and can never yield a
    false GREEN.

    Verdict rule when candidates of one geometry (same origin and width, only
    the height differs) disagree: the worst verdict wins (RED > YELLOW >
    GREEN), because a truncated prefix of an edge tile reads GREEN where the
    full tile reads RED.  Geometry hypotheses (other origin/width) compete on
    parsed blocks first, since a wrong one can read RED by misalignment.
    Rectangles taller than a nominal tile are only tried for the last tile row
    and by at most `ty` rows (the compute_grid remainder bound).

    LIMITS (A1 is narrower than "any alteration of the remainder rows"):
    * a prefix that stops exactly at the crop's bottom edge cannot be
      told from a complete tile;
    * the remainder-row bound assumes fewer than 255 tile rows/columns
      (compute_grid clamps there);
    * if the crop cuts a further tile row that has no readable anchor, the
      last-row rectangle may read part of it, misaligned (false RED
      possible; not observed in the intact-image sweep of DELTAS.md);
    * non-square tiles with a single visible tile row: height not measured
      (height_unverified), and a GREEN may cover a prefix only.
    """
    hits = scan_hits(image)
    geo = solve_geometry(hits)
    result = ScanVerifyResult(geometry=geo, hits=len(hits))
    if geo is None:
        return result

    H, W = image.shape[:2]
    clusters: Dict[Tuple[int, int], List[Hit]] = defaultdict(list)
    for h in hits:
        clusters[(h.tile_x, h.tile_y)].append(h)
    tx_max = max(t for t, _ in clusters)
    ty_max = max(t for _, t in clusters)

    def rank(tr):  # prefer verdict-bearing outcomes, then valid blocks
        if tr is None:
            return (-1, -1)
        order = {TileStatus.GREEN: 3, TileStatus.YELLOW: 2,
                 TileStatus.RED: 1, TileStatus.ABSENT: 0}
        valid = sum(1 for b in tr.blocks if b.block is not None)
        return (order[tr.status], valid)

    severity = {TileStatus.GREEN: 0, TileStatus.YELLOW: 1,
                TileStatus.RED: 2, TileStatus.ABSENT: -1}

    for ty in range(0, ty_max + 1):
        for tx in range(0, tx_max + 1):
            x0 = geo.base_x + tx * geo.tile_w
            y0 = geo.base_y + ty * geo.tile_h
            cl = clusters.get((tx, ty))
            w_own = _solve_tile_width(cl) if cl else None

            if not geo.tile_h_known:
                # tile_h was not measured (square guess only).  Non-square
                # tiles make the square rectangle wrong, so the geometry of
                # the tile comes from its own anchors and the candidate
                # heights are: the square guess and "down to the crop edge".
                if not cl:
                    continue
                w_t = w_own or geo.tile_w
                ox = Counter(); oy = Counter()
                for h_ in cl:
                    off = PIXELS_PER_BLOCK * h_.block_index
                    ox[h_.x - off % w_t] += 1
                    oy[h_.y - off // w_t] += 1
                ex0 = ox.most_common(1)[0][0]
                ey0 = oy.most_common(1)[0][0]
                heights = {w_t, H - ey0} if ey0 >= 0 else set()
                rects = [(ex0, ey0, w_t, hh) for hh in sorted(heights)]
                scored = []
                for rc in rects:
                    tr = _try_tile(image, tx, ty, *rc, strict)
                    if tr is not None and rank(tr)[1] > 0:
                        scored.append((tr, rc))
                if not scored:
                    continue
                # candidates share origin and width and differ only in
                # height: a prefix reads GREEN where the full tile reads RED,
                # so the worst verdict wins (as for A1).
                tr, rc = max(scored, key=lambda tc: (severity[tc[0].status],
                                                     rank(tc[0])[1]))
                result.tiles.append(tr)
                result.height_unverified.append((tx, ty))
                if len({t.status for t, _ in scored}) > 1:
                    result.divergent.append(
                        (tx, ty, sorted({t.status.name for t, _ in scored})))
                why = _incomplete_reason(image, tr, rc, geo)
                if why:
                    result.incomplete[(tx, ty)] = why
                continue

            def tall_ok(ch):
                """A rectangle taller than the nominal tile is legitimate
                only for the real last tile row: the remainder rows of
                compute_grid are < rows = ty + 1, so at most ty extra rows,
                and the tile must be in the last row seen.  Anything taller
                reads the tiles below, misaligned, and can fake a RED."""
                return ch <= geo.tile_h or (ty == ty_max and
                                            ch - geo.tile_h <= ty)

            candidates = [(x0, y0, geo.tile_w, geo.tile_h)]
            if cl:
                if w_own and w_own != geo.tile_w:
                    # edge-column tile: origin re-derived under its own width
                    ox = Counter(); oy = Counter()
                    for h_ in cl:
                        off = PIXELS_PER_BLOCK * h_.block_index
                        ox[h_.x - off % w_own] += 1
                        oy[h_.y - off // w_own] += 1
                    ex0 = ox.most_common(1)[0][0]
                    ey0 = oy.most_common(1)[0][0]
                    candidates.append((ex0, ey0, w_own, geo.tile_h))
                    if tall_ok(H - ey0):
                        candidates.append((ex0, ey0, w_own, H - ey0))
            # edge-row candidate: tile extends to the bottom of the crop
            if y0 >= 0 and H - y0 > geo.tile_h and tall_ok(H - y0):
                candidates.append((x0, y0, geo.tile_w, H - y0))
            # edge corner
            if cl and y0 >= 0:
                if w_own and H - y0 > geo.tile_h and tall_ok(H - y0):
                    candidates.append((x0, y0, w_own, H - y0))

            # A1: candidates that bear a verdict (at least one CRC-valid
            # block) may disagree, e.g. a truncated prefix of an edge tile
            # reads GREEN while the full edge rectangle reads RED.  The
            # worst verdict wins (RED > YELLOW > GREEN); a candidate that
            # bears no verdict is ignored.  Ties: most CRC-valid blocks.
            scored = []
            for rc in candidates:
                tr = _try_tile(image, tx, ty, *rc, strict)
                if tr is not None and rank(tr)[1] > 0:
                    scored.append((tr, rc))
            if scored:
                # Candidates sharing origin and width differ only in height
                # (prefix vs full tile): their disagreement is real, worst
                # verdict wins.  A different origin/width is a different
                # geometry hypothesis, and a wrong one can read RED by
                # misalignment (sync survives on the first row, payload does
                # not), so hypotheses compete on CRC-valid blocks first.
                def group_valid(g):
                    return max(rank(t)[1] for t, r_ in scored
                               if r_[:3] == g)
                g_best = max({r_[:3] for _, r_ in scored}, key=group_valid)
                scored = [(t, r_) for t, r_ in scored if r_[:3] == g_best]
                tr, rc = max(scored, key=lambda tc: (severity[tc[0].status],
                                                     rank(tc[0])[1]))
                if len({t.status for t, _ in scored}) > 1:
                    result.divergent.append(
                        (tx, ty, sorted({t.status.name for t, _ in scored})))
                result.tiles.append(tr)
                why = _incomplete_reason(image, tr, rc, geo)
                if why:
                    result.incomplete[(tx, ty)] = why

    # Conflicting-anchor audit: any claimed-coordinate cluster whose solved
    # origin contradicts the consensus grid is surfaced, never dropped.
    # Three locks keep this free of edge-tile modulus artifacts:
    #   1. at least two anchors — a single readable record cannot establish
    #      a displaced origin (and trivially self-confirms);
    #   2. the anchors must AGREE on the displaced origin (concordant
    #      votes) — wrong-modulus origins from non-uniform edge tiles
    #      disagree across record indices;
    #   3. the rectangle at that origin must verify AND its records must
    #      themselves claim the cluster's coordinates — a genuinely
    #      displaced anchor is a real tile; a neighboring tile claims its
    #      own coordinates and is rejected.
    for (tx, ty), cl in clusters.items():
        if len(cl) < 2:
            continue                      # lock 1
        w_cl = _solve_tile_width(cl) or geo.tile_w
        ox = Counter(); oy = Counter()
        for h_ in cl:
            off = PIXELS_PER_BLOCK * h_.block_index
            ox[h_.x - off % w_cl] += 1
            oy[h_.y - off // w_cl] += 1
        (x0, nx), = ox.most_common(1)
        (y0, ny), = oy.most_common(1)
        if nx < 2 or ny < 2:
            continue                      # lock 2
        if (x0 == geo.base_x + tx * geo.tile_w and
                y0 == geo.base_y + ty * geo.tile_h):
            continue                      # consistent with the grid
        confirmed = False
        for (cw, ch) in ((w_cl, geo.tile_h), (w_cl, H - y0)):
            tr = _try_tile(image, tx, ty, x0, y0, cw, ch, strict)
            if tr is not None and tr.status != TileStatus.ABSENT and \
                    any(b.block is not None and b.block.tile_x == tx and
                        b.block.tile_y == ty for b in tr.blocks):
                confirmed = True
                break
        if confirmed:
            result.conflicts.append((tx, ty, len(cl)))
    return result


if __name__ == "__main__":
    from PIL import Image as _I
    img = np.array(_I.open(sys.argv[1]).convert("RGB"))
    r = scan_verify(img)
    print(r.summary())
