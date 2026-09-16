"""
Golden tests for the single-file C port (c/pbc.c) against the Python reference.

The Python implementation in pbc/ is the oracle: every assertion here compares
the C binary's output to it. The port covers grid-mode protect (k=1) and full
verify only; append_edit, Forest/scatter, k>1 and video are out of scope.

Fixtures are seeded numpy RGB images saved as PNG, with a fixed timestamp and
originator, so protect output is deterministic and comparable byte for byte.

Run:  pytest tests/test_c_port.py -v
"""

import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pbc import OpCode, compute_grid                        # noqa: E402
from pbc.encoder import encode, encode_region               # noqa: E402
from pbc.decoder import verify, TileStatus                  # noqa: E402

C_DIR = os.path.join(ROOT, "c")
BINARY = os.path.join(C_DIR, "pbc")

TS = 1758000000
ORIGINATOR = "pbc-reference-encoder"
EDITOR = "pbc-c-port-editor"

# (name, width, height) — why each size is here:
#   978x678  bench reference (leo.jpg geometry)
#   320x320  320/128 = 2.5, Python round() is banker's → cols must be 2, not 3
#   257x131  edge tiles absorb the remainder pixels
#   1024x768 exact multiple of the 128 target
#   128x128  single tile, exactly the target size
#   100x90   single tile smaller than the target
#   64x50    smallest requested size (3200 px: still one full tile of blocks)
#   9x9      81 px < 86 px per block → no block fits, tile must read ABSENT
SIZES = [("978x678", 978, 678), ("320x320", 320, 320), ("257x131", 257, 131),
         ("1024x768", 1024, 768), ("128x128", 128, 128), ("100x90", 100, 90),
         ("64x50", 64, 50), ("9x9", 9, 9)]

STATUS_RE = re.compile(r"^\s*(GREEN|YELLOW|RED|ABSENT)\b[^:]*:\s*(\d+)", re.M)


# ------------------------------------------------------------------ helpers --

@pytest.fixture(scope="session")
def binary():
    """Build c/pbc once per session (the Makefile's single command)."""
    if not shutil.which("cc"):
        pytest.skip("no C compiler available")
    src = os.path.join(C_DIR, "pbc.c")
    if not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime(src):
        subprocess.run(["cc", "-O2", src, "-o", BINARY, "-lm"],
                       cwd=C_DIR, check=True, capture_output=True)
    return BINARY


def img_of(w: int, h: int, seed: int) -> np.ndarray:
    """Deterministic RGB noise: every LSB is random, so nothing is accidentally
    already-encoded and the bit layout is fully exercised."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def save(arr: np.ndarray, path: str) -> str:
    Image.fromarray(arr).save(path)
    return path


def load(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def c_protect(binary, src_png, out_png, timestamp=TS, originator=ORIGINATOR):
    r = subprocess.run([binary, "protect", src_png, out_png, originator, str(timestamp)],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"C protect failed: {r.stderr}"
    return load(out_png)


def c_verify(binary, png):
    """Per-status tile counts parsed from the C verification report."""
    r = subprocess.run([binary, "verify", png], capture_output=True, text=True)
    assert r.returncode in (0, 1, 2, 3), f"C verify crashed: {r.stderr}"
    counts = {m.group(1): int(m.group(2)) for m in STATUS_RE.finditer(r.stdout)}
    assert set(counts) == {"GREEN", "YELLOW", "RED", "ABSENT"}, r.stdout
    return counts


def py_counts(arr: np.ndarray) -> dict:
    """Same per-status tile counts, from the Python verifier."""
    res = verify(arr)
    tiles = [t for row in res.tile_results for t in row]
    return {name: sum(t.status == getattr(TileStatus, name) for t in tiles)
            for name in ("GREEN", "YELLOW", "RED", "ABSENT")}


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory):
    """Source PNG + Python-encoded PNG for every size, built once."""
    d = tmp_path_factory.mktemp("c_port")
    out = {}
    for i, (name, w, h) in enumerate(SIZES):
        src = img_of(w, h, seed=100 + i)
        enc = encode(src, originator=ORIGINATOR, timestamp=TS)
        out[name] = {"w": w, "h": h, "src": src, "enc": enc,
                     "src_png": save(src, str(d / f"{name}_src.png")),
                     "py_png": save(enc, str(d / f"{name}_py.png")),
                     "dir": str(d)}
    return out


# ------------------------------------------------- (a) protect bit-identity --

@pytest.mark.parametrize("name", [s[0] for s in SIZES])
def test_protect_bit_identical(binary, fixtures, name, tmp_path):
    """C protect output must be byte-identical to Python encode()."""
    fx = fixtures[name]
    c_out = c_protect(binary, fx["src_png"], str(tmp_path / f"{name}_c.png"))
    py_out = fx["enc"]
    assert c_out.shape == py_out.shape
    if not np.array_equal(c_out, py_out):
        diff = np.argwhere(np.any(c_out != py_out, axis=2))
        pytest.fail(f"{name}: {len(diff)} pixels differ, first at {tuple(diff[0])}")


# --------------------------------------------------- (b) cross-verify GREEN --

@pytest.mark.parametrize("name", [s[0] for s in SIZES])
def test_cross_verify_green(binary, fixtures, name, tmp_path):
    """Each verifier must accept the other's output: 100% GREEN both ways.
    9x9 holds no block at all, so both sides must say ABSENT instead."""
    fx = fixtures[name]
    cols, rows, _, _ = compute_grid(fx["w"], fx["h"])
    tiles = cols * rows
    expected = "ABSENT" if name == "9x9" else "GREEN"

    c_on_py = c_verify(binary, fx["py_png"])            # C verifies Python's image
    assert c_on_py[expected] == tiles, c_on_py

    c_png = str(tmp_path / f"{name}_c.png")
    c_protect(binary, fx["src_png"], c_png)
    py_on_c = py_counts(load(c_png))                    # Python verifies C's image
    assert py_on_c[expected] == tiles, py_on_c
    assert py_on_c == c_verify(binary, c_png)


# ------------------------------------------------------ (c) tamper verdicts --

def _rects(w, h):
    """Three seeded rectangles; the second straddles a tile boundary."""
    cols, rows, tw, th = compute_grid(w, h)
    rng = np.random.default_rng(7)
    out = []
    for i in range(3):
        rw, rh = max(4, w // 5), max(4, h // 5)
        if i == 1 and cols > 1 and rows > 1:            # centred on an interior corner
            x0, y0 = max(0, tw - rw // 2), max(0, th - rh // 2)
        else:
            x0 = int(rng.integers(0, max(1, w - rw)))
            y0 = int(rng.integers(0, max(1, h - rh)))
        out.append((x0, y0, min(rw, w - x0), min(rh, h - y0)))
    return out


@pytest.mark.parametrize("name", [s[0] for s in SIZES if s[0] != "9x9"])
@pytest.mark.parametrize("rect_idx", [0, 1, 2])
def test_tamper_counts_agree(binary, fixtures, name, rect_idx, tmp_path):
    """Overwrite a rectangle with random pixels: both verifiers must report the
    same per-status tile counts."""
    fx = fixtures[name]
    x0, y0, rw, rh = _rects(fx["w"], fx["h"])[rect_idx]
    t = fx["enc"].copy()
    t[y0:y0 + rh, x0:x0 + rw] = np.random.default_rng(900 + rect_idx).integers(
        0, 256, (rh, rw, 3), dtype=np.uint8)
    png = save(t, str(tmp_path / f"{name}_tamper{rect_idx}.png"))

    py, c = py_counts(t), c_verify(binary, png)
    assert py == c, f"{name} rect {rect_idx} @({x0},{y0},{rw}x{rh}): python={py} c={c}"
    assert py["GREEN"] < py["GREEN"] + py["RED"] + py["YELLOW"], "tampering went undetected"


# ------------------------------------------------------ (d) YELLOW verdicts --

@pytest.mark.parametrize("name", ["978x678", "1024x768", "257x131", "320x320"])
def test_region_reencode_yellow_agrees(binary, fixtures, name, tmp_path):
    """A PBC-aware re-encode by a different originator (encode_region) must give
    identical counts on both sides, with YELLOW on the touched tiles."""
    fx = fixtures[name]
    w, h = fx["w"], fx["h"]
    mask = np.zeros((h, w), dtype=bool)
    mask[h // 3: h // 3 + max(2, h // 6), w // 3: w // 3 + max(2, w // 6)] = True
    edited = encode_region(fx["enc"], mask, EDITOR, OpCode.EDIT_RETOUCH, timestamp=TS + 3600)
    png = save(edited, str(tmp_path / f"{name}_region.png"))

    py, c = py_counts(edited), c_verify(binary, png)
    assert py == c, f"{name}: python={py} c={c}"
    assert py["YELLOW"] > 0, f"expected re-encoded tiles to read YELLOW: {py}"
    assert py["RED"] == 0, f"a compliant re-encode must not read RED: {py}"


# ------------------------------------------------------------- (e) ABSENT ----

@pytest.mark.parametrize("name", [s[0] for s in SIZES])
def test_unencoded_is_absent_everywhere(binary, fixtures, name):
    """A never-encoded image must be ABSENT in every tile on both sides. A tile
    reading anything else is a sync-frame false positive."""
    fx = fixtures[name]
    cols, rows, _, _ = compute_grid(fx["w"], fx["h"])
    py, c = py_counts(fx["src"]), c_verify(binary, fx["src_png"])
    assert py == c, f"{name}: python={py} c={c}"
    assert py["ABSENT"] == cols * rows, f"sync false positive on {name}: {py}"


# ----------------------------------------- (f) k=1 partial-pixel bit layout --

def test_86th_pixel_only_red_channel_touched(binary, fixtures, tmp_path):
    """256 bits over 86 pixels: the 86th pixel of each block carries bit 255 in
    its R channel only, so its G and B must be untouched. Checked on the C
    output itself, per tile, in tile-local pixel order."""
    fx = fixtures["978x678"]
    c_png = str(tmp_path / "layout_c.png")
    c_out = c_protect(binary, fx["src_png"], c_png)
    w, h = fx["w"], fx["h"]
    cols, rows, tw, th = compute_grid(w, h)
    src = fx["src"]
    checked = 0
    for ty in range(rows):
        for tx in range(cols):
            x1 = (tx + 1) * tw if tx < cols - 1 else w
            y1 = (ty + 1) * th if ty < rows - 1 else h
            s = src[ty * th:y1, tx * tw:x1].reshape(-1, 3)
            o = c_out[ty * th:y1, tx * tw:x1].reshape(-1, 3)
            for b in range(len(s) // 86):
                last = b * 86 + 85                      # 86th pixel of this block
                assert o[last, 0] & 0xFE == s[last, 0] & 0xFE   # R: LSB may change
                assert o[last, 1] == s[last, 1], (tx, ty, b, "G changed")
                assert o[last, 2] == s[last, 2], (tx, ty, b, "B changed")
                checked += 1
    assert checked > 0
