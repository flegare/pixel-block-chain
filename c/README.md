# PBC — single-file C port (grid mode, k=1)

`pbc.c` is a C99 port of the PBC core protocol, bit-identical with the Python
reference in [`pbc/`](../pbc): it emits the same protected pixels byte for byte
and returns the same per-tile verdicts. Golden-tested by
[`tests/test_c_port.py`](../tests/test_c_port.py) on 8 image geometries.

Zero dependencies beyond libc/libm and the two bundled
[stb](https://github.com/nothings/stb) headers (public domain) used for PNG I/O.
No build system beyond a single `cc` call.

## Build

macOS needs the Xcode Command Line Tools (`xcode-select --install`).

```sh
make            # or: cc -O2 pbc.c -o pbc -lm
```

## Usage

```sh
./pbc protect photo.png protected.png              # timestamp = now
./pbc protect photo.png protected.png me 1758000000 # deterministic (golden tests)
./pbc verify  protected.png
```

`protect` prints the encode-only time, excluding PNG I/O. `verify` prints the
per-tile report and exits 0 when the image is GREEN or entirely ABSENT, 1 on
YELLOW, 2 on RED.

PNG only: `stb_image` is compiled with `STBI_ONLY_PNG`, and the chains live in
the pixel LSBs, so any lossy re-encode destroys them.

## Scope

Covered — everything the paper's core protocol needs:

- `protect`: grid mode, k=1, one hash-linked chain per tile, genesis hash bound
  to the tile's (tx, ty) coordinates.
- `verify`: sync frame (Hamming ≤ 6), CRC-16/CCITT, genesis and chain checks,
  GREEN / YELLOW / RED / ABSENT verdicts with the same aggregation rules.

Not covered (Python only): `append_edit`, PBC-Forest / scatter mode, k > 1,
video.

## Measuring on this machine

```sh
/usr/bin/time -l ./pbc protect photo.png out.png 2>&1 | grep -E "real|maximum resident"
/usr/bin/time -l ./pbc verify  out.png
```

`maximum resident set size` is in **bytes** on macOS — divide by 1048576 for MB.
[`benchmarks/bench_c.sh`](../benchmarks/bench_c.sh) automates this and writes
the tables in [`benchmarks/bench_c.md`](../benchmarks/bench_c.md). Numbers are
only comparable within one machine and one session.

MIT License — Copyright (c) 2026 François Légaré. The stb headers keep their own
public-domain / MIT dual licence.
