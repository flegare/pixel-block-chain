# PBC C port — benchmarks

Measured 2026-09-16 22:10 EEST on this machine, single session, median of 20 runs.
All rows below come from the same CPU; do not compare them with numbers from another machine.

- **CPU:** Intel(R) Core(TM) i7-4870HQ CPU @ 2.50GHz (4 physical cores, single-threaded code)
- **OS:** macOS 12.7.6
- **Compiler:** Apple clang version 14.0.0 (clang-1400.0.29.202) — `cc -O2 pbc.c -o pbc -lm`
- **Binary:** 139 KB · **source:** 273 non-blank lines of C99 + 2 stb headers

## Per-size timings

Encode-only / verify are the binary's own measurements (no PNG I/O).
Wall and peak RSS are for the whole process, PNG decode and encode included.

| Image | MP | protect encode-only ms | protect wall s | protect peak RSS MB | verify ms | verify wall s | verify peak RSS MB |
|---|---|---|---|---|---|---|---|
| 978×678 | 0.7 | 12.3 | 0.160 | 12.1 | 11.3 | 0.030 | 6.4 |
| 1024×768 | 0.8 | 14.6 | 0.190 | 14.0 | 13.55 | 0.040 | 7.5 |
| 2048×1536 | 3.1 | 63.15 | 0.730 | 37.2 | 57.7 | 0.160 | 27.7 |
| 4096×3072 | 12.6 | 251.5 | 2.910 | 139.3 | 230.75 | 0.635 | 108.3 |

Peak RSS includes the decoded image and the PNG writer's buffers, so it grows with pixel count.

## Same-machine comparison — 978×678

Embed and verify are the core operations only (no file I/O, no process start-up).
PBC C and PBC Python were measured back to back on the same image in this run;
TrustMark "Q" (Adobe; PyTorch 2.2.2, 1 thread) was measured on this same laptop
on 13 Sep 2026 and is reused here, not re-run.

| | Embed ms | Verify ms | Peak RSS MB | Model file MB | Code / binary |
|---|---|---|---|---|---|
| TrustMark Q (PyTorch) | 494 | 168 | 709 | 62 | PyTorch runtime + 62 MB weights |
| PBC Python (vectorized NumPy) | 26.8 | 45.7 | 38.5 | 0 | 2645 lines of Python, NumPy + Pillow |
| PBC C (this port) | 12.05 | 11.5 | 11.4 | 0 | 139 KB static binary, 273 lines of C99 |

PBC Python peak RSS is for a minimal encode+verify script (NumPy and Pillow imported);
the C figure is the whole process including PNG decode and encode.
TrustMark detects whether a watermark is present; PBC reports which tiles changed.
