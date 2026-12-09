# ICASSP 2027 benchmarks (scale, sizes, offsets, random crops)

Scripts, image manifests, seeds and result summaries for the figures of the measurement section of the author response for ICASSP 2027 paper 12718 ("Blind Re-Anchoring of Tiled Fragile Watermarks"). Everything runs on the released code at commit `5659a15` (the commit this one sits on; it is not rewritten). Tag: `icassp2027-benches`.

Developed with the help of AI tools; all results were reproduced and verified by the authors.

**What this is not.** The images themselves are not published. The 713 images are 1024x768 crops derived from public photo corpora (folder names: `hdrplus`, `fivek_*`; presumably HDR+ burst photography and MIT-Adobe FiveK, licences not re-checked here); the script that produced the crops is not part of this commit. The manifest lists each file name and SHA-256 so that any regeneration can be checked byte for byte. The 92 images of the smaller benches were re-downloaded from public sets (COCO, Oxford Flowers, Oxford-IIIT Pets, by file-name prefix) and their SHA-256 do **not** match the manifest of the images submitted with the paper; these runs are therefore re-measurements, not replays of the submitted figures.

## Layout
- `scripts/` – `lib.py`, `sweep.py`, `analyze.py`, `timing.py`, `inventory.py` (713-image bench); `lib2.py`, `m7a.py`, `m7b.py` (sizes, offsets, random crops).
- `manifests/images_713.csv` – corpus sub-folder, file name, SHA-256, size; 745 rows, 32 flagged `duplicate_of` (byte-identical files), leaving 713 distinct images.
- `manifests/images_92_redownloaded.csv` – name, SHA-256, size of the 92 images used by `m7a.py` / `m7b.py`.
- `results/` – `summary_713.json`, per-crop `M1.csv`, `M2.csv`, `M2b.csv`, and `7a_*`, `7b_i_*`, `7b_ii_*` summaries. `SHA256SUMS` covers every file under `scripts/`, `manifests/` and `results/`.

## Environment
Python 3.11.2, numpy 2.4.6, Pillow 13.0.0; Intel Xeon E5-1650 v4 3.6 GHz, shared machine (load 2-6 during the runs, so timings are indicative). Single-threaded BLAS (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`), `python -B`. Scripts take paths from the command line or environment: `PBC_CODE` (repository root; default: the repository containing the scripts), `PBC_IMGDIR` (directory with the 92 images), `PBC_BENCH_HOME` (output root; default `benches/icassp2027`, output goes to `out/`), `PBC_CORPUS` (corpus root for `inventory.py`).

## Seeds
Every seed is the first four bytes of `sha256(string)`, big-endian, passed to `numpy.random.default_rng`. Strings: 713-image bench: file name (40-70 %), `M2extreme:<name>` (10-20 %), `M2b:<name>` (20-40 %); `icassp-limites-7a-selection` (choice of the 60 images) and `A:<name>` (their random crops); sizes `B-ii:<source>@<WxH>`; offsets use no random draw except the selection of images listed in `scripts/m7b.py`. **Seeds depend on the file name**, so files must keep the names given in the manifests.

## Reproducing each figure
| Figure in the response | Command | Where to read it |
|---|---|---|
| 713 images, 5,704 crops per range; 43,031 / 43,031 complete tiles at 40-70 % kept; 6,064 / 6,064 at 20-40 %; 39 / 39 at 10-20 %; 0 GREEN tiles at a wrong position | put the 713 distinct files (names as in `manifests/images_713.csv`) in a directory `IMG`; `mkdir -p benches/icassp2027/out`; for s in 0 1 2: `python -B benches/icassp2027/scripts/sweep.py IMG benches/icassp2027/out/raw_shard$s.jsonl $s 3`; then `python -B benches/icassp2027/scripts/analyze.py benches/icassp2027` | `out/summary.json` (published: `results/summary_713.json`): keys `M1` (40-70 %), `M2b` (20-40 %), `M2` (10-20 %): `gt`, `gt_recovered`, `green_outside_gt`. `tools/crop_sweep.py --dir IMG --crops 8` on the same directory gives the same totals for 40-70 %. |
| 95 % upper bound 6.5e-4 per crop, 5.2e-3 per image | none (arithmetic) | `1 - 0.025**(1/5704) = 6.47e-4`; `1 - 0.025**(1/713) = 5.16e-3`. Clopper-Pearson, zero events. Per crop: 5,704 trials. Per image: 713 trials, one per image (an image would count as one event if any of its crops produced a wrong-position GREEN); assumes images are independent. |
| 7,445 / 7,445 tiles, resized images of 33 sizes (28 with neither side a multiple of 128) | `PBC_IMGDIR=<92 images> python -B benches/icassp2027/scripts/m7b.py ii` | `out/7b_ii_summary.json` (published: `results/7b_ii_sizes_summary.json`); the 33 sizes are the list `SIZES` in `scripts/m7b.py` |
| 42,487 / 42,487 tiles, offsets 1 to s-1 pixels, 4 images | `... m7b.py i` | `results/7b_i_offsets_summary.json` |
| 4,492 / 4,492 tiles, random crops, 60 images | `... m7a.py` | `results/7a_random_crops_summary.json` |

"GREEN at a wrong position" is defined by tile position and chain index against the ground truth computed by `tools/crop_sweep.py:ground_truth`; pixel contents of a GREEN tile were not compared with the original.

## Not covered by this commit
The per-stage timing and the enumeration-baseline comparison quoted elsewhere in the response, the archived May 2026 output, and the measurements of failure cases (strips, single tile, sub-86 px widths, edge tiles) – `m7b.py` contains the families behind some of them, but they are not documented here.

## Changes from the scripts as run
Only paths were changed (absolute locations replaced by the arguments and environment variables above) and an output directory is created if missing. Check: `sweep.py` was re-run from this tree on 9 of the 713 images (216 crops) and every record equals the original except the timing field; `m7a.py`, `m7b.py ii` and `m7b.py i` were re-run from this tree; every per-crop record equals the original run's except the timing fields (3,840, 2,376 and 18,598 records), and the summaries are identical except mean and maximum time. A comment-only edit was made to the first line of `lib2.py` after those runs.
