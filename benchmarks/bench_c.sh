#!/bin/bash
# Benchmark the single-file C port (c/pbc) on this machine.
#
# For every image size: median over $RUNS runs of
#   - the binary's own encode-only / verify time (printed by the binary),
#   - whole-process wall time and peak RSS (/usr/bin/time -l; RSS is in BYTES
#     on macOS and is converted to MB here).
#
# Markdown goes to stdout; collect it with:
#     bash benchmarks/bench_c.sh | tee benchmarks/bench_c.md
#
# Numbers are only comparable within one machine and one session; never compare
# them with numbers measured elsewhere.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN="$ROOT/c/pbc"
RUNS=${RUNS:-20}
SIZES=${SIZES:-"978x678 1024x768 2048x1536 4096x3072"}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/bench_c.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

TS=1758000000
ORIG=pbc-reference-encoder

[ -x "$BIN" ] || make -s -C "$ROOT/c"

median() { sort -n | awk '{v[NR]=$1} END{if(NR==0){print "n/a"; exit} print (NR%2)?v[(NR+1)/2]:(v[NR/2]+v[NR/2+1])/2}'; }

# photo-like synthetic images (smooth + light grain): random noise would be a
# worst case for PNG I/O and would distort the whole-process numbers
synth() {
  python3 - "$1" "$2" "$3" <<'PY'
import sys
import numpy as np
from PIL import Image
path, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
y, x = np.mgrid[0:h, 0:w]
rng = np.random.default_rng(20260916)
base = (np.stack([128 + 100 * np.sin(x / 140.0),
                  128 + 100 * np.sin((x + y) / 190.0),
                  128 + 100 * np.sin(y / 110.0)], axis=-1)
        + rng.normal(0, 6, (h, w, 3)))
Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(path)
PY
}

cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -p)
cores=$(sysctl -n hw.physicalcpu 2>/dev/null || echo "?")
os=$(sw_vers -productName 2>/dev/null) && os="$os $(sw_vers -productVersion)" || os=$(uname -sr)
ccver=$(cc --version | head -1)
binbytes=$(stat -f%z "$BIN" 2>/dev/null || stat -c%s "$BIN")
csloc=$(grep -cve '^\s*$' "$ROOT/c/pbc.c")

echo "# PBC C port — benchmarks"
echo
echo "Measured $(date '+%Y-%m-%d %H:%M %Z') on this machine, single session, median of $RUNS runs."
echo "All rows below come from the same CPU; do not compare them with numbers from another machine."
echo
echo "- **CPU:** $cpu ($cores physical cores, single-threaded code)"
echo "- **OS:** $os"
echo "- **Compiler:** $ccver — \`cc -O2 pbc.c -o pbc -lm\`"
echo "- **Binary:** $(awk -v b="$binbytes" 'BEGIN{printf "%.0f KB", b/1024}') · **source:** $csloc non-blank lines of C99 + 2 stb headers"
echo
echo "## Per-size timings"
echo
echo "Encode-only / verify are the binary's own measurements (no PNG I/O)."
echo "Wall and peak RSS are for the whole process, PNG decode and encode included."
echo
echo "| Image | MP | protect encode-only ms | protect wall s | protect peak RSS MB | verify ms | verify wall s | verify peak RSS MB |"
echo "|---|---|---|---|---|---|---|---|"

for size in $SIZES; do
  w=${size%x*}; h=${size#*x}
  mp=$(awk -v w="$w" -v h="$h" 'BEGIN{printf "%.1f", w*h/1e6}')
  src="$WORK/$size.png"; out="$WORK/${size}_p.png"
  synth "$src" "$w" "$h"

  : > "$WORK/enc"; : > "$WORK/encwall"; : > "$WORK/encrss"
  : > "$WORK/ver"; : > "$WORK/verwall"; : > "$WORK/verrss"

  "$BIN" protect "$src" "$out" "$ORIG" "$TS" >/dev/null 2>&1        # warm-up
  "$BIN" verify  "$out" >/dev/null 2>&1

  for _ in $(seq "$RUNS"); do
    o=$( { /usr/bin/time -l "$BIN" protect "$src" "$out" "$ORIG" "$TS"; } 2>&1 )
    awk '/encode only/{print $4}'                 <<<"$o" >> "$WORK/enc"
    awk '/ real /{print $1}'                      <<<"$o" >> "$WORK/encwall"
    awk '/maximum resident set size/{print $1}'   <<<"$o" >> "$WORK/encrss"

    o=$( { /usr/bin/time -l "$BIN" verify "$out"; } 2>&1 )
    awk '/^verified in/{print $3}'                <<<"$o" >> "$WORK/ver"
    awk '/ real /{print $1}'                      <<<"$o" >> "$WORK/verwall"
    awk '/maximum resident set size/{print $1}'   <<<"$o" >> "$WORK/verrss"
  done

  fmt3() { awk '{printf "%.3f", $1}'; }
  enc=$(median < "$WORK/enc");  encw=$(median < "$WORK/encwall" | fmt3)
  encr=$(median < "$WORK/encrss" | awk '{printf "%.1f", $1/1048576}')
  ver=$(median < "$WORK/ver");  verw=$(median < "$WORK/verwall" | fmt3)
  verr=$(median < "$WORK/verrss" | awk '{printf "%.1f", $1/1048576}')
  echo "| ${w}×${h} | $mp | $enc | $encw | $encr | $ver | $verw | $verr |"
done
echo
echo "Peak RSS includes the decoded image and the PNG writer's buffers, so it grows with pixel count."

# ---------------------------------------------------------------------------
# Same-machine comparison on the 978×678 bench image.
# PBC C and PBC Python are measured right here, back to back, on that image.
# TrustMark was measured on this same laptop on 13 Sep 2026 (TrustMark "Q",
# Adobe; PyTorch 2.2.2, 1 thread) and is reused as recorded in
# examples/showtell_gui.py (RUN_COMPARE); it is NOT re-run here.
# ---------------------------------------------------------------------------
TM_EMBED_MS=494; TM_VERIFY_MS=168; TM_RSS_MB=709; TM_MODEL_MB=62

cmp_src="$WORK/cmp.png"; cmp_out="$WORK/cmp_p.png"
synth "$cmp_src" 978 678
: > "$WORK/cenc"; : > "$WORK/cver"; : > "$WORK/crss"
"$BIN" protect "$cmp_src" "$cmp_out" "$ORIG" "$TS" >/dev/null 2>&1
for _ in $(seq "$RUNS"); do
  o=$( { /usr/bin/time -l "$BIN" protect "$cmp_src" "$cmp_out" "$ORIG" "$TS"; } 2>&1 )
  awk '/encode only/{print $4}'                 <<<"$o" >> "$WORK/cenc"
  awk '/maximum resident set size/{print $1}'   <<<"$o" >> "$WORK/crss"
  o=$( { "$BIN" verify "$cmp_out"; } 2>&1 )
  awk '/^verified in/{print $3}'                <<<"$o" >> "$WORK/cver"
done
c_enc=$(median < "$WORK/cenc"); c_ver=$(median < "$WORK/cver")
c_rss=$(median < "$WORK/crss" | awk '{printf "%.1f", $1/1048576}')

py=$(python3 - "$cmp_src" "$RUNS" "$ROOT" <<'PY'
import resource, statistics, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[3])
from pbc.encoder import encode
from pbc.decoder import verify
runs = int(sys.argv[2])
img = np.array(Image.open(sys.argv[1]).convert("RGB"), dtype=np.uint8)
enc = encode(img, originator="pbc-reference-encoder", timestamp=1758000000)
def med(fn):
    fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)
e = med(lambda: encode(img, originator="pbc-reference-encoder", timestamp=1758000000))
v = med(lambda: verify(enc))
print(f"{e:.1f} {v:.1f} {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576:.1f}")
PY
)
py_enc=$(echo "$py" | awk '{print $1}')
py_ver=$(echo "$py" | awk '{print $2}')
py_rss=$(echo "$py" | awk '{print $3}')
py_sloc=$(find "$ROOT/pbc" -name '*.py' -exec grep -cve '^[[:space:]]*$' {} + | awk -F: '{s+=$2} END{print s}')

echo
echo "## Same-machine comparison — 978×678"
echo
echo "Embed and verify are the core operations only (no file I/O, no process start-up)."
echo "PBC C and PBC Python were measured back to back on the same image in this run;"
echo "TrustMark \"Q\" (Adobe; PyTorch 2.2.2, 1 thread) was measured on this same laptop"
echo "on 13 Sep 2026 and is reused here, not re-run."
echo
echo "| | Embed ms | Verify ms | Peak RSS MB | Model file MB | Code / binary |"
echo "|---|---|---|---|---|---|"
echo "| TrustMark Q (PyTorch) | $TM_EMBED_MS | $TM_VERIFY_MS | $TM_RSS_MB | $TM_MODEL_MB | PyTorch runtime + 62 MB weights |"
echo "| PBC Python (vectorized NumPy) | $py_enc | $py_ver | $py_rss | 0 | $py_sloc lines of Python, NumPy + Pillow |"
echo "| PBC C (this port) | $c_enc | $c_ver | $c_rss | 0 | $(awk -v b="$binbytes" 'BEGIN{printf "%.0f KB", b/1024}') static binary, $csloc lines of C99 |"
echo
echo "PBC Python peak RSS is for a minimal encode+verify script (NumPy and Pillow imported);"
echo "the C figure is the whole process including PNG decode and encode."
echo "TrustMark detects whether a watermark is present; PBC reports which tiles changed."
