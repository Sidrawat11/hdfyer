#!/usr/bin/env bash
# Per-strip NPU latency on an Android device with a MediaTek Dimensity 9300 / 9300+ (MT6989), through the bench app.
#
#   bench/run_latency.sh                                   # the shipped model: Exp 23 INT8, AOT-compiled for MT6989
#   bench/run_latency.sh raw_qatfin_int8_aot raw_qatfin_int8_jit raw_qatfin_int8_cpu
#   RUNS=50 bench/run_latency.sh
#
# Needs: the bench APK built and installed (see bench/README.md), adb on PATH or ADB=/path/to/adb, one device
# connected (or ANDROID_SERIAL set). Input is random data, no pages: the strip shape alone sets the cost.
# Writes bench/results/<timestamp>/latency.jsonl (one JSON line per variant and shape) and prints a table.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
ADB="${ADB:-adb}"
pkg="com.hdfyer.npubench"
runs="${RUNS:-30}"
variants=( "$@" ); [ ${#variants[@]} -gt 0 ] || variants=( raw_qatfin_int8_aot )
out="$here/results/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"

dev() { "$ADB" shell "$@" | tr -d '\r'; }
[ "$("$ADB" get-state 2>/dev/null | tr -d '\r')" = "device" ] || { echo "no device in 'device' state (adb: $ADB)" >&2; exit 1; }
dev pm path "$pkg" >/dev/null || { echo "$pkg is not installed: build and install the bench app first" >&2; exit 1; }
for p in ro.product.model ro.soc.model ro.build.version.release; do echo "$p=$(dev getprop $p)"; done > "$out/device.txt"

for v in "${variants[@]}"; do
  echo "== $v ($runs timed runs per shape)"
  dev am force-stop "$pkg"; dev logcat -c
  dev am start -n "$pkg/.MainActivity" --es mode latency --es variant "$v" --es runs "$runs" >/dev/null
  t=0
  until dev logcat -d -s NpuBench:I | grep -q "done mode="; do
    sleep 3; t=$((t + 3)); [ $t -lt 900 ] || { echo "   timed out" >&2; break; }
  done
  dev run-as "$pkg" cat files/npubench/results.jsonl >> "$out/latency.jsonl" || true
  dev run-as "$pkg" rm -f files/npubench/results.jsonl
  dev am force-stop "$pkg"
  sleep 20      # let the SoC cool between variants
done
python3 "$here/parse_latency.py" "$out/latency.jsonl" | tee "$out/latency.md"
