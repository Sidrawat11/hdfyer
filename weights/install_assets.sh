#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copies the INT8 model files into the engine's assets, for apps that bundle them (the bench app). Run
# fetch_weights.sh first. The JSON metadata the engine needs (int8_manifest.json, compile_report.json, models.json) is
# already committed in the assets folder. The demo app bundles no weights: it downloads them on first launch.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="$here/../engine/engine-npu/src/main/assets"
( cd "$here" && python3 - <<'PY'
import hashlib, json
m = json.load(open("MANIFEST.json"))
bad = [f["file"] for f in m["files"] if hashlib.sha256(open(f["file"], "rb").read()).hexdigest() != f["sha256"]]
if bad:
    raise SystemExit(f"checksum mismatch: {bad} (run fetch_weights.sh)")
print(f"{len(m['files'])} models verified against MANIFEST.json")
PY
)
cp "$here"/hdfyer-2x-s-qatfin-qr_384x*_v2raw_int8*.tflite "$dest/"
echo "assets in $dest:"; ls -1 "$dest"
