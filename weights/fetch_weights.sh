#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Downloads the six INT8 model files (CC BY-NC-SA 4.0, see LICENSE.md) from the GitHub Release into this folder and
# checks each against the SHA-256 in MANIFEST.json. The files are not in the git history.
#
#   weights/fetch_weights.sh             # release v0.1.0
#   HDFYER_RELEASE=v0.1.0 weights/fetch_weights.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tag="${HDFYER_RELEASE:-v0.1.0}"
base="https://github.com/Sidrawat11/hdfyer/releases/download/$tag"
cd "$here"
for f in $(python3 -c 'import json; print(" ".join(x["file"] for x in json.load(open("MANIFEST.json"))["files"]))'); do
  if [ ! -f "$f" ]; then curl -fL --retry 3 -o "$f.part" "$base/$f" && mv "$f.part" "$f"; fi
done
python3 - <<'PY'
import hashlib, json
m = json.load(open("MANIFEST.json"))
bad = [f["file"] for f in m["files"] if hashlib.sha256(open(f["file"], "rb").read()).hexdigest() != f["sha256"]]
if bad:
    raise SystemExit(f"checksum mismatch (delete and fetch again): {bad}")
print(f"{len(m['files'])} model files verified against MANIFEST.json")
PY
