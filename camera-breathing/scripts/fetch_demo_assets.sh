#!/usr/bin/env bash
# Downloads the MediaPipe files the live demo needs (the tasks-vision package and the pose
# model the experiments used) into DEST, checking their SHA-256, so that the demo is served
# without any third-party CDN. Used by .github/workflows/pages.yml at deploy time; the files
# are too large for git and are never committed (see .gitignore).
#
# Usage: bash scripts/fetch_demo_assets.sh demo/mediapipe
set -euo pipefail

DEST=${1:?usage: fetch_demo_assets.sh DEST}
VERSION=0.10.14
PACKAGE_SHA256=3122ba7a70d414ffbb3a1bd194c370594a1bf1c90e467c375a5b8bd25be2c004
MODEL_URL=https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
MODEL_SHA256=5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

(cd "$tmp" && npm pack --silent "@mediapipe/tasks-vision@$VERSION" > /dev/null)
echo "$PACKAGE_SHA256  $tmp/mediapipe-tasks-vision-$VERSION.tgz" | sha256sum --check --quiet
tar -xzf "$tmp/mediapipe-tasks-vision-$VERSION.tgz" -C "$tmp"

curl -fsSL --retry 3 -o "$tmp/pose_landmarker_full.task" "$MODEL_URL"
echo "$MODEL_SHA256  $tmp/pose_landmarker_full.task" | sha256sum --check --quiet

mkdir -p "$DEST/wasm"
cp "$tmp/package/vision_bundle.mjs" "$DEST/"
cp "$tmp"/package/wasm/* "$DEST/wasm/"
cp "$tmp/pose_landmarker_full.task" "$DEST/"
du -ah "$DEST"
