#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${OUT:-runs/b11}"
device="${DEVICE:-cuda}"
args=()
if [[ -f "$out/manifest.json" ]]; then args+=(--resume); fi
python -u -m follow.train --config configs/training/curriculum.yaml --device "$device" --out "$out" "${args[@]}" "$@"
