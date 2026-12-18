#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
weights=()
for seed in 901 902 903; do
  model="${WEIGHT_DIR:-runs/b09}/clean_${seed}/stage4.pt"
  [[ -f "$model" ]] || { echo "Missing $model. See README.md for training or WEIGHT_DIR." >&2; exit 1; }
  weights+=("$model")
done
out="${OUT:-runs/b10}"
python -u -m follow.evaluate --weights "${weights[@]}" --device "${DEVICE:-cuda}" --out "$out" "$@"
python -u -m follow.render "$out" --fps "${FPS:-25}" --video "${VIDEO:-all}"
