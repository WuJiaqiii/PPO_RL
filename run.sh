#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
weights=()
for seed in 901 902 903; do
  if [[ -n "${LEVEL:-}" ]]; then
    model="${WEIGHT_DIR:-runs/b11}/seed_${seed}/$LEVEL/passed.pt"
  else
    model="${WEIGHT_DIR:-runs/b09}/clean_${seed}/stage4.pt"
  fi
  [[ -f "$model" ]] || { echo "Missing $model. Check LEVEL and WEIGHT_DIR." >&2; exit 1; }
  weights+=("$model")
done
out="${OUT:-runs/${LEVEL:-b10}_eval}"
if [[ -z "${LEVEL:-}" ]]; then out="${OUT:-runs/b10}"; fi
python -u -m follow.evaluate --config configs/evaluation/T01_T08.yaml --weights "${weights[@]}" --device "${DEVICE:-cuda}" --out "$out" "$@"
render=()
if [[ -n "${FPS:-}" ]]; then render+=(--fps "$FPS"); fi
if [[ -n "${VIDEO:-}" ]]; then render+=(--video "$VIDEO"); fi
python -u -m follow.render "$out" --config configs/evaluation/visualization.yaml "${render[@]}"
