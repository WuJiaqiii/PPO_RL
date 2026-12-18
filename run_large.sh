#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-train}
if (( $# )); then shift; fi
device=${DEVICE:-cuda}
train=${TRAIN_DIR:-runs/b12}
case "$mode" in
train)
  args=()
  if [[ -f "$train/manifest.json" ]]; then args+=(--resume); fi
  python -u -m follow.train --config configs/training/large_scale.yaml --device "$device" --out "$train" "${args[@]}" "$@"
  ;;
eval|long|stress)
  preset=$mode
  if [[ "$mode" == eval ]]; then preset=large_scale; fi
  out=${OUT:-runs/b12_$mode}
  args=()
  if [[ -f "$out/manifest.json" ]]; then args+=(--resume); fi
  weights=()
  for seed in ${SEEDS:-901 902 903}; do
    file="$train/seed_${seed}/${LEVEL:-C16}/passed.pt"
    [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 1; }
    weights+=("$file")
  done
  python -u -m follow.survey --config "configs/evaluation/$preset.yaml" --weights "${weights[@]}" --device "$device" --out "$out" "${args[@]}" "$@"
  ;;
*) echo 'Use train, eval, long or stress' >&2; exit 1 ;;
esac
