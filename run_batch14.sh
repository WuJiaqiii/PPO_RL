#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OUT="${OUT:-runs/b14}"
case "${1:-train}" in
train)
  if (( $# )); then shift; fi
  python -u -m follow.batch14 --device "${DEVICE:-cuda}" --source "${SOURCE:-runs/b12}" --out "$OUT" "$@"
  ;;
near|pilot|wide|stress|long|compare)
  export ARMS="${ARMS:-R0 R1 R2 R3 R4 R5 R6 R7}"
  bash run_ablation.sh "$@"
  ;;
*) echo 'Use train, compare, near, pilot, wide, long or stress' >&2; exit 2 ;;
esac
