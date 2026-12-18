#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
device=${DEVICE:-cuda}
root=${OUT:-runs/b13}
case "${1:-train}" in
compare) python -m follow.compare "$root" ;;
train)
  if (( $# )); then shift; fi
  python -u -m follow.ablate --device "$device" --source "${SOURCE:-runs/b12}" --out "$root" "$@"
  ;;
near|wide|pilot|long|stress)
  mode=$1
  shift
  arms=${ARMS:-"frozen ppo low_lr anchor equilibrium rollback lag delta ema scale consistency a2c"}
  checkpoint=${CHECKPOINT:-last}
  [[ "$checkpoint" == last || "$checkpoint" == best ]] || exit 2
  for seed in ${SEEDS:-901 902 903}; do
    for arm in $arms; do
      weight="$root/seed_$seed/$arm/$checkpoint.pt"
      [[ -f "$weight" ]] || { echo "Missing $weight. Check ARMS, SEEDS and OUT." >&2; exit 1; }
      dest="$root/bench/$mode/seed_$seed/$arm/$checkpoint"
      args=(--device "$device" --weights "$weight" --out "$dest")
      if [[ -f "$dest/manifest.json" ]]; then args+=(--resume); fi
      if [[ $mode == near ]]; then
        python -u -m follow.evaluate --config configs/evaluation/T01_T08.yaml "${args[@]}" "$@"
      else
        preset=$mode
        if [[ $mode == wide ]]; then preset=large_scale; fi
        python -u -m follow.survey --config "configs/evaluation/$preset.yaml" "${args[@]}" "$@"
      fi
    done
  done
  ;;
*) echo 'Use train, near, wide, pilot, long or stress' >&2; exit 2 ;;
esac
