#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_cooperative_speed_suite.sh train SOURCE CHECKPOINT_DIR [cpu|cuda]
  bash scripts/run_cooperative_speed_suite.sh evaluate SOURCE CHECKPOINT_DIR RESULTS_DIR [WORKERS]
EOF
}

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if [[ $# -lt 3 ]]; then
  usage >&2
  exit 2
fi

mode=$1
source=$2
checkpoints=$3
[[ -f "$source" ]] || fail "Source checkpoint missing: $source"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
entry="$repo/scripts/run_cooperative_speed_transfer.py"

seeds=(71 171 271)
arms=(narrow_full joint_full narrow_residual joint_residual narrow_full_adapted joint_full_adapted)
cases=(anchor_175 interpolation_205 within_range_24 extrapolation_275 held_two_bends_205 held_wind_delay_205)

if [[ $mode == train ]]; then
  [[ $# -le 4 ]] || fail "Expected train SOURCE CHECKPOINT_DIR [cpu|cuda]"
  device=${4:-cpu}
  [[ $device == cpu || $device == cuda ]] || fail "Unknown fit device: $device"
  if [[ $device == cuda ]]; then
    python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot access CUDA"; print(torch.cuda.get_device_name(0))'
  fi
  mkdir -p -- "$(dirname -- "$checkpoints")"
  mkdir -- "$checkpoints"
  mkdir -- "$checkpoints/logs"
  for arm in "${arms[@]}"; do
    for seed in "${seeds[@]}"; do
      run="${arm}_${seed}"
      python -u "$entry" --source "$source" train --arm "$arm" --seed "$seed" \
        --fit-device "$device" --out "$checkpoints/$run" 2>&1 | tee "$checkpoints/logs/$run.log"
    done
  done
  exit 0
fi

[[ $mode == evaluate && $# -ge 4 && $# -le 5 ]] || fail "Expected evaluate SOURCE CHECKPOINT_DIR RESULTS_DIR [WORKERS]"
results=$4
workers=${5:-4}
[[ $workers =~ ^[1-9][0-9]*$ ]] || fail "WORKERS must be a positive integer"
for arm in "${arms[@]}"; do
  for seed in "${seeds[@]}"; do
    run="$checkpoints/${arm}_${seed}"
    [[ -f "$run/candidate.pt" && -f "$run/bc.pt" ]] || fail "Incomplete checkpoint directory: $run"
  done
done

mkdir -p -- "$(dirname -- "$results")"
mkdir -- "$results"
mkdir -- "$results/common" "$results/adapted" "$results/audit" "$results/logs"

running=0
pids=()
logs=()

wait_batch() {
  local index failed=0
  for ((index=0; index<running; index++)); do
    if ! wait "${pids[index]}"; then
      printf 'Evaluation failed. See %s\n' "${logs[index]}" >&2
      failed=1
    fi
  done
  running=0
  pids=()
  logs=()
  return "$failed"
}

start_case() {
  local suite=$1 case_id=$2 arm seed run log
  local -a args eval_arms weights
  args=(evaluate --case "$case_id" --out "$results/$suite/$case_id")
  weights=()
  case "$suite" in
    common)
      eval_arms=(narrow_full joint_full narrow_residual joint_residual)
      if [[ $case_id == extrapolation_275 || $case_id == held_wind_delay_205 ]]; then
        args+=(--compensated-pd)
      fi
      ;;
    adapted)
      eval_arms=(narrow_full_adapted joint_full_adapted joint_residual)
      args+=(--eval-seeds 323101 323102)
      if [[ $case_id == held_wind_delay_205 ]]; then
        args+=(--compensated-pd)
      fi
      ;;
    audit)
      if [[ $case_id == anchor_175 ]]; then
        eval_arms=()
        args+=(--frozen-scale-audit)
      else
        eval_arms=(joint_full_adapted joint_residual)
        args+=(--eval-seeds 323101 323102)
      fi
      ;;
  esac
  if [[ $suite != audit || $case_id != anchor_175 ]]; then
    for arm in "${eval_arms[@]}"; do
      for seed in "${seeds[@]}"; do
        run="$checkpoints/${arm}_${seed}"
        weights+=("$run/candidate.pt")
        if [[ $case_id == interpolation_205 || $case_id == extrapolation_275 ]]; then
          case "$suite:$arm" in
            common:joint_full|common:joint_residual|adapted:joint_full_adapted)
              weights+=("$run/bc.pt")
              ;;
          esac
        fi
      done
    done
    args+=(--checkpoints "${weights[@]}")
  fi
  log="$results/logs/${suite}_${case_id}.log"
  printf 'Evaluating %s/%s, log %s\n' "$suite" "$case_id" "$log"
  python -u "$entry" --source "$source" "${args[@]}" >"$log" 2>&1 &
  pids+=("$!")
  logs+=("$log")
  running=$((running + 1))
  if (( running == workers )); then
    wait_batch
  fi
}

for suite in common adapted; do
  for case_id in "${cases[@]}"; do
    start_case "$suite" "$case_id"
  done
done
for case_id in anchor_175 curve_24_fixed_radius curve_24_matched_load; do
  start_case audit "$case_id"
done
if (( running > 0 )); then
  wait_batch
fi
printf 'Completed suite in %s\n' "$results"
