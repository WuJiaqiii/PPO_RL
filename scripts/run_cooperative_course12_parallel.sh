#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  printf 'Usage: bash %s {fixed|learned|envelope} WORKERS [evaluation arguments]\n' "$0" >&2
  exit 2
fi
mode=$1
workers=$2
shift 2
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
  printf 'WORKERS must be a positive integer.\n' >&2
  exit 2
fi
case "$mode" in
  fixed)
    entry=scripts/run_cooperative_full_course_eval.py
    action=run
    ;;
  learned)
    entry=scripts/run_cooperative_full_course_residual.py
    action=evaluate
    ;;
  envelope)
    entry=scripts/run_cooperative_sim_envelope_ablation.py
    action=run
    ;;
  *)
    printf 'Choose fixed, learned or envelope.\n' >&2
    exit 2
    ;;
esac

pids=()
for ((shard=1; shard<=workers; shard++)); do
  "${PYTHON:-python}" -u "$entry" "$action" "$@" --shard "$shard/$workers" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  printf 'A shard failed. Rerun the same command to reuse completed rounds.\n' >&2
  exit "$status"
fi
"${PYTHON:-python}" -u "$entry" summarize "$@"

