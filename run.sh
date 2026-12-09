#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s generalize SOURCE_RUN OUTPUT [cuda|cuda:N|cpu] [options]\n' "$0"
  printf '       %s reference-envelope {train|evaluate} [options]\n' "$0"
  printf '       %s followup --source-run DIR --prior DIR --out DIR [options]\n' "$0"
  printf '       %s visual-framing {train|evaluate|detections} [options]\n' "$0"
  printf '       %s joint-framing {flight|evaluate|replay} [options]\n' "$0"
  printf '       %s followup-status DIR [--watch]\n' "$0"
  printf '       %s SOURCE_RUN OUTPUT [cuda|cuda:N|cpu]\n' "$0"
  printf 'Generalization options: --smoke, --training-seeds 71 171 271, --experiment FILE\n'
}

if [[ "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
python=${PYTHON:-python}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ "${1:-}" == "joint-framing" ]]; then
  shift
  exec "$python" -u "$repo/scripts/run_joint_framing.py" "$@"
fi

if [[ "${1:-}" == "reference-envelope" ]]; then
  shift
  exec "$python" -u "$repo/scripts/run_reference_envelope.py" "$@"
fi

if [[ "${1:-}" == "visual-framing" ]]; then
  shift
  exec "$python" -u "$repo/scripts/run_visual_framing.py" "$@"
fi

if [[ "${1:-}" == "followup-status" ]]; then
  shift
  exec "$python" -u "$repo/scripts/course19_followup_reporting.py" "$@"
fi

if [[ "${1:-}" == "followup" ]]; then
  shift
  exec "$python" -u "$repo/scripts/run_course19_followup.py" "$@"
fi

if [[ "${1:-}" == "generalize" ]]; then
  shift
  if [[ "$#" -lt 2 ]]; then
    usage >&2
    exit 2
  fi
  source_run=$1
  out=$2
  shift 2
  device=cuda
  if [[ "$#" -gt 0 && "$1" != --* ]]; then
    device=$1
    shift
  fi
  exec "$python" -u "$repo/scripts/run_course19_generalization.py" "$@" \
    --device "$device" --run-dir "$source_run" --out "$out"
fi

if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  usage >&2
  exit 2
fi

source_run=$1
out=$2
device=${3:-cuda}
mkdir -p -- "$out"

for mode in trim fork panel; do
  log="$out/$mode.log"
  printf 'Starting %s. Log: %s\n' "$mode" "$log" >&2
  if "$python" -u "$repo/scripts/run_course19_diagnostics.py" "$mode" \
    --device "$device" --run-dir "$source_run" --out "$out/$mode" >> "$log" 2>&1; then
    continue
  else
    status=$?
    printf '%s failed with exit status %d. See %s\n' "$mode" "$status" "$log" >&2
    exit "$status"
  fi
done
