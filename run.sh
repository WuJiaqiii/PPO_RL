#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s SOURCE_RUN OUTPUT [cuda|cuda:N|cpu]\n' "$0"
}

if [[ "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  usage >&2
  exit 2
fi

source_run=$1
out=$2
device=${3:-cuda}
python=${PYTHON:-python}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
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
