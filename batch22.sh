#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${BACKEND:-airlib}
profile=${PROFILE:-pilot}
case "$profile" in pilot|full) ;; *) echo 'PROFILE=pilot or full' >&2; exit 2;; esac
args=()
if [[ "$backend" == airlib && ${1:-} != pack ]]; then
  if [[ ! -f build/airlib.so || native/airlib.cpp -nt build/airlib.so ]]; then
    bash build_airlib.sh
  fi
fi
if [[ "$profile" == pilot ]]; then args+=(--pilot); fi
exec "${PYTHON:-python}" -u -m follow --batch22 --device cpu --backend "$backend" \
  --out "${OUT:-runs/b22/$backend}" "${args[@]}" "$@"
