#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f build/airlib.so || native/airlib.cpp -nt build/airlib.so ]]; then
    bash build_airlib.sh
fi
exec python -u batch23.py "$@"
