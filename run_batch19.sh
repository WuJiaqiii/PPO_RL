#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python -u -m follow.batch19 --device "${DEVICE:-cuda}" --out "${OUT:-runs/b19}" "$@"
