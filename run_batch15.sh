#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python -u -m follow.batch15 --device "${DEVICE:-cuda}" --source "${SOURCE:-runs/b14}" --out "${OUT:-runs/b15}" "$@"
