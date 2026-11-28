#!/usr/bin/env bash
# Build CSI300 daily Alpha158 feature panel + window dataset on shared disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/packages/model-bench/src:${PYTHONPATH:-}"

CONFIG="${1:-packages/model-bench/configs/data/daily_csi300.yaml}"

echo "Using config: ${CONFIG}"
echo "Qlib instruments: <data.provider_uri>/instruments/csi300.txt"

python3 -m model_bench.data.dataset --config "${CONFIG}"

echo "Done. Outputs follow data.market=csi300 paths from config."
