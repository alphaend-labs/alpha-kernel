#!/usr/bin/env bash
# Pull Alpha158 + labels from Qlib for a given market and save artifacts
# in the same layout as CSI500 (parquet / mapping / npz / report).
#
# Usage:
#   ./scripts/build_daily_from_qlib.sh csi300
#   ./scripts/build_daily_from_qlib.sh csi500
#   ./scripts/build_daily_from_qlib.sh csi300 packages/model-bench/configs/experiment/daily_alpha158_data_csi300.yaml
#
# Prerequisites:
#   - Qlib provider data: ${ALPHA_KERNEL_DATA_ROOT}/qlib_data/cn_data
#     (instruments/csi300.txt etc. ship with cn_data; no per-market qlib download)
#   - CH_PASSWORD (or legacy CLICKHOUSE_PASSWORD) when config uses reference filter (default base config)
#   - Or use packages/model-bench/configs/data/daily_<market>_qlib.yaml to skip ClickHouse
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/packages/model-bench/src:${PYTHONPATH:-}"

MARKET="${1:-csi300}"
CONFIG="${2:-packages/model-bench/configs/data/daily_${MARKET}.yaml}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  echo "Create packages/model-bench/configs/data/daily_${MARKET}.yaml or pass an experiment yaml." >&2
  exit 1
fi

DATA_ROOT="${ALPHA_KERNEL_DATA_ROOT:?set ALPHA_KERNEL_DATA_ROOT to the data root (qlib_data/, reports/ live under it)}"
QLIB_ROOT="${DATA_ROOT}/qlib_data/cn_data"
INST_FILE="${QLIB_ROOT}/instruments/${MARKET}.txt"
if [[ ! -d "$QLIB_ROOT" ]]; then
  echo "Missing Qlib provider data: $QLIB_ROOT" >&2
  exit 1
fi
if [[ ! -f "$INST_FILE" ]]; then
  echo "Missing instrument list: $INST_FILE" >&2
  exit 1
fi

NEEDS_REFERENCE="$(uv run python3 - <<PY
from model_bench.data.config import load_config
cfg = load_config("${CONFIG}")
flag_source = str(cfg.get("trading_filter", {}).get("flag_source", "qlib")).lower()
ref_enabled = bool(cfg.get("reference", {}).get("enabled", False))
print("yes" if flag_source == "reference" or ref_enabled else "no")
PY
)"

if [[ "$NEEDS_REFERENCE" == "yes" ]]; then
  [[ -f "${REPO_ROOT:-.}/.env" ]] && set -a && source "${REPO_ROOT:-.}/.env" && set +a
  export CH_PASSWORD="${CH_PASSWORD:-${CLICKHOUSE_PASSWORD:-}}"
  if [[ -z "${CH_PASSWORD:-}" ]]; then
    echo "ERROR: this config uses JoinQuant reference (trading_filter.flag_source=reference)." >&2
    echo "       export CH_PASSWORD='***' (or put CH_PASSWORD in .env) then re-run." >&2
    echo "       Or use qlib-only config: packages/model-bench/configs/data/daily_${MARKET}_qlib.yaml" >&2
    exit 1
  fi
  if ! uv run python3 -c "import clickhouse_connect" >/dev/null 2>&1; then
    echo "Installing clickhouse-connect (required for reference trading_filter)..."
    uv pip install clickhouse-connect
  fi
fi

LOG="${DATA_ROOT}/reports/build_${MARKET}_from_qlib.log"
mkdir -p "$(dirname "$LOG")"

echo "Market:        ${MARKET}"
echo "Config:        ${CONFIG}"
echo "Qlib data:     ${QLIB_ROOT}"
echo "Instruments:   ${INST_FILE}"
echo "Log:           ${LOG}"
echo
echo "Resolved outputs:"
uv run python3 - <<PY
from model_bench.data.config import load_config
cfg = load_config("${CONFIG}")
out = cfg.get("outputs", {})
for key in ["feature_panel_path", "feature_mapping_path", "dataset_path", "report_path"]:
    print(f"  {key}: {out.get(key, '(not set)')}")
PY
echo

uv run python3 -m model_bench.data.dataset --config "${CONFIG}" 2>&1 | tee "$LOG"

echo "Done. See log: ${LOG}"
