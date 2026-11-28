#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# The sweep configs write runs to ${data_root}/checkpoints; override with CHECKPOINT_ROOT.
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${ALPHA_KERNEL_DATA_ROOT:?set ALPHA_KERNEL_DATA_ROOT or CHECKPOINT_ROOT}/checkpoints}"

EVAL_ONLY_CONFIGS=(
  "packages/model-bench/configs/experiment/daily_alpha158_loss_mse_patchtst_1d.yaml"
  "packages/model-bench/configs/experiment/daily_alpha158_loss_mae_patchtst_1d.yaml"
  "packages/model-bench/configs/experiment/daily_alpha158_loss_huber_patchtst_1d.yaml"
)

TRAIN_AND_EVAL_CONFIGS=(
  "packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_patchtst_1d.yaml"
  "packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p1_patchtst_1d.yaml"
  "packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p01_patchtst_1d.yaml"
)

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/packages/model-bench/src${PYTHONPATH:+:${PYTHONPATH}}"

# Runs in the current environment (an activated venv, or `uv run`); set CONDA_ENV to
# activate a conda environment first.
if [[ -n "${CONDA_ENV:-}" ]]; then
  CONDA_BASE="$(conda info --base)"
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

echo "Repo root: ${REPO_ROOT}"
echo "Device override: cuda:7"
echo "Eval-only configs:"
for config in "${EVAL_ONLY_CONFIGS[@]}"; do
  echo "  - ${config}"
done
echo "Train+eval configs:"
for config in "${TRAIN_AND_EVAL_CONFIGS[@]}"; do
  echo "  - ${config}"
done

resolve_experiment_name() {
  local config="$1"
  python -c "from model_bench.core.config import resolve_config; cfg = resolve_config('${config}'); print(cfg['experiment']['name'])"
}

find_latest_trained_run() {
  local experiment_name="$1"
  local exp_dir="${CHECKPOINT_ROOT}/${experiment_name}"
  if [[ ! -d "${exp_dir}" ]]; then
    return 1
  fi

  find "${exp_dir}" -mindepth 1 -maxdepth 1 -type d | sort | while read -r run_dir; do
    if [[ -f "${run_dir}/manifests/train_stage_summary.json" ]]; then
      echo "${run_dir}"
    fi
  done | tail -n 1
}

run_eval_for_existing_train() {
  local config="$1"
  local experiment_name
  local train_run_dir

  experiment_name="$(resolve_experiment_name "${config}")"
  train_run_dir="$(find_latest_trained_run "${experiment_name}")"
  if [[ -z "${train_run_dir:-}" ]]; then
    echo "No completed training run found for ${experiment_name}" >&2
    return 1
  fi

  echo
  echo "=== Running eval for latest trained run of ${config} ==="
  echo "Using input run: ${train_run_dir}"
  python -m model_bench.cli \
    --config "${config}" \
    --stage eval \
    --set eval.enabled=true \
    --set eval.input_run_dir="${train_run_dir}" \
    --set runtime.device=cuda:7
}

run_train_and_eval() {
  local config="$1"
  local train_output
  local train_run_dir

  train_output="$(mktemp)"
  trap 'rm -f "${train_output}"' RETURN

  echo
  echo "=== Running train for ${config} ==="
  python -m model_bench.cli \
    --config "${config}" \
    --stage train \
    --set train.enabled=true \
    --set runtime.device=cuda:7 2>&1 | tee "${train_output}"

  train_run_dir="$(grep -F 'Run directory:' "${train_output}" | tail -n 1 | sed 's/^.*Run directory: //')"
  if [[ -z "${train_run_dir:-}" ]]; then
    echo "Unable to resolve train run directory for ${config}" >&2
    return 1
  fi

  if [[ ! -f "${train_run_dir}/manifests/train_stage_summary.json" ]]; then
    echo "Training did not complete successfully for ${config}" >&2
    echo "Train run directory: ${train_run_dir}" >&2
    return 1
  fi

  echo
  echo "=== Running eval for ${config} ==="
  echo "Using input run: ${train_run_dir}"
  python -m model_bench.cli \
    --config "${config}" \
    --stage eval \
    --set eval.enabled=true \
    --set eval.input_run_dir="${train_run_dir}" \
    --set runtime.device=cuda:7

  rm -f "${train_output}"
  trap - RETURN
}

for config in "${EVAL_ONLY_CONFIGS[@]}"; do
  run_eval_for_existing_train "${config}"
done

for config in "${TRAIN_AND_EVAL_CONFIGS[@]}"; do
  run_train_and_eval "${config}"
done

echo
echo "All loss sweep runs completed."
