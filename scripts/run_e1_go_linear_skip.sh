#!/bin/bash
set -euo pipefail

PROJECT_ROOT="/workspace/epiwatch_code"
ARTIFACTS_ROOT="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG_DIR="${ARTIFACTS_ROOT}/experiments/_logs"
EXP_NAME="gnn_e1_go_linear_skip_batch32"
EXP_DIR="${ARTIFACTS_ROOT}/experiments/${EXP_NAME}"
FROZEN_GRAPH="${ARTIFACTS_ROOT}/experiments/_frozen_current_best_exp11b"
CONF="${PROJECT_ROOT}/configs/gnn_e1_go_linear_skip_batch32.json"

mkdir -p "${LOG_DIR}" "${EXP_DIR}/models"
export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"

# Reuse Exp11b functional_chromosome graph for fair comparison (immutable copy)
if [[ ! -f "${EXP_DIR}/edge_index.pt" ]]; then
  cp -a "${FROZEN_GRAPH}/edge_index.pt" "${EXP_DIR}/"
  cp -a "${FROZEN_GRAPH}/edge_attr.pt" "${EXP_DIR}/"
  cp -a "${FROZEN_GRAPH}/methylation_impute.npy" "${EXP_DIR}/"
  cp -a "${FROZEN_GRAPH}/graph_metadata.json" "${EXP_DIR}/"
fi

echo "[$(date -Is)] Starting E1 train" | tee -a "${LOG_DIR}/${EXP_NAME}.master.log"
python3 -m src.gnn.train --config "${CONF}" --no-resume \
  > "${LOG_DIR}/${EXP_NAME}.train.log" 2>&1

echo "[$(date -Is)] E1 val eval" | tee -a "${LOG_DIR}/${EXP_NAME}.master.log"
python3 -m src.gnn.evaluate \
  --config "${CONF}" \
  --experiment-dir "${EXP_DIR}" \
  --readout-mode go_linear_skip \
  --evaluation-split val \
  --batch-size 16 \
  > "${LOG_DIR}/${EXP_NAME}.val_eval.log" 2>&1

echo "[$(date -Is)] E1 test eval (post-selection)" | tee -a "${LOG_DIR}/${EXP_NAME}.master.log"
python3 -m src.gnn.evaluate \
  --config "${CONF}" \
  --experiment-dir "${EXP_DIR}" \
  --readout-mode go_linear_skip \
  --evaluation-split test \
  --allow-final-evaluation \
  --batch-size 16 \
  > "${LOG_DIR}/${EXP_NAME}.test_eval.log" 2>&1

echo "[$(date -Is)] E1 benchmark eval" | tee -a "${LOG_DIR}/${EXP_NAME}.master.log"
python3 -m src.gnn.evaluate \
  --config "${CONF}" \
  --checkpoint-path "${EXP_DIR}/models/gnn_age_go_linear_skip.pt" \
  --experiment-dir "${EXP_DIR}" \
  --graph-artifacts-dir "${EXP_DIR}" \
  --split-json "/workspace/data/computage_bench/gnn_benchmark_split.json" \
  --readout-mode go_linear_skip \
  --evaluation-split benchmark \
  --allow-final-evaluation \
  --batch-size 16 \
  > "${LOG_DIR}/${EXP_NAME}.benchmark_eval.log" 2>&1

python3 -m src.gnn.plot_grid --experiment-dir "${EXP_DIR}" \
  > "${LOG_DIR}/${EXP_NAME}.plot.log" 2>&1 || true

echo "[$(date -Is)] E1 pipeline completed" | tee -a "${LOG_DIR}/${EXP_NAME}.master.log"
