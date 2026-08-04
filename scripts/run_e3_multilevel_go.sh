#!/bin/bash
set -euo pipefail
PROJECT_ROOT="/workspace/epiwatch_code"
ART="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG="${ART}/experiments/_logs"
EXP_NAME="gnn_e3_multilevel_go_batch32"
EXP_DIR="${ART}/experiments/${EXP_NAME}"
FROZEN="${ART}/experiments/_frozen_current_best_exp11b"
CONF="${PROJECT_ROOT}/configs/gnn_e3_multilevel_go_batch32.json"
mkdir -p "${LOG}" "${EXP_DIR}/models"
export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"
[[ -f "${EXP_DIR}/edge_index.pt" ]] || {
  cp -a "${FROZEN}/edge_index.pt" "${FROZEN}/edge_attr.pt" "${FROZEN}/methylation_impute.npy" "${FROZEN}/graph_metadata.json" "${EXP_DIR}/"
}
echo "[$(date -Is)] Starting E3" | tee -a "${LOG}/${EXP_NAME}.master.log"
python3 -m src.gnn.train --config "${CONF}" --no-resume > "${LOG}/${EXP_NAME}.train.log" 2>&1
python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --readout-mode go_linear_skip --evaluation-split val --batch-size 16 > "${LOG}/${EXP_NAME}.val_eval.log" 2>&1
python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --readout-mode go_linear_skip --evaluation-split test --allow-final-evaluation --batch-size 16 > "${LOG}/${EXP_NAME}.test_eval.log" 2>&1
python3 -m src.gnn.evaluate --config "${CONF}" --checkpoint-path "${EXP_DIR}/models/gnn_age_go_linear_skip.pt" --experiment-dir "${EXP_DIR}" --graph-artifacts-dir "${EXP_DIR}" --split-json /workspace/data/computage_bench/gnn_benchmark_split.json --readout-mode go_linear_skip --evaluation-split benchmark --allow-final-evaluation --batch-size 16 > "${LOG}/${EXP_NAME}.benchmark_eval.log" 2>&1
python3 -m src.gnn.plot_grid --experiment-dir "${EXP_DIR}" > "${LOG}/${EXP_NAME}.plot.log" 2>&1 || true
echo "[$(date -Is)] E3 pipeline completed" | tee -a "${LOG}/${EXP_NAME}.master.log"
