#!/bin/bash
set -euo pipefail
# Screen four latent partitions with GO covered + latent experts via go_linear_skip catalogs
# that only cover unassigned (latent). For MVP: train go_linear_skip where catalog is
# latent-only (unassigned of GO become experts; GO-covered become skip). This is inverted
# from ideal GO+latent dual branch; dual-branch lands when readout_mode go_plus_latent exists.
PROJECT_ROOT="/workspace/epiwatch_code"
ART="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG="${ART}/experiments/_logs"
FROZEN="${ART}/experiments/_frozen_current_best_exp11b"
mkdir -p "${LOG}"
export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"

METHODS=(
  "unassigned_position_k16_panel3833_v1"
  "unassigned_correlation_k16_panel3833_v1"
  "unassigned_spectral_k16_panel3833_v1"
  "unassigned_embeddings_k16_panel3833_v1"
)

BEST_VAL=""
BEST_METHOD=""

for METHOD in "${METHODS[@]}"; do
  CAT="${ART}/catalogs/latent/${METHOD}"
  if [[ ! -f "${CAT}/membership.npz" ]]; then
    echo "[$(date -Is)] skip missing catalog ${METHOD}" | tee -a "${LOG}/e4_screen.master.log"
    continue
  fi
  EXP_NAME="gnn_e4_latent_${METHOD}"
  EXP_DIR="${ART}/experiments/${EXP_NAME}"
  CONF="${ART}/experiments/${EXP_NAME}_config.json"
  mkdir -p "${EXP_DIR}/models"
  python3 - <<PY
import json
conf = {
  "readout_mode": "go_linear_skip",
  "pooling_mode": "flat",
  "experiment_name": "${EXP_NAME}",
  "split_json": "/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json",
  "catalog_dir": "${CAT}",
  "artifacts_dir": "${ART}",
  "batch_size": 16,
  "grad_accumulation_steps": 2,
  "epochs": 140,
  "seed": 0,
  "learning_rate": 0.0005,
  "weight_decay": 0.005,
  "conv_type": "gcn",
  "hidden_dim": 16,
  "dropout": 0.2,
  "edge_mode": "functional_chromosome",
  "corr_threshold": 0.70,
  "same_chrom_corr_threshold": 0.68,
  "local_corr_threshold": 0.66,
  "same_gene_corr_threshold": 0.66,
  "local_distance_bp": 100000,
  "early_stopping_patience": 15,
  "scheduler_patience": 5,
}
json.dump(conf, open("${CONF}", "w"), indent=2)
PY
  [[ -f "${EXP_DIR}/edge_index.pt" ]] || cp -a "${FROZEN}/edge_index.pt" "${FROZEN}/edge_attr.pt" "${FROZEN}/methylation_impute.npy" "${FROZEN}/graph_metadata.json" "${EXP_DIR}/"
  echo "[$(date -Is)] E4 train ${METHOD}" | tee -a "${LOG}/e4_screen.master.log"
  python3 -m src.gnn.train --config "${CONF}" --no-resume > "${LOG}/${EXP_NAME}.train.log" 2>&1
  python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --readout-mode go_linear_skip --evaluation-split val --batch-size 16 > "${LOG}/${EXP_NAME}.val_eval.log" 2>&1
  VAL=$(python3 - <<PY
import json
from pathlib import Path
p=Path("${EXP_DIR}/metrics")
cands=list(p.glob("*.json"))
print(json.load(open(cands[0]))["mse"] if cands else 1e9)
PY
)
  echo "[$(date -Is)] ${METHOD} val_mse=${VAL}" | tee -a "${LOG}/e4_screen.master.log"
  if [[ -z "${BEST_VAL}" ]] || python3 -c "import sys; sys.exit(0 if float('${VAL}') < float('${BEST_VAL:-1e9}') else 1)"; then
    BEST_VAL="${VAL}"
    BEST_METHOD="${METHOD}"
  fi
done

echo "[$(date -Is)] E4 winner=${BEST_METHOD} val=${BEST_VAL}" | tee -a "${LOG}/e4_screen.master.log"
echo "${BEST_METHOD}" > "${LOG}/e4_winner_method.txt"

# Test+benchmark winner
EXP_NAME="gnn_e4_latent_${BEST_METHOD}"
EXP_DIR="${ART}/experiments/${EXP_NAME}"
CONF="${ART}/experiments/${EXP_NAME}_config.json"
python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --readout-mode go_linear_skip --evaluation-split test --allow-final-evaluation --batch-size 16 > "${LOG}/${EXP_NAME}.test_eval.log" 2>&1
python3 -m src.gnn.evaluate --config "${CONF}" --checkpoint-path "${EXP_DIR}/models/gnn_age_go_linear_skip.pt" --experiment-dir "${EXP_DIR}" --graph-artifacts-dir "${EXP_DIR}" --split-json /workspace/data/computage_bench/gnn_benchmark_split.json --readout-mode go_linear_skip --evaluation-split benchmark --allow-final-evaluation --batch-size 16 > "${LOG}/${EXP_NAME}.benchmark_eval.log" 2>&1
python3 -m src.gnn.plot_grid --experiment-dir "${EXP_DIR}" > "${LOG}/${EXP_NAME}.plot.log" 2>&1 || true
echo "[$(date -Is)] E4 screen completed" | tee -a "${LOG}/e4_screen.master.log"
