#!/bin/bash
set -e

# Configuration
PROJECT_ROOT="/workspace/epiwatch_code"
ARTIFACTS_ROOT="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG_DIR="${ARTIFACTS_ROOT}/experiments/_logs"
mkdir -p "${LOG_DIR}"

export PYTHONPATH="${PYTHONPATH}:${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MASTER_LOG="${LOG_DIR}/master_pipeline_${TIMESTAMP}.log"

echo "Master pipeline PID: $$" > "${MASTER_LOG}"
echo "Start time: $(date)" >> "${MASTER_LOG}"

# 1. Launch GO Build (CPU, parallel)
echo "Launching GO Build in background..." >> "${MASTER_LOG}"
python3 -m src.gnn.build_go_experts \
  --artifacts-dir "${ARTIFACTS_ROOT}" \
  --min-genes 50 --max-genes 500 --min-cpgs 30 --max-cpgs 700 > "${LOG_DIR}/go_build.log" 2>&1 &
GO_PID=$!

# 2. Run Edge Ablation (Sequential)
MODES=("functional_only" "functional_chromosome" "functional_gene" "gene_chromosome")

for MODE in "${MODES[@]}"; do
    CONF="configs/gnn_flat_edge_${MODE}_batch32.json"
    EXP_NAME="gnn_age_flat_edge_${MODE}_batch32"
    EXP_DIR="${ARTIFACTS_ROOT}/experiments/${EXP_NAME}"
    
    echo "Starting edge experiment: ${MODE}" >> "${MASTER_LOG}"
    
    # Train
    python3 -m src.gnn.train --config "${CONF}" --no-resume > "${LOG_DIR}/${EXP_NAME}.train.log" 2>&1 || { echo "Edge train ${MODE} failed" >> "${MASTER_LOG}"; exit 1; }
    
    # Evaluate
    python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --pooling-mode flat > "${LOG_DIR}/${EXP_NAME}.eval.log" 2>&1
    
    # Benchmark Evaluate
    python3 -m src.gnn.evaluate \
        --config "${CONF}" \
        --checkpoint-path "${EXP_DIR}/models/gnn_age_flat.pt" \
        --experiment-dir "${EXP_DIR}/benchmark_eval" \
        --split-json "/workspace/data/computage_bench/gnn_benchmark_split.json" \
        --pooling-mode flat \
        --batch-size 16 > "${LOG_DIR}/${EXP_NAME}.benchmark_eval.log" 2>&1
done

# 3. Select Winner
echo "Selecting winner..." >> "${MASTER_LOG}"
WINNER=$(python3 -c "
import json
from pathlib import Path
best_mse = float('inf')
winner = 'all' # fallback
for mode in ['functional_only', 'functional_chromosome', 'functional_gene', 'gene_chromosome']:
    path = Path('${ARTIFACTS_ROOT}/experiments/gnn_age_flat_edge_' + mode + '_batch32/metrics/gnn_age.json')
    if path.exists():
        mse = json.load(open(path))['mse']
        if mse < best_mse:
            best_mse = mse
            winner = mode
print(winner)
")
echo "Winner mode: ${WINNER}" >> "${MASTER_LOG}"

# 4. Wait for GO Build
echo "Waiting for GO Build (PID ${GO_PID})..." >> "${MASTER_LOG}"
wait ${GO_PID} || { echo "GO Build failed" >> "${MASTER_LOG}"; exit 1; }

# 5. Run GO-gated full train on winner graph
echo "Launching GO-gated training on ${WINNER} graph..." >> "${MASTER_LOG}"
GO_EXP_NAME="gnn_age_go_expert_gated_on_${WINNER}"
GO_EXP_DIR="${ARTIFACTS_ROOT}/experiments/${GO_EXP_NAME}"

# We use the config of the winner but change pooling_mode and experiment_name
WINNER_CONF="configs/gnn_flat_edge_${WINNER}_batch32.json"
GO_CONF="${ARTIFACTS_ROOT}/experiments/go_expert_config.json"

python3 -c "
import json
with open('${WINNER_CONF}') as f:
    conf = json.load(f)
conf['pooling_mode'] = 'go_expert'
conf['experiment_name'] = '${GO_EXP_NAME}'
# Potentially adjust LR or batch if needed, but keeping winner's for now
with open('${GO_CONF}', 'w') as f:
    json.dump(conf, f, indent=2)
"

# Launch GO train
python3 -m src.gnn.train --config "${GO_CONF}" --no-resume > "${LOG_DIR}/${GO_EXP_NAME}.train.log" 2>&1 || { echo "GO train failed" >> "${MASTER_LOG}"; exit 1; }

# Evaluate GO
python3 -m src.gnn.evaluate --config "${GO_CONF}" --experiment-dir "${GO_EXP_DIR}" --pooling-mode go_expert > "${LOG_DIR}/${GO_EXP_NAME}.eval.log" 2>&1

    # Benchmark Evaluate GO
    python3 -m src.gnn.evaluate \
        --config "${GO_CONF}" \
        --checkpoint-path "${GO_EXP_DIR}/models/gnn_age_go_expert.pt" \
        --experiment-dir "${GO_EXP_DIR}/benchmark_eval" \
        --split-json "/workspace/data/computage_bench/gnn_benchmark_split.json" \
        --pooling-mode go_expert \
        --batch-size 16 > "${LOG_DIR}/${GO_EXP_NAME}.benchmark_eval.log" 2>&1

echo "Pipeline completed at $(date)" >> "${MASTER_LOG}"
