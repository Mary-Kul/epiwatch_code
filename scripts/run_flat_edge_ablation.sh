#!/bin/bash
set -e

# Configuration
PROJECT_ROOT="/workspace/epiwatch_code"
ARTIFACTS_ROOT="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG_DIR="${ARTIFACTS_ROOT}/experiments/_logs"
mkdir -p "${LOG_DIR}"

export PYTHONPATH="${PYTHONPATH}:${PROJECT_ROOT}"
cd "${PROJECT_ROOT}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MASTER_LOG="${LOG_DIR}/master_edge_ablation_${TIMESTAMP}.log"

MODES=("functional_only" "functional_chromosome" "functional_gene" "gene_chromosome")

echo "Master script PID: $$" > "${MASTER_LOG}"
echo "Start time: $(date)" >> "${MASTER_LOG}"
echo "Git hash: $(git rev-parse HEAD 2>/dev/null || echo 'not a repo')" >> "${MASTER_LOG}"
git diff > "${LOG_DIR}/master_diff_${TIMESTAMP}.patch" 2>/dev/null || true

for MODE in "${MODES[@]}"; do
    CONF="configs/gnn_flat_edge_${MODE}_batch32.json"
    EXP_NAME="gnn_age_flat_edge_${MODE}_batch32"
    EXP_DIR="${ARTIFACTS_ROOT}/experiments/${EXP_NAME}"
    
    echo "----------------------------------------------------" >> "${MASTER_LOG}"
    echo "Starting experiment: ${MODE}" >> "${MASTER_LOG}"
    echo "Config: ${CONF}" >> "${MASTER_LOG}"
    echo "Start time: $(date)" >> "${MASTER_LOG}"
    
    # 1. Train
    echo "Running Train..." >> "${MASTER_LOG}"
    python3 -m src.gnn.train --config "${CONF}" --no-resume > "${LOG_DIR}/${EXP_NAME}.train.log" 2>&1
    
    # 2. Evaluate (Stratified Test)
    echo "Running Evaluate (Test)..." >> "${MASTER_LOG}"
    python3 -m src.gnn.evaluate --config "${CONF}" --experiment-dir "${EXP_DIR}" --pooling-mode flat > "${LOG_DIR}/${EXP_NAME}.eval.log" 2>&1
    
    # 3. Benchmark Evaluate
    echo "Running Benchmark Evaluate..." >> "${MASTER_LOG}"
    python3 -m src.gnn.evaluate \
        --config "${CONF}" \
        --checkpoint-path "${EXP_DIR}/models/gnn_age_flat.pt" \
        --experiment-dir "${EXP_DIR}/benchmark_eval" \
        --split-json "/workspace/data/computage_bench/gnn_benchmark_split.json" \
        --pooling-mode flat \
        --batch-size 32 > "${LOG_DIR}/${EXP_NAME}.benchmark_eval.log" 2>&1
    
    # 4. Plot Grid
    echo "Running Plot Grid..." >> "${MASTER_LOG}"
    python3 -m src.gnn.plot_grid --experiment-dir "${EXP_DIR}" >> "${MASTER_LOG}" 2>&1
    
    echo "Experiment ${MODE} completed at $(date)" >> "${MASTER_LOG}"
done

echo "All edge ablation experiments completed at $(date)" >> "${MASTER_LOG}"

# Create summary JSON (basic placeholder, can be refined)
echo "Generating summary..." >> "${MASTER_LOG}"
python3 -c "
import json
from pathlib import Path
results = {}
for mode in ['functional_only', 'functional_chromosome', 'functional_gene', 'gene_chromosome']:
    path = Path('${ARTIFACTS_ROOT}/experiments/gnn_age_flat_edge_' + mode + '_batch32/metrics/gnn_age.json')
    if path.exists():
        with open(path) as f:
            results[mode] = json.load(f)
with open('${ARTIFACTS_ROOT}/experiments/edge_ablation_results.json', 'w') as f:
    json.dump(results, f, indent=2)
" >> "${MASTER_LOG}" 2>&1

echo "Summary generated at ${ARTIFACTS_ROOT}/experiments/edge_ablation_results.json" >> "${MASTER_LOG}"
