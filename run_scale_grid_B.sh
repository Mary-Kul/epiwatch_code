#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:/workspace/epiwatch_code
cd /workspace/epiwatch_code

echo "Starting parallel Group B (scale 0.1, 1.0)..."

CONFIGS=(
  "configs/exp8_scale_0p1.json"
  "configs/exp8_scale_1p0.json"
)

for CONFIG in "${CONFIGS[@]}"; do
  echo "---------------------------------------------------"
  echo "Training Group B with config: $CONFIG"
  python3 -m src.gnn.multirel_chromosome_experiment --config "$CONFIG" --mode train --no-resume
  echo "Finished Group B training for $CONFIG"
done
