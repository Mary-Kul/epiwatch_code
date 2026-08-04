#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:/workspace/epiwatch_code
cd /workspace/epiwatch_code

echo "Starting parallel Group A (scale 0.001, 0.01)..."

CONFIGS=(
  "configs/exp8_scale_0p001.json"
  "configs/exp8_scale_0p01.json"
)

for CONFIG in "${CONFIGS[@]}"; do
  echo "---------------------------------------------------"
  echo "Training Group A with config: $CONFIG"
  python3 -m src.gnn.multirel_chromosome_experiment --config "$CONFIG" --mode train --no-resume
  echo "Finished Group A training for $CONFIG"
done
