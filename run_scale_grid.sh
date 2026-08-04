#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:/workspace/epiwatch_code
cd /workspace/epiwatch_code

echo "Starting sequential training of residual scale grid..."

CONFIGS=(
  "configs/exp8_scale_0p001.json"
  "configs/exp8_scale_0p01.json"
  "configs/exp8_scale_0p1.json"
  "configs/exp8_scale_1p0.json"
)

for CONFIG in "${CONFIGS[@]}"; do
  echo "---------------------------------------------------"
  echo "Training with config: $CONFIG"
  python3 -m src.gnn.multirel_chromosome_experiment --config "$CONFIG" --mode train --no-resume
  echo "Finished training for $CONFIG"
done

echo "Sequential training complete."
