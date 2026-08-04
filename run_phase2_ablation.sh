#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:/workspace/epiwatch_code
cd /workspace/epiwatch_code

echo "Starting Phase 2 Ablation Experiments in Parallel..."

# Create logs directory if not exists
mkdir -p logs

# Run Exp8a in background, outputting to logs/exp8a_functional_chromosome.log
echo "Launching Exp8a (functional_chromosome)..."
python3 -m src.gnn.multirel_chromosome_experiment --config configs/exp8a_functional_chromosome.json --mode train --no-resume > logs/exp8a_functional_chromosome.log 2>&1 &
PID_A=$!

# Run Exp8b in background, outputting to logs/exp8b_functional_only.log
echo "Launching Exp8b (functional_only)..."
python3 -m src.gnn.multirel_chromosome_experiment --config configs/exp8b_functional_only.json --mode train --no-resume > logs/exp8b_functional_only.log 2>&1 &
PID_B=$!

echo "Both experiments launched successfully!"
echo "Exp8a PID: $PID_A, Log: logs/exp8a_functional_chromosome.log"
echo "Exp8b PID: $PID_B, Log: logs/exp8b_functional_only.log"

# Wait for both processes to complete
wait $PID_A
EXIT_A=$?
wait $PID_B
EXIT_B=$?

echo "---------------------------------------------------"
if [ $EXIT_A -eq 0 ]; then
  echo "Exp8a completed successfully."
else
  echo "Exp8a failed with exit code $EXIT_A."
fi

if [ $EXIT_B -eq 0 ]; then
  echo "Exp8b completed successfully."
else
  echo "Exp8b failed with exit code $EXIT_B."
fi
echo "---------------------------------------------------"

if [ $EXIT_A -eq 0 ] && [ $EXIT_B -eq 0 ]; then
  echo "Phase 2 Ablation Experiments completed successfully!"
else
  echo "One or both experiments failed."
  exit 1
fi
