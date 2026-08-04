#!/usr/bin/env bash
# Re-runs chromosome attention/transformer (exp2/exp3) with the fixed combiner.
# Waits for the primary runner to finish first (single GPU), then removes the
# old broken checkpoints (incompatible with the new architecture) and retrains.
set -u
cd /workspace/epiwatch_code

EXP_ROOT=artifacts/gnn_computage_train/panel3833/experiments
TB_ROOT=artifacts/gnn_computage_train/panel3833/tensorboard
LOGDIR="$EXP_ROOT/_logs"
CONFIG=configs/gnn_train_computage_train.json
K=8
mkdir -p "$LOGDIR"

echo "[$(date '+%F %T')] waiting for primary runner to reach ALL DONE..."
while ! grep -q "ALL DONE" "$LOGDIR/runner.log" 2>/dev/null; do
  sleep 60
done
echo "[$(date '+%F %T')] primary runner finished; starting chromosome attention/transformer re-runs"

rerun () {
  local name="$1" comb="$2"
  local dir="$EXP_ROOT/$name"
  rm -rf "$dir" "$TB_ROOT/$name"
  echo "=== [$(date '+%F %T')] RERUN START $name (chromosome / $comb) ==="
  python -m src.gnn.train --config "$CONFIG" \
    --pooling-mode chromosome --group-combiner "$comb" --group-head-dim "$K" \
    --experiment-name "$name" > "$LOGDIR/$name.train.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "=== [$(date '+%F %T')] RERUN TRAIN FAILED $name ==="; return
  fi
  python -m src.gnn.evaluate --config "$CONFIG" --experiment-dir "$dir" > "$LOGDIR/$name.eval.log" 2>&1
  echo "=== [$(date '+%F %T')] RERUN DONE  $name -> $(cat "$dir"/metrics/*.json 2>/dev/null | tr -d '\n ') ==="
}

rerun gnn_age_exp2_chromosome_attention   attention
rerun gnn_age_exp3_chromosome_transformer transformer
echo "=== [$(date '+%F %T')] RERUN ALL DONE ==="
