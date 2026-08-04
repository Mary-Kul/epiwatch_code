#!/usr/bin/env bash
# Runs variants of chromosome-token attention experiment to force training.
set -u
cd /workspace/epiwatch_code

CONFIG=configs/gnn_train_computage_train.json
K=8
BATCH_SIZE=${BATCH_SIZE:-8}
EXP_ROOT=artifacts/gnn_computage_train/panel3833/experiments
LOGDIR="$EXP_ROOT/_logs"
mkdir -p "$LOGDIR"

run () {
  local name="$1" comb="$2" variant="$3"
  local dir="$EXP_ROOT/$name"
  echo "=== [$(date '+%F %T')] START $name (chromosome / $comb / $variant) ==="
  python -m src.gnn.train --config "$CONFIG" \
    --pooling-mode chromosome --group-combiner "$comb" --group-head-dim "$K" \
    --attention-variant "$variant" \
    --batch-size "$BATCH_SIZE" --experiment-name "$name" > "$LOGDIR/$name.train.log" 2>&1
  local train_rc=$?
  if [ $train_rc -ne 0 ]; then
    echo "=== [$(date '+%F %T')] TRAIN FAILED $name (rc=$train_rc); see $LOGDIR/$name.train.log ==="
    return $train_rc
  fi
  python -m src.gnn.evaluate --config "$CONFIG" --experiment-dir "$dir" > "$LOGDIR/$name.eval.log" 2>&1
  echo "=== [$(date '+%F %T')] DONE  $name -> $(tr -d '\n ' < "$dir"/metrics/*.json 2>/dev/null) ==="
}

run gnn_age_exp9a_scheduled_annealing token_attention scheduled
run gnn_age_exp9b_auxiliary_loss token_attention auxiliary
run gnn_age_exp9c_path_dropout token_attention path_dropout

echo "=== [$(date '+%F %T')] ALL DONE ==="
