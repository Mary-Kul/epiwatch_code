#!/usr/bin/env bash
# Runs the 6 grouped-head experiments (chromosome/gene x additive/attention/transformer)
# sequentially: train then evaluate on the 1484-sample test split.
set -u
cd /workspace/epiwatch_code

CONFIG=configs/gnn_train_computage_train.json
K=8
EXP_ROOT=artifacts/gnn_computage_train/panel3833/experiments
LOGDIR="$EXP_ROOT/_logs"
mkdir -p "$LOGDIR"

run () {
  local name="$1" mode="$2" comb="$3"; shift 3
  local dir="$EXP_ROOT/$name"
  echo "=== [$(date '+%F %T')] START $name ($mode / $comb) ==="
  python -m src.gnn.train --config "$CONFIG" \
    --pooling-mode "$mode" --group-combiner "$comb" --group-head-dim "$K" "$@" \
    --experiment-name "$name" > "$LOGDIR/$name.train.log" 2>&1
  local train_rc=$?
  if [ $train_rc -ne 0 ]; then
    echo "=== [$(date '+%F %T')] TRAIN FAILED $name (rc=$train_rc); see $LOGDIR/$name.train.log ==="
    return
  fi
  python -m src.gnn.evaluate --config "$CONFIG" --experiment-dir "$dir" > "$LOGDIR/$name.eval.log" 2>&1
  echo "=== [$(date '+%F %T')] DONE  $name -> $(cat "$dir"/metrics/*.json 2>/dev/null | tr -d '\n ') ==="
}

run gnn_age_exp1_chromosome_additive    chromosome additive
run gnn_age_exp2_chromosome_attention   chromosome attention
run gnn_age_exp3_chromosome_transformer chromosome transformer
run gnn_age_exp4_gene_additive          gene_hub   additive    --gene-hub-min-cpgs 2
run gnn_age_exp5_gene_attention         gene_hub   attention   --gene-hub-min-cpgs 2
run gnn_age_exp6_gene_transformer       gene_hub   transformer --gene-hub-min-cpgs 2

echo "=== [$(date '+%F %T')] ALL DONE ==="
