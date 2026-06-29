# GNN Sanity Handoff

## Current Goal

We are debugging why GNN sanity training overfits in `flat` mode but does not overfit in `chromosome` mode.

Known behavior:

- `flat` sanity can train down to low MSE, previously around `2`.
- old `chromosome` mean-pooling sanity was stuck near `382` MSE, which is approximately mean-age prediction.
- The current work replaces old chromosome mean pooling with chromosome-specific heads while preserving a direct CpG-level methylation skip signal.

This file is intentionally focused only on the current sanity/chromosome debugging state.

## Files In Scope

- `src/gnn/model.py`
- `src/gnn/train.py`
- `configs/gnn_sanity_check.json`

Primary command under discussion:

```bash
python3 -m src.gnn.train \
  --config /workspace/epiwatch_code/configs/gnn_sanity_check.json \
  --pooling-mode chromosome \
  --experiment-name sanity_chromosome
```

## Current Model Design

`flat` path:

```text
methyl -> sequence gate + positional/sequence features -> GNN -> node_head -> CpG node score
raw methylation + CpG node score -> age_head over 3833 CpGs
```

The important property is the direct skip:

```text
graph_embeddings = node_score + raw_methyl
```

`chromosome` path has been changed to mimic this skip before chromosome splitting:

```text
methyl -> sequence gate + positional/sequence features -> GNN -> node_head -> CpG node score
raw methylation + CpG node score -> scalar feature per CpG
split CpG scalar features by chromosome
each chromosome head maps its CpGs to one scalar
final age_head maps 22 chromosome scalars to age
```

For `pooling_mode == "chromosome"`:

- each chromosome head receives only scalar CpG features, not `hidden_dim + 1` concatenated features;
- in sanity mode each chromosome head is intentionally simple:

```text
Linear(n_cpg_in_chromosome, 1)
```

- final sanity head is:

```text
Linear(22, 32) -> ReLU -> Linear(32, 1)
```

This replaced the previous failed design:

```text
concat(raw_methyl, GNN_hidden_32) -> chromosome head
```

That design was too different from the working `flat` path and introduced a large early bottleneck.

## Important Hypotheses

Main hypothesis:

`flat` overfits because raw methylation reaches the final age head as all 3833 CpG-level features. Old `chromosome` failed because it compressed each chromosome too aggressively, first via mean pooling and later through a difficult early per-chromosome bottleneck.

Current test:

Keep the same CpG-level skip as `flat`, then decompose by chromosome with one linear projection per chromosome. If this still fails to overfit, likely causes are:

- chromosome split/indexing bug;
- final 22-scalar bottleneck is still too restrictive for these 10 samples;
- optimizer/LR is not suitable;
- the current edited training script has drifted from the original stable code.

## Current Training Behavior / Caveats

For sanity runs, checkpoint loading is disabled:

```python
if checkpoint_path.exists() and not args.sanity_check:
    ...
```

So sanity starts from scratch even if a checkpoint exists.

The scheduler is skipped in sanity:

```python
if not args.sanity_check:
    scheduler.step(val_loss)
```

Weight decay is forced to `0.0` for sanity, but learning rate should come from the config. The user explicitly requested not to hard-code LR in train code.

Current intended sanity config values:

```json
"batch_size": 1,
"learning_rate": 0.001,
"weight_decay": 0,
"conv_type": "gcn",
"sanity_check": true
```

Do not increase batch size casually. `batch_size=10` caused CUDA OOM with GCN graph expansion.

## Known Code Smells To Check

1. `src/gnn/train.py` was partially rewritten during debugging and may have diverged from the earlier stable version. Verify it before serious training.

2. `load_chromosome_groups()` currently reads the Illumina CSV with `skiprows=7`. This was needed because the file has metadata rows before `[Assay]`.

3. `load_chromosome_groups()` sorts chromosome names lexicographically:

```python
sorted(..., key=lambda x: str(x))
```

This gives order like `1, 10, 11, ..., 2, 20, ...`. This is probably not fatal if `group_ids` and `group_names` agree, but it is confusing. Consider numeric chromosome ordering later.

4. `MethylationGraphDataset.__getitem__()` still prints debug lines for first two samples:

```python
if idx < 2:
    print(...)
```

These are noisy and should be removed once the current debugging phase ends.

## Suggested Next Steps

Do not immediately run long training. First inspect the model and run small deterministic checks.

1. Check syntax/lints:

```bash
cd /workspace/epiwatch_code
python3 -m py_compile src/gnn/model.py src/gnn/train.py
```

2. Verify chromosome grouping:

- `group_ids.numel()` must equal `3833`;
- there must be `22` groups;
- no group should be empty;
- total CpG count across chromosome heads should equal `3833`.

3. Forward-pass check on one batch:

- create model with `pooling_mode=chromosome`;
- confirm output shape is `[batch_size]`;
- confirm chromosome scores would be shape `[batch_size, 22]`;
- confirm no NaNs.

4. Compare trainability with GNN disabled or neutralized:

The current sanity question is whether chromosome decomposition can overfit. A good diagnostic is to temporarily bypass GNN contribution and use only:

```text
graph_embeddings = raw_methyl
```

If chromosome heads overfit raw methylation, then GNN path/optimization is the issue. If not, then the 22-scalar chromosome bottleneck is still too restrictive or indexed wrong.

5. Only after these checks, run a short sanity train.

## Current User Preference

The user wants surgical debugging and wants findings/hypotheses before train runs. Avoid repeatedly launching full sanity training without first explaining what is being tested.

The user does not want the old mean-pooling chromosome behavior preserved. `chromosome` should now mean chromosome-specific heads, not chromosome mean pooling.
