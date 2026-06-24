# GNN Pipeline Handoff

## Current State

Implemented a first-pass GNN pipeline under `src/gnn` for `panel3833` age regression:

- `config.py`: default paths and train/graph/sequence configs.
- `manifest.py`: loads Illumina-style annotation/manifest tables and builds positional node features.
- `sequence_features.py`: computes the 8 statistical DNA sequence features from 122 bp CpG context.
- `graph_building.py`: builds the train-only co-methylation graph and saves `edge_index.pt`, `edge_attr.pt`, impute values, and metadata.
- `preprocess.py`: CLI for data validation, annotations, sequence features, positional features, and graph artifacts.
- `dataset.py`: PyG dataset returning one graph per sample.
- `model.py`: sequence gate/projection + PNA/GCN graph model + age MLP.
- `train.py`: CLI for train/val training and checkpoint saving.
- `evaluate.py`: CLI for test MAE/MSE/RMSE/R2.

Also updated `requirements.txt` with:

- `torch`
- `torch-geometric`
- `pyfaidx`

Also fixed `src/data_loading.py` so parquet reads include the CpG ID column (`index` or `ID_REF`) together with requested sample columns. Without this, `build_xy()` could not align methylation values to `cg...` features correctly.

The plan file was not edited after implementation started.

## Verified

Inside the running `epiwatch` container:

```bash
pip install --no-cache-dir -r /workspace/epiwatch_code/requirements.txt
python -m py_compile /workspace/epiwatch_code/src/gnn/*.py
```

Smoke preprocessing passed with placeholder reference data:

```bash
cd /workspace/epiwatch_code
python -m src.gnn.preprocess \
  --feature-set panel3833 \
  --allow-missing-reference \
  --max-train-samples 12 \
  --artifacts-root /workspace/epiwatch_code/artifacts/gnn_smoke
```

Smoke train/eval passed on tiny subsets using `gcn` fallback:

```bash
python -m src.gnn.train \
  --artifacts-dir /workspace/epiwatch_code/artifacts/gnn_smoke/panel3833 \
  --epochs 1 \
  --max-train-samples 2 \
  --max-val-samples 1 \
  --conv-type gcn \
  --batch-size 1 \
  --hidden-dim 8

python -m src.gnn.evaluate \
  --artifacts-dir /workspace/epiwatch_code/artifacts/gnn_smoke/panel3833 \
  --max-test-samples 2 \
  --batch-size 1
```

Smoke artifacts were removed after verification.

Additional real-data readiness checks inside `epiwatch`:

```bash
cd /workspace/epiwatch_code
python -m py_compile src/data_loading.py src/gnn/*.py
```

Tiny `build_xy()` check passed after the data loading fix:

- shape: `(2, 3833)`
- NaN fraction: `0.0`
- first beta values looked real, e.g. `0.9653`, `0.9346`, `0.0333`

## Important Notes

Real preprocessing still needs an external Illumina hg19 annotation/manifest table:

- Use Illumina HumanMethylation450K v1.2 / GEO `GPL13534` as the first source.
- Required/accepted columns include CpG ID (`Name`, `IlmnID`, `ID`, `ID_REF`, etc.), `CHR`, `MAPINFO`, `SourceSeq`, `UCSC_RefGene_Name`, `UCSC_RefGene_Group`, `UCSC_CpG_Islands_Name`, and `Relation_to_UCSC_CpG_Island`.
- If coverage is incomplete for `panel3833`, add/merge EPIC annotation rather than using placeholders.

Do not use `--allow-missing-reference` for real training; it only creates placeholder annotations and `N` sequences for smoke tests.

An hg19 FASTA exists on the host:

```text
/home/maria/data/deepvariant/input/ucsc_hg19.fa
```

The running container currently mounts `/home/maria/data/epiwatch` as `/workspace/data`, so copy the FASTA into mounted data or add a Docker volume before real preprocessing:

```bash
mkdir -p /home/maria/data/epiwatch/reference
cp /home/maria/data/deepvariant/input/ucsc_hg19.fa /home/maria/data/epiwatch/reference/ucsc_hg19.fa
```

Data parquet files are present and readable under:

```text
/workspace/data/computage_bench/data/train
/workspace/data/computage_bench/data/benchmark
```

The smoke graph built from only 12 samples was extremely dense, so it is not representative. For real preprocessing, build the graph from the full train split and expect memory/runtime to be much higher.

## Real Train Runbook

1. Obtain the Illumina hg19 manifest/annotation table and place it under mounted data, for example:

```text
/home/maria/data/epiwatch/reference/<illumina_manifest>.csv
```

Inside the container this becomes:

```text
/workspace/data/reference/<illumina_manifest>.csv
```

2. Run real preprocessing without `--allow-missing-reference`:

```bash
docker exec epiwatch bash -lc 'cd /workspace/epiwatch_code && python -m src.gnn.preprocess \
  --feature-set panel3833 \
  --annotation-path /workspace/data/reference/<illumina_manifest>.csv \
  --fasta-path /workspace/data/reference/ucsc_hg19.fa \
  --artifacts-root /workspace/epiwatch_code/artifacts/gnn_real'
```

3. Inspect annotation coverage and graph metadata:

```bash
docker exec epiwatch bash -lc 'python - <<PY
import json
root = "/workspace/epiwatch_code/artifacts/gnn_real/panel3833"
for name in ["preprocess_metadata.json", "graph_metadata.json"]:
    print("\\n==", name, "==")
    with open(f"{root}/{name}") as handle:
        print(json.dumps(json.load(handle), indent=2)[:4000])
PY'
```

Expected: annotation coverage should be close to `1.0`. If it is materially lower, stop and fix the annotation source before training.

4. Run a small real-reference PNA smoke train:

```bash
docker exec epiwatch bash -lc 'cd /workspace/epiwatch_code && python -m src.gnn.train \
  --artifacts-dir /workspace/epiwatch_code/artifacts/gnn_real/panel3833 \
  --epochs 2 \
  --max-train-samples 64 \
  --max-val-samples 16 \
  --conv-type pna \
  --batch-size 1 \
  --hidden-dim 16'
```

5. If the smoke train is stable and graph density/GPU memory look acceptable, run full training:

```bash
docker exec epiwatch bash -lc 'cd /workspace/epiwatch_code && python -m src.gnn.train \
  --artifacts-dir /workspace/epiwatch_code/artifacts/gnn_real/panel3833 \
  --epochs 140 \
  --conv-type pna \
  --batch-size 1 \
  --hidden-dim 32'
```

6. Evaluate the trained checkpoint:

```bash
docker exec epiwatch bash -lc 'cd /workspace/epiwatch_code && python -m src.gnn.evaluate \
  --artifacts-dir /workspace/epiwatch_code/artifacts/gnn_real/panel3833 \
  --batch-size 1'
```

