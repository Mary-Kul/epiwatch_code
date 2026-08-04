# EpiWatch GNN panel3833 handoff

**Updated**: 2026-08-04 UTC  
**Absolute Roots**:
- **Project Root**: `/workspace/epiwatch_code`
- **Data Root**: `/workspace/data` (Split file: `/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json`)
- **Artifact Root**: `/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833`

---

## 1. Overall Goal & Operating Constraints
- **Objective**: Execute GO and latent expert architecture experiments (E1–E4) alongside CpG Integrated Gradients (IG) interpretability analysis for an age-prediction Graph Neural Network (GNN) on panel3833 CpGs.
- **Detached Training**: Long-running training and screening commands must be run detached in the background to survive chat disconnects.
- **Git Policy**: Do NOT create git commits without explicit user authorization.

---

## 2. Reference Baselines & Comparable Metrics
- **Exp11b (`functional_chromosome` Flat GCN - Current Best Baseline)**:
  - Artifact Path: `artifacts/gnn_computage_train/panel3833/experiments/gnn_age_flat_edge_functional_chromosome_batch32`
  - Metrics: **Test MSE 28.8418**, **Benchmark MSE 65.0181**
  - Frozen Package: `artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b`
  - Model Checkpoint: `models/gnn_age_flat.pt`
- **Legacy Exp12 GO Gated Bottleneck**:
  - Metrics: **Test MSE 246.8780**, **Benchmark MSE 229.3724**
  - Root Cause of Failure: Low GO coverage (~40.6%) and complete loss/exclusion of unassigned CpGs.

---

## 3. Experiments E1–E4 Status & Detailed Results
- **E1 (GO + Linear Skip)**:
  - Config / Path: `gnn_e1_go_linear_skip_batch32`
  - Status: **Complete**
  - Metrics: Best Val MSE 119.7495 | Test MSE 106.9910 | Benchmark MSE 175.4323
- **E2 (Staged Flat + GO Correction)**:
  - Config / Path: `gnn_e2_flat_plus_go_correction_batch32`
  - Status: **Complete**
  - Formula: $\text{age} = \text{flat\_age} + \alpha \cdot \text{GO\_correction}$
  - Metrics: Best Val MSE 21.0464 (phase_a epoch 10) | Test MSE 28.7487 | Benchmark MSE 64.8493
  - Checkpoint Path: `experiments/gnn_e2_flat_plus_go_correction_batch32/models/gnn_age_flat_plus_go_correction.pt` (epoch 10 phase_a). *Note: stage_1/stage_2 checkpoints exist but are worse by validation selection.*
  - Details: Best $\alpha = 1.007377$, but empirical mean absolute GO contribution on 256 val samples is $\approx 0.124$ years ($\approx 0.70\%$ of absolute prediction path); last-stage $\alpha \approx 0.00863$. Top GO experts: proteolysis, protein maturation, immune receptor signaling.
  - Conclusion: Current best new experiment, but improvement over Exp11b (Test 28.8418 vs 28.7487, Benchmark 65.0181 vs 64.8493) is negligible.
- **E3 (Multilevel GO Hierarchy MVP)**:
  - Config / Path: `gnn_e3_multilevel_go_batch32`
  - Status: **Complete**
  - Metrics: Best/Last Val MSE 124.5833 | Test MSE 114.1563 | Benchmark MSE 182.2363
  - **IMPORTANT Caveat**: Implemented as MVP `go_linear_skip` using multilevel catalog, NOT a true CpG $\rightarrow$ gene $\rightarrow$ specific $\rightarrow$ mid $\rightarrow$ broad residual hierarchy.
- **E4 (Unassigned CpGs Latent Catalog Screen)**:
  - Status: **RUNNING detached**
  - Active Screen: Position K16 is the first method, currently around epoch 20 with Val MSE ~224.6944 at handoff.
  - Scripts & Processes: `scripts/watch_and_continue_pipeline.sh` and `scripts/run_e4_latent_screen.sh`.
  - Screen Order: `position` $\rightarrow$ `correlation` $\rightarrow$ `spectral` $\rightarrow$ `embeddings`.
  - **IMPORTANT Caveat**: E4 routes latent-only catalogs through `go_linear_skip` (where GO-covered CpGs become linear skip), not an ideal dual GO+latent branch with soft assignment.

---

## 4. Process & Log Monitoring Commands
*Note: `rg` is unavailable in the current shell; use `pgrep`, `nvidia-smi`, `tail`, and `grep`.*

- **Process Monitoring**:
  ```bash
  pgrep -af 'src.gnn.train|watch_and|run_e4'
  nvidia-smi
  ```
- **Key Log Files** (in `artifacts/gnn_computage_train/panel3833/experiments/_logs/`):
  - `watcher.log` (State: Watcher already chained E1 $\rightarrow$ E2 $\rightarrow$ E3 $\rightarrow$ E4 and will automatically select and evaluate the E4 winner).
  - `e4_screen.master.log`
  - `gnn_e4_latent_unassigned_position_k16_panel3833_v1.train.log`
- **Tail Live Screen Log**:
  ```bash
  tail -n 30 -f /workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_logs/e4_screen.master.log
  ```

---

## 5. Catalog & Infrastructure Overview
- **Data Split**: `/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json` (5327 train / 607 val / 1484 test).
- **Core Python Modules**:
  - `src/gnn/go_readouts.py`
  - `src/gnn/catalogs.py`
  - `src/gnn/staging.py`
  - `src/gnn/checkpointing.py`
  - Modified model files: `src/gnn/model.py`, `src/gnn/train.py`, `src/gnn/evaluate.py`, `src/gnn/groups.py`.
- **Catalogs**:
  - GO v1: 31 experts, 2494 unassigned CpGs.
  - Multilevel GO: 31 specific / 20 mid / 8 broad groups.
  - Latent K16: position, correlation, spectral, embeddings.
- **Configs & Scripts**:
  - Configs: `configs/gnn_e1_go_linear_skip_batch32.json`, `configs/gnn_e2_flat_plus_go_correction_batch32.json`, `configs/gnn_e3_multilevel_go_batch32.json`.
  - Scripts: `scripts/run_e1_go_linear_skip.sh`, `scripts/run_e2_flat_go_correction.sh`, `scripts/run_e3_multilevel_go.sh`, `scripts/run_e4_latent_screen.sh`, `scripts/watch_and_continue_pipeline.sh`.

---

## 6. Interpretability Results (Frozen Exp11b)
- **Location**: `artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b/interpretability`
- **Methodology & Completeness**:
  - Integrated Gradients (IG) with 32-step Gauss-Legendre quadrature.
  - Exact decomposition identity $\text{Full} = \text{Skip} + \text{GCN}$ was enforced at maximum error $\le 10^{-4}$.
  - Completeness is checked numerically per sample by $\delta = [f(x) - f(\text{baseline})] - \sum(\text{IG})$, where finite 32-step quadrature leaves a nonzero residual; existing completeness plots serve as numerical diagnostics.
- **Cohorts & Stratification**:
  - `hc_train` attributions: 256 samples.
  - Benchmark attributions: Refreshed with 868 stratified samples across 8 classes (128 each for CVD, HC, ISD, MBD, MSD, NDD; all available PGS=43, RSD=57).
  - Benchmark script (`scripts/run_interpret_benchmark_stratified.py`) was updated to strict per-class quota without topping up large classes.
  - **NOTICE**: Existing `summary.json` is STALE (still records 128 benchmark samples) and needs regeneration.
- **Disease-vs-HC Significant CpGs (FDR < 0.05)**:
  - CVD: 0 | ISD: 2711 | MBD: 3450 | MSD: 3594 | NDD: 3514 | PGS: 3607 | RSD: 2756.
- **Grid Plot Paths**:
  - `experiments/_frozen_current_best_exp11b/interpretability/plots/benchmark_all_diseases_volcano_grid.png`
  - `experiments/_frozen_current_best_exp11b/interpretability/plots/train_agebin_volcano_grid.png`
  - `experiments/_frozen_current_best_exp11b/interpretability/plots/all_agebin_volcano_grid.png`
  - `experiments/_frozen_current_best_exp11b/interpretability/plots/train_agebin_top_cpg_grid.png`
  - `experiments/_frozen_current_best_exp11b/interpretability/plots/all_agebin_top_cpg_grid.png`
  - *Age bins*: <18, 18-45, 45-75, 75+. Age-bin volcanoes use within-bin OLS `attribution ~ age` and report beta_age/FDR, while top-CpG bar grids rank CpGs by mean absolute IG attribution and are not significance tests.
- **Code Touched for Interpretability**:
  - `src/gnn/interpretability/{artifacts,cohorts,pipeline,statistics}.py`
  - `scripts/run_interpret_benchmark_stratified.py`

---

## 7. Compact Artifact Map
Relative to `artifacts/gnn_computage_train/panel3833/`:
```
panel3833/
├── experiments/
│   ├── gnn_age_flat_edge_functional_chromosome_batch32/  # Baseline Exp11b
│   ├── gnn_e1_go_linear_skip_batch32/                      # E1 complete
│   ├── gnn_e2_flat_plus_go_correction_batch32/             # E2 complete (best new)
│   ├── gnn_e3_multilevel_go_batch32/                       # E3 complete (MVP)
│   ├── gnn_e4_latent_unassigned_*/                        # E4 screens (running)
│   ├── _frozen_current_best_exp11b/                       # Frozen Exp11b
│   │   └── interpretability/
│   │       ├── attributions/                              # Compressed NPZ files
│   │       ├── statistics/                                # CSV tables
│   │       ├── plots/                                     # Volcano & top CpG grids
│   │       └── summary.json                               # [STALE] Needs refresh
│   └── _logs/                                             # Process log files
```

---

## 8. Verification, Caveats & Environment State
- **Tests & Linting**: Infrastructure tests (`tests/gnn`, 12 passed) succeeded earlier, but interpretability code updates require targeted tests/lints before final wrap-up.
- **Known Deficiencies**:
  - `summary.json` is stale and must be regenerated from current attributions.
  - `src/gnn/instructions/experiments.md` lacks E1–E4 results.
  - E4 screen is unfinished.
  - True multi-level hierarchy, dual GO+latent branch, and soft assignment are missing (MVP proxies were used).
- **Environment Warning**:
  - `git` CLI and `rg` were unavailable in the current shell environment during the last check. The incoming agent must verify git repository status and shell utilities before assuming a clean git state.

---

## 9. Do Not Misinterpret
- **X-axis $\beta_{\text{disease}}$**: Represents change in **MODEL ATTRIBUTION**, not methylation beta-value.
- **Y-axis $-\log_{10}(\text{FDR})$**: Represents statistical evidence after multiple-testing correction, **not** effect/correlation magnitude.
- **$\beta_{\text{age}}$**: Represents within-bin change of **model attribution per year**, not methylation change.
- **FDR < 0.05 Counts**: Measure age-adjusted differences in model IG attribution ($\beta_{\text{disease}}$) between disease cohorts and healthy controls. They are **not** EWAS findings and do **not** prove disease classification capability.

---

## 10. Ordered Next Actions
1. **Monitor E4 Screen**: Let active E4 screen processes complete. Do not start redundant training runs.
2. **Collect E4 Winner Metrics**: Record val, test, and benchmark MSE for the winning latent screening method, and generate evaluation plots.
3. **Targeted Verification**: Run tests/lints on modified interpretability and infrastructure files (`src/gnn/interpretability/`, `scripts/run_interpret_benchmark_stratified.py`), fixing only introduced issues.
4. **Architecture Discussion**: Consult with user on implementing true residual hierarchy and dual GO/latent soft assignment versus wrapping up with current MVPs.
5. **Regenerate Artifacts & Docs**:
   - Re-generate `summary.json` from refreshed attribution files.
   - Update `src/gnn/instructions/experiments.md` with final E1–E4 results.
6. **Code Review & Final Deliverables**: Run a strong-model review against technical specifications and prepare final reporting/Canvas upon request.
