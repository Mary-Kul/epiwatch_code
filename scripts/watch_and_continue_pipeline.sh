#!/bin/bash
# Detached watcher: when E1 finishes, start E2; when catalogs ready, prepare E3/E4 configs.
set -euo pipefail
PROJECT_ROOT="/workspace/epiwatch_code"
ART="${PROJECT_ROOT}/artifacts/gnn_computage_train/panel3833"
LOG="${ART}/experiments/_logs"
mkdir -p "${LOG}"
export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"

E1_DONE_MARKER="${LOG}/gnn_e1_go_linear_skip_batch32.done"
E2_PID_FILE="${LOG}/gnn_e2_flat_plus_go_correction_batch32.pid"

wait_for() {
  local pattern="$1"
  local timeout_h="${2:-36}"
  local start=$(date +%s)
  while true; do
    if eval "$pattern"; then
      return 0
    fi
    if (( $(date +%s) - start > timeout_h * 3600 )); then
      echo "[$(date -Is)] timeout waiting for: $pattern" | tee -a "${LOG}/watcher.log"
      return 1
    fi
    sleep 120
  done
}

echo "[$(date -Is)] watcher started" | tee -a "${LOG}/watcher.log"

# Wait for E1 master completion
wait_for "grep -q 'E1 pipeline completed' ${LOG}/gnn_e1_go_linear_skip_batch32.master.log 2>/dev/null" 36
touch "${E1_DONE_MARKER}"
echo "[$(date -Is)] E1 done; launching E2" | tee -a "${LOG}/watcher.log"

if [[ ! -f "${E2_PID_FILE}" ]] || ! kill -0 "$(cat "${E2_PID_FILE}")" 2>/dev/null; then
  chmod +x "${PROJECT_ROOT}/scripts/run_e2_flat_go_correction.sh"
  setsid nohup bash "${PROJECT_ROOT}/scripts/run_e2_flat_go_correction.sh" \
    > "${LOG}/gnn_e2_flat_plus_go_correction_batch32.nohup.log" 2>&1 < /dev/null &
  echo $! > "${E2_PID_FILE}"
fi

wait_for "grep -q 'E2 pipeline completed' ${LOG}/gnn_e2_flat_plus_go_correction_batch32.master.log 2>/dev/null" 36
echo "[$(date -Is)] E2 done" | tee -a "${LOG}/watcher.log"

# After E2, launch E3 then E4 screen sequentially
chmod +x "${PROJECT_ROOT}/scripts/run_e3_multilevel_go.sh" "${PROJECT_ROOT}/scripts/run_e4_latent_screen.sh" || true
echo "[$(date -Is)] launching E3" | tee -a "${LOG}/watcher.log"
setsid nohup bash "${PROJECT_ROOT}/scripts/run_e3_multilevel_go.sh" \
  > "${LOG}/gnn_e3.nohup.log" 2>&1 < /dev/null &
echo $! > "${LOG}/gnn_e3.pid"
wait_for "grep -q 'E3 pipeline completed' ${LOG}/gnn_e3_multilevel_go_batch32.master.log 2>/dev/null" 36

echo "[$(date -Is)] launching E4 screen" | tee -a "${LOG}/watcher.log"
setsid nohup bash "${PROJECT_ROOT}/scripts/run_e4_latent_screen.sh" \
  > "${LOG}/e4_screen.nohup.log" 2>&1 < /dev/null &
echo $! > "${LOG}/e4_screen.pid"
wait_for "grep -q 'E4 screen completed' ${LOG}/e4_screen.master.log 2>/dev/null" 72

echo "[$(date -Is)] watcher finished E1→E2→E3→E4 handoff" | tee -a "${LOG}/watcher.log"
