#!/usr/bin/env bash

# Wait until GPUs 0-7 are idle, then launch the desired train+eval command.
# This script is passive: it only polls nvidia-smi and never kills existing jobs.
set -euo pipefail

TARGET_GPUS=(0 1 2 3 4 5 6 7)
SLEEP_SEC=300               # interval between checks
MEM_THRESHOLD_MB=200       # treat GPU as busy if memory.used exceeds this

CMD=(bash scripts/run_train_and_eval.sh
  -e mind_drive -c scenario -f craft -p bench2drive220 -s 0
  -t 1 -g 0,1,2,3 -u 4,5,6,7  -S
)

log() { echo "[waiter $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found"; exit 1; }

TARGET_GPU_STR=$(IFS=','; echo "${TARGET_GPUS[*]}")

check_idle() {
  local busy_pids mem_ok=1

  busy_pids=$(nvidia-smi -i "$TARGET_GPU_STR" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^\s*$/d' || true)
  mapfile -t mem_used < <(nvidia-smi -i "$TARGET_GPU_STR" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)

  for mem in "${mem_used[@]:-}"; do
    mem_val=${mem%% *}
    [[ -z "$mem_val" ]] && continue
    if (( mem_val > MEM_THRESHOLD_MB )); then
      mem_ok=0; break
    fi
  done

  if [[ -z "${busy_pids}" && $mem_ok -eq 1 ]]; then
    return 0
  fi

  log "GPUs busy; pids=${busy_pids:-none}; mem=${mem_used[*]:-n/a}; retry in ${SLEEP_SEC}s"
  return 1
}

while true; do
  if check_idle; then
    log "GPUs ${TARGET_GPU_STR} idle; launching: ${CMD[*]}"
    "${CMD[@]}"
    exit $?
  fi
  sleep "$SLEEP_SEC"
done
