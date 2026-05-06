#!/bin/bash
set -euo pipefail

# Get the absolute directory path of this script
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CLEAN_WORKER_CARLA_SCRIPT="${SCRIPT_DIR}/clean_worker_carla.sh"
ROOT_PGID=$(ps -o pgid= $$ 2>/dev/null | tr -d ' ')

# Collector restart policy
MAX_RETRIES=5        # maximum number of restart attempts per worker
RESTART_DELAY=20     # seconds to wait before restarting a failed worker
# Trainer restart policy (for DDP timeout / transient failures)
TRAINER_MAX_RETRIES=2
TRAINER_RESTART_DELAY=30

# Base route config (xml will be split later)
ROUTE_DIR_PREFIX="rift/scenario/route"
DEFAULT_ROUTE_NAME="bench2drive220"
ROUTE_NAME=$(basename "${DEFAULT_ROUTE_NAME%.*}")
BASE_ROUTE="${ROUTE_DIR_PREFIX}/${ROUTE_NAME}"

# Basic experiment configs
EGO=sparsedrive
CBV=scenario
FINE_TUNER=rift
TRAIN_REPETITIONS=1
SEED=0
RECORD_VIDEO=false
RESUME=true
FROM_SCRATCH=false

# GPU settings for rollout collectors (CARLA workers)
COLLECTOR_GPU_LIST=(2 3 4)

# GPU settings for trainer (Lightning DDP)
TRAINER_GPU_LIST=(5 6 7)

# Arrays / variables to track PIDs
declare -a COLLECTOR_WATCHER_PIDS=()  # PIDs of watcher shells running run_collector_worker
TRAINER_PID=""                        # PID of trainer python process
QUIET_SHUTDOWN=1                      # flag: 1 means do not print noisy logs during cleanup
CLEANUP_TRIGGERED=0                   # guard to ensure cleanup runs once

# Timestamp logger helper: log_ts <file> <message>
log_ts() {
  local file=$1; shift
  [ -n "$file" ] && echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$file"
}


# Parse command-line options
#   -t: max retries for collector
#   -e: ego name
#   -c: cbv name
#   -f: fine_tuner name
#   -r: train_repetitions
#   -s: seed
#   -p: route name (BASE_ROUTE auto-completed with prefix)
#   -g: collector GPU list (comma-separated)
#   -u: trainer GPU list (comma-separated)
#   -S: from_scratch
while getopts "t:e:c:f:r:s:p:g:u:NVS" opt; do
  case ${opt} in
    t) MAX_RETRIES=$OPTARG ;;      # --max_retries
    e) EGO=$OPTARG ;;              # --ego_name
    c) CBV=$OPTARG ;;              # --cbv_name
    f) FINE_TUNER=$OPTARG ;;       # --fine_tuner
    r) TRAIN_REPETITIONS=$OPTARG ;;      # --train_repetitions
    s) SEED=$OPTARG ;;             # --seed
    p) ROUTE_NAME=$(basename "${OPTARG%.*}"); BASE_ROUTE="${ROUTE_DIR_PREFIX}/${ROUTE_NAME}" ;;
    g) IFS=',' read -ra COLLECTOR_GPU_LIST <<< "$OPTARG" ;;
    u) IFS=',' read -ra TRAINER_GPU_LIST <<< "$OPTARG" ;;
    N) RESUME=false ;;             # disable resume (default true)
    V) RECORD_VIDEO=true ;;        # enable recording (default false)
    S) FROM_SCRATCH=true ;;        # wipe existing logs and buffers
    \?) echo "Usage: $0 [-t max_retries] [-e EGO] [-c CBV] [-f FINE_TUNER] [-r TRAIN_REPETITIONS] [-s SEED] [-p ROUTE_NAME] [-g COLLECT_GPUS] [-u TRAIN_GPUS] [-N(no_resume)] [-V(record_video)] [-S(from_scratch)]" 1>&2; exit 1 ;;
  esac
done

COLLECTOR_GPU_NUM="${#COLLECTOR_GPU_LIST[@]}"
TRAINER_GPU_NUM="${#TRAINER_GPU_LIST[@]}"
TRAINER_VISIBLE=$(IFS=','; echo "${TRAINER_GPU_LIST[*]}")
ROUTE_TAG="${ROUTE_NAME}x${TRAIN_REPETITIONS}"

# Log and data directories
COL_LOG_DIR="log/collect_data/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-${FINE_TUNER}_finetuner"
TRAIN_LOG_DIR="log/train_ego/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-${FINE_TUNER}_finetuner"
ROLLOUT_DATA_PATH="data/rollout_data/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-${FINE_TUNER}_finetuner"
MODEL_CKPT_PATH="rift/ego/model_ckpt/${EGO}/${ROUTE_TAG}-${FINE_TUNER}_finetuner-${CBV}-seed${SEED}"
trainer_log_file="${TRAIN_LOG_DIR}/trainer.log"
COLLECTOR_DONE_FLAG="${ROLLOUT_DATA_PATH}/collectors_done.flag"
SHUTDOWN_FLAG="${COL_LOG_DIR}/shutdown.flag"
TRAINER_FAILED_FLAG="${TRAIN_LOG_DIR}/trainer_failed.flag"

if [ "$FROM_SCRATCH" = true ]; then
  echo -e "\033[33m[from_scratch] Removing existing training logs and data for ${EGO}-${CBV}-seed${SEED}\033[0m"
  rm -rf "${COL_LOG_DIR}" "${TRAIN_LOG_DIR}" "${ROLLOUT_DATA_PATH}" "${MODEL_CKPT_PATH}"
fi

mkdir -p "$COL_LOG_DIR"
mkdir -p "$TRAIN_LOG_DIR"
mkdir -p "$ROLLOUT_DATA_PATH"
mkdir -p "$MODEL_CKPT_PATH"
touch "${COL_LOG_DIR}/cleanup.log"
rm -f "$COLLECTOR_DONE_FLAG" "$SHUTDOWN_FLAG"
rm -f "$TRAINER_FAILED_FLAG"
if [ "$FROM_SCRATCH" = true ] || [ "$RESUME" = false ]; then
  rm -f "${ROLLOUT_DATA_PATH}"/.sync_ready_round_*.txt "${ROLLOUT_DATA_PATH}"/.sync_round_done_*.txt "${ROLLOUT_DATA_PATH}"/.sync_release_round_*.txt "${ROLLOUT_DATA_PATH}"/.sync_worker_done_*.txt
  rm -f "${ROLLOUT_DATA_PATH}"/rollout_worker_*.pkl "${ROLLOUT_DATA_PATH}"/rollout_worker_*.pkl.used
fi

# Trainer log handling: append when resuming, truncate when not.
if [ "$RESUME" = true ]; then
  touch "$trainer_log_file"
  log_ts "$trainer_log_file" "--- resume run: trainer log init ---"
else
  : > "$trainer_log_file"
  log_ts "$trainer_log_file" "trainer log init (fresh run)"
fi

# Kill a process group (preferred) and fall back to direct tree termination.
kill_process_tree() {
  local pid=$1
  local label=$2
  local quiet=${3:-0}
  [ -z "$pid" ] && return

  if ps -p "$pid" > /dev/null 2>&1; then
    local pgid
    pgid=$(ps -o pgid= "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$pgid" ] && [ "$pgid" != "$ROOT_PGID" ]; then
      if [ "$quiet" -ne 1 ]; then
        echo -e "\033[33m[$label] Terminating process group PGID $pgid\033[0m"
      fi
      kill -INT "-$pgid" 2>/dev/null || kill -INT "$pid" 2>/dev/null || true
      sleep 0.5
      kill -TERM "-$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      sleep 0.5
      kill -KILL "-$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    else
      if [ "$quiet" -ne 1 ]; then
        echo -e "\033[33m[$label] Terminating process tree rooted at PID $pid\033[0m"
      fi
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      sleep 0.5
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
}

# Call external script to clean CARLA server on a specific GPU
clean_worker_carla() {
  local gpu_id=$1
  local quiet=${2:-0}
  if [ -f "$CLEAN_WORKER_CARLA_SCRIPT" ]; then
    if [ "$quiet" -eq 1 ]; then
      bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu_id" >> "${COL_LOG_DIR}/cleanup.log" 2>&1
    else
      bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu_id"
    fi
  else
    if [ "$quiet" -ne 1 ]; then
      echo -e "\033[33m clean_worker_carla.sh missing; skipped GPU $gpu_id cleanup. \033[0m"
    fi
  fi
}

# Global cleanup when main script receives SIGINT/SIGTERM
cleanup() {
  local reason=${1:-signal}

  # Prevent duplicate cleanup when multiple traps fire.
  if [ "$CLEANUP_TRIGGERED" -eq 1 ]; then
    return
  fi
  CLEANUP_TRIGGERED=1

  if [ "$reason" = "signal" ]; then
    echo "Caught signal, stopping collectors and trainer..."
  else
    echo "Exiting; ensuring collectors and CARLA are cleaned up..."
  fi

  QUIET_SHUTDOWN=1
  touch "$SHUTDOWN_FLAG"

  log_ts "$trainer_log_file" "cleanup triggered (reason=${reason}); stopping collectors and trainer"

  # Stop all collector watcher shells (each watcher manages one python collector)
  for idx in "${!COLLECTOR_WATCHER_PIDS[@]}"; do
    pid=${COLLECTOR_WATCHER_PIDS[$idx]}
    if [ -n "$pid" ]; then
      kill_process_tree "$pid" "collector_watcher_$idx" 1
    fi
  done
  # Stop trainer
  if [ -n "$TRAINER_PID" ]; then
    kill_process_tree "$TRAINER_PID" "trainer" 1
  fi
  # Clean up all CARLA servers related to collector GPUs
  for gpu in "${COLLECTOR_GPU_LIST[@]}"; do
    clean_worker_carla "$gpu" 1
  done

  # Reap background processes
  wait 2>/dev/null
  log_ts "$trainer_log_file" "cleanup completed (reason=${reason})"

  # Preserve original exit code on normal exit; override on signal.
  if [ "$reason" = "signal" ]; then
    exit 130
  fi
}


# Register cleanup for Ctrl+C / kill and for any shell exit
trap 'cleanup signal' SIGINT SIGTERM
trap 'cleanup exit' EXIT

# Function: start and monitor a single collector worker on one GPU
run_collector_worker() {
  local worker_idx=$1  # worker index (0,1,2,...)
  local gpu_rank=${COLLECTOR_GPU_LIST[$worker_idx]}  # physical GPU id
  local routes="${ROLLOUT_DATA_PATH}/${ROUTE_NAME}_${worker_idx}.xml"  # split route file
  local worker_log_dir="${COL_LOG_DIR}/worker_${worker_idx}"
  local log_file="${worker_log_dir}/collector.log"
  local retries=0
  local python_pid=""
  local worker_label="worker_${worker_idx}"
  local resume_args=()
  local render_args=()

  mkdir -p "$worker_log_dir"
  if [ "$RESUME" = true ]; then
    touch "$log_file"
    log_ts "$log_file" "--- resume run: watcher started for ${worker_label} on GPU ${gpu_rank} ---"
  else
    : > "$log_file"  # truncate log file
    log_ts "$log_file" "watcher started for ${worker_label} on GPU ${gpu_rank}"
  fi

  if [ -f "$SHUTDOWN_FLAG" ]; then
    log_ts "$log_file" "${worker_label} detected shutdown flag before start; exiting"
    return 0
  fi

  if [ "$RESUME" = false ]; then
    resume_args+=(--no_resume)
  fi

  if [ "$RECORD_VIDEO" = true ]; then
    render_args+=(--record_video)
  fi
  
  # Local trap inside worker watcher:
  # when this watcher gets SIGINT/SIGTERM, it will:
  #   1) kill its python process
  #   2) clean CARLA on its GPU
  #   3) exit
  trap "log_ts \"$log_file\" \"${worker_label} received signal; shutting down\"; if [ -n \"$python_pid\" ] && ps -p \"$python_pid\" > /dev/null 2>&1; then kill_process_tree \"$python_pid\" \"$worker_label\" \"$QUIET_SHUTDOWN\"; clean_worker_carla \"$gpu_rank\" \"$QUIET_SHUTDOWN\"; fi; touch \"$SHUTDOWN_FLAG\"; exit 0" SIGINT SIGTERM

  while true; do
    if [ -f "$SHUTDOWN_FLAG" ]; then
      log_ts "$log_file" "${worker_label} shutdown flag detected before launch; exiting"
      break
    fi

    echo -e "\033[34m Starting collector $worker_idx on GPU $gpu_rank (attempt $((retries+1))) \033[0m"
    log_ts "$log_file" "${worker_label} starting collector on GPU ${gpu_rank} (attempt $((retries+1)))"

    # Launch collector python process on this GPU
    CUDA_VISIBLE_DEVICES=${gpu_rank} python -u scripts/run.py \
      --ego_cfg ${EGO}.yaml \
      --cbv_cfg ${CBV}.yaml \
      --ego_fine_tuner ${FINE_TUNER} \
      --mode collect_data \
      -s $SEED \
      --train_repetitions $TRAIN_REPETITIONS \
      --routes $routes \
      --route_name $ROUTE_NAME \
      --worker_id $worker_idx \
      "${render_args[@]}" \
      "${resume_args[@]}" \
      >> "$log_file" 2>&1 &

    python_pid=$!
    # Wait until python exits
    set +e
    wait $python_pid 2>/dev/null
    exit_code=$?
    set -e

    if [ -f "$SHUTDOWN_FLAG" ]; then
      log_ts "$log_file" "${worker_label} shutdown flag detected after exit code ${exit_code}; exiting without retry"
      break
    fi

    if [ $exit_code -eq 0 ]; then
      echo -e "\033[32m Collector worker $worker_idx completed successfully. \033[0m"
      log_ts "$log_file" "${worker_label} collector completed successfully (exit 0)"
      break
    fi

    echo -e "\033[31m Collector worker $worker_idx exited with status $exit_code. \033[0m"
    log_ts "$log_file" "${worker_label} collector exited with status ${exit_code}"
    # Try graceful cleanup of this worker (python + CARLA)
    kill_process_tree "$python_pid" "$worker_label"
    clean_worker_carla "$gpu_rank"
    python_pid=""

    retries=$((retries + 1))
    if [ $retries -gt $MAX_RETRIES ]; then
      echo -e "\033[31m Collector worker $worker_idx exceeded max retries ($MAX_RETRIES). Giving up. \033[0m"
      log_ts "$log_file" "${worker_label} exceeded max retries (${MAX_RETRIES}); giving up"
      return 1
    fi

    echo -e "\033[33m Collector worker $worker_idx restarting in ${RESTART_DELAY}s (retry $retries/$MAX_RETRIES). \033[0m"
    if [ -f "$SHUTDOWN_FLAG" ]; then
      log_ts "$log_file" "${worker_label} shutdown flag detected before retry; exiting"
      break
    fi
    sleep "$RESTART_DELAY"
  done

  return 0
}

# Function: start and monitor trainer; restart on non-zero exit (e.g., DDP timeout)
run_trainer_watcher() {
  local retries=0
  local trainer_child_pid=""
  local exit_code=0

  while true; do
    if [ -f "$SHUTDOWN_FLAG" ]; then
      log_ts "$trainer_log_file" "trainer watcher detected shutdown flag before launch; exiting"
      return 0
    fi

    local attempt=$((retries + 1))
    log_ts "$trainer_log_file" "trainer launch attempt ${attempt} on GPUs ${TRAINER_VISIBLE} (devices=${TRAINER_GPU_NUM})"

    CUDA_VISIBLE_DEVICES=${TRAINER_VISIBLE} python -u "rift/ego/fine_tuner/train.py" \
      --ego_cfg ${EGO}.yaml \
      --cbv_cfg ${CBV}.yaml \
      --ego_fine_tuner ${FINE_TUNER} \
      --buffer_root "${ROLLOUT_DATA_PATH}" \
      --seed $SEED \
      --route_name $ROUTE_NAME \
      --train_repetitions $TRAIN_REPETITIONS \
      --min_files ${COLLECTOR_GPU_NUM} \
      --devices ${TRAINER_GPU_NUM} \
      --strategy $TRAIN_STRATEGY \
      ${SYNC_FLAG} \
      >> "${trainer_log_file}" 2>&1 &

    trainer_child_pid=$!
    set +e
    wait "$trainer_child_pid" 2>/dev/null
    exit_code=$?
    set -e

    if [ -f "$SHUTDOWN_FLAG" ]; then
      log_ts "$trainer_log_file" "trainer watcher observed child exit code ${exit_code} after shutdown signal; exiting"
      return 0
    fi

    if [ "$exit_code" -eq 0 ]; then
      log_ts "$trainer_log_file" "trainer child (PID ${trainer_child_pid}) exited successfully"
      return 0
    fi

    local hint=""
    if tail -n 200 "$trainer_log_file" | grep -qiE "nccl.*timed out|watchdog caught collective operation timeout|collective operation timeout|runtimeerror:.*timeout"; then
      hint="; detected timeout signature in trainer log"
    fi
    log_ts "$trainer_log_file" "trainer child (PID ${trainer_child_pid}) exited with code ${exit_code}${hint}"

    retries=$((retries + 1))
    if [ "$retries" -gt "$TRAINER_MAX_RETRIES" ]; then
      log_ts "$trainer_log_file" "trainer exceeded max retries (${TRAINER_MAX_RETRIES}); marking failure"
      echo "$exit_code" > "$TRAINER_FAILED_FLAG"
      return "$exit_code"
    fi

    log_ts "$trainer_log_file" "restarting trainer in ${TRAINER_RESTART_DELAY}s (retry ${retries}/${TRAINER_MAX_RETRIES})"
    sleep "$TRAINER_RESTART_DELAY"
  done
}

# Step 1: split the base route xml into per-worker xmls (only once)
if [ ! -f "${ROLLOUT_DATA_PATH}/split_done.flag" ]; then
    echo -e "****************************\033[33m Attention \033[0m ****************************"
    echo -e "\033[33m Running split_xml.py \033[0m"
  python tools/split_xml.py "$BASE_ROUTE" "$ROLLOUT_DATA_PATH" $COLLECTOR_GPU_NUM
    touch "${ROLLOUT_DATA_PATH}/split_done.flag"
    echo -e "\033[32m Splitting complete. Flag file created. \033[0m"
else
    echo -e "\033[32m Splitting already done. \033[0m"
fi


# Print GPU assignment summary
echo -e "\033[32m COLLECTOR_GPU_LIST: ${COLLECTOR_GPU_LIST[@]} \033[0m"
echo -e "\033[32m TRAINER_GPU_LIST: ${TRAINER_GPU_LIST[@]} \033[0m"
echo -e "***********************************************************************************"

# Step 2: launch collector workers in parallel (one watcher per worker)
for ((i=0; i<$COLLECTOR_GPU_NUM; i++ )); do
    run_collector_worker "$i" &
    COLLECTOR_WATCHER_PIDS[$i]=$!
    sleep 5
done

echo "[parallel] all collector workers launched."

# Select strategy and sync flag only when multi-GPU
if [ "${TRAINER_GPU_NUM}" -gt 1 ]; then
  TRAIN_STRATEGY="ddp"
  SYNC_FLAG="--sync_batchnorm"
else
  TRAIN_STRATEGY="auto"
  SYNC_FLAG=""
fi

# Step 3: launch offline trainer watcher in parallel with collectors
run_trainer_watcher &
TRAINER_PID=$!

echo "[parallel] all processes launched."

# Step 4: wait for all collectors to finish, and detect if any one failed permanently
collector_failed=0
while true; do
  alive_collectors=0
  for pid in "${COLLECTOR_WATCHER_PIDS[@]}"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      alive_collectors=1
      break
    fi
  done

  if [ "$alive_collectors" -eq 0 ]; then
    break
  fi

  if [ -n "$TRAINER_PID" ] && ! kill -0 "$TRAINER_PID" 2>/dev/null; then
    log_ts "$trainer_log_file" "trainer process exited before collectors finished; stopping collectors"
    touch "$SHUTDOWN_FLAG"
    for idx in "${!COLLECTOR_WATCHER_PIDS[@]}"; do
      pid=${COLLECTOR_WATCHER_PIDS[$idx]}
      if [ -n "$pid" ]; then
        kill_process_tree "$pid" "collector_watcher_$idx" 1
      fi
    done
    collector_failed=1
    break
  fi

  if [ -f "$TRAINER_FAILED_FLAG" ]; then
    log_ts "$trainer_log_file" "trainer failure detected while collectors running; stopping collectors"
    touch "$SHUTDOWN_FLAG"
    for idx in "${!COLLECTOR_WATCHER_PIDS[@]}"; do
      pid=${COLLECTOR_WATCHER_PIDS[$idx]}
      if [ -n "$pid" ]; then
        kill_process_tree "$pid" "collector_watcher_$idx" 1
      fi
    done
    collector_failed=1
    break
  fi

  sleep 2
done

for pid in "${COLLECTOR_WATCHER_PIDS[@]}"; do
  if [ -n "$pid" ]; then
    if ! wait "$pid" 2>/dev/null; then
      collector_failed=1
    fi
  fi
done

# Notify the trainer that collectors have finished (success or failure)
if [ -n "$COLLECTOR_DONE_FLAG" ]; then
  status="success"
  if [ "$collector_failed" -eq 1 ]; then
    status="failed"
  fi
  echo "$status" > "$COLLECTOR_DONE_FLAG"
  log_ts "$trainer_log_file" "collector run finished with status: $status; flag written"
fi

# Step 5: wait for trainer watcher to finish
trainer_failed=0
if [ -n "$TRAINER_PID" ]; then
  if ! wait "$TRAINER_PID" 2>/dev/null; then
    trainer_failed=1
  fi
  log_ts "${trainer_log_file}" "trainer watcher process (PID ${TRAINER_PID}) exited"
fi

if [ -f "$TRAINER_FAILED_FLAG" ]; then
  trainer_failed=1
  trainer_exit_code=$(cat "$TRAINER_FAILED_FLAG" 2>/dev/null || echo 1)
  log_ts "${trainer_log_file}" "trainer failed permanently (exit_code=${trainer_exit_code})"
fi

# Final status
if [ $collector_failed -eq 1 ]; then
  echo "[parallel] One or more collector workers failed permanently."
  log_ts "${trainer_log_file}" "main script exit with failure (collector_failed=1)"
  exit 1
fi

if [ $trainer_failed -eq 1 ]; then
  echo "[parallel] Trainer failed permanently after retries."
  log_ts "${trainer_log_file}" "main script exit with failure (trainer_failed=1)"
  exit 1
fi

log_ts "${trainer_log_file}" "main script finished successfully"
echo "[parallel] finished."
