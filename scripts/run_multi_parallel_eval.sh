#!/usr/bin/env bash
set -euo pipefail

# Sequentially run parallel eval for multiple finetuners.
# This script is analogous to scripts/run_multi_finetuners.sh,
# but focuses on evaluation only.

EGO="pdm_lite"
CBV="scenario"
ROUTE="bench2drive220"
TRAIN_ROUTE_NAME=""
SEED=0
TRAIN_REPETITIONS=1
EVAL_RUNS=1
EVAL_GPUS="1,2,3,4"
MAX_RETRIES=3
RECORD_VIDEO=false
RESUME=true
USE_EGO_PRE_CKPT=false
USE_CBV_PRE_CKPT=false
FROM_SCRATCH=false
FINETUNERS=()

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
RUN_PARALLEL_EVAL_SCRIPT="${SCRIPT_DIR}/run_parallel_eval.sh"
CLEAN_WORKER_CARLA_SCRIPT="${SCRIPT_DIR}/clean_worker_carla.sh"

usage() {
  cat <<EOF
Usage: $0 [options] [finetuner ...]
  -e <ego>               (default: ${EGO})
  -c <cbv>               (default: ${CBV})
  -f <fine_tuner>        can be passed multiple times or as comma-separated list
  -p <route_name>        eval route name (default: ${ROUTE})
  -P <train_route_name>  optional train route name tag (default: empty)
  -s <seed>              (default: ${SEED})
  -t <max_retries>       worker max retries (default: ${MAX_RETRIES})
  -T <train_repetitions> (default: ${TRAIN_REPETITIONS})
  -r <eval_runs>         (default: ${EVAL_RUNS})
  -g <eval_gpus>         comma-separated evaluator GPUs (default: ${EVAL_GPUS})
  -V                     record video during eval
  -N                     no resume
  -E                     use ego pretrained ckpt
  -C                     use cbv pretrained ckpt
  -S                     from scratch (clear eval dir for each finetuner run)
  -h                     show this help

Notes:
  * Finetuners may be provided via -f (multiple times or comma-separated)
    or as positional arguments after options.
  * Finetuners are executed sequentially.
EOF
}

add_finetuners() {
  local list=$1
  IFS=',' read -ra fts <<< "$list"
  for ft in "${fts[@]}"; do
    [[ -n "$ft" ]] && FINETUNERS+=("$ft")
  done
}

clean_carla_servers() {
  # Best-effort cleanup for evaluator GPUs.
  if [[ -z "${EVAL_GPUS:-}" ]]; then
    return
  fi

  IFS=',' read -ra gpu_list <<< "$EVAL_GPUS"
  for gpu in "${gpu_list[@]}"; do
    if [[ -f "$CLEAN_WORKER_CARLA_SCRIPT" ]]; then
      bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu" || true
    else
      echo "clean_worker_carla.sh missing; skipped cleanup for GPU $gpu" >&2
    fi
  done
}

while getopts ":e:c:f:p:P:s:t:T:r:g:VNECSh" opt; do
  case "$opt" in
    e) EGO=$OPTARG ;;
    c) CBV=$OPTARG ;;
    f) add_finetuners "$OPTARG" ;;
    p) ROUTE=$(basename "${OPTARG%.*}") ;;
    P) TRAIN_ROUTE_NAME=$(basename "${OPTARG%.*}") ;;
    s) SEED=$OPTARG ;;
    t) MAX_RETRIES=$OPTARG ;;
    T) TRAIN_REPETITIONS=$OPTARG ;;
    r) EVAL_RUNS=$OPTARG ;;
    g) EVAL_GPUS=$OPTARG ;;
    V) RECORD_VIDEO=true ;;
    N) RESUME=false ;;
    E) USE_EGO_PRE_CKPT=true ;;
    C) USE_CBV_PRE_CKPT=true ;;
    S) FROM_SCRATCH=true ;;
    h) usage; exit 0 ;;
    *) usage; exit 1 ;;
  esac
done
shift $((OPTIND - 1))

# Append positional finetuners.
if [[ $# -gt 0 ]]; then
  FINETUNERS+=("$@")
fi

# Default finetuner list if not provided.
if [[ ${#FINETUNERS[@]} -eq 0 ]]; then
  FINETUNERS=(grpo reinforce_plus)
fi

if [[ ! -f "$RUN_PARALLEL_EVAL_SCRIPT" ]]; then
  echo "Missing script: $RUN_PARALLEL_EVAL_SCRIPT" >&2
  exit 1
fi

CMD_BASE=(bash "$RUN_PARALLEL_EVAL_SCRIPT"
  -e "$EGO" -c "$CBV" -p "$ROUTE" -s "$SEED"
  -t "$MAX_RETRIES" -T "$TRAIN_REPETITIONS" -r "$EVAL_RUNS" -g "$EVAL_GPUS"
)
if [[ -n "$TRAIN_ROUTE_NAME" ]]; then
  CMD_BASE+=( -P "$TRAIN_ROUTE_NAME" )
fi
if [[ "$RECORD_VIDEO" == true ]]; then
  CMD_BASE+=( -V )
fi
if [[ "$RESUME" == false ]]; then
  CMD_BASE+=( -N )
fi
if [[ "$USE_EGO_PRE_CKPT" == true ]]; then
  CMD_BASE+=( -E )
fi
if [[ "$USE_CBV_PRE_CKPT" == true ]]; then
  CMD_BASE+=( -C )
fi
if [[ "$FROM_SCRATCH" == true ]]; then
  CMD_BASE+=( -S )
fi

child_pid=0

stop_child() {
  if [[ $child_pid -ne 0 ]] && kill -0 "$child_pid" 2>/dev/null; then
    echo "Stopping current eval run (pid $child_pid)..."

    # run_parallel_eval.sh launches its own process tree; stop the group first.
    kill -INT "-$child_pid" 2>/dev/null || kill -INT "$child_pid" 2>/dev/null || true
    for _ in {1..8}; do
      if ! kill -0 "$child_pid" 2>/dev/null; then break; fi
      sleep 1
    done

    if kill -0 "$child_pid" 2>/dev/null; then
      kill -TERM "-$child_pid" 2>/dev/null || kill -TERM "$child_pid" 2>/dev/null || true
      for _ in {1..5}; do
        if ! kill -0 "$child_pid" 2>/dev/null; then break; fi
        sleep 1
      done
    fi

    if kill -0 "$child_pid" 2>/dev/null; then
      kill -KILL "-$child_pid" 2>/dev/null || kill -KILL "$child_pid" 2>/dev/null || true
    fi

    wait "$child_pid" 2>/dev/null || true
  fi

  clean_carla_servers
  exit 130
}
trap stop_child INT TERM

for finetuner in "${FINETUNERS[@]}"; do
  echo "===> Running parallel eval for finetuner: $finetuner"

  # New process group enables robust Ctrl+C propagation to descendants.
  setsid "${CMD_BASE[@]}" -f "$finetuner" &
  child_pid=$!

  set +e
  wait "$child_pid"
  status=$?
  set -e

  child_pid=0

  if [[ $status -ne 0 ]]; then
    echo "Parallel eval failed for finetuner $finetuner (exit $status)."
    clean_carla_servers
    exit "$status"
  fi

  sleep 10
done

echo "All finetuners parallel eval completed."
