#!/usr/bin/env bash
set -euo pipefail

# Defaults mirror scripts/run_train_and_eval.sh; finetuner may be a list.
EGO="sparsedrive_scorer"
CBV="scenario"
ROUTE="bench2drive10"
SEED=0
TRAIN_REPETITIONS=20
EVAL_RUNS=1
COLLECTOR_GPUS="4"
TRAIN_GPUS="5"
FROM_SCRATCH=false
RECORD_VIDEO=false
FINETUNERS=()

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CLEAN_WORKER_CARLA_SCRIPT="${SCRIPT_DIR}/clean_worker_carla.sh"

usage() {
  cat <<EOF
Usage: $0 [options] [finetuner ...]
  -e <ego>             (default: ${EGO})
  -c <cbv>             (default: ${CBV})
  -f <fine_tuner>      can be passed multiple times or as comma-separated list
  -p <route_name>      (default: ${ROUTE})
  -s <seed>            (default: ${SEED})
  -t <train_repetitions> (default: ${TRAIN_REPETITIONS})
  -r <eval_runs>       (default: ${EVAL_RUNS})
  -g <collector_gpus>  comma-separated (default: ${COLLECTOR_GPUS})
  -u <trainer_gpus>    comma-separated (default: ${TRAIN_GPUS})
  -S                   from scratch (pass to train/eval)
  -V                   record video during eval
  -h                   show this help

Notes:
  * Finetuners may be provided via -f (multiple times or comma-separated) or as
    positional arguments after the options. They will be run sequentially.
EOF
}

clean_carla_servers() {
  # Always attempt to clean CARLA servers on the collector GPUs; ignore failures.
  if [[ -z "${COLLECTOR_GPUS:-}" ]]; then
    return
  fi
  IFS=',' read -ra gpu_list <<< "$COLLECTOR_GPUS"
  for gpu in "${gpu_list[@]}"; do
    if [[ -f "$CLEAN_WORKER_CARLA_SCRIPT" ]]; then
      bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu" || true
    else
      echo "clean_worker_carla.sh missing; skipped cleanup for GPU $gpu" >&2
    fi
  done
}

add_finetuners() {
  local list=$1
  IFS=',' read -ra fts <<< "$list"
  for ft in "${fts[@]}"; do
    [[ -n "$ft" ]] && FINETUNERS+=("$ft")
  done
}

while getopts ":e:c:f:p:s:t:r:g:u:SVh" opt; do
  case "$opt" in
    e) EGO=$OPTARG ;;
    c) CBV=$OPTARG ;;
    f) add_finetuners "$OPTARG" ;;
    p) ROUTE=$(basename "${OPTARG%.*}") ;;
    s) SEED=$OPTARG ;;
    t) TRAIN_REPETITIONS=$OPTARG ;;
    r) EVAL_RUNS=$OPTARG ;;
    g) COLLECTOR_GPUS=$OPTARG ;;
    u) TRAIN_GPUS=$OPTARG ;;
    S) FROM_SCRATCH=true ;;
    V) RECORD_VIDEO=true ;;
    h) usage; exit 0 ;;
    *) usage; exit 1 ;;
  esac
done
shift $((OPTIND - 1))

# Finetuners to run; append any remaining args.
if [[ $# -gt 0 ]]; then
  FINETUNERS+=("$@")
fi
if [[ ${#FINETUNERS[@]} -eq 0 ]]; then
  FINETUNERS=(grpo reinforce_plus)
fi

CMD_BASE=(bash scripts/run_train_and_eval.sh
  -e "$EGO" -c "$CBV" -p "$ROUTE" -s "$SEED"
  -t "$TRAIN_REPETITIONS" -r "$EVAL_RUNS" -g "$COLLECTOR_GPUS" -u "$TRAIN_GPUS"
)
if [ "$FROM_SCRATCH" = true ]; then
  CMD_BASE+=( -S )
fi
if [ "$RECORD_VIDEO" = true ]; then
  CMD_BASE+=( -V )
fi

child_pid=0

stop_child() {
  if [[ $child_pid -ne 0 ]] && kill -0 "$child_pid" 2>/dev/null; then
    echo "Stopping current run (pid $child_pid)..."
    # Send to the child's process group to ensure its descendants exit.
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
  echo "===> Running finetuner: $finetuner"
  # Run in a new process group so Ctrl+C can stop all descendants cleanly.
  setsid "${CMD_BASE[@]}" -f "$finetuner" &
  child_pid=$!
  set +e
  wait "$child_pid"
  status=$?
  set -e
  child_pid=0
  if [[ $status -ne 0 ]]; then
    echo "Run failed for finetuner $finetuner (exit $status)."
    exit "$status"
  fi
  sleep 30
done

echo "All finetuners completed."
