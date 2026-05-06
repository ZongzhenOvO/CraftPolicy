#!/bin/bash

# Orchestrate training then evaluation with shared configs.
set -euo pipefail

ABORT=0
CURRENT_CHILD=""

terminate_group() {
  local pid=$1
  [ -z "$pid" ] && return
  if kill -0 "$pid" 2>/dev/null; then
    # Target the child's process group so its descendants exit.
    kill -INT "-$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null || true
    sleep 1
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    sleep 1
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
}

on_signal() {
  ABORT=1
  terminate_group "$CURRENT_CHILD"
  wait "$CURRENT_CHILD" 2>/dev/null || true
  exit 130
}

trap on_signal SIGINT SIGTERM

# Defaults
EGO="sparsedrive_scorer"
CBV="scenario"
FINE_TUNER="grpo"
ROUTE="bench2drive10"
SEED=0
TRAIN_REPETITIONS=1
EVAL_RUNS=1
TRAIN_G="4"          # collector GPUs
TRAIN_U="5"          # trainer GPUs
FROM_SCRATCH=false
RECORD_VIDEO=false

usage() {
  cat <<EOF
Usage: $0 [options]
  -e <ego>             (default: ${EGO})
  -c <cbv>             (default: ${CBV})
  -f <fine_tuner>      (default: ${FINE_TUNER})
  -p <route_name>      (default: ${ROUTE})
  -s <seed>            (default: ${SEED})
  -t <train_repetitions> (default: ${TRAIN_REPETITIONS})
  -r <eval_runs>       (default: ${EVAL_RUNS})
  -g <collector_gpus>  comma-separated (default: ${TRAIN_G})
  -u <trainer_gpus>    comma-separated (default: ${TRAIN_U})
  -S                   from scratch (pass to both train/eval)
  -V                   record video during eval
  -h                   show this help

Notes:
  * Eval GPU list is the union of -g and -u (order preserved, duplicates removed).
  * This script first runs training, then evaluation.
EOF
}

while getopts ":e:c:f:p:s:t:r:g:u:SVh" opt; do
  case ${opt} in
    e) EGO=$OPTARG ;;
    c) CBV=$OPTARG ;;
    f) FINE_TUNER=$OPTARG ;;
    p) ROUTE=$(basename "${OPTARG%.*}") ;;
    s) SEED=$OPTARG ;;
    t) TRAIN_REPETITIONS=$OPTARG ;;
    r) EVAL_RUNS=$OPTARG ;;
    g) TRAIN_G=$OPTARG ;;
    u) TRAIN_U=$OPTARG ;;
    S) FROM_SCRATCH=true ;;
    V) RECORD_VIDEO=true ;;
    h) usage; exit 0 ;;
    *) usage; exit 1 ;;
  esac
done

# Build eval GPU list = union of train collector and trainer GPUs
IFS=',' read -ra g_list <<< "$TRAIN_G"
IFS=',' read -ra u_list <<< "$TRAIN_U"
seen=()
eval_gpus=()
add_gpu() {
  local gpu=$1
  for s in "${seen[@]:-}"; do
    if [[ "$s" == "$gpu" ]]; then
      return
    fi
  done
  seen+=("$gpu")
  eval_gpus+=("$gpu")
}
for g in "${g_list[@]}"; do add_gpu "$g"; done
for g in "${u_list[@]}"; do add_gpu "$g"; done
EVAL_G=$(IFS=','; echo "${eval_gpus[*]}")

TRAIN_CMD=("bash" "scripts/run_parallel_train.sh"
  -e "$EGO" -c "$CBV" -f "$FINE_TUNER" -p "$ROUTE" -s "$SEED"
  -r "$TRAIN_REPETITIONS" -g "$TRAIN_G" -u "$TRAIN_U"
)
EVAL_CMD=("bash" "scripts/run_parallel_eval.sh"
  -e "$EGO" -c "$CBV" -f "$FINE_TUNER" -p "$ROUTE" -s "$SEED"
  -T "$TRAIN_REPETITIONS" -r "$EVAL_RUNS" -g "$EVAL_G"
)

if [ "$FROM_SCRATCH" = true ]; then
  TRAIN_CMD+=( -S )
  EVAL_CMD+=( -S )
fi
if [ "$RECORD_VIDEO" = true ]; then
  EVAL_CMD+=( -V )
fi

echo "[orchestrator] Training command: ${TRAIN_CMD[*]}"
setsid "${TRAIN_CMD[@]}" &
CURRENT_CHILD=$!
set +e
wait "$CURRENT_CHILD"
train_status=$?
set -e
CURRENT_CHILD=""

if [ "$ABORT" -eq 1 ]; then
  echo "[orchestrator] Aborted during training; skipping eval."
  exit 130
fi

if [ $train_status -ne 0 ]; then
  echo "[orchestrator] Training failed with exit code $train_status; skipping eval."
  exit $train_status
fi

sleep 20

echo "[orchestrator] Evaluation command: ${EVAL_CMD[*]}"
setsid "${EVAL_CMD[@]}" &
CURRENT_CHILD=$!
set +e
wait "$CURRENT_CHILD"
eval_status=$?
set -e
CURRENT_CHILD=""

if [ "$ABORT" -eq 1 ]; then
  echo "[orchestrator] Aborted during eval."
  exit 130
fi

if [ $eval_status -ne 0 ]; then
  echo "[orchestrator] Evaluation failed with exit code $eval_status."
  exit $eval_status
fi

echo "[orchestrator] Done."
