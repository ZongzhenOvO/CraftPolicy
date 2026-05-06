#!/bin/bash

# Parallel evaluator: launch multiple evaluation workers on different GPUs,
# restart on failure, and merge their results.
set -euo pipefail

# Absolute paths
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CLEAN_WORKER_CARLA_SCRIPT="${SCRIPT_DIR}/clean_worker_carla.sh"
ROOT_PGID=$(ps -o pgid= $$ 2>/dev/null | tr -d ' ')

# Restart policy
MAX_RETRIES=3
RESTART_DELAY=20

# Base route config (will be split per worker)
ROUTE_DIR_PREFIX="rift/scenario/route"
DEFAULT_ROUTE_NAME="bench2drive220"
ROUTE_NAME=$(basename "${DEFAULT_ROUTE_NAME%.*}")
BASE_ROUTE="${ROUTE_DIR_PREFIX}/${ROUTE_NAME}"

# Basic experiment configs
EGO=pdm_lite
CBV=scenario
FINE_TUNER=rift
TRAIN_REPETITIONS=1
EVAL_RUNS=1
SEED=0
RECORD_VIDEO=false
SAVE_EVAL_RESULT=false
RESUME=true
USE_EGO_PRE_CKPT=false
USE_CBV_PRE_CKPT=false
FROM_SCRATCH=false
TRAIN_ROUTE_NAME=""

# GPU settings for evaluators
EVAL_GPU_LIST=(1 2 3 4)
EVAL_GPU_NUM=${#EVAL_GPU_LIST[@]}

# Arrays / variables to track PIDs
declare -a EVAL_WATCHER_PIDS=()
QUIET_SHUTDOWN=1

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
			# Fallback: target direct children, then the pid.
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

log_ts() {
	local file=$1; shift
	[ -n "$file" ] && echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$file"
}

clean_worker_carla() {
	local gpu_id=$1
	local quiet=${2:-0}
	if [ -f "$CLEAN_WORKER_CARLA_SCRIPT" ]; then
		if [ "$quiet" -eq 1 ]; then
			bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu_id" >> "${EVAL_LOG_DIR}/cleanup.log" 2>&1
		else
			bash "$CLEAN_WORKER_CARLA_SCRIPT" "$gpu_id"
		fi
	else
		if [ "$quiet" -ne 1 ]; then
			echo -e "\033[33m clean_worker_carla.sh missing; skipped GPU $gpu_id cleanup. \033[0m"
		fi
	fi
}


usage() {
	echo "Usage: $0 [-t max_retries] [-e EGO] [-c CBV] [-f FINE_TUNER] [-T TRAIN_REPETITIONS] [-r EVAL_RUNS] [-s SEED] [-p ROUTE_NAME] [-P TRAIN_ROUTE_NAME] [-g GPU_LIST] [-V(record_video)] [-R(save_eval_result)] [-N(no_resume)] [-E(use_ego_pre_ckpt)] [-C(use_cbv_pre_ckpt)] [-S(from_scratch)]" 1>&2
	exit 1
}

while getopts "t:e:c:f:T:r:s:p:P:g:VRNECS" opt; do
	case ${opt} in
		t) MAX_RETRIES=$OPTARG ;;
		e) EGO=$OPTARG ;;
		c) CBV=$OPTARG ;;
		f) FINE_TUNER=$OPTARG ;;
		T) TRAIN_REPETITIONS=$OPTARG ;;
		r) EVAL_RUNS=$OPTARG ;;
		s) SEED=$OPTARG ;;
		p) ROUTE_NAME=$(basename "${OPTARG%.*}"); BASE_ROUTE="${ROUTE_DIR_PREFIX}/${ROUTE_NAME}" ;;
		P) TRAIN_ROUTE_NAME=$(basename "${OPTARG%.*}") ;;
		g) IFS=',' read -ra EVAL_GPU_LIST <<< "$OPTARG"; EVAL_GPU_NUM=${#EVAL_GPU_LIST[@]} ;;
		V) RECORD_VIDEO=true ;;
		R) SAVE_EVAL_RESULT=true ;;
		N) RESUME=false ;;
		E) USE_EGO_PRE_CKPT=true ;;
		C) USE_CBV_PRE_CKPT=true ;;
		S) FROM_SCRATCH=true ;;
		*) usage ;;
	 esac
done

if [ "$EVAL_RUNS" != "1" ]; then
	ROUTE_TAG="${ROUTE_NAME}x${EVAL_RUNS}"
else
	ROUTE_TAG="${ROUTE_NAME}x${TRAIN_REPETITIONS}"
fi
TRAIN_ROUTE_EFFECTIVE="${TRAIN_ROUTE_NAME:-$ROUTE_NAME}"
TRAIN_ROUTE_TAG="${TRAIN_ROUTE_EFFECTIVE}x${TRAIN_REPETITIONS}"

if [ "$USE_EGO_PRE_CKPT" = true ]; then
	EVAL_LOG_DIR="log/eval/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-pretrained"
else
	if [ "$TRAIN_ROUTE_EFFECTIVE" != "$ROUTE_NAME" ] || [ "$EVAL_RUNS" != "1" ]; then
		EVAL_LOG_DIR="log/eval/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-train_${TRAIN_ROUTE_TAG}-${FINE_TUNER}_finetuner"
	else
		EVAL_LOG_DIR="log/eval/${EGO}-${CBV}-seed${SEED}/${ROUTE_TAG}-${FINE_TUNER}_finetuner"
	fi
fi
ROUTE_DIR="${EVAL_LOG_DIR}/routes"
MERGE_LOG_FILE="${EVAL_LOG_DIR}/merge.log"
SHUTDOWN_FLAG="${EVAL_LOG_DIR}/shutdown.flag"

if [ "$FROM_SCRATCH" = true ]; then
	echo -e "\033[33m[from_scratch] Removing existing evaluation logs at ${EVAL_LOG_DIR}\033[0m"
	rm -rf "${EVAL_LOG_DIR}"
fi

mkdir -p "$EVAL_LOG_DIR" "$ROUTE_DIR"
touch "${EVAL_LOG_DIR}/cleanup.log"
rm -f "$SHUTDOWN_FLAG"

cleanup() {
	echo "Caught signal, stopping evaluators..."
	QUIET_SHUTDOWN=1
	local exit_code=${1:-130}
	touch "$SHUTDOWN_FLAG"

	for idx in "${!EVAL_WATCHER_PIDS[@]}"; do
		pid=${EVAL_WATCHER_PIDS[$idx]}
		if [ -n "$pid" ]; then
			kill_process_tree "$pid" "evaluator_watcher_$idx" 1
		fi
	done
	for gpu in "${EVAL_GPU_LIST[@]}"; do
		clean_worker_carla "$gpu" 1
	done

	wait 2>/dev/null || true
	exit $exit_code
}
trap 'cleanup 130' SIGINT SIGTERM

run_eval_worker() {
	local worker_idx=$1
	local gpu_rank=${EVAL_GPU_LIST[$worker_idx]}
	local routes="${ROUTE_DIR}/${ROUTE_NAME}_${worker_idx}.xml"
	local worker_dir="${EVAL_LOG_DIR}/worker_${worker_idx}"
	local log_file="${worker_dir}/eval.log"
	local retries=0
	local python_pid=""
	local worker_label="worker_${worker_idx}"
	local render_args=()
	local save_result_args=()
	local resume_args=()
	local ckpt_args=()
	local train_route_args=()
	mkdir -p "$worker_dir"
	if [ "$RESUME" = true ]; then
		touch "$log_file"
		log_ts "$log_file" "--- resume run: watcher started for ${worker_label} on GPU ${gpu_rank} ---"
	else
		: > "$log_file"
		log_ts "$log_file" "watcher started for ${worker_label} on GPU ${gpu_rank}"
	fi

	if [ "$RECORD_VIDEO" = true ]; then
		render_args+=(--record_video)
	fi

	if [ "$SAVE_EVAL_RESULT" = true ]; then
		save_result_args+=(--save_eval_result)
	fi

	if [ "$RESUME" = false ]; then
		resume_args+=(--no_resume)
	fi

	if [ "$USE_EGO_PRE_CKPT" = true ]; then
		ckpt_args+=(--use_ego_pre_ckpt)
	fi

	if [ "$USE_CBV_PRE_CKPT" = true ]; then
		ckpt_args+=(--use_cbv_pre_ckpt)
	fi

	if [ -n "$TRAIN_ROUTE_NAME" ]; then
		train_route_args+=(--train_route_name "$TRAIN_ROUTE_NAME")
	fi

	trap "log_ts \"$log_file\" \"${worker_label} received signal; shutting down\"; touch \"$SHUTDOWN_FLAG\"; if [ -n \"$python_pid\" ] && ps -p \"$python_pid\" > /dev/null 2>&1; then kill_process_tree \"$python_pid\" \"$worker_label\" \"$QUIET_SHUTDOWN\"; clean_worker_carla \"$gpu_rank\" \"$QUIET_SHUTDOWN\"; fi; exit 0" SIGINT SIGTERM

	while true; do
		if [ -f "$SHUTDOWN_FLAG" ]; then
			log_ts "$log_file" "${worker_label} shutdown flag detected before launch; exiting"
			break
		fi

		echo -e "\033[34m Starting evaluator $worker_idx on GPU $gpu_rank (attempt $((retries+1))) \033[0m"
		log_ts "$log_file" "${worker_label} starting evaluator on GPU ${gpu_rank} (attempt $((retries+1)))"

		cmd=(python -u scripts/run.py
			--ego_cfg ${EGO}.yaml
			--cbv_cfg ${CBV}.yaml
			--ego_fine_tuner ${FINE_TUNER}
			--mode eval
			--train_repetitions ${TRAIN_REPETITIONS}
			--eval_runs ${EVAL_RUNS}
			--routes "${routes}"
			--route_name "${ROUTE_NAME}"
			--seed ${SEED}
			--worker_id ${worker_idx}
		)
		cmd+=("${render_args[@]}")
		cmd+=("${save_result_args[@]}")
		cmd+=("${resume_args[@]}")
		cmd+=("${ckpt_args[@]}")
		cmd+=("${train_route_args[@]}")

		CUDA_VISIBLE_DEVICES=${gpu_rank} setsid "${cmd[@]}" >> "$log_file" 2>&1 &

		python_pid=$!
		set +e
		wait $python_pid 2>/dev/null
		exit_code=$?
		set -e

		if [ -f "$SHUTDOWN_FLAG" ]; then
			log_ts "$log_file" "${worker_label} shutdown flag detected after exit code ${exit_code}; exiting without retry"
			break
		fi

		if [ $exit_code -eq 0 ]; then
			echo -e "\033[32m Evaluator worker $worker_idx completed successfully. \033[0m"
			log_ts "$log_file" "${worker_label} evaluator completed successfully (exit 0)"
			break
		fi

		echo -e "\033[31m Evaluator worker $worker_idx exited with status $exit_code. \033[0m"
		log_ts "$log_file" "${worker_label} evaluator exited with status ${exit_code}"
		kill_process_tree "$python_pid" "$worker_label"
		clean_worker_carla "$gpu_rank"
		python_pid=""

		retries=$((retries + 1))
		if [ $retries -gt $MAX_RETRIES ]; then
			echo -e "\033[31m Evaluator worker $worker_idx exceeded max retries ($MAX_RETRIES). Giving up. \033[0m"
			log_ts "$log_file" "${worker_label} exceeded max retries (${MAX_RETRIES}); giving up"
			return 1
		fi

		echo -e "\033[33m Evaluator worker $worker_idx restarting in ${RESTART_DELAY}s (retry $retries/$MAX_RETRIES). \033[0m"
		if [ -f "$SHUTDOWN_FLAG" ]; then
			log_ts "$log_file" "${worker_label} shutdown flag detected before retry; exiting"
			break
		fi
		sleep "$RESTART_DELAY"
	done

	return 0
}

echo -e "****************************\033[33m Attention \033[0m ****************************"
echo -e "\033[33m Splitting route file ${BASE_ROUTE} \033[0m"
python tools/split_xml.py "$BASE_ROUTE" "$ROUTE_DIR" $EVAL_GPU_NUM
echo -e "\033[32m Splitting complete. \033[0m"

echo -e "\033[32m EVAL_GPU_LIST: ${EVAL_GPU_LIST[@]} \033[0m"
echo -e "***********************************************************************************"

for ((i=0; i<$EVAL_GPU_NUM; i++ )); do
	run_eval_worker "$i" &
	EVAL_WATCHER_PIDS[$i]=$!
	sleep 5
done

echo "[parallel-eval] all evaluator workers launched."

eval_failed=0
for pid in "${EVAL_WATCHER_PIDS[@]}"; do
	if [ -n "$pid" ]; then
		if ! wait "$pid" 2>/dev/null; then
			eval_failed=1
		fi
	fi
done

if [ $eval_failed -eq 1 ]; then
	echo "[parallel-eval] One or more evaluator workers failed permanently."
	exit 1
fi

echo "[parallel-eval] merging evaluation outputs..."
python scripts/merge_eval_results.py --eval_dir "$EVAL_LOG_DIR" --output_dir "$EVAL_LOG_DIR" >> "$MERGE_LOG_FILE" 2>&1
echo "[parallel-eval] finished."
