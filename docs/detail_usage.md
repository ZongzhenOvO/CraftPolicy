## Usage Guide (Detailed)

This document expands the quickstart in the main README with practical, script-oriented workflows.

## 1. End-to-End Workflows (Recommended)

These scripts orchestrate collection, training, and evaluation with sane defaults and automatic retries.

### 1.1 Train + Evaluate a Single Fine-Tuner

Use this when you want one fine-tuner run from data collection through evaluation.

```bash
bash scripts/run_train_and_eval.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft \
  -p bench2drive220 \
  -s 0 \
  -t 1 \
  -r 1 \
  -g 0,1,2,3 \
  -u 4,5,6,7 \
  -S \
  -V
```

Key flags (from the script help):

| Flag | Meaning |
|------|---------|
| `-e` | Ego policy name (e.g., `sparsedrive_scorer`) |
| `-c` | CBV policy name (e.g., `scenario`) |
| `-f` | Fine-tuner (e.g., `craft`, `grpo`, `ppo`, `reinforce_plus`) |
| `-p` | Route set name under `rift/scenario/route` (no `.xml`) |
| `-s` | Random seed |
| `-t` | Training repetitions |
| `-r` | Evaluation runs |
| `-g` | Collector GPUs (comma-separated) |
| `-u` | Trainer GPUs (comma-separated) |
| `-S` | From scratch (wipe existing logs/buffers/checkpoints) |
| `-V` | Record evaluation video |

### 1.2 Train + Evaluate Multiple Fine-Tuners (Sequential)

Runs the same experiment settings for several fine-tuners in sequence.

```bash
bash scripts/run_multi_finetuners.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft,grpo,ppo,reinforce_plus \
  -p bench2drive220 \
  -s 0 \
  -t 1 \
  -r 1 \
  -g 0,1,2,3 \
  -u 4,5,6,7 \
  -S
```

Notes:
| Behavior | Details |
|----------|---------|
| Fine-tuner list | Pass `-f` multiple times or as a comma-separated list; positional finetuners are also supported. |
| Cleanup | The script attempts to clean CARLA servers after each run. |

## 2. Parallel Training / Parallel Evaluation

These scripts expose the inner worker orchestration, useful for debugging or custom routing.

### 2.1 Parallel Training (Collectors + Trainer)

```bash
bash scripts/run_parallel_train.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft \
  -p bench2drive220 \
  -s 0 \
  -r 1 \
  -g 0,1,2,3 \
  -u 4,5,6,7 \
  -V \
  -S
```

Common flags:

| Flag | Meaning |
|------|---------|
| `-t` | Max retries per collector worker |
| `-N` | Disable resume (fresh run) |
| `-V` | Record videos during collection |
| `-S` | From scratch (wipe logs/buffers/ckpt) |

### 2.2 Parallel Evaluation

```bash
bash scripts/run_parallel_eval.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft \
  -p bench2drive220 \
  -s 0 \
  -T 1 \
  -r 1 \
  -g 0,1,2,3 \
  -R \
  -V
```

Common flags:

| Flag | Meaning |
|------|---------|
| `-t` | Max retries per evaluator worker |
| `-T` | Training repetitions used in checkpoint tag |
| `-P` | Train route name used to resolve a cross-route checkpoint |
| `-R` | Save merged evaluation metrics and per-route artifacts |
| `-N` | Disable resume |
| `-E` | Use ego pretrained checkpoint |
| `-C` | Use CBV pretrained checkpoint |
| `-S` | From scratch (wipe eval directory) |

### 2.3 Parallel Eval for Multiple Fine-Tuners

```bash
bash scripts/run_multi_parallel_eval.sh \
  -e sparsedrive_scorer \
  -c scenario \
  -f craft,grpo,ppo,reinforce_plus \
  -p bench2drive220 \
  -s 0 \
  -T 1 \
  -r 1 \
  -g 0,1,2,3
```

## 3. Single-Process Debugging (Direct Runner)

Use the Python runner directly for small sanity checks or debugging single-worker behavior.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run.py \
  --ego_cfg sparsedrive_scorer.yaml \
  --cbv_cfg scenario.yaml \
  --ego_fine_tuner craft \
  --mode eval \
  --seed 0 \
  --record_video \
  --save_eval_result
```

Common `scripts/run.py` arguments:

| Argument | Description |
|----------|-------------|
| `--ego_cfg` | Ego policy config under `rift/ego/config`. |
| `--cbv_cfg` | CBV config under `rift/cbv/planning/config`. |
| `--ego_fine_tuner` | Fine-tuner name used for outputs and checkpoint tags. |
| `--mode` | `collect_data`, `eval`, or `train_cbv`. |
| `--routes` | Explicit route XML path. |
| `--route_name` | Logical route name used in output tags. |
| `--train_route_name` | Training route tag for cross-route checkpoint resolution. |
| `--train_repetitions` | Route repetitions used in checkpoint/output tags. |
| `--eval_runs` | Evaluation repetitions per route. |
| `--record_video` | Save rendered videos. |
| `--save_eval_result` | Save evaluation artifacts and metrics. |
| `--no_resume` | Disable resume (fresh run). |

## 4. Manual Collection + Training

### 4.1 Rollout Data Collection

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/run.py \
  --ego_cfg sparsedrive_scorer.yaml \
  --cbv_cfg scenario.yaml \
  --ego_fine_tuner craft \
  --mode collect_data \
  -s 0 \
  --train_repetitions 1
```

### 4.2 Fine-Tuner Training (Standalone)

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python rift/ego/fine_tuner/train.py \
  --ego_cfg sparsedrive_scorer.yaml \
  --cbv_cfg scenario.yaml \
  --ego_fine_tuner craft \
  --buffer_root "data/rollout_data/sparsedrive_scorer-scenario-seed0/bench2drive220-craft_finetuner" \
  --devices 1 \
  --strategy auto \
  --keep_buffers \
  --min_files 1 \
  --route_name bench2drive220
```

Multi-GPU (DDP):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python rift/ego/fine_tuner/train.py \
  --ego_cfg sparsedrive_scorer.yaml \
  --cbv_cfg scenario.yaml \
  --ego_fine_tuner craft \
  --buffer_root "data/rollout_data/sparsedrive_scorer-scenario-seed0/bench2drive220-craft_finetuner" \
  --devices 4 \
  --strategy ddp \
  --keep_buffers \
  --min_files 4 \
  --route_name bench2drive220
```

## 5. Example Batch Script

The script [scripts/multi_run.sh](scripts/multi_run.sh) shows how to chain multiple evaluations with pauses between runs. Use it as a template for custom batch orchestration.

## 6. Output Locations (Common)

| Output | Path pattern |
|--------|--------------|
| Rollout buffers | `data/rollout_data/<ego>-<cbv>-seed<seed>/<route>x<reps>-<finetuner>_finetuner` |
| Collection logs | `log/collect_data/<ego>-<cbv>-seed<seed>/<route>x<reps>-<finetuner>_finetuner` |
| Training logs | `log/train_ego/<ego>-<cbv>-seed<seed>/<route>x<reps>-<finetuner>_finetuner` |
| Fine-tuned checkpoints | `rift/ego/model_ckpt/<ego>/<route>x<reps>-<finetuner>_finetuner-<cbv>-seed<seed>` |
| Evaluation logs | `log/eval/<ego>-<cbv>-seed<seed>/<route>x<T>-<finetuner>_finetuner` for the default `eval_runs=1` same-route case. For `eval_runs>1` or cross-route evaluation, the suffix becomes `<eval_route_tag>-train_<train_route>x<T>-<finetuner>_finetuner`. |

## 7. Create Extra Training Routes

```bash
# get the full data from LEAD
python tools/merge_data_route.py

# exclude LEAD Town13 and Town15 data
python tools/merge_data_route.py --exclude-towns Town13 Town15
```
