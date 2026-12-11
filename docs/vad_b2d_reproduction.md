# 复现 VAD B2D 后训练与闭环评估

本教程用 `vad_b2d_base.pth` 运行预训练基线，从闭环 rollout 训练 VAD 的规划模式选择头，再评估指定的后训练 checkpoint。完整评估采用 CraftPolicy 的 Bench2Drive* 协议，使用 `bench2drive220`、`scenario` 交通流、CARLA 0.9.16 和 10 Hz 控制频率。已有的 [历史结果和归档配置](../experiments/vad_b2d/README.md) 可用于核对数据与设置。

## 1. 准备环境和基础权重

在带 NVIDIA GPU 的 Linux 主机上使用 Python 3.10 和本仓库锁定的 PyTorch 2.0.1／CUDA 11.7 环境。下载并解压发布页中的 Linux 主包和配套地图包。将 `AdditionalMaps_0.9.16.tar.gz` 放进 CARLA 的 `Import/`，再在 CARLA 根目录执行 `bash ImportAssets.sh`。[CARLA 0.9.16 官方发布](https://github.com/carla-simulator/carla/releases/tag/0.9.16)

下面假定 CARLA 解压到 `$HOME/carla-0.9.16`。如果安装在其他位置，只需修改 `CARLA_ROOT`。所有训练和评估命令都从仓库根目录执行。

```bash
git clone --branch vad-b2d-v0.1.1 https://github.com/ZongzhenOvO/CraftPolicy.git
cd CraftPolicy
conda create -n craft-vad python=3.10
conda activate craft-vad

export CARLA_ROOT="$HOME/carla-0.9.16"
export PYTHONPATH="$PWD:$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla${PYTHONPATH:+:$PYTHONPATH}"
test -x "$CARLA_ROOT/CarlaUE4.sh"
python -m pip install "$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl"
python -m pip install -r requirements.txt
python -m pip install -e .
```

然后按 [B2D 安装指南的步骤 1–3](../rift/ego/b2d/README.md#install) 准备 CUDA 编译环境并构建仓库自带的 `mmcv` 扩展。VAD 使用这套 `mmcv`，SparseDrive 和 HiP-AD 专用算子可跳过。若环境缺少 `pyquaternion`，执行 `python -m pip install pyquaternion==0.9.9`。

把 HD map 数据和限速数据解压到项目对应目录。举例来说，Town13 的 HD map 路径应为 `data/map_data/Town13_HD_map.npz`。下载位置见 [项目数据说明](../README.md#-data-and-checkpoints)。

VAD 的 recorder 在导入时会读取 `/usr/share/fonts/truetype/msttcorefonts/times.ttf`，包括未录制视频的运行。如果文件缺失，可在 Ubuntu 安装 `ttf-mscorefonts-installer`。先确认 GPU、CARLA 导航模块和本地 CUDA 扩展可用。

```bash
nvidia-smi
python -c "import carla, torch, mmcv._ext; from agents.navigation.local_planner import RoadOption; from rift.gym_carla.visualization.e2e_recorder import E2ERecorder; assert torch.cuda.is_available(); print(torch.__version__)"
```

下载并校验基础权重。`rift/ego/b2d/ckpt` 是仓库自带的符号链接，`realpath -m` 会解析其实际目标。

```bash
(
  set -euo pipefail
  weight="$(realpath -m rift/ego/b2d/ckpt/vad/vad_b2d_base.pth)"
  mkdir -p "$(dirname "$weight")"
  curl --fail --location --retry 3 \
    https://huggingface.co/rethinklab/Bench2DriveZoo/resolve/15ab28ddc1b227efc38cfd2ed2386ae1f9baf92e/vad_b2d_base.pth \
    --output "$weight.part"
  printf "%s  %s\n" \
    0f2d48b5c6cdb06d0dffb21612791fe740f3f5c7273b3b5e78e1f19e4a527eab "$weight.part" | sha256sum -c -
  mv -- "$weight.part" "$weight"
)
```

## 2. 评估预训练 VAD

先在一张空闲 GPU 上跑仓库自带的 10 条路线，确认相机渲染、CARLA 地图和基础权重都能加载。`-E` 强制读取 `vad.yaml` 的基础权重路径。

```bash
bash scripts/run_parallel_eval.sh \
  -e vad -c scenario -f ppo -p bench2drive10 \
  -s 0 -T 1 -r 1 -g 0 -E
```

环境通过后，运行完整基线。下面的 GPU 列表会启动四个 worker，与已归档的预训练基线分片数一致。按主机的空闲物理 GPU 修改编号，保留分片数和顺序可提高结果的可比性。

```bash
bash scripts/run_parallel_eval.sh \
  -e vad -c scenario -f ppo -p bench2drive220 \
  -s 0 -T 1 -r 1 -g 0,1,2,3 -E

baseline_dir=log/eval/vad-scenario-seed0/bench2drive220x1-pretrained
grep -H -F "Loaded pretrained weights from vad_b2d_base.pth" "$baseline_dir"/worker_*/eval.log
```

完整结果在 `log/eval/vad-scenario-seed0/bench2drive220x1-pretrained/simulation_results.json`。每个 worker 的结果和日志都保存在同一目录下。这里的 `-f ppo` 提供配置上下文，`-E` 让实际加载的权重仍是预训练 VAD。

## 3. 从基础权重做后训练

以下命令启动 CARLA collector 和 Lightning trainer。`method` 可设为 `ppo`、`craft` 或 `grpo`。示例给 collector 和 trainer 分配不同的空闲 GPU，`-r 1` 表示每条路线在采集计划中安排一次。多张训练卡会启用 DDP。

```bash
method=ppo
bash scripts/run_parallel_train.sh \
  -e vad -c scenario -f "$method" -p bench2drive220 \
  -s 0 -r 1 -g 0,1,2,3 -u 4,5,6,7

checkpoint_dir="rift/ego/model_ckpt/vad/bench2drive220x1-${method}_finetuner-scenario-seed0"
find "$checkpoint_dir" -maxdepth 1 -type f -name "iteration=*.ckpt" -print | sort -V
```

训练输出用方法、路线、采集次数和训练 seed 命名。首次运行可使用干净的 checkout，后续用相同设置继续运行时会尝试恢复进度。训练脚本的 `-S` 会删除同组旧日志、rollout 和 checkpoint，只在确认需要丢弃该组产物时使用。每个训练迭代默认跑四个 epoch，实际产生的迭代数随 collector 产出的训练批次而定。

| 产物 | 路径（训练 seed 0） |
| --- | --- |
| 采集日志 | `log/collect_data/vad-scenario-seed0/bench2drive220x1-<method>_finetuner/worker_*/collector.log` |
| 训练日志和实际配置 | `log/train_ego/vad-scenario-seed0/bench2drive220x1-<method>_finetuner/` |
| 后训练 checkpoint | `rift/ego/model_ckpt/vad/bench2drive220x1-<method>_finetuner-scenario-seed0/iteration=*.ckpt` |

要换用其他方法，修改 `method` 后重跑本节。历史运行的 PPO、CRAFT 和 GRPO 超参数见 [训练配置快照](../experiments/vad_b2d/training)。

## 4. 评估指定的后训练 checkpoint

后训练权重来自本节之前的训练，或来自已有 `.ckpt`。示例选择训练 seed 0 的 PPO iteration 2，可按实际产物修改 `method`、`train_seed` 和 `iteration`。如果 checkpoint 由其他机器提供，可将 `candidates` 指定为其绝对路径。

评估使用的规划模型配置会启用 `plan_mode_logit`。下面的子 shell 会临时切换 `vad.yaml` 的模型配置，退出时恢复。运行期间，在这个 checkout 中只运行这一组评估。脚本为所选 checkpoint 建立一个带 SHA-256 前缀的索引目录，`-P` 指向这个目录的命名标签，评估仍使用 `-p bench2drive220` 的实际路线。修改 `eval_seed` 即可拿同一份训练权重运行其他评估 seed。

```bash
(
  set -euo pipefail
  shopt -s nullglob
  method=ppo
  train_seed=0
  iteration=2
  eval_seed=0
  eval_gpus=0,1,2,3

  checkpoint_dir="rift/ego/model_ckpt/vad/bench2drive220x1-${method}_finetuner-scenario-seed${train_seed}"
  candidates=("$checkpoint_dir"/iteration="$iteration"-*.ckpt)
  if (( ${#candidates[@]} != 1 )); then
    echo "Expected one checkpoint for iteration $iteration in $checkpoint_dir" >&2
    printf "Candidate: %s\n" "${candidates[@]}" >&2
    exit 1
  fi
  checkpoint="$(realpath "${candidates[0]}")"
  digest="$(sha256sum "$checkpoint" | cut -d " " -f 1)"
  selection="selected-${digest:0:12}"
  eval_models="rift/ego/model_ckpt/vad/${selection}x1-${method}_finetuner-scenario-seed${eval_seed}"
  mkdir -p "$eval_models"
  staged="$eval_models/$(basename "$checkpoint")"
  if [[ ! -e "$staged" ]]; then
    ln -s "$checkpoint" "$staged"
  fi
  staged_checkpoints=("$eval_models"/*.ckpt)
  test "${#staged_checkpoints[@]}" -eq 1
  test "$(realpath "$staged")" = "$checkpoint"

  ego_config=rift/ego/config/vad.yaml
  backup="$(mktemp)"
  cp -- "$ego_config" "$backup"
  trap 'cp -- "$backup" "$ego_config"; rm -f -- "$backup"' EXIT
  sed -i "s@/VAD_base_e2e_b2d.py@/VAD_craft_inference_b2d.py@" "$ego_config"
  grep -q "^config_path: .*VAD_craft_inference_b2d.py" "$ego_config"

  bash scripts/run_parallel_eval.sh \
    -e vad -c scenario -f "$method" -p bench2drive220 -P "$selection" \
    -s "$eval_seed" -T 1 -r 1 -g "$eval_gpus"

  eval_dir="log/eval/vad-scenario-seed${eval_seed}/bench2drive220x1-train_${selection}x1-${method}_finetuner"
  for worker_log in "$eval_dir"/worker_*/eval.log; do
    grep -H -F "Loaded actor weights from $(basename "$checkpoint") (missing=0, unexpected=0)" "$worker_log"
  done
  test -s "$eval_dir/simulation_results.json"
  printf "Checkpoint SHA-256: %s\nResult: %s/simulation_results.json\n" "$digest" "$eval_dir"
)
```

每个 worker 都应记录选中的 `.ckpt` 文件名和 `missing=0, unexpected=0`。如果日志显示 `Loaded pretrained weights`，说明回退到了基础权重，请检查 `-P`、`-s` 与 checkpoint 索引目录是否对应。如果看到 `unexpected=2`，请检查 worker 的 `config.yaml` 是否使用 `VAD_craft_inference_b2d.py`，并重跑到一个干净的结果目录。历史归档中的后训练成绩是在规划头未启用的配置下采集的。

## 5. 检查结果并生成报告

把 `result` 换成上一节打印的路径即可验证后训练结果。下面用预训练输出作示例。完整基准每次应合并 220 条唯一路线，`Failed` 等已结束的路线结果仍计入统计。

```bash
(
  set -euo pipefail
  result=log/eval/vad-scenario-seed0/bench2drive220x1-pretrained/simulation_results.json
  python - "$result" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
checkpoint = result["_checkpoint"]
records = checkpoint["records"]
assert checkpoint["progress"] == [220, 220], checkpoint["progress"]
assert len(records) == len({route["route_id"] for route in records}) == 220
print("220 complete, unique route records")
PY
  python tools/analyze_eval_result.py --result "$result" --out "$(dirname "$result")/report"
)
```

`report/` 包含 Markdown、HTML 和 CSV。记录 Git 提交、checkpoint SHA-256、训练 seed、评估 seed、CARLA 版本和 worker 分片配置，方便复查。比较基线和后训练时，让两边使用相同的路线、评估 seed、控制频率和分片方式。已公开的历史记录保存在 [`vad-b2d-v0.1.0`](https://github.com/ZongzhenOvO/CraftPolicy/releases/tag/vad-b2d-v0.1.0)。
