# VAD 后训练与闭环评估

本归档记录 `vad_b2d_base.pth` 的预训练基线及 PPO、CRAFT、GRPO 后训练实验。[实验清单](manifest.json)关联每次评估的 checkpoint、训练与评估 seed、配置、分片、逐路线结果和 SHA-256。

从头运行实验请使用 [VAD B2D 复现教程](../../docs/vad_b2d_reproduction.md)。

## 历史结果

评估使用 CraftPolicy 的 Bench2Drive*、CARLA 0.9.16、10 Hz 和 `scenario` 交通配置。每次评估覆盖 220 条唯一路线，每条路线运行一次。DS 为平均 Driving Score，SR 为无违规成功率，RC 为平均路线完成率，IP 为平均违规惩罚因子。

| Run | 分片数 | DS | SR | RC | IP |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pretrained-eval-seed0](runs/pretrained-eval-seed0/simulation_results.json) | 4 | 43.76 | 13.18% (29/220) | 55.32% | 0.766 |
| [ppo-iter2-eval-seed0](runs/ppo-iter2-eval-seed0/simulation_results.json) | 8 | 43.55 | 13.64% (30/220) | 54.20% | 0.777 |
| [craft-iter2-eval-seed0](runs/craft-iter2-eval-seed0/simulation_results.json) | 8 | 45.19 | 15.45% (34/220) | 56.24% | 0.774 |
| [craft-iter2-eval-seed1](runs/craft-iter2-eval-seed1/simulation_results.json) | 8 | 44.44 | 15.91% (35/220) | 55.75% | 0.770 |
| [craft-iter2-eval-seed2](runs/craft-iter2-eval-seed2/simulation_results.json) | 8 | 44.65 | 15.45% (34/220) | 55.59% | 0.773 |
| [grpo-iter1-eval-seed0](runs/grpo-iter1-eval-seed0/simulation_results.json) | 6 | 45.40 | 16.82% (37/220) | 56.14% | 0.780 |
| [grpo-iter2-eval-seed0](runs/grpo-iter2-eval-seed0/simulation_results.json) | 4 | 46.52 | 17.27% (38/220) | 57.26% | 0.784 |
| [grpo-iter2-eval-seed1](runs/grpo-iter2-eval-seed1/simulation_results.json) | 6 | 43.10 | 13.18% (29/220) | 54.87% | 0.767 |
| [grpo-iter2-eval-seed2](runs/grpo-iter2-eval-seed2/simulation_results.json) | 6 | 42.91 | 15.00% (33/220) | 54.46% | 0.760 |

CRAFT 和 GRPO 的 iter2 均使用训练 seed 0 的同一份 checkpoint，分别评估 seed 0、1、2。标准差使用三个评估结果的样本标准差。

| 方法 | DS 均值 ± 标准差 | SR 均值 ± 标准差 |
| --- | ---: | ---: |
| craft-iter2 | 44.76 ± 0.39 | 15.61% ± 0.26 pp |
| grpo-iter2 | 44.18 ± 2.03 | 15.15% ± 2.05 pp |

**权重加载限制**。历史后训练评估的 worker 日志记录 `missing=0, unexpected=2`。checkpoint 含 `plan_mode_logit.weight` 和 `.bias`，历史评估使用的 VAD 模型配置未启用该头。这批分数描述历史评估配置下的行为。归档中包含[启用规划头的配置](../../rift/ego/b2d/adzoo/vad/configs/VAD/VAD_craft_inference_b2d.py)，供复测时替换 `rift/ego/config/vad.yaml` 中的 `config_path`。复测时请确认这两个参数已加载，并将结果保存为新 run。各 run 的日志摘录见[实验清单](manifest.json)。

固定评估 seed 时，分片数和分片顺序仍可能影响路线中的交通随机量。`runs/` 下保存了每个 worker 的路线 XML、配置和合并结果。归档配置将本机项目目录改为相对路径，并更新了分片文件引用。历史运行的完整命令和精确代码快照尚未确认，清单以 `null` 表示。`published_code_commit` 指本次归档中迁移的代码提交。

## 下载基础权重

从 [Bench2DriveZoo 固定版本下载 `vad_b2d_base.pth`](https://huggingface.co/rethinklab/Bench2DriveZoo/resolve/15ab28ddc1b227efc38cfd2ed2386ae1f9baf92e/vad_b2d_base.pth) 并放到 `rift/ego/b2d/ckpt/vad/`。该目录经过仓库自带的 `ckpt` 软链接。

```bash
weight="$(realpath -m rift/ego/b2d/ckpt/vad/vad_b2d_base.pth)"
mkdir -p "$(dirname "$weight")"
curl --fail --location \
  "https://huggingface.co/rethinklab/Bench2DriveZoo/resolve/15ab28ddc1b227efc38cfd2ed2386ae1f9baf92e/vad_b2d_base.pth" \
  --output "$weight"
printf "%s  %s\n" \
  0f2d48b5c6cdb06d0dffb21612791fe740f3f5c7273b3b5e78e1f19e4a527eab "$weight" | sha256sum -c -
```

后训练 checkpoint 的原文件名、放置路径和 SHA-256 见[实验清单](manifest.json)。这些 checkpoint 当前保存在训练工作区。

## 查阅配置和重算报告

- [PPO 后训练指南](../../docs/ppo_vad_finetune_guide.md)与[训练配置](training/ppo/iter2.yaml)
- [CRAFT 多 seed 结果](../../docs/craft_vad_multiseed_results.md)、[早期 BN 消融记录](../../docs/vad_craft_finetune_results.md)与[训练配置](training/craft/iter2.yaml)
- [GRPO 训练与评估](../../docs/grpo_vad_training_results.md)及 [iter1](training/grpo/iter1.yaml)、[iter2](training/grpo/iter2.yaml) 训练配置

在仓库根目录从任一逐路线 JSON 重算报告：

```bash
python3 tools/analyze_eval_result.py \
  --result experiments/vad_b2d/runs/craft-iter2-eval-seed0/simulation_results.json \
  --out /tmp/vad-b2d-craft-iter2-seed0-report
```

## 版本和回退

- `vad-b2d-v0.1.0` 固定本归档。新增评估使用新 run ID 和版本标签。
- `vad-b2d-pre-release-v0.1.0` 固定合并前 fork 的 `main`，即 `2eed26a6284ff78483c5832366ccc7d454fbbf9b`。
- `vad-b2d-before-v0.1.0` 保留整理发布时最初的基线 `2ff9ab6c80440fced61d85e0b0fde8cac33c20d0`。

在干净 checkout 中拉取标签，再检出发布前版本：

```bash
git fetch origin --tags
git switch --detach vad-b2d-pre-release-v0.1.0
```

回到本次发布版本时，执行 `git switch --detach vad-b2d-v0.1.0`。如果需要撤销 fork 的 `main` 上的整个发布，从最新 `main` 建回退分支，运行 `git revert -m 1 <发布合并提交>`，再通过 PR 合并回退提交。两个历史版本仍可通过各自标签检出。
