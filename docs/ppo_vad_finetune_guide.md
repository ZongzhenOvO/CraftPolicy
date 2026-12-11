# 用 PPO 微调 VAD — 文件改动清单 + 参数说明

> 历史记录。归档结果和权重加载说明见[VAD 实验版本](../experiments/vad_b2d/README.md)。文中的 log 路径用于定位原始运行目录。

本文记录「对 VAD 做 PPO 闭环微调」涉及的文件、需要改的 3 处代码、以及各训练参数的位置与含义。实验环境：CraftPolicy 仓库、CARLA 0.9.16、bench2drive220 路线集。

---

## 1. 项目自带的 PPO 微调基础设施（本来就有，通常不用动）

仓库自带的 "Fine-Tuning Support" 已实现 PPO，核心文件：

| 文件 | 作用 |
| --- | --- |
| `rift/ego/config/vad.yaml` | VAD 的 ego 配置，含 `fine_tuner.ppo` 段（选 reward、可训练层、覆盖参数） |
| `rift/ego/fine_tuner/ppo/ppo_finetuner.py` | `PPOFineTuner` + `PPOContainer`（actor + critic + 冻结的 teacher） |
| `rift/ego/fine_tuner/ppo/ppo_trainer.py` | `LightningTrainer`，PPO 损失 = policy + value + distill + kl |
| `rift/ego/fine_tuner/ppo/ppo_datamodule.py` | `PPODataModule`，GAE 优势计算、特征解码、DataLoader |
| `rift/ego/fine_tuner/config/ppo_training.yaml` | hydra 顶层入口（指定 datamodule / trainer） |
| `rift/ego/fine_tuner/config/custom_trainer/ppo_trainer.yaml` | **训练超参**（lr / epochs / clip / 权重） |
| `rift/ego/fine_tuner/config/datamodule/ppo_datamodule.yaml` | **数据超参**（batch_size / gamma / GAE λ） |
| `rift/ego/b2d/mmcv/models/dense_heads/VAD_head.py` | `plan_mode_logit` 头（6 档速度 mode 选择） |
| `rift/ego/b2d/mmcv/models/detectors/VAD.py` | `forward_fine_tuning`（backbone 无梯度、head 可训练） |
| `rift/ego/b2d/team_code/vad_b2b_agent.py` | agent 的 collect / eval 路径 |

---

## 2. 需要改的 3 处代码（本次实验新增的改动）

`git diff` 里对 PPO 相关文件的改动只有下面三处。

### 2.1 `rift/ego/config/vad.yaml` — 让 critic 可训练

在 `fine_tuner.ppo.trainable_layers` 里加一行：

```yaml
trainable_layers:
- "actor.pts_bbox_head.plan_mode_logit::"
- "critic.net::"   # 新增：PPO 的 value 网络必须可训练
```

**原因**：`freeze_parameters()` 会先冻结所有参数、再按 `trainable_layers` 解冻。原来只解冻 `plan_mode_logit`，导致 critic 被冻死（表现为 `loss_value` 巨大、`explained_variance≈0`）。加上 `critic.net::` 后，可训练参数从 3.1K 涨到 200K。

### 2.2 `rift/ego/fine_tuner/ppo/ppo_trainer.py` — 冻结 BatchNorm（真正生效的补丁）

在 `LightningTrainer` 里加 `on_train_start` 钩子：

```python
def on_train_start(self) -> None:
    from torch.nn.modules.batchnorm import _BatchNorm
    targets = [self.model.actor]
    pretrained = getattr(self.model, "pretrained_actor", None)
    if pretrained is not None:
        targets.append(pretrained)
    for sub in targets:
        for m in sub.modules():
            if isinstance(m, _BatchNorm):
                m.eval()
```

**原因**：多卡训练会自动加 `--sync_batchnorm`，Lightning 的 `convert_sync_batchnorm` 会把 BN 换成新的 `SyncBatchNorm` 并重置成 train 模式，导致 backbone 的 running_mean/var 被污染（craft 退化的根因）。`on_train_start` 在转换**之后**执行，把 BN 置回 eval，锁住统计量。

### 2.3 `rift/ego/fine_tuner/ppo/ppo_finetuner.py` — `train()` 里的 BN eval（冗余但无害）

```python
def train(self, mode=True):
    super().train(mode)
    if self.pretrained_actor is not None:
        self.pretrained_actor.eval()
    for m in self.actor.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.eval()
    return self
```

**说明**：这是第一版补丁，后来发现会被 `convert_sync_batchnorm` 覆盖（时序问题），所以真正生效的是 2.2 的 `on_train_start`。这一处留着无害，可删可不删。

> 一句话总结：**2.1 解决 critic 不学习，2.2 解决 BN 被污染，2.3 是 2.2 的冗余版。**

---

## 3. 训练参数在哪里改

### 3.1 训练超参 → `config/custom_trainer/ppo_trainer.yaml`

| 参数 | 默认 | 含义 |
| --- | ---: | --- |
| `lr` | 1e-4 | 学习率 |
| `min_lr` | 5e-6 | 最小学习率 |
| `epochs` | 4 | 每个迭代训练几轮 |
| `ppo.policy_weight` | 1.0 | 策略梯度权重 |
| `ppo.value_weight` | 0.5 | value 损失权重 |
| `ppo.distill_weight` | 0.5 | 蒸馏（拉向 teacher）权重 |
| `ppo.kl_loss_weight` | 0.1 | KL 约束权重 |
| `ppo.clip_eps` | 0.2 | PPO 裁剪 |
| `ppo.value_clip_eps` | 2.0 | value 裁剪 |
| `ppo.critic_lr_multiplier` | 2.0 | critic 学习率倍数 |

### 3.2 数据 / GAE → `config/datamodule/ppo_datamodule.yaml`

| 参数 | 默认 | 含义 |
| --- | ---: | --- |
| `train_batch_size` | 24 | 全局 batch（分到各卡） |
| `gamma` | 0.98 | 折扣因子 |
| `lambda_gae_adv` | 0.95 | GAE λ |
| `num_workers` | 0 | DataLoader 进程数（**=0 是训练慢的元凶**） |
| `decode_workers` | 8 | 压缩特征解码线程数 |
| `feature_decoder_type` | compressed_image | 特征解码方式 |

### 3.3 模型 / 奖励 → `rift/ego/config/vad.yaml` 的 `fine_tuner.ppo` 段

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `real_reward_model` | carl | 闭环真实奖励（carl / corrective） |
| `sim_reward_model` | none | 前向仿真奖励（PPO 不用） |
| `use_kl_term` | True | 是否加 KL |
| `hidden_dim` | [256, 256] | critic 隐层 |
| `state_dim` | 512 | critic 输入维度 |
| `action_dim` | 3 | 动作维度 |
| `trainable_layers` | plan_mode_logit + critic.net | 可训练层 |
| `override_params.plan_temperature` | 0.8 | 采样温度 |
| `feature_decoder_type` | compressed_image | 特征解码方式 |

顶层还有 `temperature: 0.8`、`batch_size: 24`、`buffer_capacity: 10000`。

---

## 4. 运行命令

```bash
cd .
nohup bash scripts/run_train_and_eval.sh \
  -e vad -c scenario -f ppo -p bench2drive220 \
  -s 0 -t 1 -r 1 -g 0,1,2,3 -u 4,5,6,7 -S \
  > log/ppo_vad.log 2>&1 &
```

| 参数 | 含义 |
| --- | --- |
| `-e vad` | ego 策略 = VAD |
| `-c scenario` | 交通流 = scenario |
| `-f ppo` | 微调方法 = PPO |
| `-p bench2drive220` | 路线集（220 条） |
| `-s 0` | 随机种子 |
| `-t 1` | train_repetitions |
| `-r 1` | 评估轮数 |
| `-g 0,1,2,3` | 采集卡（CARLA worker，每卡一个） |
| `-u 4,5,6,7` | 训练卡（Lightning DDP） |
| `-S` | 从零开始（清掉旧日志/buffer/checkpoint） |

输出位置：

| 产出 | 路径 |
| --- | --- |
| 训练日志 | `log/train_ego/vad-scenario-seed0/bench2drive220x1-ppo_finetuner/trainer.log` |
| 微调 checkpoint | `rift/ego/model_ckpt/vad/bench2drive220x1-ppo_finetuner-scenario-seed0/` |
| 评估结果 | `log/eval/vad-scenario-seed0/bench2drive220x1-ppo_finetuner/simulation_results.json` |
| 评估报告 | `log/eval/vad-scenario-seed0/bench2drive220x1-ppo_finetuner/report/report.md`（需手动跑 `tools/analyze_eval_result.py` 生成） |

---

## 5. 实验结论（供参考）

在 bench2drive220（220 条）、seed 0 上的三方对比：

| 指标 | 预训练 VAD | CRAFT（BN bug） | PPO（BN 修复后） |
| --- | ---: | ---: | ---: |
| Driving Score | 43.76 | 17.44 | 43.55 |
| Route Completion | 55.32% | 24.24% | 54.20% |
| Success Rate | 13.18% (29/220) | 1.36% (3/220) | 13.64% (30/220) |
| Multi-Ability | 10.9% | 1.0% | 14.6% |

结论：
1. craft 的退化是 **BN 污染** 造成的，不是算法问题——PPO 修好 BN 后就不退化。
2. PPO 结果 ≈ 预训练 VAD（`plan_mode_logit` 策略头几乎没动）。
3. 策略头学不动的原因是**动作空间太窄**：`plan_mode_logit` 只能在同一条轨迹上选 6 档速度缩放（0.75×~1.25×），改变不了转向/换道/避障，carl 奖励里没有它能利用的信号；叠加 GAE 优势零均值化 + 初始化过于自信（bias=3.0、温度 0.8），梯度≈0。

若要真正提升，需要扩大动作空间（让 mode 选不同轨迹而非只选速度档），并降低初始化置信度/加 entropy bonus。
