# VAD + GRPO 实验结果整理

> 历史记录。归档结果和权重加载说明见[VAD 实验版本](../experiments/vad_b2d/README.md)。文中的 log 路径用于定位原始运行目录。

> 路线集：Bench2Drive220，交通流 `scenario`。训练 seed=0；iteration 2 评测覆盖 seed0/1/2。
> 任务：`bash scripts/run_parallel_train.sh -e vad -c scenario -f grpo -p bench2drive220 -s 0 -r 1 -g 1,2,3 -u 0 -S`
> 数据截至：2026-11-20 09:15。
> 状态：**iteration 1/2 训练均已完成；iteration 2 已完成 seed0/seed1/seed2 三组闭环评测，iteration 1 已完成 seed0 评测。**
> CRAFT 对比已补三 seed：见 [craft_vad_multiseed_results.md](craft_vad_multiseed_results.md)。

---

## 1. 实验设置

| 项 | 值 |
|---|---|
| Ego 模型 | VAD，初始化自 `vad_b2d_base.pth` |
| 微调方法 | GRPO（离线 buffer + 冻结 teacher） |
| 可训练参数 | 仅 `actor.pts_bbox_head.plan_mode_logit`，约 **3.1K / 116M** |
| 动作空间 | 同一规划轨迹上的 6 档速度缩放 mode |
| 每轮训练 | `max_epochs=4`，batch size 24 |
| GRPO 损失 | `policy_weight=1.0`, `distill_weight=0.5`, `kl_loss_weight=0.1` |
| temperature | 0.8 |
| 学习率 | iteration 1：`1.0e-4 → 9.525e-5`；iteration 2：`9.525e-5 → 9.05e-5` |
| Rollout | GPU 1/2/3 三个 collector；GPU 0 单卡训练 |
| 训练框架 | PyTorch Lightning + W&B offline |

---

## 2. 运行时间线

| 时间 | 事件 |
|---|---|
| 11-16 18:58 | 启动 iteration 1 rollout 采集 |
| 11-16 21:44–22:11 | 三个 worker 分别完成 round 0 采集 |
| 11-16 22:12 | iteration 1 开始训练 |
| 11-17 15:43 | iteration 1 训练结束，保存 `iteration=1-epoch=3-train_loss=-0.003.ckpt` |
| 11-17 15:43–17:24 | collector 使用 policy v1 完成 round 1 采集 |
| 11-17 17:24 | iteration 2 开始训练，加载 iteration 1 checkpoint |
| 11-17 17:29 | iteration 2 数据预处理完成，开始 4 个 epoch 的训练 |
| 11-17 19:14 | iteration 2 仍在训练，尚未产生新的 epoch 级日志/checkpoint |
| 11-18 08:12 | iteration 2 训练结束，保存 `iteration=2-epoch=3-train_loss=-0.002.ckpt`，训练主流程退出 |
| 11-18 12:04 | iteration 2 checkpoint 完成 220 条闭环评测 |
| 11-18 18:00 | iteration 1 checkpoint 开始 220 条闭环评测，6 卡并行 |
| 11-18 21:55 | iteration 1 评测完成，220 条结果合并成功 |
| 11-18 22:34–11-19 01:55 | iteration 2 的 seed1 评测完成，220 条结果合并成功 |
| 11-19 01:55–05:19 | iteration 2 的 seed2 评测完成，220 条结果合并成功 |

### rollout 产物

| round | worker snapshot | 文件大小 |
|---|---|---:|
| 0 | `rollout_worker_0_snapshot_49.pkl` | 3.13 GB |
| 0 | `rollout_worker_1_snapshot_45.pkl` | 3.14 GB |
| 0 | `rollout_worker_2_snapshot_45.pkl` | 2.92 GB |
| 1 | `rollout_worker_0_snapshot_74.pkl` | 1.51 GB |
| 1 | `rollout_worker_1_snapshot_73.pkl` | 1.92 GB |
| 1 | `rollout_worker_2_snapshot_73.pkl` | 1.77 GB |

---

## 3. iteration 1 训练结果

### 3.1 各 epoch 指标

| epoch | global_step | 累计运行时间 | train_loss | policy_loss | distill_loss | KL loss | entropy | group_std | max_prob | expected_adv |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1276 | 4h 11m 50s | -0.002477 | -0.002610 | 0.000111 | 2.224e-5 | 0.50344 | 0.15345 | 0.89534 | 0.002610 |
| 1 | 2553 | 9h 06m 34s | -0.002483 | -0.002625 | 0.000118 | 2.374e-5 | 0.50360 | 0.15402 | 0.89529 | 0.002625 |
| 2 | 3830 | 13h 22m 05s | -0.002474 | -0.002624 | 0.000125 | 2.507e-5 | 0.50352 | 0.15395 | 0.89531 | 0.002624 |
| 3 | 5107 | 17h 31m 24s | -0.002518 | -0.002673 | 0.000129 | 2.581e-5 | 0.50351 | 0.15412 | 0.89531 | 0.002673 |

### 3.2 训练动态

- **训练稳定，没有发散或 NaN。** 4 个 epoch 的 loss 都在 -0.00247 到 -0.00252 之间。
- **策略更新幅度非常小。**
  - `expected_advantage` 仅从 0.002610 升到 0.002673；
  - `policy_loss` 从 -0.002610 变为 -0.002673；
  - 两者绝对值都在千分之几量级。
- **策略分布几乎没动。**
  - `entropy` 始终约 0.5035；
  - `max_prob` 始终约 0.8953；
  - 说明 6 档速度 mode 的概率分布基本保持原状。
- **与 teacher 的距离略有增加，但绝对量很小。**
  - `distill_loss` 从 0.000111 增至 0.000129；
  - reverse/forward KL 从 2.22e-5 增至 2.58e-5。
- **GRPO 分组归一化正常。**
  - `group_mean` 基本为 0（约 1e-9），`group_std` 稳定在 0.154 左右。
- **训练吞吐。** 每个 epoch 约 1276–1277 step，耗时 4h 09m–4h 55m；iteration 1 总计约 **17h 31m**。

### 3.3 阶段判断

iteration 1 的数值结果说明 GRPO 训练链路本身是通的，但**策略学习信号很弱**：

1. 仅 `plan_mode_logit` 的 3.1K 参数可训练，动作空间仍然只有速度模式；
2. entropy 和 max_prob 几乎不变，说明策略没有明显变得更确定或更随机；
3. 训练 loss 的变化主要来自极小的 policy advantage 和蒸馏/KL 项，没有出现显著策略漂移；
4. 因此不能仅凭训练 loss 判断微调有效，必须看闭环 Driving Score / Success Rate。

---

## 4. iteration 2 训练结果

- 启动时间：2026-11-17 17:24:31；
- 加载 checkpoint：`iteration=1-epoch=3-train_loss=-0.003.ckpt`；
- 数据预处理：277.44s；
- 训练结束：2026-11-18 08:12:21；
- 总步数：2675，4 个 epoch；
- 最终 checkpoint：`iteration=2-epoch=3-train_loss=-0.002.ckpt`
- 训练耗时：约 14h 48m（17:24 → 08:12）。

| epoch | global_step | train_loss | policy_loss | distill_loss | KL loss | entropy | group_std | max_prob |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 668 | -0.001841 | -0.002001 | 0.000133 | 2.67e-5 | 0.50369 | 0.16182 | 0.89526 |
| 1 | 1337 | -0.001861 | -0.002017 | 0.000130 | 2.60e-5 | 0.50390 | 0.16097 | 0.89520 |
| 2 | 2006 | -0.001881 | -0.002026 | 0.000120 | 2.40e-5 | 0.50390 | 0.16124 | 0.89521 |
| 3 | 2675 | -0.001908 | -0.002074 | 0.000138 | 2.77e-5 | 0.50380 | 0.16075 | 0.89522 |

iteration 2 与 iteration 1 类似：训练数值稳定，但 entropy、max_prob 基本不变，策略分布仍然几乎没有移动。

## 5. 闭环评测结果

两个 checkpoint 均使用 Bench2Drive220 / `scenario` / seed0 评测，每个 run 都完整覆盖 220 条路线，权重加载均为 `missing=0 / unexpected=2`。

### 5.1 核心指标

| 指标 | GRPO iteration 1 | GRPO iteration 2 |
|---|---:|---:|
| Driving Score | 45.40 | **46.52** |
| Route Completion | 56.14% | **57.26%** |
| Infraction Penalty | **0.780** | 0.784 |
| Success Rate | 16.82% (37/220) | **17.27% (38/220)** |
| Multi-Ability | **18.4%** | 17.3% |
| 状态分布 | Perfect 37 / Completed 35 / Failed 148 | Perfect 38 / Completed 33 / Failed 149 |

### 5.2 与 VAD 其他方法对比

| 方法 | Driving Score | Route Completion | Infraction Penalty | Success Rate | Multi-Ability |
|---|---:|---:|---:|---:|---:|
| 预训练 VAD | 43.76 | 55.32% | **0.766** | 13.18% (29/220) | 10.9% |
| PPO | 43.55 | 54.20% | 0.777 | 13.64% (30/220) | 14.6% |
| CRAFT（BN 修复） | 45.26 | 55.76% | 0.777 | 16.36% (36/220) | **18.8%** |
| GRPO iteration 1 | 45.40 | 56.14% | 0.780 | 16.82% (37/220) | 18.4% |
| **GRPO iteration 2** | **46.52** | **57.26%** | 0.784 | **17.27% (38/220)** | 17.3% |

相对预训练 VAD：

| 方法 | ΔDS | ΔRC | ΔSR | ΔMA |
|---|---:|---:|---:|---:|
| GRPO iteration 1 | +1.64 | +0.82 pp | +3.64 pp | +7.5 pp |
| GRPO iteration 2 | **+2.76** | **+1.94 pp** | **+4.09 pp** | +6.4 pp |

相对 CRAFT：

| 方法 | ΔDS | ΔRC | ΔSR | ΔMA |
|---|---:|---:|---:|---:|
| GRPO iteration 1 | +0.14 | +0.38 pp | +0.46 pp | -0.4 pp |
| GRPO iteration 2 | +1.26 | +1.50 pp | +0.91 pp | -1.5 pp |

### 5.3 逐路线配对比较

| 对比 | 平均 ΔDS | 95% CI | t 值 | 变好/变差/不变 |
|---|---:|---:|---:|---:|
| iteration 2 − iteration 1 | +1.120 | [-1.768, 4.008] | 0.76 | 53 / 52 / 115 |
| iteration 1 − 预训练 VAD | +1.639 | [-1.609, 4.887] | 0.99 | 67 / 50 / 103 |
| iteration 2 − 预训练 VAD | **+2.758** | **[0.313, 5.204]** | 2.21 | 56 / 32 / 132 |
| iteration 1 − CRAFT | +0.138 | [-2.824, 3.100] | 0.09 | 53 / 40 / 127 |
| iteration 2 − CRAFT | +1.258 | [-2.174, 4.690] | 0.72 | 64 / 53 / 103 |

配对 Perfect（严格成功）差异：

| 对比 | 仅前者成功 | 仅后者成功 | McNemar exact p |
|---|---:|---:|---:|
| iteration 2 vs iteration 1 | 10 | 9 | 1.000 |
| iteration 1 vs 预训练 | 16 | 8 | 0.152 |
| iteration 2 vs 预训练 | 11 | 2 | **0.022** |
| iteration 1 vs CRAFT | 9 | 8 | 1.000 |
| iteration 2 vs CRAFT | 12 | 10 | 0.832 |

结论：

1. **iteration 2 比 iteration 1 高 +1.12 DS，但不显著。** 95% CI 跨 0，严格成功数基本持平。
2. **iteration 1 已经基本追平 CRAFT。** DS 仅差 +0.14，MA 18.4% vs 18.8%，逐路线配对差异完全在噪声内。
3. **iteration 2 相对预训练的提升名义显著**，但相对 CRAFT 的优势仍不显著。
4. 由于只有 seed0 单次评测，以上显著性只反映逐路线配对波动，不包含 eval seed 带来的整体噪声；最终结论仍需多 seed 平均。

### 5.4 Multi-Ability 细分

| 能力 | 预训练 VAD | PPO | CRAFT | GRPO iter1 | GRPO iter2 |
|---|---:|---:|---:|---:|---:|
| Overtaking | 4.4% | 6.7% | **13.3%** | 8.9% | 4.4% |
| Merging | 10.0% | 8.8% | 8.8% | **11.3%** | **11.3%** |
| Emergency_Brake | 30.0% | 26.7% | 30.0% | 30.0% | **36.7%** |
| Give_Way | 10.0% | 30.0% | **40.0%** | **40.0%** | 30.0% |
| Traffic_Sign | 0.0% | 1.1% | 2.1% | 2.1% | **4.2%** |
| **Mean** | 10.9% | 14.6% | **18.8%** | 18.4% | 17.3% |

- iteration 1 的 Give_Way 和 Overtaking 更好，MA 与 CRAFT 接近；
- iteration 2 的 Emergency_Brake 和 Traffic_Sign 更好，但 Give_Way、Overtaking 回落；
- 两轮 GRPO 的 Merging 都为 11.3%，高于预训练和 CRAFT。

### 5.5 失败与违规

| 指标 | GRPO iteration 1 | GRPO iteration 2 |
|---|---:|---:|
| 未归类失败 | 65 | 66 |
| 路线偏离 | 32 | 38 |
| 车辆被堵 | 38 | 36 |
| 超时 | 13 | 9 |
| 碰撞-车辆（原始次数） | 38 | 39 |
| 碰撞-静态物 | 26 | 26 |
| 碰撞-行人 | 2 | 2 |
| 驶出车道 | 39 | 29 |
| DS < 20 的路线 | 69/220 | 70/220 |

iteration 2 相比 iteration 1：

- 驶出车道减少（39 → 29）；
- 被堵和超时减少（38 → 36，13 → 9）；
- 但路线偏离增加（32 → 38），碰撞-车辆略增（38 → 39）。

### 5.6 iteration 1 vs iteration 2 总结

- **训练层面**：iteration 2 从 iteration 1 继续训练，loss/entropy/max_prob 几乎不变，策略分布没有明显移动。
- **闭环层面**：iteration 2 的 DS / RC / SR 都略高，其中 DS +1.12、SR +0.45 pp。
- **统计层面**：逐路线配对 95% CI 跨 0，严格成功 10 vs 9（p=1.0），不能证明第二轮训练带来真实增益。
- **能力结构**：iteration 1 更接近 CRAFT，强在 Give_Way / Overtaking；iteration 2 更偏向 Emergency_Brake / Traffic_Sign。

### 5.7 iteration 2 多 seed 汇总

`-s` 改变的是评测场景难度参数和时间相关随机量，路线集合仍是同一套 220 条。三次评测均完整覆盖 220 条路线，且均加载 iteration 2 checkpoint。

| seed | Driving Score | Route Completion | Infraction Penalty | Success Rate | Multi-Ability |
|---:|---:|---:|---:|---:|---:|
| 0 | 46.52 | 57.26% | 0.784 | 17.27% (38/220) | 17.3% |
| 1 | 43.10 | 54.87% | 0.767 | 13.18% (29/220) | 14.4% |
| 2 | 42.91 | 54.46% | 0.760 | 15.00% (33/220) | 18.9% |
| **mean ± std** | **44.18 ± 2.03** | **55.53 ± 1.51%** | **0.770 ± 0.013** | **15.15 ± 2.05%** | **16.87 ± 2.28%** |

Perfect 数分别为 38 / 29 / 33，平均 33.3 ± 4.5。

多 seed 能力均值：

| 能力 | seed0 | seed1 | seed2 | mean ± std |
|---|---:|---:|---:|---:|
| Overtaking | 4.4% | 4.4% | 6.7% | 5.2 ± 1.3 pp |
| Merging | 11.3% | 10.0% | 11.3% | 10.9 ± 0.8 pp |
| Emergency_Brake | 36.7% | 26.7% | 23.3% | 28.9 ± 7.0 pp |
| Give_Way | 30.0% | 30.0% | 50.0% | 36.7 ± 11.5 pp |
| Traffic_Sign | 4.2% | 1.1% | 3.2% | 2.8 ± 1.6 pp |
| **Mean** | 17.3% | 14.4% | 18.9% | **16.9 ± 2.3 pp** |

观察：

1. **seed0 是三次评测中最好的结果。** seed0 DS 46.52，比另外两个 seed 高约 3.4–3.6 分；仅用 seed0 会高估最终模型表现。
2. **跨 seed 波动明显。** DS 标准差 2.03，SR 标准差 2.05 pp，MA 标准差 2.28 pp；这与之前 SparseDrive 实验中观察到的评测噪声量级一致。
3. **多 seed 均值约为 DS 44.18 / SR 15.15%。** 和预训练 VAD seed0（DS 43.76 / SR 13.18%）相比方向仍为正；CRAFT 现已补三 seed（DS 44.76 ± 0.39 / SR 15.61 ± 0.26%），但 pretrained / PPO 仍只有 seed0，因此与基线还不是对称对比。
4. **CRAFT 与 GRPO 的差异已完成多 seed 复核：基本持平。** CRAFT 三 seed 均值 44.76 ± 0.39，GRPO 44.18 ± 2.03；逐路线 pooled ΔDS(CRAFT−GRPO) = +0.59、95% CI [−1.22, +2.39]。seed0 上 GRPO 高 1.33，seed1/seed2 上 CRAFT 高 1.34 / 1.74，方向随 seed 翻转；之前“GRPO 比 CRAFT 高 +1.26”只在 seed0 成立。详见 [craft_vad_multiseed_results.md](craft_vad_multiseed_results.md)。
5. **iteration 1 目前只有 seed0 一组评测**，因此 iteration 1 vs iteration 2 的 +1.12 DS 也还没有多 seed 支持。

因此当前最稳妥的表述是：

- GRPO iteration 2 的 **seed0 结果为 DS 46.52 / SR 17.27%**；
- 三 seed 平均为 **DS 44.18 ± 2.03 / SR 15.15 ± 2.05%**；
- 相比预训练和 CRAFT 的最终结论，还需要对基线方法补同样的 seed1/seed2 评测。

## 6. 产物位置

| 内容 | 路径 |
|---|---|
| iteration 1 checkpoint | `rift/ego/model_ckpt/vad/bench2drive220x1-grpo_finetuner-scenario-seed0/iteration=1-epoch=3-train_loss=-0.003.ckpt` |
| Trainer 日志 | `log/train_ego/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/trainer.log` |
| iteration 1 W&B | `log/train_ego/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/iteration=1/wandb/offline-run-20261116_221229-6p2horr8/` |
| iteration 2 W&B | `log/train_ego/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/iteration=2/wandb/offline-run-20261117_172433-fcjgrxee/` |
| iteration 1 评测结果 | `log/eval/vad-scenario-seed0/bench2drive220x1-train_bench2drive220_grpo_iter1x1-grpo_finetuner/` |
| iteration 2 评测结果 | `log/eval/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/` |
| rollout round 0 | `data/rollout_data/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/rollout_worker_*_snapshot_*.pkl` |
| collector 日志 | `log/collect_data/vad-scenario-seed0/bench2drive220x1-grpo_finetuner/worker_{0,1,2}/collector.log` |

---

## 7. 结论与下一步

### 结论

1. GRPO 两轮训练均完整跑通，iteration 1 / iteration 2 checkpoint 都完成过 220 条闭环评测。
2. iteration 2 的 seed0 结果为 DS 46.52 / SR 17.27%，是三组 seed 中最好的一组，但不应直接当作最终模型均值。
3. iteration 2 三 seed 汇总为 **DS 44.18 ± 2.03、RC 55.53 ± 1.51%、SR 15.15 ± 2.05%、MA 16.87 ± 2.28%**。
4. iteration 1（仅 seed0）为 DS 45.40 / SR 16.82% / MA 18.4%；与 iteration 2 seed0 的 +1.12 DS 差异不显著。
5. GRPO 相对预训练和 CRAFT 的单 seed 表观优势，部分甚至全部可能来自评测 seed 波动；目前缺少基线方法的多 seed 数据，不能下最终优劣结论。
6. 训练侧仍显示策略分布变化很小：entropy 约 0.5035、max_prob 约 0.8952，说明主要瓶颈仍是动作空间和可训练参数量。

### 建议

1. **补齐预训练 VAD / PPO 的 seed1 / seed2 评测。** CRAFT 已完成三 seed 复核；预训练与 PPO 仍是当前最关键的缺失项。
2. **给 iteration 1 补 seed1 / seed2**，与 iteration 2 做三 seed 配对比较。
3. 汇报时优先使用 **mean ± std**，不要只报告 seed0。
4. GRPO 与 CRAFT 的三 seed 均值已经基本持平（44.18 vs 44.76），应重点转向动作空间扩展或增加可训练层，而不是继续训练同一个 3.1K policy head。
