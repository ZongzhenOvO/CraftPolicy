# VAD + CRAFT 多 Seed 评测结果（iteration 2）

> 历史记录。归档结果和权重加载说明见[VAD 实验版本](../experiments/vad_b2d/README.md)。文中的 log 路径用于定位原始运行目录。

> 模型：VAD + CRAFT（BN 修复），checkpoint `rift/ego/model_ckpt/vad/bench2drive220x1-craft_finetuner-scenario-seed0/iteration=2-epoch=3-train_loss=0.055.ckpt`
> 设置：Bench2Drive220（220 条路线）、CBV `scenario`、`eval_runs=1`、eval seeds 0/1/2。
> 三组评测均完整覆盖 220/220；所有 worker 均加载同一 iteration=2 权重（`missing=0 / unexpected=2`）。
> 数据截至：2026-11-20 09:15（Asia/Shanghai）。

![CRAFT vs GRPO across eval seeds](figures/craft_vad_multiseed.png)

## 0. 结论速览

- CRAFT 三 seed 均值：DS **44.76 ± 0.39**、RC **55.86 ± 0.34%**、IP **0.773 ± 0.002**、SR **15.61 ± 0.26%**、MA **16.27 ± 1.15%**。
- 与 GRPO iter2 三 seed 均值（DS 44.18 ± 2.03、SR 15.15 ± 2.05%、MA 16.87 ± 2.28%）基本持平：CRAFT 的 DS +0.59、SR +0.45 pp、RC +0.33 pp、MA −0.60 pp；逐路线配对 pooled ΔDS 95% CI **[−1.22, +2.39]**，不显著。
- **单 seed0 上 GRPO 高 1.33，但 seed1/seed2 上 CRAFT 分别高 1.34 / 1.74。** 之前“GRPO iter2 比 CRAFT 高 +1.26”的结论只在 seed0 成立，跨 seed 不成立。
- CRAFT 的三个 eval seed 很稳定（DS 极差 0.75、SR 极差 0.45 pp）；同协议下 GRPO 的极差为 3.61 / 4.09 pp。3 个 seed 不足以检验方差差异（Levene p=0.44），只能作为描述性观察。
- CRAFT seed0 没有明显高估：45.19 vs 三 seed 均值 44.76（+0.43）；GRPO seed0 46.52 vs 均值 44.18（+2.34）。
- 相对预训练 VAD（seed0 43.76）：CRAFT 三 seed 均值高 **+1.00 DS**，但预训练 / PPO 仍只有 seed0，不能当作严格的多 seed 对比。

## 1. 实验设置

| 项 | 值 |
|---|---|
| Ego 模型 | VAD，初始化自 `vad_b2d_base.pth` |
| 微调方法 | CRAFT（BN 修复），仅训练 `actor.pts_bbox_head.plan_mode_logit` |
| Checkpoint | `iteration=2-epoch=3-train_loss=0.055.ckpt` |
| 交通流 | `scenario` |
| 路线集 | `bench2drive220`，220 条 |
| Eval seeds | 0 / 1 / 2 |
| `eval_runs` | 1 |
| 评测并行 | 8 个 worker，GPU 0–7 |
| 覆盖率 | 每个 seed 均 220/220 routes merged |
| 权重加载 | 所有 worker 均为 iteration=2，`missing=0 / unexpected=2` |

运行命令：

```bash
bash scripts/run_parallel_eval.sh \
  -e vad -c scenario -f craft \
  -p bench2drive220 \
  -s <seed> -T 1 -r 1 \
  -g 0,1,2,3,4,5,6,7 \
  -R -S
```

## 2. 核心指标

| seed | Driving Score | Route Completion | Infraction Penalty | Success Rate | Multi-Ability | Perfect / Completed / Failed |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 45.19 | 56.24% | 0.774 | 15.45% (34/220) | 15.6% | 34 / 36 / 150 |
| 1 | 44.44 | 55.75% | 0.770 | 15.91% (35/220) | 17.6% | 35 / 34 / 151 |
| 2 | 44.65 | 55.59% | 0.773 | 15.45% (34/220) | 15.6% | 34 / 35 / 151 |
| **mean ± std** | **44.76 ± 0.39** | **55.86 ± 0.34%** | **0.773 ± 0.002** | **15.61 ± 0.26%** | **16.27 ± 1.15%** | 34.3 ± 0.6 |

> 标准差为 3 个 seed 的样本标准差（ddof=1）。SR 的 std 单位为百分点（pp）。

## 3. Multi-Ability 细分

| 能力 | seed0 | seed1 | seed2 | mean ± std |
|---|---:|---:|---:|---:|
| Overtaking | 6.7% (3/45) | 4.4% (2/45) | 4.4% (2/45) | 5.2 ± 1.3 pp |
| Merging | 12.5% (10/80) | 12.5% (10/80) | 13.8% (11/80) | 12.9 ± 0.8 pp |
| Emergency_Brake | 26.7% (16/60) | 30.0% (18/60) | 26.7% (16/60) | 27.8 ± 1.9 pp |
| Give_Way | 30.0% (3/10) | 40.0% (4/10) | 30.0% (3/10) | 33.3 ± 5.8 pp |
| Traffic_Sign | 2.1% (2/95) | 1.1% (1/95) | 3.2% (3/95) | 2.1 ± 1.1 pp |
| **Multi-Ability** | **15.6%** | **17.6%** | **15.6%** | **16.27 ± 1.15%** |

能力排序稳定：Give_Way ≈ Emergency_Brake > Merging > Overtaking > Traffic_Sign。Merging 和 Emergency_Brake 的 seed 间波动最小，Give_Way 因只有 10 条场景而波动最大。

## 4. 跨 seed 噪声（同一份权重）

同一份 `iteration=2` 权重，只改变 eval seed。逐路线配对：

| 对比 | ΔDS | 95% CI | 逐路线 好/差/平 | 仅前者 Perfect / 仅后者 Perfect | McNemar p |
|---|---:|---:|---:|---:|---:|
| seed1 − seed0 | −0.75 | [−3.09, +1.59] | 45 / 44 / 131 | 7 / 6 | 1.00 |
| seed2 − seed0 | −0.54 | [−2.69, +1.61] | 44 / 40 / 136 | 5 / 5 | 1.00 |
| seed2 − seed1 | +0.21 | [−2.18, +2.60] | 43 / 44 / 133 | 6 / 7 | 1.00 |

- 每对 seed 有 **130 条以上路线分数完全不变**，整体 DS 只移动 0.5–0.8 分。
- 逐路线 ΔDS 的标准差约 **16–18 分**，远大于整体均值差；单条路线的涨跌基本被抵消。
- 三个 seed 的 Pairwise CI 都跨 0，说明这批评测中 eval seed 对 CRAFT 的整体均值影响很小。

与 GRPO iter2 的跨 seed 波动对比（描述性）：

| 指标 | CRAFT 三 seed 范围 | CRAFT std | GRPO 三 seed 范围 | GRPO std |
|---|---:|---:|---:|---:|
| Driving Score | 44.44–45.19（极差 0.75） | 0.39 | 42.91–46.52（极差 3.61） | 2.03 |
| Success Rate | 15.45–15.91%（极差 0.45 pp） | 0.26 | 13.18–17.27%（极差 4.09 pp） | 2.05 |
| Multi-Ability | 15.6–17.6%（极差 2.0 pp） | 1.15 | 14.4–18.9%（极差 4.5 pp） | 2.28 |

> 注意：每组只有 3 个 seed，Levene 检验 p=0.44（DS），Welch t 检验 p=0.67，均不显著。不能据此断言 CRAFT 的方差更小；只能说在这批数据里 CRAFT 对 eval seed 不敏感，而 GRPO seed0 的 46.52 看起来偏高。

## 5. 与 GRPO / 基线对比

### 5.1 三 seed 汇总

| 方法 | seeds | Driving Score | Route Completion | Infraction Penalty | Success Rate | Multi-Ability |
|---|---|---:|---:|---:|---:|---:|
| 预训练 VAD | 0 | 43.76 | 55.32% | 0.766 | 13.18% (29/220) | 10.9% |
| PPO | 0 | 43.55 | 54.20% | 0.777 | 13.64% (30/220) | 14.6% |
| **CRAFT（本文）** | **0/1/2** | **44.76 ± 0.39** | **55.86 ± 0.34%** | **0.773 ± 0.002** | **15.61 ± 0.26%** | **16.27 ± 1.15%** |
| GRPO iter1 | 0 | 45.40 | 56.14% | 0.780 | 16.82% (37/220) | 18.4% |
| GRPO iter2 | 0/1/2 | 44.18 ± 2.03 | 55.53 ± 1.51% | 0.770 ± 0.013 | 15.15 ± 2.05% | 16.87 ± 2.28% |

> 预训练 / PPO / GRPO iter1 仍只有 seed0，与 CRAFT、GRPO iter2 的多 seed 均值不是严格对称比较。

### 5.2 CRAFT vs GRPO 逐 seed

| seed | CRAFT DS | GRPO DS | ΔDS (CRAFT−GRPO) | CRAFT SR | GRPO SR |
|---:|---:|---:|---:|---:|---:|
| 0 | 45.19 | 46.52 | **−1.33** | 15.45% | 17.27% |
| 1 | 44.44 | 43.10 | **+1.34** | 15.91% | 13.18% |
| 2 | 44.65 | 42.91 | **+1.74** | 15.45% | 15.00% |
| mean | 44.76 | 44.18 | **+0.59** | 15.61% | 15.15% |

### 5.3 配对统计

| 对比 | ΔDS | 95% CI | 逐路线 好/差/平 | 仅前者成功 / 仅后者成功 | McNemar p |
|---|---:|---:|---:|---:|---:|
| CRAFT − GRPO（seed0） | −1.33 | [−4.59, +1.94] | 52 / 55 / 113 | 8 / 12 | 0.50 |
| CRAFT − GRPO（seed1） | +1.34 | [−1.75, +4.43] | 58 / 57 / 105 | 15 / 9 | 0.31 |
| CRAFT − GRPO（seed2） | +1.74 | [−1.31, +4.79] | 55 / 52 / 113 | 10 / 9 | 1.00 |
| CRAFT − GRPO（三 seed pooled） | +0.59 | [−1.22, +2.39] | 165 / 164 / 331 | — | — |
| CRAFT − 预训练（seed0） | +1.43 | [−1.91, +4.77] | 64 / 48 / 108 | 14 / 9 | 0.40 |
| CRAFT − PPO（seed0） | +1.65 | [−0.81, +4.10] | 45 / 48 / 127 | 9 / 5 | 0.42 |
| CRAFT − GRPO iter1（seed0） | −0.21 | [−3.08, +2.66] | 52 / 51 / 117 | 8 / 11 | 0.65 |

- CRAFT 与 GRPO iter2 的差异**随 seed 变号**，pooled 均值 +0.59 的 CI 跨 0，不能得出“谁更好”的结论。
- CRAFT 相对预训练 VAD 的 seed0 配对增益 +1.43，CI 仍跨 0；多 seed 均值比预训练 seed0 高 +1.00，但缺少预训练多 seed 对照。
- CRAFT 与 GRPO iter1 在 seed0 基本持平（−0.21）。

### 5.4 Multi-Ability 对比（三 seed 均值）

| 能力 | CRAFT | GRPO iter2 | Δ (CRAFT−GRPO) |
|---|---:|---:|---:|
| Overtaking | 5.2% | 5.2% | 0.0 pp |
| Merging | **12.9%** | 10.9% | **+2.1 pp** |
| Emergency_Brake | 27.8% | **28.9%** | −1.1 pp |
| Give_Way | 33.3% | **36.7%** | −3.3 pp |
| Traffic_Sign | 2.1% | **2.8%** | −0.7 pp |
| **Mean** | 16.27% | **16.87%** | −0.6 pp |

差异都在 seed 间波动范围内；CRAFT 的相对优势主要在 Merging，Give_Way 略弱（10 条场景，波动大）。

## 6. 失败与违规

### 6.1 状态分布

| seed | Perfect | Completed | Failed 合计 | 未归类 Failed | 被堵 | 路线偏离 | 超时 | DS < 20 的路线 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 34 | 36 | 150 | 71 | 33 | 35 | 11 | 74 |
| 1 | 35 | 34 | 151 | 72 | 38 | 33 | 8 | 72 |
| 2 | 34 | 35 | 151 | 73 | 37 | 33 | 8 | 71 |
| mean | 34.3 | 35.0 | 150.7 | 72.0 | 36.0 | 33.7 | 9.0 | 72.3 |

### 6.2 违规原始次数（220 条路线合计）

| 类型 | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| 碰撞-车辆 | 39 | **46** | 42 |
| 碰撞-静态物 | 32 | 26 | 29 |
| 碰撞-行人 | 3 | 2 | 5 |
| 闯红灯 | 3 | 3 | 3 |
| 闯停车标志 | 2 | 2 | 2 |
| 驶出车道 | 32 | 33 | 30 |
| 未避让紧急车辆 | 5 | 4 | 5 |
| 场景超时 | 48 | 49 | 46 |
| 路线偏离 | 36 | 35 | 35 |
| 车辆被堵 | 33 | 38 | 37 |
| 路线超时 | 11 | 8 | 8 |

- 车辆碰撞是最主要的违规类型（39–46 次/220 条），seed1 最高。
- 被堵（33–38）和路线偏离（33–36）是主要的失败原因，三个 seed 基本稳定。
- 超时相关失败在 seed0 略多（路线超时 11 vs 8），但整体量级不大。

## 7. 分 Town（DS）

| Town | n | seed0 | seed1 | seed2 | mean |
|---|---:|---:|---:|---:|---:|
| Town12 | 104 | 43.5 | 41.0 | 44.5 | 43.0 |
| Town13 | 47 | 52.7 | 54.7 | 48.0 | 51.8 |
| Town04 | 12 | 35.4 | 36.3 | 37.0 | 36.2 |
| Town03 | 11 | 40.2 | 40.5 | 41.7 | 40.8 |
| Town05 | 9 | 28.4 | 23.0 | 30.1 | 27.2 |
| Town11 | 7 | 61.9 | 61.7 | 50.9 | 58.1 |
| Town15 | 7 | 44.7 | 51.8 | 53.1 | 49.8 |
| Town06 | 6 | 54.5 | 48.2 | 48.3 | 50.3 |
| Town07 | 5 | 30.2 | 31.2 | 30.6 | 30.6 |
| Town01 | 4 | 61.9 | 61.9 | 61.9 | 61.9 |
| Town10HD | 4 | 38.2 | 23.4 | 38.4 | 33.4 |
| Town02 | 4 | 48.9 | 69.6 | 49.5 | 56.0 |

Town12 + Town13 占 151/220 条路线，整体 DS 主要由这两个 Town 决定；其余 Town 只有 4–12 条，单个 Town 的分数基本不可用于结论。Town01 三条 seed 完全一致（4 条路线），Town02/Town10HD 的波动主要来自小样本。

## 8. 运行时间与产物

| seed | 开始 | 合并完成 | 挂钟时间 |
|---:|---|---|---:|
| 0 | 11-19 21:28 | 11-20 01:05 | 约 3 h 37 min |
| 1 | 11-20 01:05 | 11-20 04:55 | 约 3 h 50 min |
| 2 | 11-20 04:55 | 11-20 07:54 | 约 2 h 59 min |

> 8 个 worker 并行；机器上同时有其他任务，挂钟时间高于空闲机器。

产物：

| 内容 | 路径 |
|---|---|
| seed0 合并结果 | `log/eval/vad-scenario-seed0/bench2drive220x1-craft_finetuner/simulation_results.json` |
| seed1 合并结果 | `log/eval/vad-scenario-seed1/bench2drive220x1-craft_finetuner/simulation_results.json` |
| seed2 合并结果 | `log/eval/vad-scenario-seed2/bench2drive220x1-craft_finetuner/simulation_results.json` |
| 各 seed 报告 | `log/eval/vad-scenario-seed{0,1,2}/bench2drive220x1-craft_finetuner/report/report.md` |
| 各 worker 日志 | `log/eval/vad-scenario-seed{0,1,2}/bench2drive220x1-craft_finetuner/worker_*/eval.log` |
| 对比图 | `docs/figures/craft_vad_multiseed.png` |

## 9. 注意事项

1. **这里的 seed 是 eval seed，不是训练 seed。** 三组评测加载的是同一份 `iteration=2` 权重；seed 只改变场景难度参数和时间相关随机量，路线集合仍是同一套 220 条。
2. **只有 3 个 eval seed。** CRAFT 均值 DS 的 95% CI 约为 [43.80, 45.73]，GRPO 约为 [39.13, 49.23]；跨 seed 结论应带误差条，不能只看单点。
3. **预训练 / PPO / GRPO iter1 仍只有 seed0。** 它们与 CRAFT 多 seed 均值的比较不是严格对称的。
4. **旧单 seed CRAFT 结果为 DS 45.26 / SR 16.36% / MA 18.8%**（2026-11-14，见 [vad_craft_finetune_results.md](vad_craft_finetune_results.md)）。本次统一重跑 seed0 为 45.19 / 15.45% / 15.6%，DS 仅差 0.07，SR/MA 的差异更大，可能来自评测随机性与代码版本变化；本文以 2026-11-20 的三 seed 统一重跑为准。
5. **没有独立训练 seed 复现。** 若需要训练侧方差，需要重新采集 + 训练 seed1/seed2，而不是软链同一份权重。

## 10. 结论

1. CRAFT 的三 seed 均值为 **DS 44.76 ± 0.39 / SR 15.61 ± 0.26% / MA 16.27 ± 1.15%**，且 seed0 不再异常偏高。
2. CRAFT 与 GRPO iter2 跨 seed **基本持平**：DS +0.59、SR +0.45 pp，配对 CI 跨 0；seed0 的 GRPO +1.33 不能推广到其他 seed。
3. CRAFT 相对预训练 VAD 的方向仍为正（seed0 +1.43；多 seed 均值 vs 预训练 seed0 +1.00），但因预训练缺多 seed，暂不能给出严格显著的结论。
4. 失败结构稳定：车辆碰撞、被堵、路线偏离是主要问题；这些是后续提升 DS 的重点。
5. 汇报时建议使用 **mean ± std**，并同时给出逐 seed 表；不要只引用 seed0。
