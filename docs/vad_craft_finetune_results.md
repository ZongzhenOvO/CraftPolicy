# VAD 微调实验 — 完整结果汇总

> 历史记录。归档结果和权重加载说明见[VAD 实验版本](../experiments/vad_b2d/README.md)。文中的 log 路径用于定位原始运行目录。

> **2026-11-20 多 seed 更新**：CRAFT（BN 修复）已在 seed0/1/2 上统一重跑，DS 45.19 / 44.44 / 44.65（均值 **44.76 ± 0.39**），SR 15.45 / 15.91 / 15.45%（均值 **15.61 ± 0.26%**）。本文以下表格保留 2026-11-14 的早期单 seed 结果；多 seed 分析见 [craft_vad_multiseed_results.md](craft_vad_multiseed_results.md)。

> 路线集：bench2drive220（220 条），seed=0，eval_runs=1。
> 评估指标来自各 `log/eval/vad-scenario-seed0/<run>/report/report.md`。

---

## 1. 实验设置

| 项 | 值 |
| --- | --- |
| Ego 策略 | VAD（基于 `vad_b2d_base.pth`） |
| 交通流 | scenario |
| 路线集 / 种子 | bench2drive220 / seed 0 |
| 微调目标 | 仅 `actor.pts_bbox_head.plan_mode_logit`（可训练 3.1K / 总 116M） |
| 训练轮次 | 每迭代 `max_epochs=4`；PPO 与 CRAFT 均跑 2 个迭代 |
| 训练卡 | CRAFT 重训用 2 卡（GPU 6,7，DDP）；PPO 用 4 卡 |

---

## 2. 核心结果总览（4 组对比）

| 指标 | 预训练 VAD | CRAFT（BN bug） | PPO（BN 修复） | CRAFT（BN 修复） |
| --- | ---: | ---: | ---: | ---: |
| **Driving Score** | 43.76 | 17.44 | 43.55 | **45.26** |
| **Route Completion** | 55.32% | 24.24% | 54.20% | **55.76%** |
| Infraction Penalty | 0.766 | 0.833 | 0.777 | 0.777 |
| **Success Rate** | 13.18% (29/220) | 1.36% (3/220) | 13.64% (30/220) | **16.36% (36/220)** |
| **Multi-Ability** | 10.9% | 1.0% | 14.6% | **18.8%** |

> 说明：CRAFT（BN bug）是早期未冻结 BN 的一次训练，因视觉 backbone 的 BatchNorm running 统计量被污染导致全面退化；修复 BN 冻结后重训（CRAFT BN 修复），退化消失且反超基线。

---

## 3. Multi-Ability（5 项能力成功率）对比

| 能力 | 预训练 VAD | CRAFT（BN bug） | PPO（BN 修复） | CRAFT（BN 修复） |
| --- | ---: | ---: | ---: | ---: |
| Overtaking | 4.4% (2/45) | 2.2% (1/45) | 6.7% (3/45) | **13.3% (6/45)** |
| Merging | 10.0% (8/80) | 1.2% (1/80) | 8.8% (7/80) | 8.8% (7/80) |
| Emergency_Brake | **30.0%** (18/60) | 1.7% (1/60) | 26.7% (16/60) | **30.0% (18/60)** |
| Give_Way | 10.0% (1/10) | 0.0% (0/9) | 30.0% (3/10) | **40.0% (4/10)** |
| Traffic_Sign | 0.0% (0/95) | 0.0% (0/95) | 1.1% (1/95) | **2.1% (2/95)** |

---

## 4. 关键结论

1. **BN 冻结修复了退化**：CRAFT 从「BN bug」的 DS 17.44 / 成功率 1.36% 恢复到 DS 45.26 / 成功率 16.36%，彻底消除「车辆被堵」暴增（143 → 35）的退化现象。
2. **CRAFT（BN 修复）超越了预训练基线**：DS +1.50、成功率 +3.18pp、Multi-Ability +7.9pp。
3. **CRAFT 优于 PPO**（同为 BN 修复）：DS 45.26 vs 43.55，成功率 16.36% vs 13.64%，Multi-Ability 18.8% vs 14.6%。
4. **能力增益集中在交互类场景**：Overtaking 4.4%→13.3%、Give_Way 10%→40%、Traffic_Sign 0%→2.1%；与 CRAFT「反事实代理 + 交互残差修正」的设计预期一致。
5. 上述结论与论文主结果方向一致（CRAFT 在闭环 Bench2Drive 上取得最强增益）。

---

## 5. 技术要点备忘

### 5.1 BN bug（早期 CRAFT 退化的根因）

- 微调只冻结了 `requires_grad=False`，但视觉 backbone 的 BatchNorm 仍在 train 模式，其 `running_mean/running_var` 会在训练时被 batch 统计量持续更新，导致预训练统计量被污染。
- 证据：对比微调 checkpoint 与 base checkpoint，发生变化的 159 个张量**全部**是 BN 的 running 统计量（`img_backbone.bn1.running_var` 漂移 11.95、`num_batches_tracked` 0→1252），非 BN 权重 0 个变化。

### 5.2 修复方案（已落到全部 6 个微调器）

- 每个 `*_finetuner.py` 的 `Container.train()`：把 actor 的 BN 置 eval。
- 每个 `*_trainer.py` 的 `on_train_start` 钩子（**真正生效**）：在多卡 `--sync_batchnorm` 触发 `convert_sync_batchnorm` 之后，把 BN 重新置回 eval。
- 覆盖：craft / grpo / ppo / reinforce_plus / rift / soft_align。

### 5.3 运行备注

- CRAFT 重训命令（空闲卡 0,1,4,5,6,7，采集 4 卡 + 训练 2 卡）：
  ```bash
  bash scripts/run_train_and_eval.sh \
    -e vad -c scenario -f craft -p bench2drive220 \
    -s 0 -t 1 -r 1 -g 0,1,4,5 -u 6,7 -S
  ```
- 训练产出 2 个迭代的 checkpoint（`iteration=1`、`iteration=2`），评估由 6 个 worker 完成并 merge 到 `simulation_results.json`。
- 评估报告可用 `tools/analyze_eval_result.py` 重新生成。
