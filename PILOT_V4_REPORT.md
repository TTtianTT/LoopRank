# LoopRank Pilot v4 报告：Do All Hidden Channels Need to Recur?

（草稿：随实验进度填写；最终版本见文末“状态”。）

分支 `cc/pilot-v4`（基于 v3 的 `170ebaf`）。计划与全部预注册修订见 `PILOT_V4_PLAN.md`（R0–R5，append-only），v3 勘误见 `PILOT_V3_ERRATA.md`，实现审计见 `PILOT_V4_MODEL_AUDIT.md`，作业记录见 `results/pilot_v4/RUN_LOG.md`、`jobs.csv`、`budget.json`。所有计算都通过 Slurm（`scripts/slurm/submit_v4.sh` → sbatch → srun）。

标签：**Confirmed**（预注册检验，在冻结后的确认集上满足预注册阈值）；**Exploratory**（screening、dev4、单种子、事后分析）；**Inconclusive**；**Not Run**；**Implementation Limitation**。

---

## 1. 设置

### 1.1 研究问题
- RQ1：固定的通道切分（无可学习投影）能否达到 learned low-rank 接口的效果？
- RQ2：中等比例的循环更新是否优于全部通道更新？
- RQ3：B256 在 v3 中的优势在更长训练（3B token）与严格等计算下是否保持？
- RQ4：不更新的固定通道起什么作用？
- RQ5：部分循环改善的是优化、最终质量，还是只是一种正则？

### 1.2 模型
与 v3 相同的主干：d = 512，6 个共享 pre-norm 层，8 × 64 heads，SwiGLU 1408，RMSNorm 与共享 loop-boundary norm，RoPE，tied embedding，seq 512，Llama-2 32K tokenizer，T = 4，bf16 autocast（fp32 残差流），只编译共享栈。A4、S_r：35,658,240 参数（embedding 16,384,000）；B256/Bu256/D1/D2/D2c-256：+131,072（+0.37%）。边界规则见图 1 与 `PILOT_V4_MODEL_AUDIT.md` §1。

### 1.3 训练协议
AdamW(0.9, 0.95)，wd 0.1，clip 1.0，lr 1e-3，batch 128 × 512 = 65,536 token，WSD（100 步 warmup，最后 20% 线性衰减）。100M = 1,536 步；1B = 15,360 步；3B = 45,776 步（2,999,975,936 token）。每 token 训练 FLOPs：A4 = S256 = 598,548,480；A3 = 473,487,360；B256 = 601,702,400（+0.53%）。A3-FM（与 S256 等训练 FLOPs）57,867 步；A3-FM-B256 58,172 步。

### 1.4 数据（job 87808，`manifests/pilot_v4/data_manifest.json`，PLAN R4）
- train3（v3，1,708,930,819 token，sha256 与 v3 manifest 一致）+ train4_ext（FineWeb-Edu sample/10BT 分片 002–004；2,206,000 篇文档，精确去重删除 28,040 篇与 v3 重复、21,101 篇内部重复；2,151,935 篇，2,519,515,543 token）。
- **train4 = 4,228,446,362 token，一个 epoch 64,520 步；所有 Stage 24 运行（最长 58,172 步）都不到一个 epoch，没有重复窗口。** Stage 22/23 使用 train3 与 v3 的窗口顺序（tag 3），以便与 v3 运行严格配对；Stage 24 使用 train4 与新的窗口顺序（tag 4）。
- 评测集（文档级切分，13-gram 重叠 ≥ 50% 的文档删除）：dev4 973,863 有效 token（960 篇）；confirm4 1,911,513（1,917 篇）；stat4 1,926,063（1,857 篇，只用于干预统计与梯度诊断）；cross4 1,000,116（C4 en validation 分片 1，1,768 篇）。新评测集 13-gram 平均 6.7–6.8% 出现在 train4 中（cross4 0.8%），新旧评测集之间 ≤ 0.12%。

---

## 2. Stage 21：D2 修复与锚点/更新形式的等价性

### 2.1 D2 勘误（`PILOT_V3_ERRATA.md` E1）
v3 的 `D2` 实际实现为 x = P(y − b)，不是计划中的 x = P y（CPU 测试确认；v3 的参考实现复制了同一误解）。v4 保留原实现为 **D2_legacy**，新增 **D2_correct**（x = P y）。

### 2.2 B ≡ Bu（Decision A）
推导：P 为正交投影时 (I − P)x_t = (I − P)b 对所有 t 成立，所以 b + P(y − b) = x + P(y − x)。作为 Ũ 的函数（经 QR）两者处处相等，对 Ũ 的梯度相等；对 U 的欧氏梯度不同，Stiefel 切向分量相同。

验证（CPU fp64 toy + v3 的 B16/B64/B256 1B checkpoint；详见 `PILOT_V4_MODEL_AUDIT.md` §3.2）：
- FP64：logits、NLL、backbone 与 Ũ 梯度的相对差 ≈ 1e-15。
- FP32：logits 相对差 4e-7，ΔNLL = 0，KL 2.5e-12，backbone 梯度相对差 2.4–3.2e-7（重跑噪声 7e-8）。
- BF16：批内 |ΔNLL| ≤ 2.8e-4，KL 1.4e-4，top-1 一致 99.4–99.5%；dev3 全集 |ΔNLL| ≤ 3e-5。
- 欧氏 dL/dU 相差 23–44%，切向分量相差 1e-15。第一个边界逐位相同，差异从第二个边界开始（fp32 舍入与 1e-6 级的正交误差）。
- 实测：B256 与 Bu256 的前向（13.23 vs 13.27 ms）、训练步（95.4 vs 95.5 ms）与峰值显存（3.41 / 54.58 GB）相同。
- 训练层面（Stage 22，100M）：Bu256 vs B256 的 dev4 relPPL +0.01% [−0.15, +0.16]，与同一函数的重跑差异（+0.24%）同量级。

**Decision A：成立（数学等价，三个 checkpoint 上 FP64/FP32/BF16 的预注册容差全部满足）。** 锚点形式“需要 d + r 维跨轮状态”是实现的性质；更新形式只需 d 维，但两者实测显存相同（autograd 保存的激活远大于边界状态）。

---

## 3. Stage 22：100M screening（种子 0；Exploratory）

18 个新运行（jobs 87785、87786）+ 复用 v3 的 16 个 screening 运行；dev4 由同一脚本事后评测（87810）；分析 87859（`analysis/screen.json`，`screen_table.csv`）。

**噪声基线**：同一函数的两次训练（B256 的 v3 运行 vs v4 重跑）相差 +0.24% [+0.09, +0.38]；同一架构不同初始化抽样（S256-first、S256-interleave vs S256）相差 −0.13% 与 +0.31%。文档 bootstrap 的 CI（约 ±0.2%）不包含训练随机性，单次运行之间小于约 0.3% 的差异不可解释。

| 配置 | dev4 relPPL vs A4 | 配置 | dev4 relPPL vs A4 |
|---|---|---|---|
| A2（r = 0） | −2.22% | B16 | −3.07% |
| S16 | −2.54% | B32 | −3.25% |
| S32 | −2.94% | B64 | −4.36% |
| S64 | −3.02% | B128 | −4.71% |
| S128 | −3.56% | B256 | −4.59% |
| S192 | −4.19% | Bu256 | −4.59% |
| S256 | −3.89% | D64（固定 Haar U） | −3.27% |
| S320 | −3.99% | D256 | −3.86% |
| S384 | −3.19% | D1-64 / D1-256（b + Py） | −1.40% / −1.79% |
| S448 | −3.20% | D2_legacy-64 / -256（P(y − b)） | +7.12% / +0.61% |
| A3 | −3.47% | D2_correct-64 / -256（P y） | +14.26% / +7.04% |

- **S_r 的比例曲线**：r/d 在 0.375–0.625（S192–S320）附近最好，两端（S16、S448）较差。**在 100M 时 A4 是 A 系列中最差的**（A3 −3.47%，A2 −2.22%），所以“优于 A4”在此阶段主要反映 4 轮模型早期训练慢。
- **learned vs 固定**：r = 256 时 S256 vs B256 +0.73% [+0.57, +0.90]，S256 vs D256 −0.04%，D256 vs B256 +0.77%；r = 64 时 S64 vs B64 +1.40%，S64 vs D64 +0.25%。即在 100M，固定坐标 ≈ 固定随机子空间，learned U 好约 0.7–1.4%。
- **D2 修复的结果**：完全去掉锚点（D2_correct，x = P y）比 v3 的 D2_legacy 更差（r = 64：+14.26% vs +7.12%；r = 256：+7.04% vs +0.61%），且差于 A4。v3“锚点（保留固定的非循环成分）是关键成分”的定性结论在修正定义下仍成立，而且更强；但 v3 报告中“无锚点 +12%”的数值描述的是 P(y − b) 这一变体。

（以下各节待 Stage 23–26 完成后填写。）
