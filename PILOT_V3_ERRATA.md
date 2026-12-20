# Pilot v3 勘误（在 Pilot v4 审计中发现；v3 报告原文不修改）

记录时间 2026-12-20，分支 `cc/pilot-v4`。证据：CPU 单元测试 job 87779（`tests/test_v4.py`，109/109 通过），GPU 审计 job 87780（`results/pilot_v4/audit/gpu_audit.json`）。

## E1. D2 的实现与计划不一致（影响结论）

**计划**（`PILOT_V3_PLAN.md` §4.2；`src/looprank/pretrain/model.py` 的文档字符串也这样写）：
> D2_r（无锚点）：x = U Uᵀ y，第 2 轮输入仍为 b；第 3、4 轮只看到 r 维状态。

**实际实现**（`model.py` 的 v3 路径）：

```python
u = (yf @ U) if a.kind == "D1" else ((yf - bf) @ U)    # D2 也减去了锚点 b
...
if a.kind == "D2":
    x = z @ U.t()                                     # 解码端不加回 b
```

即实际计算的是 **x = UUᵀ(y − b) = P(y − b)**，不是 P y。

- **验证**：`test_S21_v3_D2_is_P_of_y_minus_b_not_P_y` 用从头写出的两个参考公式检查。v3 的 D2 与 P(y − b) 一致到 1e-10，与 P y 的差异 > 1e-3。
- **为什么 v3 的审计没发现**：v3 的参考实现 `tests/test_v3.py::explicit_unrolled` 对 D2 使用了同样的编码 (y − b)Uᵀ 与解码 zUᵀ，复制了同一个误解。测试 K 只检查了“闭环实现 = 参考展开”，没有检查参考展开是否等于计划中的公式。
- **受影响的 v3 结果**：
  - screening（100M token，种子 0，dev3，Exploratory）：D2-64 为 3.6588，相对 A4 +7.29%，相对 B64 +12.35%。
  - `PILOT_V3_REPORT.md` §2、§9 的表述“无锚点（D2，+12%）与绝对状态（D1，+3%）明显更差……**锚点是关键成分**”。
  - 这些数字本身是正确测得的，但对应的模型是 **P(y − b)**：第 3、4 轮读到的是投影后的“更新量”，没有任何静态内容。它不是计划中的“无锚点、只保留投影状态 P y”的模型。
- **修正后的解释**：“锚点是关键成分”只对 P(y − b) 这一变体成立，不能推广到“无锚点”本身。v4 中原实现保留为 **D2_legacy**（kind `D2`），新增 **D2_correct**（kind `D2c`，x = P y），在 Stage 22 的 100M screening 中重新比较（r = 64 与 r = 256），结果见 `PILOT_V4_REPORT.md`。
- 不受影响：B、C、D（fixed random U）、D1 的实现与计划一致（CPU 测试 `test_S21_each_kind_matches_its_formula` 对 B、D1 逐项核对）。v3 的 Decision A–G 都不使用 D2。

## E2. “B 需要跨轮保存 d + r 维状态”是实现的性质，不是函数的性质（澄清）

v3 报告（§0 第 3 条、§7）写道：B 在循环之间携带 b（d 维）与 z（r 维），共 d + r 维，多于 A4 的 d 维。

- 这对 v3 的**锚点实现**是对的。但当 UᵀU = I 时，x = b + P(y − b) 恒等于 x ← x + P(y − x)（推导见 `PILOT_V4_PLAN.md` §3.2）。更新形式只需要当前状态 x（d 维），与标准循环相同。
- v4 Stage 21 在 v3 的 B16/B64/B256 checkpoint 上验证了两种实现的等价性：
  - FP64：logits 与梯度的相对差 ≈ 1e-15；
  - FP32：logits 相对差 ≈ 4e-7，NLL 差 0；
  - BF16：dev3 全集 NLL 差 ≤ 3e-5。
- 实测上两种实现的时间与峰值显存相同（训练步 95.4 vs 95.5 ms，峰值 54.58 GB；`gpu_audit.json` 的 `perf_B256_vs_Bu256`）。所以“d + r > d”不构成架构的内在劣势，但也没有带来实际显存收益：autograd 保存的激活远大于跨轮状态。
- v3 关于“动态状态压缩不等于显存压缩、没有显存优势”的结论不变。

## E3. FLOPs 公式中 QR 的反向未计入（可忽略）

`flops.py` 对 QR 只计正向 QR 与每步回缩，未计 QR 的反向。每 token 的摊销量 < 5e3 FLOPs（< 0.001% 的 598.5M），不影响任何等 FLOPs 比较。v4 沿用同一公式并在报告中注明。

## 其他复核项（无误）

- Stage 18 一律使用最终 checkpoint，无早停。
- A3-FM 与 A4 等训练 FLOPs（19,417 步 vs 15,360 步）。B64、B256 比 A4 多 0.13%、0.53%，v3 报告已如实说明。
- v4 代码重现 v3 checkpoint：B16/B64/B256/A4/A3-FM 种子 0 的 dev3 NLL 与训练时记录的数值逐位相同（`gpu_audit.json` 的 `v4_code_reproduces_v3_dev3_*`）。
