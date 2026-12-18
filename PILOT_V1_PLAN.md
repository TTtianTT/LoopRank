# LoopRank Pilot v1 — 实验计划与预注册决策规则

*How Much State Does a Looped Transformer Need?*

本文件在任何实验作业提交之前写成并推送（commit 见 git log）。之后只允许做**可执行性调整**，
且每项调整都追加在文末 §12「修订记录」中，注明日期、原因以及它是否发生在看到 development 结果之后。

---

## 0. 研究问题与边界

研究对象：冻结的 `ByteDance/Ouro-1.4B`（24 个共享 decoder layer × 4 loops，d = 2048），
在自然语言正常 forward 中产生的跨循环隐状态与循环更新。

* RQ1 自然循环更新是否有稳定的低秩结构（局部 / 全局 / 逐循环 / 跨循环）？
* RQ2 高方差方向能否保留语言建模能力？
* RQ3 功能相关子空间（梯度 / Fisher / 学习的投影）是否优于 PCA、随机子空间和幅度对照？
* RQ4 连续多轮经过低维瓶颈后，循环收益还能保留多少？
* RQ5 是否存在跨循环、跨输入、跨语料共享的低维基底？
* RQ6 冻结模型上的证据是否足以支持下一阶段的受控低秩循环架构训练？

不做：从头预训练、LoRA、任何 backbone 参数更新。允许：冻结 backbone 后学习小型正交投影矩阵 U。
**不预设低秩一定有效**；负结果照实报告。

## 1. 记号与模型实现（Stage 0 需逐项核实）

```
h_0 = embed(ids)                         # loop entry（循环入口，单独报告）
for t = 1..4:  h_t = F(h_{t-1})          # F = 24 个共享 layer + 共享 RMSNorm（post-norm）
logits = lm_head(h_4)                    # exit_at_step=3, use_weighted_exit=False, use_cache=False
```

* `h_t`：第 t 轮 **post-RMSNorm** 隐状态（= 第 t+1 轮输入）。
* 自然更新：`δ_1 = h_2 − h_1`，`δ_2 = h_3 − h_2`，`δ_3 = h_4 − h_3`；循环入口 `δ_0 = h_1 − h_0` 单独报告。
* 跨循环边界（boundary）：b1（h1→h2）、b2（h2→h3）是真正把信息传给后续循环的边界；
  b3（h3→h4）的输出只进入 lm_head，**是终端读出，不是 recurrent bottleneck**。
* 读代码得到的预期（待 Stage 0 数值核实）：`current_ut` 只用于 KV cache 索引；`use_cache=False` 时
  F 与循环序号无关。若成立，则 **static-only recurrence（后续每轮都从 b=h_1 出发）在数学上等于
  2 轮 early readout**。我们会分别实现两者并数值比较，不预先混为一谈。
* 注意：官方 `OuroForCausalLM.forward` 在传入 `labels` 时会改用加权 early-exit 混合 logits；
  因此所有 NLL 一律由我们从 `lm_head(h_4)` 自行计算，从不传 `labels`。

## 2. 数据与划分（不同集合使用不同原始文档）

| 集合 | 来源 | 选择规则 | 用途 |
|---|---|---|---|
| A calibration | WikiText-103-raw-v1 **train** | 随机 256 篇文章（seed 20261219），每篇 [BOS]+前 511 token | 所有基底拟合（PCA、梯度、Fisher）与 learned projector 的训练数据 |
| E early-stop | WikiText-103 train（与 A 文章不相交） | 随机 32 篇，每篇 1 段 | learned projector 早停（见 §12 说明） |
| B development | WikiText-103 **validation** | 全部文章，每篇 [BOS]+前 511 token | 全部探索性扫描、方法/rank 选择 |
| C confirmation | WikiText-103 **test** | 全部文章，每篇前两段不重叠 511-token 片段（各加 BOS） | 冻结后一次性确认 |
| C4-A / C4-B / C4-C | allenai/c4 en validation shard 00000（≥256 token 的文档，随机不相交） | 192 / 64 / 128 篇，每篇 [BOS]+前 511 token | 跨语料基底 / 探索 / 确认 |
| 下游 | HellaSwag val、PIQA dev（官方 AI2 包）、ARC-Easy test | 本地缓存；全量或预注册的固定随机子集 | 仅评测；答案绝不进入基底拟合 |

* 文章边界：WikiText 顶级标题行 ` = Title = `；文本先用 lm-eval-harness 的 wikitext detokenizer 还原。
* 序列长度 512（含 BOS）；token 级有效预测 = 每条序列的 n−1 个 shifted label；padding 位置不计入。
* 统计单位：文章 / 文档 / 下游题目为 cluster。
* 所有集合写入 `manifests/data_manifest.json`（文档 id、token 数、序列数、sha256）。
* C4 原始文件：`data/raw/c4/c4-validation.00000-of-00008.json.gz`，
  sha256 `1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f`（git-ignored，从 HF 下载）。

## 3. Stage 0 — 模型正确性与基线（P0）

审计 A–K（结果写入 `MODEL_AUDIT.md`）：
A 官方 forward vs 自定义显式循环 forward；B 空 hook vs 无 hook；C 循环边界 / norm 前后 / 调用顺序；
D `lm_head(h_4)` 复现官方 logits；E rank=d 理论恒等（bypass）与数值恒等（U=I / 完整正交基）；
F rank=0 与显式零更新一致；G 干预不影响更早循环；H causal：修改位置 p 不改变 <p 的任何量；
I batch 内样本互不污染；J toy looped network 单元测试；K 冻结 backbone 参数在所有作业前后 sha 不变。
同时记录 dtype（bf16 vs fp32）对 logits/NLL 的影响。

基线（B、C、C4 各集合）：1/2/3/4 轮 early readout 的 NLL/PPL，以及 static-only recurrence 的 NLL/PPL。

## 4. Stage 1 — 自然循环更新谱（P0）

在 A 上流式累积（fp64）二阶矩 `Σ x xᵀ` 与均值，不保存完整激活。对象：
`h_0..h_4`、`δ_0..δ_3`、`h_t − h_1`（t=2,3,4）、centered δ_t、单位化 δ_t、跨循环合并 δ（b1–b3 与 b1–b2）。
统计：奇异值谱、stable rank、熵有效秩、50/90/95/99% 能量 rank、token 范数、相对更新范数
`‖δ_t‖/‖h_t‖`、相邻更新 cosine、主角度、子空间重叠、held-out（B、C4-B）重建能量、跨语料与跨循环迁移。
区分：(1) 单序列局部低秩（每条序列 511×2048 矩阵的 SVD），(2) 跨样本全局低秩，(3) 逐循环基底，
(4) 跨循环共享基底；centered 与 uncentered 分别报告；affine（均值+低秩残差）单独报告均值的额外能量。

## 5. Stage 2 — 单步更新投影（P0）

当前循环输入 x，`y = F(x)`，`δ = y − x`，压缩后 `y' = x + P_r(δ)`，`P_r = U_r U_rᵀ`。
rank grid：0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048（dev 全扫描）。

| id | 方法 | 说明 |
|---|---|---|
| U0 | full | bypass（不投影）；另测数值恒等 U=I |
| U1 | zero | δ' = 0 |
| U2 | Haar random | 3 个种子（关键 rank 5 个） |
| U3 | Delta PCA | 该边界 δ_t 的 uncentered 二阶矩 top-r |
| U4 | Hidden-state PCA | 该边界输出状态 h_{t+1} 的 uncentered 二阶矩 top-r |
| U5 | Bottom PCA | δ_t 二阶矩 bottom-r（负对照） |
| U6 | Energy-matched scalar | (a) 当前更新：`‖P δ‖/(‖δ‖+ε)·δ`（使用当前 token 的范数统计，标注为 oracle 幅度）；(b) 固定标量 `α_r = sqrt(E‖Pδ‖²/E‖δ‖²)`（仅 A 估计） |
| U7 | Shared cross-loop Delta PCA | 合并 δ_1..δ_3 的二阶矩 |
| U8 | Centered affine PCA | `μ_t + P_c(δ − μ_t)`，均值向量是额外 d 维参数 |
| U9 | Norm-restored PCA | `Pδ · ‖δ‖/‖Pδ‖` |
| U10 | Mean update only | δ' = μ_t（A 上的平均更新） |

位置：b1、b2、b3（终端）、b1+b2（**A：只压缩真正跨循环边界，最后一轮完整读出**）、
b1+b2+b3（**B：含终端在内全部压缩**）。所有有效 token 都干预；连续干预基于已干预状态**重新执行**下一轮
（闭环）。未干预轨迹的 δ 只用于单独标注的 open-loop 诊断。
指标：NLL、PPL、相对 PPL 增量、token 级 KL(full‖comp)、top-1 一致率、top-5 重叠、保留更新能量、
状态范数、更新范数、逐循环误差 `‖h'_t − h_t‖/‖h_t‖`。

## 6. Stage 3 — 功能子空间（F0–F3、F6 为 P0；F4、F5 为 P1）

对边界 t，`h(τ) = x + τ(y − x)`，把 h(τ) 放在**同一个目标位置**（第 t+1 轮输出），其余循环自然运行，
对 A 上真实 next-token NLL（总和）求 `g = ∂L/∂h(τ)`：
τ=1 clean gradient（自然输出处）、τ=0 start gradient（把输入 x 放到输出位置）、τ=0.5 midpoint gradient。
F2 = clean 梯度二阶矩 top-r；F3 = midpoint；F4 = {0, 0.5, 1} 合并；F5 = Fisher：按完整模型分布
采样标签的 score gradient 二阶矩（**不用 KL(full‖comp) 在相同分布处的梯度——其一阶梯度为零**，
单元测试覆盖此陷阱）；raw 与单位化梯度两种 PCA 都做。记录梯度范数分布、零梯度率、谱、状态数量、
forward/backward 成本。所有基底使用同一批 A token（相同数据预算）。

F6 learned orthogonal projector：冻结全模型，只学 U（`U = QR(W)`，正交误差逐步记录），
目标 `E KL(p_full ‖ p_comp)`，作用于 Stage 4 的 shared 真动态瓶颈；rank 64、128（P0），
初始化 PCA（主）与 random（对照）；Adam，至多 400 步，每 25 步在 E 上早停；保存训练曲线。
不收敛时先检查实现与优化，再报告失败。

## 7. Stage 4 — 真动态状态瓶颈（P0，最关键）

`b = h_1`；`z_1 = 0`；非终端循环 `x_t = b + U z_t`，`y = F(x_t)`，`z_{t+1} = Uᵀ(y − b)`；
最终 `logits = lm_head(F(x_3))`（终端读出不加瓶颈；加瓶颈的版本单独报告为 BN-all）。

| id | 条件 |
|---|---|
| S0 | Full recurrence |
| S1 | Static only（每个后续循环都从 b 出发 = rank 0） |
| S2 | Static + random dynamic state（3 种子） |
| S3 | Static + PCA dynamic state：(a) 累计状态 `h_t − b` 的合并 PCA（主）；(b) 相邻更新 δ 的合并 PCA；(c) loop-specific 累计 PCA |
| S4 | Static + gradient dynamic state（dev 上最好的梯度基底） |
| S5 | Static + learned dynamic state（F6） |
| S6 | 无静态锚点的完整状态压缩 `x = UUᵀy` |
| S7 | Mean anchor（A 上状态均值 m）+ 压缩 |
| S8 | Embedding anchor（`h_0`）+ 压缩（尺度不匹配，探索性） |
| S9 | Shuffled z（batch 内跨样本置换 z，b 不变） |

**等价关系**（推导写入 MODEL_AUDIT.md 并有单元测试）：shared 固定 U、同一静态起点时，
Stage 2 的连续逐步更新投影（b1+b2）与 Stage 4 累计状态投影**数学上完全相同**：
`h'_3 = h'_2 + P(y_3 − h'_2) = (I−P)h'_2 + P y_3 = (I−P)b + P y_3 = b + P(y_3 − b)`，
因为 `(I−P)h'_2 = (I−P)b`。因此该组合只作为一个结果报告，不作为独立发现。
loop-specific U_t 不等价：逐步更新投影的累计状态位于 `span(U_1) + span(U_2)`，维数可达 2r。
信息路径审计：下一轮输入只由 (b, z) 重建；`use_cache=False`；不保留未压缩 history / 原始轨迹 / 额外 residual。
报告：动态状态维度 r、静态维度 d、持久化总维度 d + r、投影参数量、额外 FLOPs。
**不宣称 d + r < d，不把动态状态压缩率写成显存压缩率。**

## 8. Stage 5 — 泛化与下游（LM 确认为 P0；下游为 P1）

dev 上选择少量代表性配置并冻结（§10），在 C 与 C4-C 上一次性确认；下游：HellaSwag / PIQA / ARC-Easy，
lm-eval-harness 风格的 likelihood 多选打分（context/continuation 边界按 harness 规则，续写前置空格，
序列前加 BOS），主指标 acc_norm（按字符长度归一），次要 acc；报告样本数、Full / Static / 压缩准确率、
pp 差、配对 bootstrap CI、循环收益。若某任务 Full 与 Static 无可靠差异，标为不适合评估收益保留率。

## 9. Stage 6 — 跨模型参考（P1，仅在预算允许时）

Ouro-2.6B：自身的 PCA（及可行时功能基底），冻结方法在 rank 64/128/256 测试。
Qwen2.5-1.5B（dense reference）：28 层切成 4 个 7 层 block（相对深度 0.25/0.5/0.75/1.0），
压缩 block 更新；控制 block 深度、原始计算收益（跳过 block）、相对 rank、更新幅度。不据此断言权重共享导致低秩。

## 10. 统计量与预注册决策规则

主指标：`ΔNLL = NLL_comp − NLL_full`（token 加权，nats/token）；相对 PPL 增量 `exp(ΔNLL) − 1`；
KL(full‖comp)；循环收益保留率 `R = (NLL_static − NLL_comp)/(NLL_static − NLL_full)`，
**先报告分子与分母**，不裁剪到 [0,1]。

分母 `D = NLL_static − NLL_full` 有效 ⇔ D 的 95% CI 下界 > 0 **且** D ≥ 0.02 nats/token；
否则 R 记为 INCONCLUSIVE。
Bootstrap：以文档 / 题目为 cluster 的配对 cluster bootstrap，B = 2000，种子 20261219；
比值类统计量在每个 bootstrap 复本中按“和之比”重新计算；随机基底 / 训练种子的变化与数据抽样不确定性分开报告。

决策（在 C 上评估真动态瓶颈 mode A，即 b1、b2 被压缩、终端完整；基底与 rank 由 dev 选出并冻结）：

* **A Strong Go**：存在 r ≤ 128 使相对 PPL 增量 ≤ 2%、R ≥ 0.90、下游宏平均准确率下降 ≤ 1 pp。
  “确认”需 CI 版本：ΔNLL 上界 ≤ ln 1.02 且 R 下界 ≥ 0.90；只有点估计满足时记为“点估计满足（未确认）”。
  下游 CI 不足以支持非劣性时标为 provisional。
* **B Go**：r ≤ 256，相对 PPL 增量 ≤ 5%、R ≥ 0.80、下游下降 ≤ 2 pp（同样的 CI / 点估计分级）。
* **C Functional Low Rank**：同 rank、同划分下，功能基底或 learned projector 的 ΔNLL 显著低于 PCA
  （配对差 CI 不含 0）且压缩损失相对降低 ≥ 20%；同时报告绝对 NLL 改善与 CI。
* **D Shared Subspace**：shared vs loop-specific，(i) 相同 rank（动态状态相同）与 (ii) 匹配总参数量
  （shared 2r vs 两个 loop-specific r）两种口径分别报告；shared 在 (i) 下 ΔNLL 差 ≤ 0.01 nats
  或相对差 ≤ 10% 记为“共享基底足够”。
* **E Accumulated Error**：在单边界干预相对 PPL 增量 ≤ 2% 的 rank 上，连续干预（b1+b2）的
  ΔNLL 超过单边界之和的 1.5 倍且 CI 排除可加性（比值 CI 下界 > 1），即成立；同时量化逐循环误差与范数漂移。
* **F Weak Frozen Compressibility**：rank 512 时 PCA、功能基底、learned 中最好的一个仍有相对 PPL 增量 > 5%
  或 R < 0.80。只能说明冻结模型不易直接压缩，**不能否定端到端低秩训练**。
* **G Inconclusive**：D 无效（Static 与 Full 接近或无可靠循环收益）时，不把压缩后的高性能解释为保留了循环计算。

## 11. 冻结、确认与预算

* 冻结前：数据 manifest、样本规则、模型 revision、rank grid、主指标、主要比较、随机种子、方法超参数、
  决策标准与代码 commit 写入 `configs/pilot_v1_confirm.json`，记录其 sha256 与 git commit；
  确认作业启动时校验 sha256 与代码版本，不一致即退出。探索结果写 `results/pilot_v1/explore/`，
  确认结果写 `results/pilot_v1/confirm/`。
* 冻结的确认 rank：32, 64, 128, 256, 512（learned 只在其训练 rank）。
* 资源：全局（整个账号）最多 2 张 GPU（running + pending 均计入），单作业单卡；本 Pilot 新增 GPU 预算 10 GPU-h
  （含失败、取消、调试）；`scripts/slurm/submit.sh` 每次提交前在文件锁下检查 squeue / scontrol / sacct，
  超额即拒绝。所有计算（含单元测试、分析、绘图）通过 sbatch + srun；CPU 作业不申请 GPU。
  新增磁盘预算 40 GB。
* 预算分配（预估，按优先级）：Stage 0 0.4，Stage 1 0.4，Stage 2 1.0，Stage 3 1.5，Stage 4 1.0，
  Stage 5 LM 0.5 + 下游 1.5，Stage 6 2.0，余量 1.7 GPU-h。不足时按 P0 → P1 的顺序保留，
  P1（下游、Ouro-2.6B、Qwen）先砍并标 NOT RUN。

## 12. 修订记录

* 2026-12-19（写计划时）：learned projector 的早停使用与 A 不相交的 WikiText train 文章集合 E，
  而不是 B（development）。原因：B 同时用于所有方法的 rank/方法选择，若再用于早停会使 learned 在 B 上的
  比较产生偏向；E 同样是不参与基底拟合的独立文档，C 仍完全不参与任何选择。
* 2026-12-19 01:00（Stage 0 结果之后）：MODEL_AUDIT 中“数值 rank-d 投影”的容差由固定的 max-abs 0.5 改为
  以测试 I 测得的 bf16 batch-composition 噪声底（相对 L2）为标准；图结构相同的比较仍要求完全相等（0）。
  原因：固定阈值是拍脑袋的，fp32 投影回写 bf16 后经后续循环传播的差异与 batch 形状差异同量级。
* 2026-12-19 01:05（第一次 dev sweep 之后）：sweep 中 `BASE|static` 漏写 `static_only=True`（与 full 相同）。
  分析改用显式 rank-0 瓶颈 `S4|static|b12|r0`（与 static-only 逐位相同，MODEL_AUDIT F）；脚本已修复。
  原始逐文档结果不受影响。
* 2026-12-19 01:08（看到 P0 learned projector 的 E 集合曲线之后、冻结之前）：P0 设置（≤400 步、
  LR 网格 {3e-4, 1e-3, 3e-3}）在两个 rank 上都选中网格上界 3e-3，r128 的最佳步数 375 接近 400 上限。
  因此追加一个**探索性扩展族**：rank 32/64/128/256/512、≤1000 步、LR 网格 {1e-3, 3e-3, 1e-2}、patience 6，
  选择仍只用 E。P0 与扩展族都在 dev 上评估；冻结时每个 rank 选 dev 最好的 learned 版本，确认集上
  同时报告 P0 版本，以便区分“预注册设置”与“扩展设置”。
* 2026-12-19（执行层面）：node01 上的作业无法启动 step（0 CPU、日志为空），本 Pilot 的作业固定在 node02
  （B300q）运行；被卡住的两个 CPU 作业已取消，计入 RUN_LOG。
* 2026-12-19 01:35（看到扩展 learned 族在 E 上的曲线之后、冻结之前）：所有 learned 运行都显示明显的
  训练/早停 KL 差距（例如 r128：train KL ≈ 0.032，E 上 KL ≈ 0.089），说明 256 条校准序列可能限制了 learned
  projector。追加一个**探索性数据规模检查**：`wt_calib_big` = wt_calib + 同一训练集随机排列中位于 wt_early
  之后的 1792 篇文章（共 2048 条，与 E/B/C 文档不相交，脚本断言），用扩展族的设置训练 r64、r128（后缀 `_big`）。
  仍只用 E 早停、B 选择；确认集上与其它 learned 版本一起报告，不替代预注册的 P0 结论。
* 2026-12-19 02:01 **冻结**：`configs/pilot_v1_confirm.json`（config_sha256 583daf50…，文件 sha256 03f40841…，
  构建时代码 commit 3d88c837）。dev 选择：最佳功能基底 = 归一化 Fisher（bn_nfisher，rank 64/128/256 平均 ΔNLL 最低）；
  每个 rank 的 learned 版本 = dev ΔNLL 最低者（r32 `_x`、r64/r128 `_big`、r256/r512 `_x`），其余 learned 版本同时在确认集报告。
  确认集此前从未被任何作业读取（除 data prep 的切分与 hash）。
