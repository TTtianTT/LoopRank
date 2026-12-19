# LoopRank Pilot v2 — 实验计划与预注册决策规则

*Optimization vs parameterization: what limits a low-dimensional dynamic state in a frozen looped Transformer?*

分支 `cc/pilot-v2`，基于 `cc/pilot-v1` 的 `0be3afe`。v1 的代码、结果、配置和报告全部保留，不修改。
本文件在任何 v2 实验作业提交前写成并推送。之后只允许**可执行性调整**，每项调整都追加到 §13「修订记录」，
写明时间、原因，以及调整发生在看到哪些结果之前或之后。

---

## 0. 本轮问题

1. **Q-opt**：v1 learned orthogonal projector 在 R≈0.8 附近的平台，是优化/数据不足，还是参数化约束？
2. **Q-untie**：解耦编码器与解码器（z = Vᵀ(y−b)，x = b + W z）能否显著提高低维动态状态的功能容量？
3. **Q-geo**：随机投影“rank 越大越差”的异常，能否由正交扰动几何（Pδ = aδ + ε）解释？
4. **Q-depth**：连续压缩的超可加损失，有多少来自循环深度本身的非线性收益（有效深度混淆）？
5. **Q-go**：现有证据是否足以支持启动小规模受控架构预训练？（本轮只给建议，不启动）

范围：冻结 `ByteDance/Ouro-1.4B@574fa66c` 的 backbone，只训练压缩接口与小型门控模块。
不做从头预训练、LoRA 或任何 backbone 更新。Ouro-2.6B 只在预算允许时复现最关键的 M1 vs M3 比较。

## 1. v1 审计结论与命名对照

### 1.1 已审计的 v1 实现（本轮先复核，`tests/test_core.py` 会全部重跑）

| 组件 | 文件 | 复核结论 / v2 处理 |
|---|---|---|
| 闭环执行 | `src/looprank/loops.py::run_policy` | 从第一个干预边界开始重新执行后续循环；更早的循环复用自然轨迹（审计 G）。v2 沿用 |
| 投影干预 | `loops.py::Transition` | 投影算术为 fp32，结果写回 bf16。bottleneck 的锚点是 `aux['b'] = h1`。rank 0 = static（审计 F）。v2 沿用；新增类型放在新模块，不改旧类型 |
| learned projector | `functional.py::LearnedProjector`、`scripts/stage3_learn.py` | `U = QR(W)` 带符号约定；目标是有效 token 上的平均 KL(p_full‖p_bn)；Adam + 余弦衰减到 0.1×；无 warmup；早停与 checkpoint 选择只用 E 的 KL（阈值 1e-5，patience 计数）。**问题**：① `_big` 的 best_step 触及 1000 步上限，训练饱和未被证明；② `grad_norm` 只记录最后一步，不是区间均值；③ 只有 KL 一个选择标准。v2 训练器修正 ②，同时记录 KL 与 NLL 两种选择标准 |
| 下游打分 | `data.py::encode_mc`、`mc.py` | continuation = `tok(ctx+' '+choice)[len(tok(ctx)):]`，前缀一致性检查 0 失败；序列前加 BOS（harness 默认**不**加 BOS，这是已知偏差）；acc_norm = ll / 选项字符长度（不含分隔空格，与 harness 相同）；MC 用带 padding 的显式 mask 路径。v2 在 Stage 13 逐项核查（§9.3） |
| shared basis 等价性 | `tests/test_core.py::test_shared_fixed_basis_equivalence_stage2_vs_bottleneck` | float64 下精确成立；bf16 下差异在噪声底内（MODEL_AUDIT E）。v2 重跑 |
| Slurm 保护 | `scripts/slurm/submit.sh` | flock 下检查全账号 squeue（running + pending + array 展开，所有分区和项目）+ sacct 预算。**缺口**：① squeue/scontrol 失败时 GPU 计数会被当作 0，v2 改为拒绝提交；② 分区写死为 B300q；③ 预算和账本只对应 v1。v2 增加 `--pilot v2`：作业名前缀 `l2-`，预算 8 GPU-h，账本 `results/pilot_v2/submissions.tsv`；增加 `--partition`。全局 2 卡上限逻辑不变 |

### 1.2 v1 名称对照（v1 计划 id ≠ v1 代码前缀）

v1 代码中的 `S2|…` 和 `S4|…` 是**阶段前缀**（Stage 2 更新投影、Stage 4 真瓶颈），不是计划中的条件编号 S2 或 S4。
例如 learned 在代码里叫 `S4|learned_r128_cpca_big|b12|r128`，但它在计划里是条件 S5。

| v1 计划 id | v1 代码名 | 实际方法 | v2 名称 |
|---|---|---|---|
| S0 | `BASE|full` | 完整 4 轮 | `BASE|full4` |
| S1 | `BASE|static`、`S4|static|b12|r0` | static-only（≡ 2 轮读出） | `BASE|static`（同时报告 `BASE|full2`） |
| — | `BASE|readout3` | 3 轮读出 | `BASE|full3` |
| S2 | `S4|bn_rand|b12|r*|s*` | Haar 随机动态状态 | `BN|rand|b12|r*|s*` |
| S3a / S3b / S3c | `S4|bn_cpca` / `bn_dpca` / `bn_cpca_ls` | 累计状态 PCA / 相邻更新 PCA / loop-specific PCA | `BN|pca|…`（= **M0**） |
| S4 | `S4|bn_nfisher` 等 | 梯度/Fisher 基底 | `BN|nfisher|…` |
| S5 | `S4|learned_r{r}_{init}{suffix}` | learned orthogonal（F6） | `IF|M1v1|…`（v1 checkpoint） |
| S6 / S7 / S8 / S9 | `noanchor` / `meananchor` / `embanchor` / `shuffle` | 无锚点 / 均值锚点 / embedding 锚点 / 打乱 z | 不再运行 |
| U0–U10 | `S2|<method>|<pos>|r*` | 单步更新投影 | `UPD|<method>|<pos>|r*` |

v2 统一命名为 `FAMILY|method|position|r<rank>|<variant>`。FAMILY 取 BASE、UPD（更新投影）、BN（固定基底真瓶颈）、
GEO（Stage 8 几何）、ACC（Stage 9 交互/匹配对照）、IF（学习接口）。

## 2. 数据（全部为 v1 从未使用过的原始文档）

v1 的 wt_calib / wt_calib_big / wt_early / wt_dev / wt_confirm / c4_* / 下游集合在 v2 中只作**历史复现**，
不再称为独立确认集。

| 集合 | 来源 | 规则 | 用途 |
|---|---|---|---|
| `train2` | WikiText-103 train 中 v1 未用的文章 | 新随机排列（种子 `seed_for('data-v2','wt-train')`）；排除 v1 全部文档 id；≥511 token；取第一段 511 token | 接口训练（T2/T3 的“更多独立数据”）。规模由可用文档决定，目标 ≥16,384 篇 |
| `es2` | 同上，与其余集合不相交 | 64 篇 | 训练中的早停与 checkpoint 选择（KL 主标准、NLL 诊断）。不用于方法比较 |
| `dev2` | 同上 | 192 篇 | 全部探索性比较与配置选择（Stage 7–12） |
| `confirm2` | 同上 | 384 篇 | **主确认集**：冻结后一次性评估 |
| `cross2` | C4 en validation shard 00000 中 v1 未用的文档 | ≥256 token，384 篇，第一段 | 跨语料确认（只评估，不做任何选择） |
| `mc2_*` | HellaSwag **train**（随机 3000 题）、PIQA **train**（随机 2000 题）、ARC-Easy **train + validation**（全部） | v1 未用的 split | 下游确认 |
| 历史集 | v1 的 wt_dev、wt_confirm、c4_confirm、v1 下游三集 | — | 只作历史复现与 HellaSwag 机制诊断 |

* WikiText 的 train/val/test 来自不同文章。v2 的 WikiText 集合都取自 train split，与 v1 的开发集和确认集文章不同。
  如果可用的新 WikiText 文档不足以组成 confirm2（< 384 篇），改用 C4 作主确认集，并在 §13 记录。
* 去重：
  - 按原始文本（规范化空白后）的 sha256 去掉完全重复的文档；
  - 检查 v2 每个评估集与每个 v1 集合、以及与 train2 的文档 id 交集，要求为空；
  - 检查完全相同的序列 hash；
  - 检查 13-gram token 重叠率（每个序列有多少 13-gram 出现在对方集合中）。
  结果写入 `manifests/data_manifest_v2.json`。
* 下游 fresh split 与 v1 split 之间，检查完全相同的 context 字符串，并报告。

## 3. 统一设置

* 模型：Ouro-1.4B `@574fa66c`；bf16，sdpa，`use_cache=False`，固定 4 轮，logits = lm_head(h4)。
  所有接口算术用 fp32，结果写回 bf16。
* 静态锚点 `b = h1`。动态瓶颈作用于两个真正的循环边界 b1、b2，最后一轮完整读出。
  持久化维度为 d + r，**不宣称显存节省**。
* 硬件：v1 在 B300（node02）运行。v2 开始时 B300q 的三个节点都处于 drain 状态，v2 改用 **B200q（node04）单卡**。
  v1 的数值（例如 learned checkpoint 的 dev 结果）在 v2 中都在 B200 上重新评估，与 v2 条件做同批次配对比较，
  不直接引用 B300 上的数字作配对比较。
* 指标：
  - ΔNLL = NLL_comp − NLL_full（token 加权）；relPPL = exp(ΔNLL) − 1；KL(full‖comp)；top-1 一致率；
  - R = (NLL_static − NLL_comp)/(NLL_static − NLL_full)，先报告分子与分母，不裁剪；
  - **ΔNLL_vs3 = NLL_comp − NLL_full3**，相对 3 轮完整模型的差距；
  - 下游 acc_norm（主）和 acc。
* 统计：
  - 以文档或题目为 cluster 的配对 bootstrap，B = 2000，种子 20261219；比值类统计量在每个复本中按“和之比”重算。
  - D 有效 ⇔ D_lo > 0 且 D ≥ 0.02，否则 R 记为 INCONCLUSIVE。
  - **训练种子不确定性与数据抽样不确定性分开报告**：
    - 种子平均模型的 CI，做法是先对种子平均逐文档 NLL 和，再做 bootstrap；
    - 种子间的均值、SD 与范围另外列出；
    - 也报告“每个种子单独都满足”的判断。
  - 不足 3 个训练种子的比较标为 **[降级: n 种子]**。

## 4. Stage 7 — 有效深度基线（P0）

在 dev2、confirm2、cross2 以及历史集上测量：

* Full 1/2/3/4 loops：NLL、PPL、KL、top-1 一致率、下游准确率、各轮边际收益。
* 显式零更新：zero(b1)、zero(b2)、zero(b1+b2)。

逐位核对 zero(b1) ≡ 3 轮、zero(b2) ≡ 3 轮、zero(b1+b2) ≡ 2 轮。记录 logits max-abs 差与 NLL 差；同一 batch 内应为 0。

由此计算：

* 边际收益 g_t = NLL(t−1) − NLL(t)；
* 离散二阶差分 g_3 − g_4 与 g_2 − g_3；
* 零更新的超可加比值 Δ(2 loops) / (Δ(3 loops, 经 b1) + Δ(3 loops, 经 b2))；
* 零更新的交互项 I_zero（见 Stage 9）。

全部带 CI。v1 的近似值（0.017、0.324、≈ 9.5 倍）不作为测量值引用。
**禁止把原始 NLL 超可加性直接解释为低秩投影特有的误差放大。**

## 5. Stage 8 — 随机投影几何（P0：b1；P1：b2、b1+b2）

### 5.1 分解与数值检查

对边界的自然更新 δ = y − x 和正交投影 P（逐 token 计算）：
`a = ‖Pδ‖²/‖δ‖²`，`ε = Pδ − aδ`，于是 `Pδ = aδ + ε`、`⟨ε, δ⟩ = 0`、`‖ε‖² = a(1−a)‖δ‖²`。

数值核对内容：
- 正交性与范数恒等式（fp32，报告最大误差）；
- G3 + G4 重构 G2；
- Haar 投影的 E[a] = r/d，以及 Var[a] 与 Beta(r/2, (d−r)/2) 的理论值对比。

### 5.2 条件

rank ∈ {0, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 1920, 2016, 2048}，Haar 随机种子 {0, 1, 2}，dev2 全量。

| id | 新状态 | 说明 |
|---|---|---|
| G0 | x + δ | 原始更新（= full） |
| G1 | x | 零更新 |
| G2 | x + Pδ | 投影更新 |
| G3 | x + aδ | 只保留平行分量（逐 token 的 a） |
| G4 | x + ε | 只保留正交扰动 |
| G5 | x + aδ + η | η ⟂ δ 随机方向，‖η‖ = ‖ε‖（逐 token） |
| G5r | x + aδ + η_r | 同 G5，另外匹配 ε 在当前状态 x 上的径向分量：⟨η_r, x⊥⟩ = ⟨ε, x⊥⟩，x⊥ 是 x 中与 δ 正交的部分 |
| G6 | x + δ + ε | 完整更新加正交扰动 |
| G7 | x + √a·δ | 范数匹配的标量更新（‖√a δ‖ = ‖Pδ‖） |
| G8 | x + aδ − ε | 正交扰动取反 |
| G9 | x + Pδ·‖δ‖/‖Pδ‖ | 范数恢复到原更新的投影方向 |

**二维扰动**：δ_new = αδ + βη，η ⟂ δ，‖η‖ = ‖δ‖，α ∈ {0, .25, .5, .75, 1}，β ∈ {0, .1, .25, .5, .75, 1}。
η 用两个种子。记录 NLL、KL 和编辑后状态范数。

**PCA 与 learned 的几何孪生**：
- 对 Δ-PCA（`d1` 基底；r ∈ {32, 128, 512, 1024}）与 v1 learned r128 的 b1 投影，也计算 a、ε，并运行同几何的随机孪生 G5 和 G5r；
- 问题是：匹配平行分量、噪声幅度与径向几何之后，结构化方向与随机方向是否仍有差异。

**记录量**（逐条件的 token 平均）：
- 保留能量 a；
- 平行系数；
- ‖ε‖²/‖δ‖²；
- 编辑后状态范数 ‖x_new‖ 与 ‖y‖；
- 扰动与当前状态的径向余弦 cos(ε, x)；
- 下一轮输入的 RMS。

### 5.3 要回答的问题（不预设最差点在 d/2）

1. 随机投影的最差 rank 在哪里？
2. 正交扰动幅度能解释多少损伤？
3. 固定更新能量、改变方向时，性能是否显著变化（G7 vs G2 vs G9）？
4. 匹配几何后，PCA 与随机的差异是否仍存在？

## 6. Stage 9 — 误差累积与非加性复核（P0）

对每种方法 m：L00 = full，L10 = 只压缩 b1，L01 = 只压缩 b2，L11 = 两者都压缩（闭环）。

* 绝对交互项：`I = L11 − L10 − L01 + L00`（ΔNLL 尺度，配对 bootstrap CI）。
* 原始超可加比：`(L11 − L00)/((L10 − L00) + (L01 − L00))`。
* 同时报告 I_zero、I_m、`I_m − I_zero` 和 `I_m − I_ctrl(m)`。`I_m − I_zero` 只是差异诊断量，不自动解释为动力学放大。

**方法**：
- zero；
- 标量衰减 x + αδ（α ∈ {0.25, 0.5, 0.75}）；
- Haar random（r128、r512，3 种子）；
- PCA 真瓶颈（r128、r512）；
- v1 learned orthogonal（r128 `_big`）；
- v2 最好的 untied 接口（Stage 11 产出后补跑）。

单边界版本：真瓶颈在 b1 上等于更新投影；在 b2 上为 `x3 = b + P(y3 − b)`。

**匹配对照**（dev2 上校准；无法同时匹配时分开报告）：

| 对照 | 构造 | 是否需要校准 |
|---|---|---|
| GM(m) 几何匹配 | x + c·δ + η。逐 token 匹配 m 在该边界的平行系数 c = ⟨new−x, δ⟩/‖δ‖² 和正交残差范数；η 随机且 ⟂ δ | 无需校准 |
| NM(m) 注入误差范数匹配 | y + η，‖η‖ = ‖new_m − y‖（逐 token） | 无需校准 |
| LM(m) 单步损失匹配 | y + βη。β 在 b1、b2 上分别校准，使单边界 ΔNLL 等于 m 的 L10、L01 | 用 dev2 上的 β 网格做单调插值 |
| KM(m) 单步 KL 匹配 | 同 LM，但匹配单边界 KL | 同上 |

**配对轨迹诊断**（代表性条件：zero、PCA r128、random r128、v1 learned r128、best untied）：
- 每一轮记录：‖h'_t − h_t‖、相对误差、cos(h'_t, h_t)、循环末 RMSNorm 前（pre-norm 残差流）的变化、post-norm 变化，以及最终输出的 KL。
- 单次干预（b1）后关闭后续所有压缩，观察误差在共享 block 中放大还是收缩：误差增益 ‖e_4‖/‖e_2‖。
- 自然传播误差与第二次主动注入误差的比较：
  - **closed-loop**：第二次压缩作用在已被扰动的状态上（真实干预）；
  - **teacher-forced / open-loop 诊断**：第二次压缩的误差在自然轨迹上计算，再加到已扰动的状态上。
  **oracle / open-loop 轨迹只用于机制诊断，不计入可部署方法。**

目标是区分四类来源：(1) 有效计算深度减少；(2) 方向扰动；(3) 后续循环的动力学放大；(4) 两次压缩的交互。

## 7. Stage 10 — 优化与数据规模（P0；主 rank 128，扩展到 32）

M1（v1 的 `U = QR(W)`）保持 v1 的训练目标与 backbone 不变：`min KL(p_full ‖ p_bn)`。

| id | 训练数据 | 最大步数 | 说明 |
|---|---|---|---|
| T0 | v1 `wt_calib_big`（2048 篇） | 1000 | v1 原始配置（`_big`） |
| T1 | 同 T0 | 4000 | 相同数据，更长训练 |
| T2 | `train2`（≥16k 篇，独立新文档） | 1000 | 更多独立数据，相同步数（每条序列至多见一次） |
| T3 | `train2` | 4000 | 更多独立数据，更长训练 |

**固定超参**：
- bs 8；Adam；LR 1e-2（v1 探针在 r ≤ 128 时选中的值，v2 不再探针）；
- 余弦衰减到 0.1×（按各自的最大步数）；PCA 初始化（v1 `cpool23`）。
- 每 50 步在 es2 上评估一次；早停 patience 8 次评估（以 KL 为准）。
- v1 用 E 早停；v2 一律改用 es2，这是唯一偏离 T0 原配置的地方。

**顺序**（避免完整笛卡尔积）：
1. 用 seed 0 在 r128 上跑 T0–T3；
2. 按 dev2 的 ΔNLL 选出 T*；
3. 主比较（T* vs T0）补到 3 个种子；
4. r32 上跑 T0 与 T*（预算允许时 3 个种子，否则降级）。

种子同时决定数据顺序；PCA 初始化本身是确定的。
同一数据流上的不同配置在同一作业中**共享自然轨迹、同步 batch**（成对设计，节省 4/10 的前向计算）。

**记录**：
- train KL（区间均值）、es2 KL、es2 NLL、best checkpoint 及其步数（两种选择标准）；
- overfitting gap（es2 KL − train KL）；
- 梯度范数（区间均值与最大值）、正交误差；
- tokens seen、唯一序列数；
- 作业 GPU-h，以及按计算量分摊到各模型的 GPU-h。

**规则**：
- **主选择标准**是 es2 上的 KL 最低 checkpoint；NLL 最低 checkpoint 只作诊断。
- best checkpoint 落在最后一次评估时，标记为“**训练饱和度未被证明**”。
- 有限计算下的平台不解释为理论上限。

## 8. Stage 11 — 解耦编码器/解码器（本轮最高优先级方法实验）

统一参数化（便于区分“幅度”与“方向”）：`x = b + Q_w · M · Q_vᵀ (y − b)`。
Q_w = QR(W̃)、Q_v = QR(Ṽ) 是 d×r 的列正交框架，M 是 r×r 核心矩阵，动态状态为 z = Q_vᵀ(y−b) ∈ R^r。

| id | 约束 | 等价写法 | 可训练参数 | 理论自由度 |
|---|---|---|---|---|
| M0 | 冻结 PCA，Q_w = Q_v = U_pca，M = I | — | 0 | 0 |
| M1 | Q_w = Q_v = U，M = I | z = Uᵀ(y−b)，x = b + Uz | dr | r(d − r)（Grassmann，见 §13 A1） |
| M2g | Q_w = Q_v = U，M = sI（全局标量） | x = b + s·UUᵀ(y−b) | dr + 1 | r(d − r) + 1 |
| M2d | Q_w = Q_v = U，M = diag(s) | x = b + U diag(s) z | dr + r | dr − r(r−1)/2 |
| M3a | Q_w ≠ Q_v，M = I | W、V 各自列正交，彼此独立 | 2dr | 2(dr − r(r+1)/2) − r(r−1)/2 |
| M3 | Q_w ≠ Q_v，M 为 r×r 满矩阵 | **任意秩 ≤ r 的线性映射 W Vᵀ**（z = Vᵀ(y−b)，x = b + Wz，W = Q_w M，V = Q_v） | 2dr + r² | 2dr − r² |
| M4 | 每个边界各自一套 (Q_w, M, Q_v) | loop-specific untied | 2×M3 | |
| M5 | 共享 Q_w、M，loop-specific Q_v | 共享解码器 | | |
| M6 | 共享 Q_v，loop-specific Q_w、M | 共享编码器 | | |

* M3 的函数类与 raw `W, V ∈ R^{d×r}` 完全相同（任意秩 r 矩阵 = Q_w M Q_vᵀ）。尺度不可辨识性（W→cW, V→V/c 及一般 GL(r) 规范）被列正交框架消除：尺度只存在于 M。因此不会出现 W 与 V 的相反尺度爆炸。
  报告 raw 视角时使用平衡分解：W = Q_w A S^{1/2}，V = Q_v B S^{1/2}，其中 M = A S Bᵀ。
* M2 与 M3 的对比区分“幅度自由度”和“独立编码/解码方向”；M3a 进一步区分“方向分离”和“非正交缩放 / 一般低秩”。
  M3 的函数类等于“untied 框架 + 每方向增益”（SVD），所以 M3 − M2 衡量 untie 的作用，M3 − M3a 衡量增益的作用。
* 一般低秩线性映射**不称为 orthogonal projection**。
* 初始化：
  - M3 / M3a / M2 的主初始化：Q_w = Q_v = U_pca，M = I（初始函数 ≡ M1 的 PCA 初始化）；
  - M3 的 warm start：Q_w = Q_v = U_M1（同 rank、同训练配置训练好的 M1），M = I；
  - 随机初始化（预算允许）：Q_w、Q_v 是独立 Haar，M = 0（初始 ≡ static）。
* 学习率：框架沿用 M1 的 1e-2。增益与核心的 LR 在 r128、es2 上用 200 步探针从 {1e-3, 3e-3, 1e-2} 中选（只看 es2 KL）。
* warm start 的成本：
  - M1 的历史训练步数计入 M3(M1-init) 的累计训练量；
  - 对照组为 **M1-continued**：从同一 M1 checkpoint 继续训练相同步数；
  - 比较按累计步数匹配。
* 记录：
  - 框架：‖W‖_F、‖V‖_F（平衡视角）；
  - 核心：W Vᵀ 的奇异值（= M 的奇异值）、谱范数、有效秩；
  - 编码/解码主角度；
  - 相对非对称度 ‖A − Aᵀ‖_F/‖A‖_F，A = W Vᵀ，全部用 r×r 小矩阵计算，不构造 d×d；
  - 重建误差 ‖x − y‖²/‖y − b‖²；
  - 输出 KL；
  - 正交误差。
* 公平比较：
  - **A 同 recurrent rank**：M1 r64 vs M3 r64（以及 r32、r128）；
  - **B 近似同参数**：M1 r128（262k）vs M3 r64（266k）。
  - 同时报告可训练参数量、理论自由度和动态状态维度 r。
* 优先级：M1–M3（含 M2g、M2d、M3a）为 P0，r ∈ {32, 64, 128}；M4–M6 为 P1，择优执行。
* 训练预算（与 Stage 10 衔接）：
  - 筛选阶段：所有接口都用 **T2 预算**（train2，1000 步），每个 rank 的全部接口在同一作业共享数据流。
  - r128、r64 各 3 个种子；r32 用 1 个种子（降级）。
  - 若 Stage 10 的 T* ≠ T2，主比较对（M1 vs dev2 最好的 untied 接口，r128）再用 T* 预算训练，预算允许时 3 个种子。

## 9. Stage 12 — 小型自适应接口（仅在 Stage 10/11 完成且仍有预算时）

`z = Q_vᵀ(y − b)`；`g = 2·sigmoid(A z + c)`；`x = b + Q_w M (g ⊙ z)`。A ∈ R^{r×r}，c ∈ R^r。

* 初始化：A = 0，c = 0，即 g ≡ 1，初始输出与对应的 M3 完全相同。
* 门控只读取低维 z，不读取任何额外保存的高维动态状态。
* 比较三种门：
  - constant gate（只有 c）：函数类已包含在 M3 内，作为实现检查；
  - per-loop gate（每个边界各自的 c）；
  - token-dependent gate（A z + c）。
* 记录额外参数与 FLOPs。如果简单的 M3 已达到主要目标，就不扩展门控。
* 本轮不引入 MoE、超网络或其他复杂结构。

## 10. Stage 13 — 冻结、确认与泛化

### 10.1 冻结

dev2 完成全部选择之后，写入 `configs/pilot_v2_confirm.json`，记录：
- 数据 manifest 与各文件的 sha256；
- 模型 revision；
- 每个接口 checkpoint 的 sha256；
- 策略列表、种子；
- 决策阈值；
- 分析代码 commit。

先推送冻结 commit，再提交确认作业。确认作业启动时校验配置、输入 sha256 与工作树干净状态，任何不一致即退出。
确认结果写入 `results/pilot_v2/confirm/`，且只运行一次。

### 10.2 确认集上的比较（confirm2、cross2；下游 mc2_*）

至少包括：
- Full 4 / Full 3 / Full 2 loops 与 static-only；
- PCA（r32、r64、r128）；
- v1 learned 参照（r32 `_x`、r64 `_big`、r128 `_big`）；
- 训练更久的 M1（T*，3 个种子）；
- M2（dev2 上较好的 M2g 或 M2d）；
- M3（dev2 最好的初始化，3 个种子）；
- 预算允许时，合格的额外变体（M4–M6 或门控）。

主指标：
- ΔNLL、relPPL、KL、R；
- **ΔNLL_vs3**：Full 3 loops 是独立的强基线，不能只报告“超过 static”；
- 下游准确率损失。

### 10.3 HellaSwag 异常（机制诊断，只用 v1 的历史 HellaSwag val，不用确认题目）

1. 逐项核对：
   - tokenizer 边界与 context/continuation 拼接；
   - 末尾空格；
   - acc_norm 的长度定义；
   - padding；
   - token shift；
   - 选项打分；
   - 各选项的长度偏差。
2. 如果能安装官方 lm-evaluation-harness（独立 venv，不改项目环境），抽取 ≥ 100 题，用 full 模型逐题对照 loglik 与预测，
   记录一致率与差异原因（例如 BOS）。装不上则标 NOT RUN。
3. 分析：
   - 正确与错误候选的 margin；
   - 按候选长度分桶；
   - 逐 token 位置的损失差。
4. **context-only 压缩**与 **continuation-only 压缩**：瓶颈只作用在 context 位置或 continuation 位置上，仅作机制分析。

**禁止为提高分数而事后修改 scoring。**确认用的打分器与 v1 相同。

### 10.4 Ouro-2.6B（预算允许时）

只复现 r128 上的 M1 vs M3（T2 预算，1 个种子），不做全组合扫描。

## 11. 预先冻结的决策标准

保留 v1 的 Strong Go 与 Go 阈值，并新增以下科学决策。除非另有说明，均在 **confirm2** 上评估，配置和 checkpoint 由 dev2 选出。

* **A Optimization limitation**
  - 比较：r128，M1(T*) vs M1(T0)，T* 是 dev2 上 ΔNLL 最低的 T1–T3 之一。
  - 成立：剩余 ΔNLL 相对降低 ≥ 20%，配对差 CI 排除 0（种子平均模型），且 3 个种子各自方向一致。
  - 部分成立：降低在 0 到 20% 之间且 CI 排除 0。
  - 不足 3 个种子：降级。
  - T* 的 best checkpoint 若仍在最后一次评估，注明“饱和未证明”。
* **B Untied interface advantage**
  - 成立：在 r64 或 r128 至少一个 rank 上，M3 相对同预算、充分训练的 M1，剩余 ΔNLL 降低 ≥ 20%，CI 排除 0，3 个种子方向一致。
  - 复核（不改变 B 的判定，单独报告）：近似同参数时 M3 r64 是否不差于 M1 r128；M2 的表现。
* **C Scale-only explanation**
  - 定义：G_X = ΔNLL_M1 − ΔNLL_X。
  - 若 G_M2 ≥ 0.5·G_M3（M2 取 M2g、M2d 中较好者），判定 **C 成立**：幅度自由度解释了 M3 的大部分增益，不能宣称独立编码/解码方向是必要的。
  - 只有当 G_M3 的 CI 排除 0、G_M2 < 0.5·G_M3、且 M3 − M2 的配对差 CI 排除 0 时，才允许宣称“独立方向必要”。
  - M3a 单独报告，用于区分方向分离与一般低秩。
* **D Depth-confounded super-additivity**（dev2；随后在 confirm2 上复核同一批条件）
  - 若零更新本身超可加（I_zero CI 下界 > 0），**不得**直接主张 recurrent error amplification。
  - 某方法的“投影特有放大”只有在 I_m − I_ctrl(m) > 0（CI 排除 0）且 ≥ 0.2·I_m 时才成立。
    I_ctrl 用 GM 与 LM 两种对照分别判定，两者都满足才称“稳健”。
  - 否则判定超可加主要由有效深度或一般扰动动力学解释（**D 成立**：depth-confounded）。
* **E Geometric random-projection explanation**（dev2，b1）
  - 用 Stage 8 二维网格 (α, β) 的 ΔNLL 曲面，经双线性插值预测随机投影 G2 的 rank–损伤曲线，坐标取逐条件测得的 (mean a, mean √(a(1−a)))。
    预测中**不使用任何 G2 数据**。held-out 解释力 = 1 − SSE/SST，在 12 个非平凡 rank 的 3 种子均值上计算。
  - E 成立：≥ 0.80；部分成立：0.50–0.80；不成立：< 0.50。
  - 同时报告无需拟合的反事实孪生 G5 与 G2 的逐 rank 配对差。
* **F Architecture Go**
  - Strong Go：r ≤ 128 时 relPPL ≤ 2%、R ≥ 0.90、下游宏平均下降 ≤ 1 pp，并在 cross2 上复现。
  - Go：r ≤ 256 时 relPPL ≤ 5%、R ≥ 0.80、下游宏平均下降 ≤ 2 pp。
  - CI 与点估计的分级同 v1。
  - 必须同时报告 ΔNLL_vs3。即使达到阈值，若明显逊于 Full 3 loops（ΔNLL_vs3 的 CI 下界 > 0），也**不能宣称实用效率提升**。
* **G Controlled training recommendation**
  综合以下五项给出建议，本轮不启动训练：
  - 冻结模型上最好的低秩接口；
  - 与 3 轮模型的差距；
  - 训练是否充分（A）；
  - 是否发现明确的架构约束（B、C）；
  - 是否存在值得端到端验证的研究假设。

## 12. 资源、优先级与预算

* 全账号同时最多 2 张 GPU（running + pending，含其他项目与交互式分配）。单作业单卡，最多 2 个并行单卡作业。
  所有计算，包括单元测试、统计与绘图，都通过 `scripts/slurm/submit.sh --pilot v2`（sbatch + srun）执行；CPU 作业不申请 GPU。
* 新增 GPU 预算 **8 GPU-h**，含失败、取消、调试与重试。新增磁盘预算 30 GB。
* 预估分配（单位 GPU-h，冒烟测量后可在 §13 修订；修订必须发生在相应结果出现之前）：

| 项目 | 预估 |
|---|---|
| 工程与冒烟（吞吐、单元测试、审计） | 0.2 |
| Stage 7 | 0.05 |
| Stage 8 | 0.35 |
| Stage 9 | 0.25 |
| Stage 10 | 2.0 |
| Stage 11 | 2.4 |
| Stage 12 | 0.3 |
| Stage 13：LM | 0.15 |
| Stage 13：下游 | 0.45 |
| Stage 13：HellaSwag 诊断与 harness | 0.2 |
| Ouro-2.6B | 0.4 |
| 余量 | 1.25 |

* 预算不足时按优先级削减，不平均削减：
  - 先砍 2.6B、Stage 12、M4–M6、Stage 8 的 b2/b12、r32 的多种子；
  - P0 依次是 Stage 7、Stage 8 b1、Stage 9、Stage 10 r128 主比较、Stage 11 M1–M3（r128/r64）、Stage 13 的 LM 与下游。
  - 被砍的项目标 NOT RUN。
* 每个 Stage 完成后 commit 并 push。计划、核心代码、冻结配置、确认结果和最终报告各自独立推送。
  不提交模型权重、大型激活、checkpoint（*.pt 在 .gitignore 中）、密钥或逐运行的大型原始数据；提交 manifest、sha256、命令与汇总。

## 13. 修订记录

以下修订均在对应实验产生任何结果之前写入并 push。
写入时已有的 v2 结果只有：smoke、学习率探针（200 步，es2）、Stage 7/8 的 dev2 扫描。这些修订不改变 Stage 7/8 的分析。

**A1（自由度表更正）**
- 原表按 Stiefel 流形计数，有误。函数类只依赖子空间与核心，应按商空间计数：
  - M1：Grassmann，r(d−r)；
  - M2g：r(d−r)+1；
  - M2d：dr − r(r−1)/2（diag 增益固定了框架的符号/排列以外的 O(r) 规范）；
  - M3a：2(dr − r(r+1)/2) − r(r−1)/2（同时旋转两框架不改变 Q_w Q_vᵀ）；
  - M3：2dr − r²（秩 r 矩阵流形）。
- 代码 `Interface.theoretical_dof()` 已按此实现。

**A2（学习率：从“只探核心 LR”扩为“每个接口同一网格探框架 LR”）**
- 原计划框架 LR 固定为 1e-2，只对核心 LR 探针。
- 第一次探针（框架 1e-2）中，M3 与 M3a 在 200 步时的 es2 KL 明显劣于 M1（0.099 / 0.097 vs 0.088），而且 M3 对核心 LR 不敏感。
  这说明限制它们的是框架 LR，不是参数化本身。
- 为保证公平，所有接口在同一框架 LR 网格 {1e-2, 3e-3, 1e-3} 上探针（M3 另加 3e-4，因 1e-3 处于边界）。
  - 数据：train2 seed 99，bs 8，200 步余弦；以 es2 KL 选择。

  | 接口 | 选中框架 LR | 选中核心 LR | es2 KL@200 |
  |---|---|---|---|
  | M1 | 3e-3 | — | 0.0840 |
  | M2g | 3e-3 | 1e-3 | 0.0846 |
  | M2d | 3e-3 | 1e-2 | 0.0832 |
  | M3a | 1e-3 | — | 0.0860 |
  | M3 | 1e-3 | 3e-3 | 0.0859 |

  - 每个接口探针点数不完全相等（M1 3 个，M3 6 个）。M2d/M3 的核心 LR 只在部分框架 LR 下探过。完整数据：`results/pilot_v2/explore/train/probe*.json`。
- Stage 10 的 T0–T3 仍按预注册使用 1e-2（运行名带 `-v1lr`）。T0 = v1 配置的复现。
- 新增“调参臂”：M1 在 3e-3 下的 T2、T3（运行名不带后缀）。
  - 决策 A 同时报告：(i) 预注册 LR 下 T* vs T0；(ii) 所有 M1 臂中 dev2 最优者 vs T0。
  - 选择只用 dev2，dev2 最优臂进入确认。
- Stage 11 一律用表中 LR；M1 的 Stage-11 参照为 3e-3 版本。

**A3（作业拆分）**
- s10B（train2 seed s）：M1-T2-v1lr + 五个接口的 T2 预算筛选。
- s10C（同一数据流）：M1-T3-v1lr、M1-T3、M3-T3。
- 两作业的 Stream 由 (train2, seed) 决定，batch 序列逐步相同，成对设计不受拆分影响。
- M3 的 T3 预算提前在 seed 0 上运行，用于 T* ≠ T2 时的主比较对，不改变选择规则。

**A5（Stage 9：补充 v1 的“更新投影”定义作为次要分析）**
- 写入时已看到 Stage 9 主定义的 GM/NM 结果（dev2），尚未有 LM/KM 与本补充的结果。
- 原因：v1 报告的“连续压缩超可加 2.35–4.65×”用的是更新投影：单独压缩 b2 = `x3 = x + P(y3 − x)`，锚点为 loop 3 的输入。
  v2 预注册的主定义是真瓶颈：单独压缩 b2 = `x3 = h1 + P(y3 − h1)`，它同时压掉了 loop 2 的更新。
- 两种定义的 L11（b1+b2，共享 U）在数学上相同，只有 L01 不同，所以 I 值随定义改变。
- 处理：
  - 主定义（预注册）保持不变，决策 D 按主定义判定；
  - 补充 `ACC|m|b2upd` 及其 GM/NM/LM/KM 对照，作为次要分析单独报告，用于和 v1 的数字对齐；
  - 同时数值核对 b1+b2 下两种定义的等价性（`b12upd − b12`）。

**A6（confirm2 的近重复敏感性分析，在任何确认运行之前写入）**
- 数据审计（`manifests/data_manifest_v2.json`）：
  - confirm2 与 train2 无完全重复序列；
  - 13-gram 重叠占 3.7%（WikiText 模板化文本）；
  - 384 条中有 4 条 ≥ 50% 的 13-gram 出现在 train2。
- 训练目标是对 full 模型分布的 KL，不使用标签，但仍补充一个敏感性分析：
  主分析用全部 confirm2；同时报告剔除这 4 条后的 ΔNLL / R，不改变任何判定。
- cross2（C4）与所有 WikiText 集合几乎无重叠（< 0.01%）。

**A4（硬件与吞吐）**
- 全部 GPU 作业在 B200q（node04）。B300 节点处于 drain 状态。
- smoke 结果：
  - backbone 指纹与 v1 相同；
  - v1 learned r128_big 在 wt_dev 上的 ΔNLL 在 B200 上复现为 0.047468，与 v1 一致到 1e-7；
  - zero(b1)/zero(b2) ≡ full3 逐位一致。
- 训练吞吐：单模型 0.33 s/步；4–6 个模型同批 0.16–0.18 s/(模型·步)。


**A7（P1 额外变体与 Ouro-2.6B 进入确认的规则，写于任何 P1 / 2.6B 结果产生之前）**
- P1 变体（M4、M5、M6、M1+const/loop/tok 门控、M3 warm start、M1-continued）都只有 seed 0、T2 预算。
- 进入确认的条件：dev2 ΔNLL 低于同预算、同种子的 M3-r128-T2-s0，且配对 95% CI 排除 0。满足的变体全部进入确认，标注“单种子，降级”。
- warm start 只与 M1-continued 按累计步数比较（§8）。
- Ouro-2.6B：
  - M1 与 M3 r128 各只有 seed 0、T2 预算，学习率沿用 1.4B 探针选出的值，以 es2 KL 选择 checkpoint；
  - 冻结配置中单列一个 `ouro26` 块，只在 confirm2 与 cross2 上评估：Full 4/3/2、static、PCA r128（2.6B 自己的 v1 moments）以及两个接口；
  - 结果只作描述（单模型、单种子），不参与决策 A–C。
- 因为 T* = T3（§7 的 dev2 规则），决策 B 在确认集上同时报告 r128 的 T* 主比较对：M1-T3（dev2 最优 M1 臂）vs M3-T3，各 3 个种子。
  预注册的 B 判定仍为“r64 或 r128 至少一个 rank 成立”，T2 与 T* 两个预算分别报告。
