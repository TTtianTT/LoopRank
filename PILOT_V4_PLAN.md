# LoopRank Pilot v4 — 实验计划与预注册决策规则

*Partial Recurrence in Looped Transformers — Do All Hidden Channels Need to Recur?（暂定）*

- 分支 `cc/pilot-v4`，基于 `cc/pilot-v3` 的最终提交 `170ebaf`。v1/v2/v3 的代码、结果、配置与报告全部保留。v3 的模型代码只做**追加**：新增架构走新的代码路径，v3 的所有架构在不传边界 hook 时仍走原路径（单元测试逐位验证，§3.3）。
- 本文件在任何 Stage 22 训练作业提交之前写成并推送。之后只允许在 §14「修订记录」中**追加**修订：注明时间、原因，以及修订时已经看到了哪些数据。
- v3 的结果只作为动机，不作为 v4 的确认证据。v3 用过的评测集（dev3/confirm3/cross3）在 v4 中只用于历史复核。

---

## 0. 研究问题

| 编号 | 问题 |
|---|---|
| RQ1 | 能否完全去掉可学习的低秩投影，只用固定的坐标通道切分（零新增参数）得到同样的效果？ |
| RQ2 | Looped Transformer 在中等循环更新比例下是否优于全部通道更新？ |
| RQ3 | v3 中 B256 相对标准循环模型的优势，能否在更长训练（3B token）和严格等计算条件下保持？ |
| RQ4 | 不更新的（静态）隐藏通道起什么作用？ |
| RQ5 | 部分循环更新改善的是优化过程、最终质量，还是普通的正则化？ |

**不预设结论**：S（通道切分）无效、优势在长训练后消失、learned/random/coordinate 三者无差别，都是可接受的结果，并如实报告。

---

## 1. Pilot v3 审计（Stage 21 之前完成）

### 1.1 已阅读
`PILOT_V3_PLAN.md`（含 R0–R4）、`PILOT_V3_REPORT.md`、`PILOT_V3_MODEL_AUDIT.md`、`src/looprank/pretrain/{model,train,data,flops,stats3}.py`、`scripts/v3_*.py`（训练、数据构造、Stage 17 post-hoc、Stage 19 干预、Stage 20 benchmark、冻结、分析）、`scripts/slurm/{submit.sh,submit_v3.sh,gpu_job.sbatch,cpu_job.sbatch}`、`tests/test_v3.py`、`results/pilot_v3/RUN_LOG.md`、`manifests/pilot_v3/data_manifest.json`。

### 1.2 发现

1. **D2 实现与计划不一致（已由 CPU 测试确认，job 87779，`tests/test_v4.py::test_S21_v3_D2_is_P_of_y_minus_b_not_P_y`）。**
   - 计划（v3 PLAN §4.2）：D2 为 x = UUᵀy（无锚点，第 3、4 轮只看到 r 维投影状态）。
   - 实现：编码端仍减去锚点 u = Uᵀ(y − b)，解码端不加回：x = UUᵀ(y − b)。
   - v3 的单元测试参考实现复制了同一公式，因此没有发现。
   - 影响：v3 screening 中“D2-64 比 B64 差 12.35%”与报告中“锚点是关键成分”的依据，实际是 P(y − b) 这一变体，不是计划中的无锚点模型。勘误写入 `PILOT_V3_ERRATA.md`，v3 报告原文不改。
   - v4 处理：原实现保留为 **D2_legacy**（代码 kind `D2`），新增 **D2_correct**（kind `D2c`，x = UUᵀy）。在 Stage 22 中重新比较。
2. **锚点形式与更新投影形式的关系（§3）。** B 的定义 x = b + P(F(x) − b) 在 UᵀU = I 时等价于 x ← x + P(F(x) − x)。这意味着 v3 报告中“B 需要跨轮保存 d + r 维（b 与 z）”是**实现**的性质，不是函数本身的性质；更新形式只需要保存 d 维的 x。是否在有限精度下成立，由 Stage 21 验证。
3. **FLOPs 公式**：v3 对 QR 只计正向与回缩、未计 QR 的反向；每 token 不到 5e3 FLOPs（< 0.001%），不影响任何比较。其余项（attention 投影、按平均因果上下文计的 score/value、FFN、LM head、共享模块调用次数、反向 = 2 × 正向、U 的投影矩阵乘）复核无误。S 的切片与拼接是内存操作，不计 FLOPs，但计入实测时间（§8）。
4. **Stage 18 checkpoint 选择**：一律最终 checkpoint，无早停，复核无误。
5. **提交保护**（`scripts/slurm/submit.sh`）：在单一 `flock` 下检查全账号（所有项目）running + pending 的 GPU 总数 + 新请求 ≤ 2，以及本 pilot 的 GPU-h（sacct 已消耗 + 运行/排队作业的剩余 time limit + 新作业 time limit）≤ 预算。`sacctmgr show qos` 中 `normal` QOS 没有 GPU 上限，不能依赖调度器，因此继续使用统一提交器。v4 新增 `--pilot v4`（前缀 `l4-`，预算 25 GPU-h，台账 `results/pilot_v4/submissions.tsv`），其余逻辑不变。

### 1.3 v3 中只作为动机的观察
- B256 在 1B token、3 个种子下相对 A4 为 −1.57%，相对等 FLOPs 的 A3-FM 为 −0.0031 nat（confirm3）、−0.0047 nat（cross3），但它是探索性配置，FLOPs 多 0.53%。
- B 相对 A4 的优势随训练缩短：100M 时约 −4.5%，1B 时 −0.5%。短训练排序不可靠。
- fixed random U 与 learned U 在 ±1% 内等价；门控几乎全开。
- 没有实际速度或显存优势。

---

## 2. 资源与工程约束

- **GPU 并发**：全账号同时最多 2 张 GPU（所有项目、含 pending 与交互 allocation）。每个作业 1 张卡，最多两个单卡作业，不使用 DDP。每次提交都经 `scripts/slurm/submit_v4.sh`，在锁内重新检查 squeue/scontrol 与预算。需要排队时只在登录节点循环调用该提交器（`--wait-slot`），不在登录节点做任何计算。
- **Slurm**：所有计算（数据处理、单元测试、数值等价检查、训练、评测、benchmark、统计、绘图）都通过 sbatch → srun。登录节点只做 git、编辑、日志查看、轻量文件检查、Slurm 管理与网络下载（计算节点无网）。
- **GPU 预算**：新增 25 GPU-h（含失败、取消、编译、调试、重试）。提交器拒绝任何会超出预算的提交。
- **磁盘**：新增 ≤ 40 GB，放在 `/export/home4/zailong/looprank_v4/`（`/dataset1` 配额已满），以符号链接 `cache/pilot_v4`、`data/raw/fineweb_edu_v4`、`data/raw/c4_v4` 接入项目。复用 v3 的 train3、tokenizer 与 checkpoint，只读，不删除、不覆盖。
  - checkpoint 策略：每个运行保存最终 checkpoint（仅模型）；Stage 24 另存 1B token 处的仅模型 checkpoint 和 stable 末端的仅模型 checkpoint；不保存中间 optimizer state。
- **硬件**：B300q。所有训练、评测与效率测试使用同一种 GPU（B300 SXM6）、同一软件环境（torch 2.11 + cu128）、同一 attention 后端（Flash；cuDNN SDPA 关闭）。
- **Git**：在 §12 的节点 commit 并 push；不提交权重、optimizer state、原始数据、token 化数据、激活缓存与大型逐样本结果。

---

## 3. Stage 21：修复 D2，验证锚点形式与更新形式的等价性

### 3.1 定义（T = 4，b = F(e)，P = UUᵀ，U = QR(Ũ)，UᵀU = I）

| id | 两个受限边界上的状态更新 | 代码 kind |
|---|---|---|
| B | x = b + P(y − b) | `B` |
| D1 | x = b + P y | `D1` |
| D2_legacy | x = P(y − b)（v3 的实际实现） | `D2` |
| D2_correct | x = P y | `D2c` |
| Bu（update projection） | x ← x + P(y − x) | `Bu` |

y 为当前循环 F 的输出，x 为该循环读入的状态。第 1 轮与第 4 轮都是完整计算，第 2 轮读入 b。

### 3.2 等价推导（B ≡ Bu）
- 设 x₁ = b（第 2 轮输入）。若 x_t = b + P(y_t − b)，则 (I − P)x_t = (I − P)b，因为 P(y_t − b) 位于 P 的像空间且 (I − P)P = P − P² = 0。
- 于是 x_t + P(y − x_t) = (I − P)x_t + P y = (I − P)b + P y = b + P(y − b)。对 t = 1 也成立（x₁ = b）。
- 条件：P 是正交投影（P² = P = Pᵀ，即 UᵀU = I）；两种形式使用同一个 U；F 是确定性的。
- **梯度**：两种形式作为 Ũ 的函数（经 QR）处处相等，所以对 Ũ 的梯度相等。作为 U 的函数，它们只在 Stiefel 流形上相等：在任意（非正交）U 上，欧氏梯度 ∂L/∂U 一般不同，只有投影到流形切空间的分量相同。比较时使用同一个 QR 参数化，并单独报告欧氏梯度与切向分量。
- **存储**：B 跨轮需要保存 b（d 维）与当前状态（或 z，r 维）；Bu 只需要当前状态 x（d 维），与标准循环相同。

### 3.3 验证
- CPU（fp64 toy，`tests/test_v4.py`）：每种 kind 与从头写出的独立公式一致；v3 的 D2 等于 P(y − b) 且不等于 P y；B ≡ Bu 的前向（每轮状态、logits）、backbone 与 Ũ 的梯度；欧氏 U 梯度不同而切向分量相同；非正交 U 下等价失效；Bu 的 r = 0 与 r = d 边界；v4 代码路径对 v3 的 A/B/D1/D2 逐位重现。
- GPU（真实规模，`scripts/v4_gpu_audit.py`）：用 v3 的 B16/B64/B256（种子 0，1B token）checkpoint，分别在 FP64、FP32（关闭 TF32）、BF16 autocast 下比较：
  1. 每轮完整隐状态（h1–h4，以及两个边界状态 x1、x2）；
  2. 最终 logits；3. NLL；4. KL(p_B ‖ p_Bu)、top-1 一致率；
  5. backbone 参数梯度；6. Ũ 的梯度；
  7. 跨边界的误差增长；
  8. 前向与训练步的实际时间、峰值显存（编译后的共享栈，交错重复）。
  同时测量 ‖UᵀU − I‖，并以同一实现的重跑差异作为 GPU 噪声基线（Flash 反向不是逐位确定的）。另在 dev3 全集上用两种实现评测（BF16），并与 v3 训练时记录的 dev3 NLL 比较，检验 v4 代码能否逐值重现 v3 checkpoint。

**数值容差（预注册，= Decision A 的数值判据）**：
- FP64：logits 相对 L2 < 1e-10，|ΔNLL| < 1e-10，backbone 与 Ũ 梯度相对 L2 < 1e-8。
- FP32：logits 相对 L2 < 1e-4，|ΔNLL| < 1e-5，KL < 1e-6，backbone 梯度相对差 ≤ max(3 × 重跑噪声, 1e-3)。
- BF16：批内 |ΔNLL| < 2e-3，KL < 1e-3，top-1 一致率 > 99%，dev3 全集 |ΔNLL| < 1e-3。
- 超出容差时先诊断原因（正交化误差、累积误差、编译），不得默默改用不等价的实现。

---

## 4. Stage 22：零参数 Partial Recurrence（S_r）

### 4.1 定义
所有 v3 主干设置不变（d = 512、6 个共享层、4 轮、attention、RMSNorm 位置、RoPE、tokenizer、FFN、tied embedding、loss、优化器、训练策略、精度与 attention 后端）。

**S_r（Fixed Channel Split Recurrence）**：x = [s, z]，s ∈ R^{d−r}（静态），z ∈ R^r（动态）。
- h1 = F(e)；y2 = F(h1)；x2 = concat(h1[:d−r], y2[d−r:])；y3 = F(x2)；x3 = concat(x2[:d−r], y3[d−r:])；h4 = F(x3)；logits = LMHead(h4)。
- 全部 512 维都进入共享 Transformer block，F 内部的 attention 与 FFN 宽度不变；没有可学习投影、没有 QR、没有门控、没有新增参数。
- 第 1 轮与第 4 轮是完整计算，只有两个中间边界受限。
- r = d 时严格等于 A4；r = 0 时状态恒为 h1，与 A2 前向和梯度相同（多余的两次 F 调用不影响输出）。代码以 d − r 索引并单独处理 r ∈ {0, d}，避免 `y[..., -0:]` 取到整个张量。
- S_r ≡ B_r 取固定 U = 动态坐标的单位基（对角 0/1 投影）≡ Bu_r 取同一 U。

### 4.2 通道选择的对称性（推导，不当作独立发现）
- 残差流坐标的任意置换 Π 都是精确的重参数化：embedding 列、各层输入矩阵的列、输出矩阵的行、RMSNorm 增益一起置换，函数不变（RMSNorm 对坐标置换等变，RoPE 作用在 head 维而非残差维）。
- 初始化是 i.i.d. 高斯、norm 增益为 1，分布对置换不变；AdamW、weight decay 是逐元素的，全局范数裁剪对置换不变，因此训练轨迹对置换等变。
- 所以 S_r-last、-first、-interleaved、-permuted 是**同一个架构**：在同一种子下，它们只相当于初始化的另一次随机抽样，与换种子同类。测试 `test_symmetry_channel_choice_is_a_reparametrisation_under_adamw` 在 fp64 下验证了“置换初始化 + AdamW 5 步”的轨迹逐元素一致。
- 一般旋转不是训练的对称性：初始化时函数分布不变，但 AdamW 的逐坐标预条件与 RMSNorm 的对角增益使坐标基成为特殊基（`test_symmetry_rotation_is_not_preserved_by_adamw`）。因此 S（坐标基）与 D（Haar 随机正交基）可能不同，这是 Stage 23 S256 vs D256 要检验的内容。
- Stage 22 只训练 S256-first 与 S256-interleave 各一次，作为实现与稳定性检查，并给出“同一架构、不同初始化抽样”的差异量级。主实验一律用连续切分（`last`），不需要 gather/scatter。

### 4.3 正确性审计（全部经 Slurm）
`tests/test_v4.py`（CPU fp64）与 `scripts/v4_gpu_audit.py`（GPU，真实配置）覆盖用户要求的 A–P：
A/B S512 与 A4 的前向、梯度逐位一致；C/D S0 与 A2 的前向、梯度一致；E 对角 0/1 投影与通道切分一致；F 各种掩码（last/first/interleave/perm）与参考展开一致；G 静态通道跨边界不变；H 动态通道来自本轮输出；I 所有通道进入 block，第 3、4 轮读取静态通道（梯度非零），F 的宽度与 FLOPs 不变；J 因果性与 batch 独立；K 最后一轮完整；L optimizer 无重复参数、无新增参数；M 无高维旁路（扰动 y 的静态分量不改变输出）；N checkpoint 保存/恢复 CPU 逐位一致、GPU 训练循环续训一致；O BF16 与 compile 数值稳定；P 小 batch 过拟合。

### 4.4 Screening（100M token，种子 0，dev4 + dev3；探索性）
- 协议与 v3 screening 完全相同：train3、窗口排列 tag 3、同一初始化、lr 1e-3、WSD（100 步 warmup，最后 20% 线性衰减）、1536 步、编译共享栈。因此 v3 的 screening 运行可直接作为配对基线。
- **复用（v3，同一协议）**：A2、A3、A4、B16、B32、B64、B128、B256、D64、D1-64、D2_legacy-64、C 系列。它们的最终 checkpoint 在 dev4 上补评测。
- **新训练（18 个）**：S16、S32、S64、S128、S192、S256、S320、S384、S448；D256；D2_correct-64、D2_correct-256；D1-256、D2_legacy-256（与 B256、D2_correct-256 组成 r256 的四种边界形式）；S256-first、S256-interleave（对称性检查）；Bu256（训练层面的等价检查）；B256 重跑（同一实现的重跑差异，作为 Bu256 比较的噪声基线）。
- 观察：rank–NLL 曲线、是否存在内部最优 rank、固定坐标能否替代 learned U、约 50% 动态通道是否有优势、各架构的样本效率与实测吞吐。
- **100M 结果只用于初筛，不作最终架构判断**（v3 已显示短训练排序不可靠）。

---

## 5. Stage 23：1B token 架构复核（v3 协议，种子 0–2）

### 5.1 矩阵
- 新训练：S256 × 3 个种子（0、1、2），D256 × 3 个种子，S128 × 种子 0，S384 × 种子 0。
- 复用 v3 Stage 18（同一协议、同一种子）：A4、A3、A3-FM、A2、B256、B64、B16、D64、C64。
- 可比性核查（逐项记录在 `results/pilot_v4/analysis/s23_comparability.json`）：数据流与窗口顺序（train3、tag 3、同种子）、初始 backbone 指纹（同种子逐位相同）、tokenizer、优化器、学习率、schedule、总 token、FLOPs、代码版本（v4 代码重现 v3 checkpoint 在 dev3 上的训练时数值，§3.3）。不满足者单独报告，不进入配对比较。
- 预算允许时（在 Stage 24 预算确保之后），为 dev4 上最好的额外 rank 补种子；否则 S128/S384 保持单种子、探索性。

### 5.2 比较（dev4 为选择集；confirm3/cross3 只作历史复核）
1. S256 vs B256；2. S256 vs D256；3. S256 vs A4；4. S256 vs A3-FM；5. D256 vs B256。
所有 1B 模型在确认冻结后也在 confirm4/cross4 上评测（§10，作为次要确认证据）。

### 5.3 Stage 24 候选的预注册选择规则（在任何 Stage 23 结果产生之前固定）
- 统计量：dev4 上三种子平均的 relPPL(S256 vs B256) = exp(L_S256 − L_B256) − 1（1B，最终 checkpoint）。
- 若 relPPL(S256 vs B256) ≤ +0.5%：**S256 为主候选**（Decision C、D 的主架构），B256 为次要配置。
- 若 > +0.5%：**B256 为主候选**，S256 为次要配置（保留其诊断结果）。
- 预算允许时两者都完整训练 3 个种子，不因一方较差而删除。预算不足时的削减顺序见 §6.4。
- Decision E 的内部 rank 固定为 Stage 24 中训练的 r = 256。若 dev4 显示其他 rank（S128 或 S384）在 1B 时明显更好，如实报告，但 3B 矩阵不改（保持与 B256 的可比性）。

---

## 6. Stage 24：3B token 长训练确认

### 6.1 数据（Stage 24 之前完成，`scripts/v4_prep_data.py`，`manifests/pilot_v4/data_manifest.json`）
- 新增 FineWeb-Edu `sample/10BT` 分片 002、003、004（sha256 与 HF LFS oid 核对）。
- 精确去重：规范化文本哈希；新文档若与 v3 的任何文档（分片 000/001，含 v3 评测集）或此前的新文档重复，则删除；评测候选在任何地方都不得有副本。
- 从新文档中按固定种子抽取：dev4（≥ 1.0M 有效 token）、confirm4（≥ 2.0M）、stat4（≥ 2.0M，用于干预统计与梯度诊断，不评测）；其余为 train4_ext。
- cross4：C4 en validation 分片 1（cross3 用的是分片 0），≥ 1.0M 有效 token，与全部 FineWeb 文档和 C4 分片 0 精确去重。
- 近重复：每篇评测文档的 13-gram 在 train4（= train3 ++ train4_ext）中出现比例 ≥ 50% 的，在任何评测之前删除；报告与 v3 评测集、以及 v4 评测集之间的重叠。
- **train4 = train3 ++ train4_ext**。预计约 4.2B token，足够让每个 3B 运行与 A3-FM（约 3.8B）都单 epoch、无重复。训练时记录实际 seen tokens、独立文档数、epoch 数（必须 < 1）与各架构所见的训练前缀。若数据不足以单 epoch，则明确报告并调整计划，不把重复采样描述为独立数据。

### 6.2 矩阵与 schedule
- 配置：A4、A3-FM（与主候选严格等训练 FLOPs）、B256、S256；新种子 3、4、5（与 v3 的 0–2 独立）。
- 同一种子内，所有配置的初始 backbone 逐位相同，数据顺序相同（train4，窗口排列 tag 4）；A3-FM 看到同一顺序的更长前缀。
- 3B = 45,776 步 × 65,536 = 2,999,975,936 token。全部从头训练，不从已衰减的 1B checkpoint 重启。
- schedule：WSD，与 v3 相同的超参数（lr 1e-3、AdamW(0.9, 0.95)、wd 0.1、clip 1.0、batch 65,536 token）。warmup 保持 100 步（v3 的 29 个 1B 运行在此 warmup 下全部稳定），衰减为最后 20% 的步数（3B 时从 2.4B token 开始）。不对任何架构单独调 lr。
- 评测点（dev4 + dev3）：100M、250M、500M、750M、1B、1.5B、2B、2.4B（stable 末端）、2.5B（衰减中）、3B（最终）；A3-FM 另加 3.0B、3.5B 与最终。**衰减阶段的点与 stable 阶段的点分别标注**；3B schedule 的 1B 中间点不等同于 1B schedule 的最终结果。
- 保存：最终 checkpoint、1B token 处与 stable 末端的仅模型 checkpoint。
- 发散规则沿用 v3（NaN/Inf 或连续 50 步高于最小值 + 2.0；第 300 步 loss ≥ 7.0 视为平台失败），对所有架构相同：从头重试一次，再失败标记 FAILED 并报告。

### 6.3 严格等计算
- 每 token 训练 FLOPs（flops.py，3 × 前向 + 摊销 QR）：A4 = S256 = 598,548,480；A3 = 473,487,360；B256 = 601,702,400（+0.53%）。
- 主候选为 S256 时：A3-FM = round(45,776 × 598,548,480 / 473,487,360) = **57,867 步**（3.792B token），FLOPs 偏差 +0.0004%。
- 主候选为 B256 时：A3-FM = round(45,776 × 601,702,400 / 473,487,360) = **58,172 步**（3.812B token），偏差 < 0.001%。
- 只训练与主候选匹配的一个 A3-FM。次要配置与该 A3-FM 的比较如实标注 FLOPs 差（B256 比 S256 多 0.53%），不称为严格等 FLOPs。
- 同时报告：等训练 token、等训练 FLOPs、等实测训练 GPU 时间、推理 FLOPs、推理延迟。训练 FLOPs 与实测时间分开报告。不对训练曲线观测区间之外外推。

### 6.4 预算不足时的优先级
1. A4、A3-FM、主候选 × 3 个种子（关键基线与主比较不削减）；
2. 次要配置：尽量 3 个种子，至少 1 个；
3. Stage 25/26 缩小规模（少量 checkpoint、少量 batch），不削减主比较。

---

## 7. Stage 25：部分循环更新的机制（主要比较完成并冻结之后）

模型：Stage 24 的 S256、B256、A4（种子 3–5 的最终 checkpoint）；需要时加 Stage 23 的 S128/S384/D256。数据：干预与诊断在 confirm4 上评测，均值、donor 库与诊断 batch 来自 stat4。

### 7.1 静态与动态通道的因果干预
对第一个受限边界、第二个受限边界、两个同时，分别执行：

| id | 干预 |
|---|---|
| I0 | 原始 |
| I1 / I2 | 静态 / 动态通道置零 |
| I3 / I4 | 静态 / 动态通道替换为位置条件均值（stat4，按位置 0–511、按边界） |
| I5 / I6 | 静态 / 动态通道跨文档交换（同位置，batch 内循环置换） |
| I7 | 静态通道替换为本轮 block 输出（即该边界做完整更新） |
| I8 | 动态通道保留上一轮的值（第一个边界的“上一轮”是 h1，第二个边界是 x2 的动态部分） |
| I9 / I10 | 静态 / 动态通道替换为逐 token 范数匹配的随机方向 |
| I9e / I10e | 等能量加性扰动：两组通道加上相同绝对范数（‖δ‖ = 0.25 × 该 token 完整状态范数）的随机扰动 |
| I11 | 同 token donor（stat4 中相同 token id 的状态），分别替换静态 / 动态 |
| I12 | 同文档更早位置 donor（因果），分别替换静态 / 动态 |

- “动态通道保留上一轮”“动态通道置零”“重置为第一轮动态状态”是三个不同的干预，分别报告（I8 在第一个边界恰好等于重置为 h1）。
- 指标：ΔNLL、KL、top-1 一致率、hidden 范数、update 范数、余弦相似度、注入扰动的范数。
- B256：静态/动态分量定义为 (I − P)x 与 Px，在 U 与其正交补的坐标中干预。A4：随机的等大小通道划分（固定种子），作为“普通模型的通道干预”对照。
- S256 的静态与动态各 256 维，是主要的平衡对照；维度不同的配置报告等维度与等能量扰动。
- 不能仅凭某组通道被破坏后损失更大，就断言它编码了特定语义。

### 7.2 早期表示保留
- 逐轮 hidden 余弦、线性 CKA、相对更新范数、跨轮漂移、逐轮 logit-lens NLL、中间读出与最终输出的 KL；分别对完整状态、静态通道、动态通道、block 输出（切分前）计算。
- 静态通道在边界保持不变是定义直接保证的性质，不作为发现报告。重点是：静态通道在 block 内部如何被读写（例如第 3、4 轮各层输入矩阵对静态/动态列的权重范数、对静态通道的输入梯度），以及阻止其更新是否带来独立的功能收益（I7）。

### 7.3 梯度与优化稳定性（A4、B256、S256）
- 输入 embedding 梯度、各边界状态的梯度范数、共享模块每次调用的梯度贡献、各共享层的更新范数、静态/动态通道的梯度分布、训练日志中的梯度裁剪频率（每 50 步的被裁剪步比例）、训练 loss 方差。
- g_t = 第 t 次共享模块调用对共享参数梯度的贡献（每次调用使用独立的参数副本，`analysis4.per_call_grads`）；验证 Σ_t g_t 等于真实总梯度；计算 cos(g_i, g_j)，检查部分循环是否降低跨调用的梯度冲突。
- 只在少量冻结 checkpoint（1B 中间点与最终）与 stat4 的独立诊断 batch 上执行。

### 7.4 训练阶段与架构收益
- 不同训练 token 下的相对 NLL 与相对 PPL；收敛速度；达到相同目标 NLL 所需的 token、FLOPs、GPU-h（只在 stable 段内插值）；模型排序是否随训练改变。
- 若优势只出现在早期、最终与 A4 持平，解释为可能的优化效率现象；不外推到更长训练。

---

## 8. Stage 26：实际效率

- 模型：A4、A3、B256（锚点实现）、B256（更新实现 Bu）、D256、S256。同一 GPU 型号、同一环境、同一 attention 后端、相同编译设置（只编译共享栈；另报告整模型编译的对照）。
- 指标：训练 token/s；teacher-forced 前向 token/s；batch 1 延迟；中等 batch 延迟；大 batch 吞吐；训练与推理峰值显存；跨轮持久状态大小；参数量；profiler 分解（block、边界运算、QR、拼接）。
- 方法：warmup、`torch.cuda.synchronize`、多次重复、架构交错的运行顺序；报告中位数与波动区间、硬件型号。
- 检查：compile 的 graph break、torch.cat 的额外复制、投影矩阵乘耗时、QR 耗时、kernel launch 开销、融合与未融合实现的差异。对 S 允许合理的实现优化（如避免无意义复制），但必须保持前向与反向正确，且不给新方法额外的编译优化。
- 自回归解码：若在预算内实现并验证了带 KV cache 的增量解码（解码 logits 与 teacher-forced logits 一致），则测量每 token 解码延迟；否则记为 **NOT RUN**，不用 teacher-forced 前向代替。
- S256 仍执行 4 个完整循环，不会自动减少 block 计算；不能仅因零新增参数宣称推理加速。

---

## 9. 统计

- LM 指标：token 加权 NLL、PPL、relPPL = exp(ΔNLL) − 1、ΔNLL。以文档为 cluster 的配对 bootstrap，2000 次。多种子时先对每篇文档的 NLL 求种子平均，再 bootstrap（只反映文档抽样随机性）。
- 训练随机性单独报告：每个种子的原始值、配对种子差、均值、标准差、方向一致性（几/3），以及配对种子差的 t 区间（n = 3，只作参考）。三个种子的证据有限：文档 bootstrap 很窄不代表训练随机性已被控制。
- “确认”要求：冻结后的确认集上文档 bootstrap CI 满足阈值，且 3/3 种子的点估计同向满足。只有点估计满足的记为“点估计层面”。
- 等价检验：TOST，90% CI 完全落在等价区间内才能宣称等价；普通的不显著差异不是等价证据。
- 探索结果（screening、dev4、单种子、事后分析）与确认结果分开。v3 用过的数据只作历史复核。
- **确认流程**：Stage 24 完成后，先把以下内容写入 `configs/pilot_v4/confirm.json` 并 push：全部 checkpoint 及 sha256、评测数据 sha256、方法与 rank、分析代码与其 sha256、主要比较、统计规则。之后才运行任何 confirm4/cross4 评测；每个确认作业启动时校验 sha256。

---

## 10. 预注册决策（项目阈值，不是领域标准）

记号：L_X 为 confirm4 上三种子平均的最终 checkpoint NLL（主证据：Stage 24，3B，种子 3–5）；relPPL(X vs Y) = exp(L_X − L_Y) − 1；cross4 为第二语料。

**Decision A — Mathematical equivalence（B vs Bu）**
- 成立：§3.3 的 FP64、FP32、BF16 容差全部满足（三个 checkpoint 都满足）。分别报告前向、反向、状态存储与实测性能。
- 若 FP64 满足而低精度超出容差：记为“数学等价，数值实现有限精度偏差”，给出偏差来源。

**Decision B — Zero-parameter interface（S256 vs B256）**
- 主检验：Stage 24（3B，种子 3–5，confirm4）。若 B256 未进入 Stage 24，则用 Stage 23（1B，种子 0–2，confirm4）。另一规模作为次要证据报告。
- 等价（±0.5%，主界限）：relPPL(S256 vs B256) 的 90% bootstrap CI 完全落在 [−0.5%, +0.5%]，且 3 个种子的配对点估计都在 ±0.5% 内。
- 等价（±1%，次要界限）：同上，界限为 ±1%。
- 若 95% CI 上界 < 0 且 3/3 种子 S256 更好：记为“S256 优于 B256”。若 95% CI 下界 > 0 且 3/3：记为“S256 劣于 B256”（同时判断是否仍在等价界内）。
- cross4 结果单独报告。

**Decision C — Partial recurrence advantage（主架构 vs A4，3B）**
- 成立：confirm4 上 relPPL(主架构 vs A4) ≤ −0.5%（点估计），95% CI 上界 < 0，3/3 种子同向（改善），cross4 点估计同向（< 0）。
- 较弱证据：95% CI 上界 < 0 且 3/3 种子同向，但改善不足 0.5%，或 cross4 方向不一致。
- 无证据：其余情况。

**Decision D — Matched-compute advantage（主架构 vs A3-FM，训练 FLOPs 偏差 ≤ 0.1%）**
- Strong：confirm4 上 relPPL ≤ −0.3%（点估计），95% CI 上界 < 0，3/3 种子同向，cross4 复现（点估计 < 0 且 95% CI 上界 < 0）。
- Weak：存在稳定改善（confirm4 95% CI 上界 < 0），但幅度不足 0.3%，或种子（< 3/3）或语料之间不一致。
- No evidence：无法重复 v3 的等计算优势。
- 同时比较实测训练 GPU 时间。等训练 FLOPs 优势不解释为推理效率优势。

**Decision E — Non-monotonic rank dependence**
- 内部 rank 固定为 r = 256（§5.3）。三种强度分别判定：
  1. **部分循环有效**：S256 同时优于 r = d 端点（A4，3B confirm4，按 Decision C 的“成立”或“较弱证据”标准中的 CI 与种子条件）与 r = 0 端点（≡ A2；在 1B confirm4 上，S256 vs A2，95% CI 上界 < 0，3/3 种子）。
  2. **中等比例最优**：在 dev4（Stage 22 + Stage 23）上存在内部 rank 的 NLL 低于两侧相邻 rank 与两个端点，且在 1B 上至少有两侧相邻 rank 的多种子证据。本轮 S128/S384 预计只有 1 个种子，因此最多为 Exploratory。
  3. **最优比例恰为 50%**：需要 r = 256 显著优于 r = 192 与 r = 320（或 128 与 384）且多种子。预计无法确认，记为 Exploratory / Inconclusive。
- 仅有一个内部 rank 超过完整模型，不足以确定最优 rank 的位置。

**Decision F — Mechanism**（每一项都要有对照；无法区分的解释标记 INCONCLUSIVE）
1. 静态通道是否有特殊的输入相关作用：I5（静态交换）与 I3（静态位置均值）相对 I1（置零）的损伤，对照 A4 的随机等大小划分与等能量扰动 I9e。
2. 动态通道是否承担主要迭代计算：I2/I6/I8 的损伤与 S256 vs A2 的差距；与静态通道对应干预比较（等维度、等能量）。
3. 部分更新是否改善跨循环梯度一致性：cos(g_i, g_j) 在 A4、B256、S256 之间的差异（多 batch、多种子）。
4. 相对性能收益是否主要发生在训练早期：relPPL 随 token 的轨迹（Stage 24 dev4 曲线，stable 段）。
5. 简单的输入保留能否解释结果：I7（静态通道改为完整更新）是否把 S256 的收益抹掉，以及 B256/D256/S256 是否给出相同的收益。

**Decision G — 是否扩大模型训练**
- Strong Go：零参数或简单部分循环架构在 3B 训练后仍稳定优于 A4（Decision C 成立），且超过严格等 FLOPs 的 A3-FM（Decision D Strong）。建议下一阶段扩大到约 100M 参数。
- Conditional Go：稳定超过 A4，但与 A3-FM 接近（Decision D 为 Weak 或无证据），且有新的、可验证的优化或机制发现。建议有限的进一步验证，不做大规模扫描。
- No-Go：长训练后优势消失、不能超过标准基线、没有新的独立机制证据、也没有实际效率收益。停止扩展架构训练，总结负面结果与已有的可发表发现。
- 本轮无论结果如何，不启动 Pilot v5，不扩大到 100M 以上。

---

## 11. 图与交付物

图（PDF + PNG，`figures/v4/`）：
1. Standard / learned projection / channel split 架构对比；2. 循环更新比例 vs 验证 NLL；3. learned vs fixed random vs fixed coordinate；4. 训练与验证 loss vs token；5. 相对 PPL 优势 vs 训练 token；6. 质量 vs 等训练 FLOPs；7. 质量 vs 实测 GPU-h；8. 静态/动态通道干预；9. 跨循环梯度一致性；10. 训练吞吐、推理延迟与显存；11. 长训练确认（各种子与语料）。
不生成未执行实验的图。

文件：`PILOT_V4_PLAN.md`、`PILOT_V4_REPORT.md`（中文）、`PILOT_V4_MODEL_AUDIT.md`、`PILOT_V3_ERRATA.md`；`configs/pilot_v4/`；`results/pilot_v4/{audit,screen,s23,s24,confirm,analysis}/`、`RUN_LOG.md`、`budget.json`、`jobs.csv`；`figures/v4/`；`manifests/pilot_v4/`。

---

## 12. 推送节点

1. v3 复核、勘误与本计划；2. 新架构实现与正确性测试；3. screening 配置冻结；4. Stage 22 结果；5. Stage 23 结果；6. 长训练预注册与配置冻结；7. Stage 24 完成；8. 机制与效率分析；9. 最终中文报告、图表与汇总结果。

---

## 13. 预算（GPU-h，初始分配；按实测吞吐调整，绝对上限 25）

v3 实测（B300，编译）：A4 约 715k token/s；1B token 的 4 轮运行约 0.41 GPU-h（含评测与 checkpoint），B256 约 0.42。

| Stage | 内容 | GPU-h |
|---|---|---|
| 21 | 实现修复与等价审计 | 0.3 |
| 22 | 18 个 100M screening + v3 checkpoint 的 dev4 评测 | 0.9 |
| 23 | 8 个 1B 运行 + 复用 checkpoint 的评测 | 3.5 |
| 24 | 4 个配置 × 3 个种子 × 3B（A3-FM 约 3.8B） | 14.7 |
| 确认评测 | confirm4/cross4 | 0.3 |
| 25 | 机制分析 | 0.6 |
| 26 | 效率与消融 | 0.4 |
| 预留 | 失败与重试 | 4.3 |
| **合计** | | **≤ 25** |

每次提交前，提交器计算已消耗、运行中作业的最大剩余与新作业的 time limit。预算不足时按 §6.4 的顺序削减。

---

## 14. 修订记录（APPEND-ONLY）

- **R0（2026-12-20，计划初稿）**：本文件。
  - 修订时已看到的数据：v3 的全部结果与报告；v4 CPU 单元测试（job 87779，109/109 通过，含 D2 勘误确认与 fp64 下 B ≡ Bu）。
  - **未看到任何 v4 训练结果，也未看到任何 dev4、confirm4、cross4 上的评测**（这些数据集此时尚未构造完成）。
- **R1（2026-12-20 11:55，Stage 22 screening 冻结，任何 screening 训练之前）**：
  - 修订时已看到的数据：CPU 测试（87779）与 GPU 审计（87780，全部通过，含 Stage 21 的 B ≡ Bu 数值结果，见 `PILOT_V4_MODEL_AUDIT.md`）；数据准备的 debug 运行（87777，仅新分片前 20k 篇文档）的去重统计。**未看到任何 v4 训练结果，也未看到任何模型在 dev4、confirm4、cross4 上的评测。**
  - 冻结的 screening：`configs/pilot_v4/runs/screen/*.json`，即 §4.4 的 18 个新运行，与 v3 screening 配置逐字段相同（`scripts/v4_make_runs.py screen`，除 v4 的记录字段外与 `configs/pilot_v3/runs/screen/B256-s0.json` 无差异）。
  - 评测集的实施细节：完整数据准备尚未完成（dev4 未生成），为了不让 GPU 空闲，screening 训练中只评测 dev3（与 v3 screening 相同）。训练结束后，用同一个脚本 `scripts/v4_eval.py` 在 dev4 上评测全部 screening 最终 checkpoint（18 个新运行与复用的 v3 运行），**Stage 22 的选择统计以 dev4 为准**，dev3 曲线只用于样本效率的描述。
  - 执行：两条单卡链，各 9 个运行（链 1：S16–S448；链 2：D256、D2c-64、D2c-256、D1-256、D2-256、S256-first、S256-interleave、Bu256、B256 重跑），time limit 各 45 min。
- **R2（2026-12-20 13:10，Stage 23 提交时，任何 Stage 23 结果之前）**：
  - 修订时已看到的数据：Stage 22 的 18 个 100M 运行已完成，**只看过它们在 dev3 上的最终 NLL 与吞吐**（训练日志里打印的）。没有看过任何 dev4、confirm4、cross4 结果，也没有看过任何 Stage 23 结果。
  - Stage 23 的矩阵与 R0 §5 相同，没有因为 screening 调整：S256 与 D256 各用种子 0–2，S128 与 S384 各用种子 0，共 8 个 1B 运行。配置是 `configs/pilot_v4/runs/s23/*.json`，与 v3 Stage 18 的 `B256-s{0,1,2}` 相比，只有 arch 和 v4 的记录字段不同。
  - 数据集的执行细节与 R1 相同：训练时只评测 dev3；dev4 在训练结束后由 `scripts/v4_eval.py` 对最终 checkpoint 评测，新运行与复用的 v3 运行（A4、A3、A3-FM、A2、B256、B64、B16、D64、C64，各三个种子）用同一份代码。
  - 选择规则（§5.3）不变：只看 dev4 上三个种子均值的 relPPL(S256 vs B256)。
  - 分析脚本先写好再看结果：`scripts/v4_analyze_screen.py` 与 `scripts/v4_analyze_s23.py`。统计方法在 `src/looprank/pretrain/stats4.py`：文档级配对 bootstrap，基于种子平均后的逐文档 NLL；每个种子的配对差与 t 区间单独报告；对 S256 vs B256 做 TOST，界为 ±0.5% 和 ±1%。
  - 提交队列 `scripts/slurm/v4_s23_queue.sh`：链 A 跑 S256 和 D256 的种子 0/1；链 B 等数据作业 87808 完成后，先做 dev4 评测，再跑 S256-s2、D256-s2、S128、S384。
- **R3（2026-12-20 13:45，Stage 24 预注册与配置冻结；在任何 Stage 23 结果之前）**：
  - 修订时已看到的数据与 R2 相同：只看过 Stage 22 的 dev3 最终 NLL 与吞吐。尚未看到任何 Stage 23 结果，也未看到任何 dev4、confirm4、cross4 数据。
  - 冻结的配置是 `configs/pilot_v4/runs/s24/`（`scripts/v4_make_runs.py s24`），种子 3、4、5，包括：
    - A4、S256、B256：45,776 步，2,999,975,936 token；
    - A3-FM（与 S256 等训练 FLOPs）：57,867 步；
    - A3-FM-B256（与 B256 等训练 FLOPs）：58,172 步。
    - 两种 A3-FM 只训练与主候选匹配的那一种（§6.3）。
    - 其余设定：train4，窗口排列 tag 4；WSD 衰减占最后 20%（各模型按自己的总步数计）；评测点 100M/250M/500M/750M/1B/1.5B/2B/2.5B，加 stable_end 与 final，A3-FM 另加 3.0B/3.5B；dev4 与 dev3 每个点都评测；在 1B token 处与 stable 末端只保存模型 checkpoint（不含优化器）。
  - 提交顺序（`scripts/slurm/v4_s24_queue.sh`）：
    1. 先等数据作业完成，并确认 train4 的 steps_per_epoch ≥ 58,172（单 epoch）。
    2. 再做 Stage 23 的 dev4 评测与 CPU 分析，由 `s23_selection.json` 按 §5.3 的规则确定主候选与次要配置。
    3. 依次提交 A4-s3 → 主候选-s3 → 匹配的 A3-FM-s3 → 对种子 4、5 重复（A4 → 主候选 → A3-FM）→ 次要配置的种子 3、4、5。
    - 次要配置只在满足以下条件时提交：已消耗 + 已预留 + 本运行的 time limit（1.58 h）+ 2.4 GPU-h（Stage 25 0.6、Stage 26 0.5、确认评测 0.3、余量 1.0）≤ 25。否则跳过并在报告中写明。
  - 每个运行的成本估计：按 v3 实测的 1B 吞吐线性外推到 3B，A4 约 1.20 h，S256 约 1.20 h，B256 约 1.24 h，A3-FM 约 1.23 h；time limit 1:35:00；12 个运行约 14.7 GPU-h。
  - Stage 24 主要检验（confirm4，3B 最终 checkpoint，种子 3–5，在确认冻结 `configs/pilot_v4/confirm.json` 推送之后才评测）：
    - 判定 C：主候选 vs A4（等 token）。
    - 判定 D：主候选 vs 匹配的 A3-FM（严格等训练 FLOPs）。
    - 判定 B：S256 vs B256 等价性（TOST，±0.5%，三个种子都在界内）。
    - 次要配置 vs A3-FM 的比较标注 FLOPs 差（+0.53% 或 −0.53%），不称为严格等 FLOPs。
    - cross4 只用于判定 C 和 D 的跨语料复现条件，以及描述性报告。
    - 中间评测点（100M–2.5B）只用 dev4，作为描述性的样本效率曲线；它们不是独立的 1B schedule 结果。
    - 等 GPU 时间：用实测 train_s 在 stable 阶段的 dev4 曲线上对数插值，不外推。
  - 若某个运行发散：从头重试一次（与 §6.2 相同）；再失败则标为 FAILED，相关比较报告为 Inconclusive。
- **R4（2026-12-20 13:40，数据准备完成；只涉及数据统计，未看任何模型在新数据上的结果）**：
  - 新增数据（`manifests/pilot_v4/data_manifest.json`，job 87808，用时 1620 s）：
    - 新分片 002–004 共 2,206,000 篇文档。精确去重删除 28,040 篇（与 v3 文档重复）与 21,101 篇（新文档内部重复）。
    - train4_ext：2,151,935 篇文档，2,519,515,543 token。
    - train4 = train3 ++ train4_ext：4,228,446,362 token，8,258,684 个窗口，一个 epoch 为 64,520 步。最长的运行（A3-FM-B256，58,172 步）也不到一个 epoch，**没有重复窗口**。
  - 评测集（13-gram 重叠 ≥ 50% 的文档已删除）：

    | 集合 | 文档数 | 有效 token | 删除的近重复文档 |
    |---|---|---|---|
    | dev4 | 960 | 973,863 | 36 |
    | confirm4 | 1,917 | 1,911,513 | 81 |
    | stat4 | 1,857 | 1,926,063 | 73 |
    | cross4（C4 validation 分片 1） | 1,768 | 1,000,116 | 10 |

  - 与计划目标的偏差：
    - dev4 比 §6.1 的 1.0M 少 2.6%，原因是删除了近重复文档。不重新抽样，因为 dev4 只用于选择与描述，样本量足够。
    - confirm4 与 cross4 满足用户的最低要求（≥ 500k 与 ≥ 300k）。cross4 达到 1M。
  - 重叠：
    - 新评测集的 13-gram 平均有 6.7–6.8% 出现在 train4 中，cross4 为 0.8%，主要来自网页模板化文本。
    - 新旧评测集之间的 13-gram 重叠 ≤ 0.12%。
- **R5（2026-12-20 13:55，在任何 S128/S384 的 1B 结果之前；也未看到 S256/D256 的任何 Stage 23 结果）**：
  - 修订时已看到的数据：Stage 22（100M，dev4/dev3）结果；复用的 v3 1B checkpoint 在 dev4 上的 NLL（分析脚本的试运行 87875，只含 v3 的 A4/A3/A3-FM/A2/B256/B64/B16/D64/C64）。
  - 新增内容：用户允许“预算允许时增加种子”。为了让 Decision E.2 的“两侧相邻 rank 的多种子证据”可以检验，追加 4 个 1B 运行：S128 与 S384，种子 1、2。
    - 这个决定在 S128/S384 的任何 1B 结果出来之前做出，不论 Stage 23 的结果如何都执行。
  - 优先级最低：等 Stage 24 队列全部提交之后，才由 `scripts/slurm/v4_extra_queue.sh` 提交。每个运行提交前检查：已消耗 + 已预留 + 0.6 h + 2.4 h ≤ 25；不满足就跳过，并在报告中写明。
  - 这些运行只用于 dev4（Stage 23 的 E.2 分析）与 confirm3/cross3 的历史复核，不进入 confirm4 的预注册检验。
- **时间更正（2026-12-20 13:45）**：R2–R5 条目中手写的时间是估计值，有偏差。以 git 提交时间为准：

  | 修订 | 提交 | 时间 |
  |---|---|---|
  | R1 | `fe41af8` | 11:50 |
  | R2 | `837b380` | 13:07 |
  | R3 | `c56a83f` | 13:15 |
  | R4 | `c84aba8` | 13:32 |
  | R5 | `35b2725` | 13:43 |

  相对实验事件的先后关系不受影响：
  - Stage 23 的第一个结果（S256-s0 的 dev3 训练曲线）在 13:29 写入日志；R3 在此之后提交，但 R3 的选择规则与 R0 相同，没有改动。
  - S256/D256 的 dev4 结果此时都还不存在。
  - S128/S384 的 1B 训练此时都还没有开始。
  - **更正上一条**：R3（13:15）在 S256-s0 完成（约 13:29）之前提交。当时可见的 Stage 23 信息只有日志中 S256-s0 在 50M 中间点的 dev3 NLL（3.9847），这个值在训练日志中出现过。没有任何 1B 最终结果，也没有任何 dev4 结果。
