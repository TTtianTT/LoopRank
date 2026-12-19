# LoopRank Pilot v3 — 实验计划与预注册决策规则

*Wide Computation, Narrow Recurrence: Decoupling State and Compute Width in Looped Transformers（暂定）*

- 分支 `cc/pilot-v3`，基于 `cc/pilot-v2` 的最终提交 `01d8754`。v1/v2 的代码、结果、配置与报告全部保留，不修改。
- 本文件在任何 v3 实验作业提交之前写成并推送。
- 之后只允许追加修订：每项修订写入 §17「修订记录」（APPEND-ONLY），注明时间、原因，以及修订时已经看到了哪些数据。
- 正式 screening 矩阵与 token 预算在 Stage 15 吞吐量实测之后冻结（§17 中的 R1）；确认方案在 confirm3 首次评测之前冻结并推送。

---

## 0. 研究问题与范围

| 编号 | 问题 |
|---|---|
| RQ1 | Transformer 内部计算宽度（d）与跨循环动态状态宽度（r）能否独立设计？ |
| RQ2 | 从训练开始就使用低维循环状态（joint），能否显著优于训练结束后再做低秩压缩（post-hoc）？ |
| RQ3 | 输入相关的低维门控能否提高动态状态的利用效率？ |
| RQ4 | 低维状态是否真正携带输入相关的中间计算结果？ |
| RQ5 | 低秩循环架构能否在合理计算预算下达到有竞争力的语言建模表现？ |

**范围**：
- 从头训练约 36M 参数的小型 looped decoder-only LM，允许更新新建模型的全部参数。
- 不修改任何已有预训练模型（Ouro、Qwen 等）的 backbone，不修改 LoopLens 或其他项目。
- 不启动更大模型，不开始 Pilot v4。

**不预设结论**：低秩架构无效、post-hoc 与 joint 无差别、随机接口足够、门控无用，都是可接受的结果，并会如实报告。

---

## 1. 审计：v1/v2 的结论只作为动机

### 1.1 已阅读的文件

- `README.md`、`MODEL_AUDIT.md`
- `PILOT_V1_PLAN.md`、`PILOT_V1_REPORT.md`、`PILOT_V2_PLAN.md`、`PILOT_V2_REPORT.md`
- `src/looprank/{interfaces,loops,trainer,geometry,traj}.py`
- `scripts/slurm/*`

v1/v2 的结果来自冻结的 Ouro-1.4B（d = 2048）。要点：
- 自然循环更新没有强的全局低秩结构：PCA r128 在 confirm2 上只保留 23.4% 的后两轮循环收益。
- learned orthogonal r128 保留 85.3%；untied r128 保留 86.2%（relPPL +4.28%）。
- Full 3 loops 保留 93.2%，明显优于所有四轮压缩配置。
- 独立编码/解码方向收益有限，逐方向缩放能解释大部分 untied 增益。
- token 门控在短预算下最好，但只有单种子。
- v1 的“超可加误差”是有效深度混淆。
- Static anchor + dynamic state 需要持有 d + r 维信息，**没有**证明显存节省。

**这些结果不外推到从头训练的模型**，只用来选定 v3 的设计：
- 选用真瓶颈形式 x = b + U z；
- 必须设 A3 基线；
- 必须设 constant-gate 对照；
- 必须区分动态维度与总状态存储。

### 1.2 代码复用

v3 架构代码放在新模块 `src/looprank/pretrain/`，不导入、不修改 v1/v2 的 Ouro 包装器，因此 v1/v2 的可复现性不受影响。复用以下组件：
- `looprank.stats` 的配对 cluster bootstrap；
- `looprank.common` 的 seed 与 hash 工具；
- v2 的接口设计思想：QR 参数化的正交框架、fp32 接口算术、KL(full‖compressed) 蒸馏目标。v2 的 `Interface` 类绑定 Ouro，本轮按同样规则重写为 `pretrain/posthoc.py`。

### 1.3 v2 作业计数勘误（不修改 v2 报告原文）

`PILOT_V2_REPORT.md` 开头写“共 45 个 Slurm 作业（17 个 GPU，28 个 CPU）”，而最终的 `results/pilot_v2/jobs.csv`、`budget.json` 和最终总结为 49 个。原因如下：
- 报告引用的是作业 87431（`l2-an-final`，17:25）生成的 `budget.json` 快照，当时只记录到 87431，共 45 个作业。
- 之后又提交了 4 个**纯 CPU** 作业：87432 `figs`、87433 `figs`、87434 `mc-table`、87435 `budget`，共 49 个（17 GPU + 32 CPU）。
- GPU 作业数（17）与 GPU 用量（5.5494 GPU-h）不变。
- 另外，`jobs.csv` 把 87435 记为 RUNNING，因为它在运行中统计了自己；sacct 显示该作业 COMPLETED，用时 3 s。

正确数字是 49 个作业（17 GPU / 32 CPU），5.55 GPU-h。

### 1.4 提交保护审计

`scripts/slurm/submit.sh`：
- 在单一 `flock` 下检查全账号 GPU 上限：所有项目的 running + pending 作业，含交互 allocation 与 array task，GPU 合计加上新请求必须 ≤ 2。
- 检查本 Pilot 的预算：sacct 已消耗 + 运行中/排队作业的剩余 time limit + 新作业 time limit，必须 ≤ 预算。
- 集群没有 GPU QOS 上限（`sacctmgr show qos` 为空），所以由统一提交器保证这两条。

v3 修改：
1. 新增 `--pilot v3`：作业前缀 `l3-`，预算 20 GPU-h，台账 `results/pilot_v3/submissions.tsv`，默认分区 B300q。
2. `--wait-slot` 等待期间**释放锁**，每次重试重新加锁，并从头重新检查预算与上限。v2 中等待会一直持锁，挡住所有 CPU 提交。

v1/v2 模式的行为不变。

---

## 2. 资源与工程约束

- **GPU 并发**：全账号同时最多 2 张 GPU，所有项目合计，含 pending 和交互 allocation。每个作业 1 张卡，最多两个单卡作业并行。不使用 DDP。
- **Slurm**：所有计算（数据处理、tokenizer、单元测试、训练、评测、benchmark、统计、绘图）都通过 `scripts/slurm/submit_v3.sh` → sbatch → srun。登录节点只做 git、编辑、查看日志、轻量文件检查与网络下载（计算节点无网）。
- **GPU 预算**：新增 20 GPU-h，按分配 GPU 数 × 运行时间计，失败、取消、调试都计入。提交器按“已消耗 + 运行中最大剩余 + 新作业 time limit”拒绝超额提交。
- **磁盘**：新增上限 60 GB。
  - 审计时发现 `/dataset1` 的用户配额已满：首次下载在 2.9 GB 处因 `Disk quota exceeded` 失败，部分文件已删除。
  - 因此 v3 的大文件（原始语料、token 化数据、checkpoint）放在 `/export/home4/zailong/looprank_v3/`（260 TB 可用），并以符号链接 `data/raw/{fineweb_edu,lambada,blimp}`、`cache/pilot_v3` 接入项目。
  - 这是存储位置的偏离，不影响可复现性：所有 sha256 写入 manifest。
- **硬件**：B300q（node02 空闲）。所有 GPU 作业在同一种 GPU（B300）上运行，吞吐量与 GPU 时间可直接比较。如 B300 不可用，等待，不混用 GPU 型号。
- **Git**：在 §15 规定的节点 commit 并 push。不提交权重、optimizer state、原始数据、token 化数据、激活和大型逐样本结果。

---

## 3. 数据（Stage 15）

- **训练语料**：`HuggingFaceFW/fineweb-edu` 的 `sample/10BT` 前两个 parquet 分片（`000_00000`、`001_00000`），sha256 分别为 `b1ba7b2c…`、`3fcf2dc6…`，与 HF LFS oid 一致。预计约 1.5–1.7B token，满足 ≥ 1B 独立训练 token。
- **跨语料**：C4 English validation 分片 `c4-validation.00000-of-00008`（本地已有）。
- **Tokenizer**：Llama-2 32K SentencePiece-BPE（`TinyLlama/TinyLlama_v1.1@ff3c701f` 的 `tokenizer.json`，Apache-2.0），vocab 32000，BOS = 1，EOS = 2，带 byte fallback。成熟的 32K tokenizer，不截断、不修改特殊 token。
  - 选择理由：本地已有的 tokenizer 词表为 50K–152K，会让 embedding 占参数量的 57%–80%。用 32K 时 embedding 占 46%（§4.4）。
- **文档格式**：每篇文档编码为 `[BOS] + tokens(text)`（`add_special_tokens=False`）。
  - 训练流把文档首尾相接，切成 513 token 的窗口（512 个预测）。注意力允许跨文档：这是标准 packing，每篇文档以 BOS 开头作为边界信号。
  - 评测按文档独立进行：每篇文档切成连续、不重叠的 ≤ 512 token 窗口，padding 不计 loss，以文档为 cluster 汇总。
- **划分**：按原始文档划分。以固定种子打乱 FineWeb-Edu 文档顺序后依次取：
  - `dev3`：≥ 1.0M 有效 token，用于全部探索与选择；
  - `confirm3`：≥ 2.0M 有效 token，冻结后才评测；
  - `stat3`：≥ 2.0M token，用于 Stage 19 的均值状态估计和 post-hoc PCA 校准，既不训练也不评测；
  - `train3`：其余全部文档。
  - `cross3`：C4 中 ≥ 1.0M 有效 token 的文档。
- **去重**：
  - 精确重复：规范化文本（小写、合并空白）的 sha256。精确重复文档只保留第一份，评测集中不保留任何与 train3 精确重复的文档。
  - 近重复：对每篇评测文档，计算其 13-gram（token 级）在 train3 中出现的比例。比例 ≥ 50% 的评测文档在任何评测之前删除（规则在此预先固定）。同样检查评测集之间的重叠。
- **记录**：`manifests/pilot_v3/data_manifest.json` 记录来源、sha256、文档数、有效 token、文档 id 列表的 sha256、重复与重叠统计、每个实验所用的确切训练前缀。
- **训练顺序**：train3 流切成不重叠的 513 token 窗口；种子 s 决定窗口的排列。同一种子下所有架构看到**完全相同**的 batch 序列。
  - 单次训练 ≤ 1 个 epoch，没有重复采样；如出现重复，记录重复次数。
  - 每个实验记录 seen tokens、unique tokens、epoch 数和窗口排列种子。

---

## 4. 模型（Stage 14）

### 4.1 主配置（在 smoke test 之前固定，如调整则写入修订记录）

| 项 | 值 |
|---|---|
| hidden_size d | 512 |
| 共享层数 | 6 |
| heads × head_dim | 8 × 64 |
| FFN | 1408，SwiGLU |
| norm | RMSNorm，pre-norm residual，加一个共享的 loop-boundary RMSNorm |
| 位置编码 | RoPE，θ = 10000 |
| attention | causal `scaled_dot_product_attention`（Flash 后端） |
| embedding | tied 输入/输出 embedding，无缩放 |
| 其他 | dropout 0，无 bias |
| 序列长度 | 512 |
| 精度 | BF16 autocast；fp32 主权重与残差流；接口和门控在 fp32 中计算 |

**共享循环体** F_θ(x) = Norm_∂(L₆ ∘ … ∘ L₁(x))，与 Ouro 的“层栈 + 共享 norm”一致。LM head 读取最后一轮 F 的输出（已经过 Norm_∂）。所有架构使用同一个 F_θ、同一 norm 位置、同一残差结构、同一 attention 实现和 LM head。
- 主实验不使用 loop embedding、early exit 或中间监督。
- 不给任何架构额外的 embedding 注入、残差旁路、loop-specific norm 或额外层。

**初始化**：
- backbone 参数由种子 s 的 CPU 生成器按固定顺序生成（emb → 各层 qkv/o/gu/down → norm），与架构无关：同一种子下 A2/A3/A4/B/C/D 的初始 backbone 逐位相同。
- 线性层与 embedding 服从 N(0, 0.02²)；o 与 down 服从 N(0, (0.02/√12)²)；norm 权重为 1。
- 接口和门控参数使用独立的生成器（种子 s + 1000003），不改变 backbone 的初始化。

### 4.2 架构

| id | 定义（T = 4 时） | 说明 |
|---|---|---|
| A2/A3/A4 | h₀ = e，h_t = F(h_{t−1})，logits 取自 h_T | 三个深度各自从头独立训练。A4 的中间读出只作诊断，不能替代 A2/A3 |
| B_r | b = F(e)；h₂ = F(b)；z₂ = Uᵀ(h₂ − b)；h₃ = F(b + U z₂)；z₃ = Uᵀ(h₃ − b)；h₄ = F(b + U z₃)；logits 取自 h₄ | 真实闭环。U ∈ R^{d×r}，UᵀU = I，可训练，在 token、样本、循环间共享 |
| C_r（token） | 同 B，但 z_{t+1} = (1 − g) ⊙ z_t + g ⊙ u_t，g = σ(W_g [z_t; u_t] + c)，W_g ∈ R^{r×2r}，z₁ = 0 | 门控只读取低维的 z_t、u_t |
| C_r const | g = σ(c)，c ∈ R^r（逐通道常数，不依赖输入） | 区分“自适应”与“简单的更新缩放” |
| C_r scale | z_{t+1} = 2σ(A u_t + c) ⊙ u_t（v2 的乘性门控，不保留 z_t） | P2 |
| D1_r | u = Uᵀ y（绝对状态），x = b + U z | anchor 只在解码端 |
| D2_r | x = U Uᵀ y（无 anchor），第 2 轮输入仍为 b | 第 3、4 轮只看到 r 维状态 |
| D_r（D3） | B_r，但 U 冻结在 Haar 随机正交框架，backbone 正常训练 | 检验是否需要学习投影方向 |

**C 的初始化**：W_g ~ N(0, 0.02²)，c = 0。初始 g ≈ 0.5，不饱和；初始 gate 分布写入日志。

**U 的正交性**：
- 前向中 U = QR(Ũ)，使用符号固定的薄 QR，fp32，可微。
- 每次 optimizer step 之后做 retraction：Ũ ← QR(Ũ)。
- QR 与 retraction 的耗时单独计时，计入吞吐量。
- 每次评测时记录正交误差 ‖UᵀU − I‖。

**边界情形**：
- r = d 且 U = I：精确恒等实现（x ≡ y），与 A4 逐位一致。通用路径（U = I，fp32）与 A4 的差距 ≤ 1e-5。
- r = 0：x ≡ b，模型退化为 static-only。由于 F 不依赖循环序号且是确定性的，B₀ 的前向与梯度都与 A2 相同。测试 J 验证这一点后，**B₀ 直接复用 A2，不重复训练**。

**注意**：
- B 的持久化逻辑状态是 b（d 维）加 z（r 维），共 d + r 维。动态维度压缩**不等于**显存压缩（§12）。
- 线性重参数化可以吸收部分 U 的作用，因此不对 learned basis 本身的“特殊性”做过度解释。

### 4.3 参数量（vocab 32000，d 512）

| 部分 | 参数量 |
|---|---|
| embedding（tied） | 16,384,000 |
| 每层（attn 1,048,576 + MLP 2,162,688 + 2 norm） | 3,212,288 |
| 6 层共享栈 + boundary norm（循环共享参数） | 19,274,240 |
| **总计（A）** | **35,658,240**（embedding 占 45.9%） |
| B_r 接口 Ũ | 512 · r（r64：32,768，占 0.09%） |
| C token 门控 | 2r² + r（r64：8,256） |
| C const | r |
| C scale | r² + r |

有效展开深度：A_T 为 6T 层；B/C/D 为 24 层（T = 4）。

### 4.4 每 token FLOPs（前向，矩阵乘按 2mn 计；causal attention 按平均上下文 256.5 计）

- 每层：矩阵乘 6,422,528，attention 核心 525,312；每轮共 41,687,040。
- LM head：32,768,000。
- 前向：A_T = 41.687M · T + 32.768M。A2 为 116.1M，A3 为 157.8M，A4 为 199.5M。
- 训练按 3 × 前向计：A2 348.4M，A3 473.4M，A4 598.5M。
- B_r 额外：两个边界的编码与解码，前向 8 · d · r。r64 为 0.26M，即 A4 的 0.13%。
- C token 额外：两个边界，每边界 2 · r · 2r + O(r)。
- QR 与 retraction：每步 O(d r²)，按每步摊到每个 token。
- embedding gather、norm、RoPE、softmax 等逐元素运算不计入 FLOPs，但都包含在实测时间里。
- 等 FLOPs 时，A3 的 token 数为 A4 的 598.5 / 473.4 = 1.264 倍。

---

## 5. 正确性审计（Stage 14，全部通过 Slurm，在任何正式训练之前）

`tests/test_v3.py`（CPU，toy 配置 + fp64 或 fp32）与 `scripts/v3_gpu_audit.py`（GPU，真实配置 + bf16）。逐项：

- **A** causal mask 正确。
- **B** 改变未来 token 不影响过去位置的输出（A、B、C、D1、D2 都测）。
- **C** 所有循环共享同一组参数：用前向 hook 计数，每个 Block 在 T 轮中各被调用 T 次，参数对象唯一。
- **D** 梯度经过所有循环：分别把 h₁…h_T 上的梯度置零，loss 的梯度改变；每一轮的 F 调用都有非零梯度贡献。
- **E** 静态 anchor b 没有被 detach：b 的梯度来自后续所有边界。
- **F** z 没有被 detach：∂loss/∂z₂ ≠ 0，并且与有限差分一致。
- **G** U 可训练，梯度非零；D3 的 U 梯度为 None 且不在 optimizer 中。
- **H** r = d 且 U = I：精确实现与 A4 逐位一致；通用路径的差距 ≤ 1e-5（fp32）。
- **I** r = d 时，backbone 梯度与 A4 一致（精确实现逐位一致；通用路径 ≤ 1e-5）。
- **J** r = 0 与 A2 的前向和 backbone 梯度逐位一致。
- **K** 模型的连续压缩前向与逐步显式展开的参考实现一致（≤ 1e-6）。
- **L** 无高维动态旁路：
  - 固定 b，只要 z 相同，第 3、4 轮的输入相同；
  - 扰动 y 中与 U 正交的分量，输出不变（≤ 1e-6）。
- **M** 门控参数梯度非零；随机输入下 g ∈ (0, 1) 且无 NaN。
- **N** loss mask、labels 移位、文档边界（BOS）与 padding：评测 padding 位置不计 loss；labels = ids 右移一位。
- **O** checkpoint 保存与恢复：中断续训与不中断训练的 loss 序列一致（CPU fp32 下逐位一致，GPU bf16 下 ≤ 1e-3）。
- **P** batch 之间无污染：单样本前向与 batch 内同一样本的前向一致。
- **Q** optimizer 参数列表中没有重复的共享权重。
- **R** tied embedding 只出现一次，并且同时接收输入端和输出端的梯度。
- **S** 固定小 batch 过拟合：A4、B64、C64 在 4 × 128 token 上训练 300 步，loss < 0.5。
- **T** 短训练中没有 NaN/Inf，梯度范数有界且不持续为零（smoke 中统计）。

另外检查同种子下不同架构的 backbone 初始参数指纹逐位相同。

结果写入 `PILOT_V3_MODEL_AUDIT.md`。

---

## 6. 训练配置

- AdamW（fused），β = (0.9, 0.95)，ε = 1e-8，weight decay 0.1。weight decay 作用于全部二维 backbone 权重（含 embedding），不作用于 norm 权重和接口/门控参数（Ũ 由 QR 归一化，对它做衰减没有意义）。
- 梯度裁剪：全局范数 1.0。
- global batch 65,536 token（128 × 512），单卡，不做梯度累积（如显存不足则用累积，数学上等价）。
- 学习率 schedule：WSD（warmup-stable-decay）。
  - 100 步线性 warmup，之后保持峰值；
  - 最后 20% 的步数线性衰减到 0；
  - 衰减开始前的 checkpoint（stable 末端）连同 optimizer state 一起保存，以便延长训练。
  - 从不“降到接近 0 再重启”。如需延长，只从 stable 段的 checkpoint 继续。
  - 中间 checkpoint（stable 段）与独立收尾的最终 checkpoint 分开命名、分开报告。
- **学习率选择**（在 screening 之前，只用 dev3）：
  - A4 与 B64 在 {3e-4, 6e-4, 1e-3, 2e-3} 上各训练一次：50M token，同样形状的 WSD，种子 100，与 screening 的种子分开。
  - 选择共同学习率 lr\* = argmin over lr of mean(NLL_dev3(A4), NLL_dev3(B64))。所有架构（A2/A3/A4/B/C/D）使用 lr\*，标准模型和新方法得到同等的调参机会。
  - 若 lr\* 落在网格边界，追加一个外侧点（4e-3 或 1.5e-4），规则不变。
  - 每架构各自最优的学习率与它在 lr\* 下的差距作为敏感性分析报告。
- **checkpoint 选择**：一律使用最终 checkpoint（衰减结束），不早停，不按 dev 选步数。
- **发散规则**（对所有架构相同）：
  - 判定：loss 为 NaN/Inf，或训练 loss 连续 50 步高于此前最小值 + 2.0。
  - 处理：从最近的 checkpoint 恢复，跳过当前 batch，重试一次；再次发散则该运行标记为 FAILED。
  - FAILED 运行保留并报告，不只恢复新架构，也不删除失败的基线。不只报告最好的种子。
- **记录**（每 25 步训练指标；每次评测时记录诊断）：
  - training NLL、dev3 NLL、LR、全局梯度范数；
  - 逐轮 hidden 范数、相对更新范数 ‖h_t − h_{t−1}‖/‖h_{t−1}‖；
  - 接口梯度范数、正交误差、gate 分布；
  - 有效 token/s、峰值显存、checkpoint 耗时、累计 wall time、累计 GPU-h。
- **评测点**：5M、10M、25M、50M、75M token、stable 末端、最终。dev3 全量评测。

---

## 7. Stage 15：smoke test 与预算

在 A4、B64、C64 上各训练约 2M token，分别测量：
- 编译时间、数据加载、首次 warmup；
- 稳态 token/s；forward、backward、optimizer、QR 各自的时间；
- 峰值显存，以及能获取时的 GPU 利用率。

eager 与 `torch.compile`（只编译共享循环体 F_θ，接口在 eager 中运行）对所有架构统一选择：
- 若 compile 对 A4、B64、C64 都稳定，并带来 ≥ 15% 的稳态加速，所有架构都用 compile；否则都用 eager。
- 编译成本单独报告。

根据实测吞吐量计算 100M / 300M / 500M / 1B token 每个模型的 GPU-h，形成预算表，然后在 R1 修订中冻结 screening 矩阵与 Stage 18 的 token 数。

---

## 8. Stage 16：受控架构 screening（dev3，种子 0）

默认每个模型 100M token（1536 步 × 65,536 = 100.7M）。按优先级：

| 优先级 | 运行 |
|---|---|
| P0 | A3、A4、B32、B64、B128、C64（token）、D64（固定随机 U） |
| P1 | A2（≡ B0）、B16、B256、C32、C128、C64-const |
| P2 | D1-64（绝对状态）、D2-64（无 anchor）、C64-scale |

同一种子下，所有运行共享初始 backbone 与数据顺序。若某运行发散，按 §6 的统一规则处理，并对**所有**架构同样执行。

**比较**（全部在 dev3 上，属探索性）：
1. 等 token 的 NLL（各评测点）；
2. 等训练 FLOPs 的 NLL：只在共同的 stable 段内对训练曲线插值；
3. 等实际 GPU 时间的 NLL：同上，用每个运行的实测累计 GPU 时间；
4. 同 rank 的 B 与 C；
5. learned U 与 fixed random U；
6. A3 与低秩四轮模型；
7. rank scaling 曲线。

等 FLOPs 与等 GPU 时间的比较不外推到观测范围之外。正式的等 FLOPs 对照（A3-FM）在 Stage 18 中单独训练。

---

## 9. Stage 17：Joint training vs post-hoc compression（r = 64；预算允许时加 r = 32 或 128）

| id | 训练范式 |
|---|---|
| P0 | 从头训练的完整 A4 |
| P1 | post-hoc PCA：在 stat3 上收集冻结 A4 的动态状态 v = y − b（两个边界合并），取未中心化二阶矩的前 r 个特征向量作为 U，按 B 的闭环结构插入，backbone 冻结 |
| P2 | post-hoc learned：冻结 A4，只训练 U（与 B 相同的 QR 参数化），目标为 KL(p_A4 ‖ p_compressed)，以 P1 的 U 初始化 |
| P3 | joint：B64，从初始化开始联合训练 backbone 与 U |
| P4 | fixed random joint：D64 |
| P5 | late bottleneck：取 A4 在 75% token 处的 stable checkpoint（含 optimizer state），插入 r = 64 瓶颈（U 由该 checkpoint 的 PCA 初始化），之后继续联合训练直到总 token 与 P3 相同，使用相同的 WSD 剩余 schedule |

**P2 的训练**：
- 优化器为 Adam，在训练流上训练（与 backbone 见过的数据相同），步数与 batch 与 screening 一致（1536 × 65,536 token），cosine 衰减到 10%。
- 学习率在 {3e-4, 1e-3, 3e-3} 中按 dev3 KL 选择：只用 300 步短训练，避免把 post-hoc 基线做弱。
- 若训练结束时 dev3 KL 仍在下降，标注“未饱和”。

**关键对照**：
- P2 vs P3：冻结模型与从头联合训练之间的差距；
- P3 vs P4：是否必须学习方向；
- P3 vs P5：瓶颈是否需要从一开始就存在。

**成本**：对每个范式分别报告
- backbone 预训练 token、接口训练 token；
- 教师模型的额外前向；
- 总训练 FLOPs、总 GPU-h。

post-hoc 方法额外用了教师和接口训练，不称为“相同训练成本”。

Stage 17 先在 screening 规模（100M，种子 0）做，属探索性。决策 A 在 Stage 18 规模上用 3 个种子确认：每个 A4 种子都做 P1、P2；P5 视预算而定。

---

## 10. Stage 18：扩展训练与多种子

**预先固定的选择规则**（只看 dev3 的 screening 结果，不看 confirm3）：

1. 必选：A4、A3、B64、C64（token）。这是用户指定的主要匹配比较：A4 vs B64，A4 vs C64，A3 vs 最佳低秩。
2. A3-FM（等 FLOPs 的 A3，token 数为 A4 的 1.264 倍）：必选。若预算不足以做 3 个种子，至少做 1 个种子并标注 exploratory。
3. D64：除非 screening 中 D64 相对 B64 的 relPPL 差 > 5%（此时方向学习的必要性已经很明显，screening 结论作为 exploratory 报告），否则纳入。
4. C64-const：若 screening 中 C64 比 B64 的 relPPL 低 ≥ 0.5%，则纳入，用于区分自适应与缩放。
5. 最佳简单低秩 B：r ∈ {16, 32, 64, 128} 中，dev3 relPPL（相对 A4）≤ 1% 的最小 rank；若没有 rank 达到 1%，取 ≤ 3% 的最小 rank。若选出的 rank 不是 64，在预算允许时作为附加配置。

**token 预算**：目标每模型 500M（7680 步），在 R1 中根据实测吞吐量冻结为 300M、500M 或 1B 中的一个。

**种子**：0、1、2。同一种子下所有配置的 backbone 初始化与数据顺序配对。不足 3 个种子的配置标注 provisional。

**冻结**：确认评测之前，冻结以下内容并写入 `configs/pilot_v3/confirm.json`：
- 模型结构与 rank、checkpoint 选择（最终）；
- 数据 manifest、种子；
- 评测指标、统计方法、判断阈值；
- 代码版本（commit）；
- 各 checkpoint 的 sha256。

冻结 commit 在任何 confirmation 作业提交之前 push。

---

## 11. Stage 19：动态状态利用（B/C/D 的最终模型）

保持静态 anchor b 不变，对 z₂（第一次动态状态）、z₃（第二次）以及两者同时进行干预：

| id | 干预 |
|---|---|
| S0 | 原始状态 |
| S1 | 零状态 |
| S2 | 全局均值：在 stat3 上估计，两个边界合并 |
| S3 | 位置条件均值：按 token 位置 0..511，在 stat3 上估计 |
| S4 | 循环条件均值：按边界，在 stat3 上估计 |
| S5 | 跨样本交换：同一位置，换成 batch 内另一样本的 z（循环置换） |
| S6 | 样本内位置替换：换成同一样本中更早位置的 z（donor 位置 p − k，k ~ U{1..p}；位置 0 保持不变），保持因果性 |
| S7 | 上一轮状态：z₃ → z₂，z₂ → z₁ = 0 |
| S8 | 范数匹配随机：R^r 中的随机方向，逐 token 匹配 ‖z‖ |
| S9 | 同 token donor：来自 stat3、当前 token id 相同的随机位置的状态；无 donor 时用 S4 |
| S10 | static-only：两个边界都置零（与 S1-both 相同，作为单独一行报告） |

**指标**：ΔNLL、KL(p_orig ‖ p_int)、PPL、top-1 一致率、潜变量范数、状态余弦相似度、每轮的功能贡献。

**定义**：
- D_state = NLL_zero(both) − NLL_orig，在同一个训练好的模型内计算。独立训练的 A2 与 A4 之差**不**等同于状态的因果贡献。
- R_shuffle = (NLL_shuffle − NLL_orig) / D_state，只在 D_state 的 CI 下界 > 0.01 nat 时解释。
- Rec_X = (NLL_zero − NLL_X) / D_state，表示均值类替换恢复了多少收益。

跨样本交换、位置替换和 donor 替换都是机制诊断，不是部署方法。自回归评测中不使用未来位置的状态：S6 只用更早位置，S5 与 S9 来自其他独立文本。

**结构**（B/C/D）：
- z 的协方差谱、有效秩（谱熵）、stable rank、通道方差、死维度（方差 < 1e-3 × 均值）；
- gate 的均值/标准差、饱和（< 0.05 或 > 0.95）、熵，以及 gate 与 token surprisal 的相关；
- 不同循环之间、不同语料（confirm3 vs cross3）之间的潜子空间重叠。

不把“实际使用的维度数”当作最小所需维度。

---

## 12. Stage 20：泛化、效率、下游

**主要评测**：confirm3、cross3（C4）的 NLL、PPL、相对 A4 的 relPPL，以及训练和验证曲线。

**下游**（小模型可能接近随机水平）：
- BLiMP（67 个子集，最小对准确率，chance 50%）；
- LAMBADA（OpenAI 版，最后一个词的贪心准确率）；
- PIQA、ARC-Easy、HellaSwag：复用 v2 的 mc2_* 题目，acc_norm。

若某任务的点估计没有以 95% CI 超过 chance（LAMBADA 以 1% 为阈值），该任务标注 INCONCLUSIVE，不作为架构决策依据。

**效率**（同一种 GPU、同一种实现）：
1. 实际训练 token/s；
2. teacher-forced 前向 token/s；
3. 固定 batch（8 × 512）的前向延迟；
4. 训练峰值显存；
5. 推理峰值显存；
6. 参数量；
7. 持久化静态状态大小；
8. 持久化动态状态大小；
9. 总持久状态大小；
10. 每 token FLOPs；
11. KV cache：每层每轮 K、V 各 d 维。looped 模型每轮各有一组 KV，因此 B 与 A4 的 KV 一样多。

标准循环跨轮只需保存 d 维的当前状态；static + dynamic 需要 b 与 z，共 d + r 维。报告中区分：
- dynamic state compression；
- total recurrent state storage；
- actual peak GPU memory；
- training throughput；
- inference throughput。

teacher-forced 前向不等同于自回归解码速度。

---

## 13. 统计规范

- **LM 评测**：以文档为 cluster，token 加权（每文档 NLL 求和 / token 数）。
  - 配对文档 bootstrap，2000 次，每次重采样都重新计算比值。
  - 多种子时，先对每篇文档的 NLL 求种子平均，再 bootstrap，这一部分只反映文档采样随机性。
- **训练随机性**：单独报告：
  - 每个种子的原始值、均值、标准差；
  - 配对种子差（同种子下两配置之差）；
  - 方向一致性（几/3 个种子同向）。
- **“确认”需要同时满足**：
  1. 种子平均模型的文档 bootstrap 95% CI 满足阈值；
  2. 3/3 种子的点估计同向满足方向要求。
- 若只有点估计满足，记为“点估计层面”。不足 3 个种子的结果标注 provisional。不依赖正态近似。
- **下游**：以题目为 cluster bootstrap。
- **选择透明度**：screening 与 Stage 18 的选择全部记录在案。探索中选出的最优值不当作预注册的确认结论。所有探索都只用 dev3。

---

## 14. 预注册决策标准（项目决策阈值，不是领域公认标准）

**记号**：
- L4：独立训练的 A4 的 NLL；L3：独立训练的 A3 的 NLL；
- Lr：联合训练的低秩模型的 NLL；Lp：post-hoc 压缩的 NLL；
- 均为 confirm3、种子平均、最终 checkpoint。

**派生量**：
- relPPL = exp(Lr − L4) − 1
- Joint improvement = Lp − Lr
- Gap3 = Lr − L3
- R_depth = (L3 − Lr) / (L3 − L4)：只在 L3 − L4 的 CI 下界 > 0 时定义，否则标注“不可稳定解释”。这一指标比较的是不同训练架构，与 v1/v2 在同一冻结模型内计算的 R 不同。

**A — Joint training advantage**（r = 64，3 个种子）
- 剩余损失降低 = 1 − (Lr − L4) / (Lp − L4)，其中 Lp 取 P2（post-hoc learned），同时报告相对 P1 的结果。
- 成立：降低 ≥ 30%，且配对差 Lp − Lr 的 CI 下界 > 0，3/3 种子同向。
- 若只有点估计满足，记为“点估计层面”。若 Lr < L4，同时报告绝对改善。

**B — Narrow recurrence feasibility**

| 判定 | 条件（全部满足） |
|---|---|
| Strong Go | r/d ≤ 12.5%（r ≤ 64）；relPPL ≤ 1%；cross3 上同样 ≤ 1%；动态状态确实被使用；3/3 种子满足 |
| Go | r/d ≤ 25%（r ≤ 128）；relPPL ≤ 3%；明显优于 A3（Lr < L3，CI 下界 > 0，3/3 种子）；动态状态确实被使用 |

- “动态状态确实被使用”：D_state 的 CI 下界 > 0 且 D_state ≥ 0.01 nat。
- relPPL 用 CI 上界判定的为“确认”，用点估计判定的为“点估计层面”，分别报告。
- 若同样训练预算下 A4 不优于 A3（L3 − L4 的 CI 包含 0 或为负），先讨论循环计算是否带来有效收益，B 的 Go 判定相应标注。

**C — Adaptive gating advantage**（r = 64）
- 需要同时满足：
  1. L_C(token) < L_B：配对差的 CI 下界 > 0，3/3 种子；
  2. L_C(token) < L_C(const)：CI 下界 > 0，3/3 种子。若 C-const 不在 Stage 18 中，则 2 只能以 screening 的 exploratory 结果说明，C 最多为“部分”。
- 同时报告门控的额外参数与 FLOPs。
- 若 C-const 解释了全部收益（L_C(const) ≤ L_C(token) 或差值不显著），则不宣称输入自适应必要。

**D — Learned subspace necessity**（r = 64）
- 预先冻结的等价界限：relPPL(D64 相对 B64) ∈ [−1%, +1%]。
- 等价：(D64 − B64) 的 90% CI 落在 ±1% 内（TOST）。
- learned 必要：B64 优于 D64，CI 下界 > 1%，3/3 种子。
- 其余情况为“不确定”。普通的不显著差异不当作等价证据。

**E — Input-specific dynamic information**（B64/C64 的 confirm3）
- 输入特异：S1（zero）与 S5（shuffle）都显著损害（CI 下界 > 0），R_shuffle ≥ 0.5，且 S2/S3/S4（均值类）的最大恢复率 Rec_max < 0.5。
- 若 Rec_max ≥ 0.8，判定为“状态主要是控制/进度信号”；介于两者之间为“混合”。
- shuffle 造成的退化只说明模型依赖状态与上下文的匹配，不单独证明 z 编码了特定语义。

**F — Practical efficiency**（只看实测，至少满足一项）
1. 相同质量下真实训练成本更低；
2. 相同质量下真实推理速度更高；
3. 相同质量下实际峰值显存更低；
4. 等 FLOPs 下语言建模质量更好：低秩 4 轮模型优于 A3-FM，CI 下界 > 0，3/3 种子。

只在等 token 条件下超过 A3 不构成效率证据。

**G — 是否值得扩大**：综合 §0 的 RQ 与 A–F，结合以下问题给出建议：
1. 低维状态是否真正有效？
2. 联合训练是否解决了冻结模型的适配问题？
3. 是否有明确的 rank–performance scaling？
4. 是否优于简单减少循环次数？
5. 门控是否有独立贡献？
6. 固定随机接口是否已经足够？
7. 是否存在新的计算–性能 Pareto 优势？
8. 是否具备独立于 LoopLens 的论文贡献？

只给下一阶段建议，不启动 Pilot v4。

---

## 15. 交付物与推送节点

**推送节点**：
1. 审计与本计划；
2. 架构实现与测试；
3. 数据与吞吐量报告；
4. screening 冻结（R1）；
5. Stage 16 结果；
6. 确认方案冻结；
7. 各主要 Stage；
8. 最终报告。

**文件**：
- 计划与报告：`PILOT_V3_PLAN.md`、`PILOT_V3_MODEL_AUDIT.md`、`PILOT_V3_REPORT.md`（中文）。
- 配置：`configs/pilot_v3/`。
- 结果：`results/pilot_v3/{smoke,screen,confirm,analysis}/`，以及 `RUN_LOG.md`、`budget.json`、`jobs.csv`。
- 图与 manifest：`figures/v3/`（PDF + PNG）、`manifests/pilot_v3/`。
- 本地大文件：`cache/pilot_v3/`（→ `/export/home4/zailong/looprank_v3/cache`），不提交。

**图**：
1. 架构图（矢量）；
2. 训练与验证 loss vs token；
3. NLL vs rank；
4. joint vs post-hoc；
5. standard / gated / fixed random；
6. NLL vs 训练 FLOPs；
7. NLL vs 实际 GPU-h；
8. 状态干预；
9. gate 分布与有效秩；
10. 质量–成本 Pareto。

---

## 16. 预算（初始分配，R1 中按实测更新）

| Stage | GPU-h |
|---|---|
| 14 审计（GPU 部分） | 0.5 |
| 15 smoke 与吞吐量 | 0.5 |
| LR 选择（计入 16） | ≈ 0.5 |
| 16 screening（16 个运行） | ≈ 3.0 |
| 17 joint vs post-hoc | ≈ 1.0 |
| 18 扩展与多种子 | ≈ 9.0 |
| 19 状态机制 | 0.5–1.0 |
| 20 泛化与效率 | 0.5–1.0 |
| 预留 | ≥ 2.0 |
| **合计** | **≤ 20** |

若吞吐量低于预期，按以下顺序缩减：
1. P2 运行；
2. P1 运行；
3. Stage 18 的 token 数（500M → 300M）；
4. A3-FM 与 D64 的种子数。

关键基线 A3、A4 的公平性不缩减。

---

## 17. 修订记录（APPEND-ONLY）

- **R0（2026-12-19，计划初稿，无任何 v3 数据）**：本文件。
- **R1（2026-12-19 22:20，screening 冻结）**：
  - **修订时已看到的数据**：
    - CPU 审计 60/60 通过（`results/pilot_v3/audit/pytest_cpu.log`）；GPU 审计全部通过（`gpu_audit.json`）。
    - smoke 吞吐量（`results/pilot_v3/smoke/smoke_analysis.json`，40 步，种子 0，lr 6e-4）。
    - 数据 token 统计：train3 共 1,708,930,819 token、1,442,414 篇文档。
    - **未看到任何 dev3 / confirm3 / cross3 上的模型评测。**
  - **实现调整**：
    1. cuDNN 的 SDPA 后端在 B300 上报错（作业 87600），所有架构统一关闭，改用 Flash。
    2. GPU 上 flash-attention 的 backward 不是逐位确定的。B0 与 A2 的梯度只在重跑噪声范围内一致：相对差 0.0030，同一计算重跑也是 0.0030。CPU fp64 下逐位一致。
  - **compile**：A4、B64、C64 的稳态加速分别为 2.36×、2.33×、2.33×（规则要求 ≥ 1.15×），且输出与 eager 一致（相对 L2 差 0.007，bf16 噪声量级）。因此**所有架构都只编译共享循环体 F_θ**。首个模型的编译耗时约 13 s，单独报告。
  - **吞吐量（B300，compile，65,536 token/步）**：

    | 架构 | token/s | 实测 TFLOPs | 峰值显存 | 每步时间 |
    |---|---|---|---|---|
    | A4 | 715k | 428 | 53.3 GB | fwd 32.3 ms + bwd 59.8 ms + opt 1.9 ms |
    | B64 | 700k | — | — | 每步多 QR retraction 0.38 ms |
    | C64 | 698k | — | — | — |

    A3、A2 按 FLOPs 估计约为 904k、1228k token/s，screening 中会实测。每个模型的 GPU-h（不含评测）：100M 约 0.04，500M 约 0.20，1B 约 0.39。
  - **冻结的 screening（Stage 16）**：
    - 规模：种子 0，100M token（1536 步），lr\* 由 §6 的 LR 规则决定，此修订之后不再更改。
    - P0、P1、P2 共 16 个运行全部执行，预算足够，不按优先级裁剪：
      - P0：A3、A4、B32、B64、B128、C64、D64；
      - P1：A2、B16、B256、C32、C128、C64-const；
      - P2：D1-64、D2-64、C64-scale。
    - A4 额外保存 75M token 处带 optimizer 的 checkpoint，供 Stage 17 的 P5 使用。
  - **LR 选择**：按 §6 原方案，A4 与 B64 × {3e-4, 6e-4, 1e-3, 2e-3}，50M token（768 步），种子 100。
  - **Stage 18 的 token 预算冻结为 1B**：
    - 15,360 步 = 1.007B token，单 epoch 内无重复（train3 每 epoch 26,075 步）。
    - A3-FM 用 19,417 步（1.273B token），按每 token 训练 FLOPs 598.5M / 473.5M = 1.2641 与 A4 等 FLOPs。B64、C64 的 FLOPs 比 A4 多 0.13–0.14%，如实报告。
    - 评测点：50、100、200、300、500、750M token，以及 stable 末端与最终。
    - 种子 0、1、2。
    - §10 规则 1–5 照旧，另加 A2（3 个种子），为深度曲线 A2/A3/A4 提供同规模基线。
  - **Stage 17 的确认规模**：
    - 每个 Stage 18 的 A4 种子都做 P1、P2；P2 训练 1536 步。
    - 每个种子都做 P5：从 75%（11,520 步）处的 stable checkpoint 插入 r64 瓶颈，继续到 15,360 步。
  - **预算估计**：
    - 审计、smoke、LR：0.6；screening 加 Stage 17 探索：1.2；
    - Stage 18：8 个配置 × 3 个种子 × 约 0.4 ≈ 9.5；
    - Stage 17 确认：约 0.6；Stage 19、20：约 0.5；预留 ≥ 3。
    - 合计 ≤ 16 GPU-h。
- **R2（2026-12-19 22:40，LR 选择结果；尚未看到任何 screening 数据）**：
  - **LR 扫描**（dev3，50M token，种子 100）：

    | lr | A4 | B64 | 均值 |
    |---|---|---|---|
    | 3e-4 | 4.3582 | 4.3622 | 4.360 |
    | 6e-4 | 4.1021 | 4.0828 | 4.092 |
    | 1e-3 | 3.9188 | 3.9047 | 3.912 |
    | 2e-3 | **7.4100** | 3.9327 | 5.671 |

    按 §6 规则，**lr\* = 1e-3**：它不在网格边界，也是两个架构各自的最优值，所有架构共用。
  - **A4 在 2e-3 下的失败形式**：50 步内陷入 unigram 平台，loss 约 7.4，梯度范数持续下降。这不是 NaN 发散，§6 的发散判据没有触发。同一 LR 下 B64 正常训练（3.93）。这一稳定性差异作为探索性观察报告（单种子）。
  - **补充失败规则**（对所有架构相同，在 screening 之前写入）：
    - 若某运行在第 300 步时训练 loss ≥ 7.0（平台失败），或按 §6 发散，则用相同配置从头重试一次。GPU kernel 非确定，重试的轨迹可能不同。
    - 再次失败则标记为 FAILED 并报告，不为单个架构改配置，也不删除失败的运行。
- **R3（2026-12-19 23:10，Stage 16 已完成，Stage 18 开始前）**：
  - **修订时已看到的数据**：
    - 16 个 screening 运行在 dev3 上的结果，`results/pilot_v3/analysis/screen.json`；
    - Stage 17 screening 规模的 P1（dev3 NLL 3.7776，KL 0.182）与 P2 的 LR 检查（3e-4 / 1e-3 / 3e-3 → 300 步后 dev3 KL 为 0.1232 / 0.1152 / 0.1138）。
    - **仍未看到 confirm3 或 cross3 上的任何结果。**
  - **Screening 要点**（单种子、100M token，属探索性）：
    - A4（3.5884）比 A3（3.5506）和 A2（3.5630）都差；
    - B16–B256 都优于 A4，relPPL 为 −3.2% 到 −4.7%；
    - C64 比 B64 差 0.55%，D64 比 B64 差 1.19%；
    - D1-64 为 −1.5%（相对 A4），D2-64 为 +7.3%。
  - **由此带来的解释风险**：在本预算下 A4 < A3 不成立，所以 §14 中依赖 A4 < A3 的 R_depth 与 Decision A 可能不可解释。规则不变，按 §13「分母 CI > 0 才可解释」的原定规则处理。
  - **§10 规则的机械应用**（`results/pilot_v3/analysis/selection.json`）：
    - 必选：A4、A3、B64、C64、A3-FM、A2。
    - D64：相对 B64 为 +1.19% ≤ 5%，**纳入**。
    - C64-const：C64 相对 B64 为 +0.55%，不满足 ≤ −0.5%，**不纳入**。
    - best-B：r ≤ 128 中 relPPL(vs A4) ≤ 1% 的最小 r 为 16，**纳入 B16**。由于所有 B 都优于 A4，这条规则退化为"最小的 r"，这一点如实报告。
  - **新增的探索性配置**（不参与 Decision A–G 的判定，只用于解释）：
    1. **B256 × 3 个种子**：补全 rank 曲线 r ∈ {16, 64, 256}。r = 512 且 U = I 时 B 与 A4 精确等价，所以 A4 就是 r = d 的端点。
    2. **A4 与 B64 在 lr 6e-4 下各跑一次（种子 0，1B token）**：A4 在 2e-3 下失败，在 100M token 时又落后，"B 的优势只是因为 A4 在 lr\* 下优化更难"是主要替代解释。这两个运行用来检验该解释。它们不改变 lr\*，也不进入主表。
  - **Stage 17 确认规模**：
    - P2 的 LR 固定为 3e-3（screening LR 检查的最优值）。它位于网格边界，但 1e-3 与 3e-3 的 KL 只差 1.2%，因此不再扩展网格，作为限制如实报告。
    - P1、P2 在每个 A4 种子的最终 checkpoint 上进行；P5 从第 11,520 步（75%）的 checkpoint 加 PCA 初始化的 U 继续训练到第 15,360 步。
  - **执行顺序**：
    - 两条单卡通道，每轮一个种子：通道 1 为 A4 → B64 → C64 → D64；通道 2 为 A3-FM → A3 → A2 → B16 → B256。
    - 依次跑种子 0、1、2。之后是 LR 稳健性作业，以及每个种子的 Stage 17（在对应 A4 完成之后）。
    - 提交时始终满足全账号 ≤ 2 张 GPU（running + pending）。
  - **预算更新**：
    - 已用约 1.2 GPU-h；
    - Stage 18 约 11.2（3 × 3.46 + 0.82）；
    - Stage 17 确认约 0.6；Stage 19、20 约 1.0；
    - 合计约 14 GPU-h，预留约 6。
    - Stage 18 超出最初建议的 7.0 GPU-h 分配。差额来自 R1 加入的 A2、A3-FM、D64、B16 以及本次的探索性配置，由预留和其他 stage 的结余覆盖，总预算 20 GPU-h 不变。
  - **确认冻结**：Stage 18 与 Stage 17 全部完成后，先写入 `configs/pilot_v3/confirm.json`（包含每个 checkpoint 的 sha256），提交并推送，然后才运行任何 confirm3 或 cross3 评测。
- **R4（2026-12-20 05:30，Stage 18 与 Stage 17 全部完成，确认冻结之前）**：
  - **修订时已看到的数据**：Stage 18 全部 29 个运行与 Stage 17（3 个种子）在 **dev3** 上的结果（`results/pilot_v3/RUN_LOG.md`）。**仍未看到 confirm3 或 cross3 上的任何结果。**
  - **dev3 上已观察到、在确认前如实披露的现象**（selection 集，探索性）：
    - 三种子平均的排序：B256（3.044）≈ A3-FM（3.046）< C64（3.054）≈ B64（3.054）< D64（3.057）< A4（3.059）< B16（3.067）< A3（3.072）< A2（3.092）。
    - B64 相对 A4 的优势从 100M token 的 −4.5% 缩小到 1B token 的约 −0.5%；A4 在 1B 时已优于 A3（screening 中相反）。
    - 等 FLOPs 的 A3-FM 在 dev3 上优于 A4、B64、C64、D64，与 B256 相差约 0.002 nat（B256 略好，未检验）。
    - P2（learned post-hoc）3.243–3.250，P1 3.362–3.391，远差于联合训练的 B64。
  - **决策规则不变**（§13–§14，R0）。以下是在看到确认数据之前固定的**解释细节**，与 `scripts/v3_analyze_confirm.py` 一致：
    1. Decision A：“确认”= 剩余损失降低的 bootstrap CI 下界 ≥ 30%，且 Lp − Lr 的 CI 下界 > 0，且 3/3 种子的逐种子降低 ≥ 30%；“点估计层面”= 点估计降低 ≥ 30% + Lp − Lr 的 CI 下界 > 0 + 3/3 种子。Lr < L4 时降低 > 100%，同时报告 L4 − Lr 绝对值。
    2. Decision B：“明显优于 A3”= Lr − L3 的 95% CI 上界 < 0 且 3/3 种子 Lr < L3。“动态状态确实被使用”按 §14，取 confirm3 上 Stage 19 的 D_state，要求 3 个种子都满足。
    3. R_depth 与 Gap3 按 §14 定义计算；L3 − L4 的 CI 下界 ≤ 0 时 R_depth 标注“不可稳定解释”。
    4. dev3 上的表格与配对比较也会输出（`analysis/confirm.json` 的 `dev3|…` 键），只作为探索性结果，不参与任何判定。
    5. `v3_analyze_confirm.py --test` 用 dev3 与 screening 的 Stage 19 输出检查代码路径，结果写到 `analysis/test_dev3_*.json`，不用于任何判定。
  - **确认阶段的执行清单**（写入 `configs/pilot_v3/confirm.json`）：
    - `v3_confirm_eval.py`：所有冻结模型在 confirm3、cross3 上的最终 checkpoint 评测，先校验 sha256。另对 P1-r64-s0、P2-r64-s0、B64-s0 重算 dev3，检查与训练时评测一致（只作复现检查）。
    - `v3_interventions.py --set confirm3 --cross cross3 --stage confirm`：B16、B64、B256、C64、D64 × 3 个种子；统计量（均值、donor bank）来自 stat3。Decision E 只用 B64、C64（§14），其余为探索性。
    - `v3_downstream.py --stage confirm`：A4、A3、A3-FM、A2、B16、B64、B256、C64、D64 × 3 个种子。
  - **预算**：已用 12.84 GPU-h；确认阶段估计约 1.5 GPU-h；剩余预留约 5.6 GPU-h，不再新增训练。
