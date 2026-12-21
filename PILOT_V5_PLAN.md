# LoopRank Pilot v5 计划：Architecture Validation and Mechanistic Analysis

暂定论文标题：*Do All Hidden Channels Need to Recur? Partial Recurrence in Looped Transformers*

分支 `cc/pilot-v5`，基于 `cc/pilot-v4` 的最终提交 `bd28b39`。本文件在任何 v5 训练结果出现之前写成并推送；之后的修改只以 append-only 的修订（§R）记录，每条修订写明当时已经看到哪些结果。

---

## 0. 资源与工程约束（与 v4 相同的保护逻辑）

- **全账号同时最多两张 GPU**（本项目、其他项目、interactive allocation、pending 作业都计入）。`scripts/slurm/submit_v5.sh` = `submit.sh --pilot v5`：在同一把 flock 下检查 `squeue`/`scontrol` 中本账号所有 running + pending 作业的 GPU 数，加上新请求不得超过 2；`normal` QOS 没有 GPU 上限（v4 审计），所以以提交器为准。`--wait-slot` 等待时释放锁。不取消、修改或抢占任何其他作业。
- **预算**：Pilot v5 新增 25 GPU-h，从 2026-12-21 12:00 起累计所有 `l5-*` 作业（含失败、取消、编译、调试、重试）；提交器以“已消耗 + 运行/排队作业剩余时限 + 新作业时限”预估，超过 25 即拒绝。**本计划另设自用上限：任何提交使预估总量 > 24.5 GPU-h 时不提交**（保留最终评测与机制分析所需）。
- **磁盘**：新增 ≤ 40 GB，全部在 `/export/home4/zailong/looprank_v5/{raw,cache}`（符号链接 `cache/pilot_v5`、`data/raw/{fineweb_edu_v5,c4_v5}`）。只读复用 `/export/home4/zailong/looprank_v3`、`looprank_v4`，不修改、不删除。100M 运行只保存最终的仅模型 checkpoint；1B/3B 运行不保存 optimizer state（除非发散诊断需要）。
- **所有计算通过 sbatch + srun**（训练、评测、数据处理、单元测试、probe、干预、统计、绘图、benchmark）；CPU 作业只申请 CPU。登录节点只做 git、编辑、日志与文件检查、Slurm 管理和数据下载（计算节点无外网）。
- GitHub：只在 `cc/pilot-v5` 上工作，不合并 main，不 force push，不删除旧分支，不修改 LoopLens 或其他项目；不提交权重、optimizer state、原始数据、大型激活或凭据（大文件只提交 manifest、sha256、大小与生成命令）。
- 不启动 100M 及以上参数的模型训练，不启动 Pilot v6。

## 1. v4 审计结论（详见 `PILOT_V5_MODEL_AUDIT.md`）

逐项核对代码（`src/looprank/pretrain/{model,train,data,flops,stats4,analysis4}.py`、`scripts/v4_*`、`scripts/slurm/*`）：

| 项目 | 实际实现 |
|---|---|
| backbone 初始化 | CPU generator（种子 = 训练种子），固定创建顺序，与架构无关：同一种子下所有架构的初始 backbone 逐位相同；Linear N(0, 0.02)，o/down 为 0.02/√(2·6)；RMSNorm 权重 1；接口参数用独立 generator（种子 + 1,000,003） |
| loop boundary norm | `Stack` = 6 个 pre-norm block 后接一个共享 RMSNorm；每次 F 的输出都经过它（包括送入 LM head 的最后一轮） |
| 第一轮与最后一轮 | b = F(e) 完整；最后一轮 F(x₂) 完整，送入 tied head；只有两个中间边界（loop 3、loop 4 的输入）受限 |
| S256 动态通道 | `split='last'`：坐标 256–511 在边界更新，0–255 保持；x' = concat(x[:256], y[256:])；静态通道在两个边界都等于 b 的对应坐标 |
| 参数共享 | 4 次调用同一个 `Stack`（同一组参数）；embedding 与 head 绑定 |
| tokenizer | Llama-2 32K（`data/raw/tok_llama2_32k/tokenizer.json`，sha256 bcd04f0e…，v3 起未变） |
| optimizer | AdamW(0.9, 0.95)，eps 1e-8，fused；backbone 2D 参数 wd 0.1，1D 参数 wd 0，接口参数单独一组 wd 0；clip 1.0 |
| LR schedule | WSD：100 步线性 warmup，lr 1e-3 恒定，最后 20% 线性衰减到 0 |
| batch | 128 × 512 = 65,536 token / 步 |
| 训练 token | 100M = 1,536 步；1B = 15,360 步（1.007B）；3B = 45,776 步（2,999,975,936）；A3-FM（等 S256/A4 FLOPs）1B 19,417 步、3B 57,867 步；A3-FM-B256 58,172 步 |
| 数据切分 | train3（v3，tag 3 窗口顺序）用于 100M/1B；train4 = train3 ++ train4_ext（tag 4）用于 3B；文档级评测集（dev3/4、confirm3/4、stat3/4、cross3/4），13-gram ≥ 50% 的文档删除 |
| checkpoint 选择 | 总是最终 checkpoint（无早停、无按评测集挑选） |
| FLOPs | 每 token 前向 = T·L·(2(4d² + 3df) + 2·2·d·(n+1)/2) + 2Vd；训练 = 3 × 前向（+ QR 摊销，仅 B/D 类）；逐元素运算不计。A4 = S256 训练 598,548,480；A3 473,487,360 |

v4 已有结果（确认集 confirm4，3B，种子 3–5）：B256 vs A4 −0.995%，S256 vs A4 −0.975%，B256 vs A3-FM-B256 −0.686%，S256 vs A3-FM-B256 −0.666%（S256 少 0.53% FLOPs），S256 vs B256 +0.020%（±0.5% 等价）。限制见题述（只有 35.7M、单一 LR、没有与已有 input injection 比较、只有固定分工、机制只有探索性证据、没有严格匹配 S256 的 A3）。

## 2. 统一定义与假设

e = Emb(tokens)；b = F(e)；在两个中间边界 t = 1, 2：y_t = F(x_t)，x₁ = b。

- 标准循环 A4：x_{t+1} = y_t。
- S256：x_{t+1} = (1 − M) ⊙ x_t + M ⊙ y_t，M 固定、256 个 1；因静态通道从不改变，等价于 x_{t+1} = (1 − M) ⊙ b + M ⊙ y_t（v4 测试 SG/SH；v5 测试 `test_O100_is_S256`、`test_S256_is_bimodal_eps0_*`）。
- **数学恒等式（不是实验发现）**：S256 是 R3（a ⊙ y + c ⊙ b）在 a = M、c = 1 − M 处的一个点，也是 anchor/residual 软混合在 g = M 处的点（sigmoid 门只能逼近，不能精确达到）。所以 R3 与可学习通道门 H4 的函数类严格包含 S256；实验比较的是“固定二值约束 + 零参数”与“从 A4 初始化（a = 1, c = 0 或 g = 0.5）出发、由优化器自行寻找”的差别。S256 不在 history-state 注入（R7，B_j 跨边界共享）的函数类中。

假设与对应实验：

| 假设 | 内容 | 主要检验 |
|---|---|---|
| H1 Initial information preservation | 只要持续引入 b，就有类似收益 | Stage 27（R1–R7，尤其 R3、R2）；Decision A |
| H2 Update attenuation | 收益来自减小每轮更新幅度 | Stage 28 residual 网格、能量匹配 H7；Decision B |
| H3 Hard channel specialization | 固定二值掩码迫使通道分工 | Stage 28 双峰插值 H6、学到的门 H4；Stage 32 probe/donor；Decision B、E |
| H4 Stable recurrent subspace | 收益来自跨轮更新方向一致（同一组动态通道） | Stage 29 overlap、随机掩码；Decision C |
| H5 Optimization regularization | 主要改善优化/正则，不一定增加容量 | 训练曲线（stable vs decay）、随机掩码、LR 扫描；Decision D |
| H6 Hyperparameter interaction | v4 收益来自 LR 敏感性差异 | Stage 30；Decision D |

## 3. Stage 27：已有 Input Injection 基线（`scripts/v5_make_runs.py`，kind `R`）

所有方法只在两个中间边界作用；第一轮与最终输出轮完整；注入参数在两个边界之间共享（与 arXiv 2609.36636 “shared across recurrent iterations” 一致）；**与原文的差别（formula-level adaptation，不称为复现）**：原文的注入作用于每次执行共享栈之前，初始状态 h₀ 是 prelude 输出 P(e(x))；我们的初始状态是第一轮完整输出 b（R6 用 e），且只作用于两个受限边界；原文用 Muon 训练隐藏矩阵，我们沿用 v4 的 AdamW。

| 名称 | 公式 | 额外参数 | 初始化 |
|---|---|---|---|
| A4 | x' = y | 0 | — |
| S256 | x' = (1 − M) ⊙ b + M ⊙ y | 0 | — |
| R1-α | x' = y + α b，α ∈ {0.1, 0.25, 0.5, 1.0} 固定 | 0 | — |
| R2 | x' = y + α b，α 可学习标量 | 1 | α = 0 |
| R3 | x' = a ⊙ y + c ⊙ b（原文 Eq. 2 channel-wise） | 2d = 1,024 | a = 1, c = 0 |
| R4 | x' = (1 + δa) ⊙ y + c ⊙ b | 2d | δa = c = 0 |
| R5 | x' = W_y y + W_b b（= concat 后线性投影） | 2d² = 524,288 | W_y = I, W_b = 0 |
| R6r / R6n | x' = y + α e（原始 embedding）/ x' = y + α e/rms(e)（单位 RMS，无可学习权重） | 1 | α = 0 |
| R6c | x' = a ⊙ y + c ⊙ e/rms(e) | 2d | a = 1, c = 0 |
| R7s2 / R7c2 / R7c1 | x' = y + Σ_{j ≤ m} B_j ⊙ (h_{ℓ−j} − y)（原文 Eq. 3；h₁ = b, h₂ = y₁；m = min(w, 已完成的先前输出数)）：标量 w = 2 / 通道 w = 2 / 通道 w = 1 | w / w·d | B = 0 |

- **R3 ≡ R4**：a = 1 + δa，对 a 与 δa 的梯度相同；接口参数组 weight decay = 0（与 v3/v4 的 U 相同），AdamW 对参数平移等变 ⇒ 两者的训练轨迹在精确算术下相同（`test_R3_and_R4_follow_the_same_AdamW_trajectory_with_weight_decay_zero`：6 步 fp64 后 |a − (1 + δa)| < 1e-12，backbone 参数相同；wd > 0 时不同）。**因此 R4 不单独训练**，不把它包装成独立基线。两者只在“接口参数也做 weight decay”时不同（R3 衰减向 a = 0、R4 衰减向 a = 1）；所有 v5 接口参数统一 wd = 0，并在报告中说明。
- R5 存储为 W_y = I + ΔW（ΔW = 0 初始化）：同一函数类，wd = 0 时与直接参数化的 AdamW 轨迹相同；这样单位矩阵部分在 TF32 下精确，初始时与 A4 逐位相同。R5 的边界额外前向 FLOPs = 2 个边界 × 4d² = 2,097,152 / token（+1.05% 前向）。
- R6 用来区分“第一轮上下文表示 b”与“初始 token embedding e”；e 的尺度（训练后约 0.02·√d 量级）与 b（RMSNorm 输出）差别很大，所以同时保留原始 e 与单位 RMS 的 e/rms(e)；二者都不是 R2 的同一方法，报告中分开列出。
- R7 实现原文 Eq. 3 的窗口形式（只含已完成的循环输出，不含 h₀ = e）；不实现时间步条件（Loop Gating / Branch Gating / AdaLN；需要改动 backbone 的归一化或分支，属于次要实验，本轮 Not Run）。
- 训练：100M screening（种子 0）共 14 个运行：上表除 A4、S256、R4 外的 13 个 + **S256-v5（用 v5 代码重训 S256，作为代码复现与同函数重跑噪声参照）**。A4、A3、A2、S256、B256 等复用 v3/v4 的 100M 运行（同协议、同种子、同数据顺序）。

## 4. Stage 28：Hard vs Soft（kind `H`）

Anchor：x' = (1 − g) ⊙ b + g ⊙ y；Residual：x' = (1 − g) ⊙ x + g ⊙ y。两种形式分别实现（第一个边界 x = b 时相同，第二个边界起不同，`test_soft_mixing_formulas_and_anchor_vs_residual`）。固定二值 g = M 时二者都等于 S256。

| 名称 | g | 形式 |
|---|---|---|
| H0 | S256（复用 + S256-v5） | — |
| HA-g / HR-g（H1、H2） | 固定标量 g ∈ {0.25, 0.5, 0.75, 0.9}（g = 0.5 即 H1 uniform soft） | anchor / residual |
| HA-ls / HR-ls（H3） | g = σ(α)，α 初始化使 g = 0.5 | anchor / residual |
| HA-ls95（H3 稳健性） | g = σ(α)，初始 g = 0.95（接近完整更新） | anchor |
| HA-lc / HR-lc（H4） | g = σ(a)，a ∈ R^d，初始 0（g = 0.5） | anchor / residual |
| HA-rp / HR-rp（H5） | 固定连续随机 g：通道随机配对 (u, 1 − u)，u ~ U(0, 1)，均值严格 0.5 | anchor / residual |
| HA-bmε / HR-bmε（H6） | 与 S256 相同分组：静态半 g = ε，动态半 g = 1 − ε；ε ∈ {0.05, 0.1, 0.25}（ε = 0 即 S256，ε = 0.5 即 uniform 0.5） | anchor / residual |
| HE-tok / HE-tokd / HE-cal / HE-sqrt（H7） | x' = x + α (y − x)；α = ‖M ⊙ δ‖ / (‖δ‖ + 1e-6) 逐 token（梯度经过 α / α 截断梯度）；α 为校准常数（每个边界一个）；α = √0.5 | residual |

- H4 记录：g 的均值、方差、直方图、< 0.1 与 > 0.9 的比例、平均二元熵（bits），以及 1B 时多个种子的分布稳定性（若 H4 进入 1B 多种子）。
- H7 校准（HE-cal）：在 stat5 上用同规模的 S256 checkpoint（100M：v4 screen S256-s0；1B：v4 s23 S256-s0）测量每个边界的 E[‖M δ‖ / ‖δ‖]（δ = y − x，x 为 S256 自身的状态），作为固定 α；校准只用开发数据，在 GPU 审计作业中完成并写入 `results/pilot_v5/audit/he_calibration.json`。
- **逐 token 能量匹配的梯度**：HE-tok 让 α 参与反向传播（α 是 δ 的函数，梯度同时经过 α 与 δ）；HE-tokd 截断 α 的梯度（α 视为常数）；两者前向相同、梯度不同（`test_energy_matched_update`）。
- 注意：平均更新系数相同（g = 0.5）不等于更新能量相同；对随机方向的 δ，‖M δ‖/‖δ‖ ≈ √0.5，因此 HE-sqrt 是各向同性近似。
- 训练：100M screening（种子 0）共 25 个运行（8 + 3 + 2 + 2 + 6 + 4）。

## 5. Stage 29：Channel Overlap（kind `O`）

M₁ = S256 掩码（坐标 256–511）；M₂ = 坐标窗口 [256 − k, 512 − k)，k = 256(1 − ρ)，|M₁ ∩ M₂| = 256ρ。ρ = 1 即 S256（O100），ρ = 0 时 M₂ = M₁ 的补集。

- 主实验 **carry-over**：x_{t+1} = (1 − M_t) ⊙ x_t + M_t ⊙ y_t；次要 **anchor-reset**：x_{t+1} = (1 − M_t) ⊙ b + M_t ⊙ y_t（ρ = 1 时相同，ρ < 1 时不同，`test_overlap_carry_and_anchor_formulas_differ_below_one`）。
- 通道计数（`test_overlap_masks_and_channel_counts`）：从未更新 = 256ρ；两次都更新 = 256ρ；只更新一次 = 512(1 − ρ)。改变 ρ 同时改变这三个量与每通道更新次数的分布，本实验不能把 overlap 效应归因于其中任何单一机制，报告中按此限制解释。
- 随机掩码对照（ρ = 1，区分“稳定通道身份”与普通随机正则）：
  - RM-step：每个训练步重新抽样一个 256 子集，两个边界相同；
  - RM-indep：每步两个边界各自独立抽样（期望 ρ = 0.5）；
  - RM-cyc4：4 个固定随机子集按步循环；
  - 固定随机坐标子集：复用 v4 的 S256-first / S256-interleave（100M，种子 0）。
  - **预先定义的评测规则**：随机掩码模型用 4 个固定的、以 mask_seed 播种的评测掩码（RM-cyc4 即其 4 个训练掩码）分别评测，主指标为 4 个掩码的逐文档 NLL 平均（不是概率集成）；同时报告每个掩码的 NLL。训练时掩码由 (mask_seed, step) 决定，可复现、可续训。
- 训练矩阵：100M（种子 0）：O75、O50、O25、O0、O50a、O0a、RM-step、RM-indep、RM-cyc4（9 个）；1B：O50、O0 × 种子 0–2（O100 = 复用 v4 的 S256 1B 种子 0–2，严格同协议）。O75/O25 的 1B 运行与 3B 的 overlap 对照只在预算允许时执行（§9、§13）。
- 输出：overlap vs NLL / relative PPL / 表示漂移 / token 身份恢复 / 梯度对齐（Stage 32）。单种子的 100M 曲线不用于宣称严格单调。

## 6. 数据（job `l5-prep`，`scripts/v5_prep_data.py`，`manifests/pilot_v5/data_manifest.json`）

- **train5 = train4**（train3.u16 ++ train4_ext.u16，sha256 与 v3/v4 manifest 一致才继续）。100M/1B 用 train3 + 窗口顺序 tag 3（与复用的 v3/v4 运行严格配对），3B 用 train4 + tag 4（与 v4 Stage 24 严格配对）。
- 新的评测文档全部来自之前任何 pilot 都未使用的分片：FineWeb-Edu sample/10BT `005_00000.parquet`（sha256 = HF LFS oid e08d7992…）与 C4 en validation `00002-of-00008`（4bf6b248…）。
- 005 中的每篇文档与 000–004 所有文档（v3/v4 的全部训练与评测文档）做精确去重；有任何副本的文档不进入评测集；文档级随机切分（种子 2026122105）：**dev5** 1.0M、**confirm5** 2.0M、**stat5** 2.0M（干预 donor、能量校准、梯度诊断）、**probe5** 3.0M（probe-train/dev/test 按文档 60/20/20）有效 token；其余合格文档组成 **sense5** 池（≤ 200M token，只用于 Stage 32 的上下文词义任务）。
- **cross5**：C4 validation 分片 2，1.0M token（≥ 300k 要求），与 C4 分片 0/1 及所有 FineWeb 文档精确去重。
- dev5/confirm5/stat5/probe5/cross5 对整个 train5 流做 13-gram 审计（≥ 50% 删除），并报告与 dev3/confirm3/stat3/cross3/dev4/confirm4/stat4/cross4 之间的 13-gram 重叠。
- **用途**：dev5 是唯一的选择/开发集；confirm5 与 cross5 在确认冻结（§11.3）之前不被任何作业读取；confirm4 只作历史复核，不称为新的确认集。

## 7. 正确性测试

- CPU（`tests/test_v5.py` + v4/v3 回归，`scripts/v5_pytest.py`，Slurm CPU 作业）：初始点逐位等于 A4（R 全部变体、前向与 backbone 梯度）；S256 恒等式（R3、H 双峰 ε = 0、O100 carry/anchor）；每种公式与独立展开实现一致；anchor ≠ residual、carry ≠ anchor（ρ < 1）；overlap 计数；随机掩码可复现、评测掩码固定；R3 ≡ R4（wd = 0）；接口参数进入 wd = 0 组、掩码/门不进入 state_dict；参数与 FLOPs 计数；因果性与 batch 独立；trace/bhook/state_dict 往返；v4 kinds 不受新字段影响。
- GPU（`scripts/v5_gpu_audit.py`，单卡）：bf16 下各新 kind 的初始点与 A4、S256 恒等式；compile ≡ eager；**v5 代码在 dev4/dev3 上逐位重现复用的 v3/v4 checkpoint（100M、1B、3B 各取代表）已记录的 NLL**；随机掩码训练步的设备与确定性；HE-cal 校准；每个新 kind 的吞吐（10 步）。

## 8. Stage 30：学习率稳健性

η = 1e-3（v3 由 A4 与 B64 的共同扫描选出；v3 记录：A4 在 2e-3、50M token 时陷入 unigram 平台）。

1. **短训练稳定性**（100M，种子 0）：A4、S256、R3、A3 × {1.5e-3, 2.5e-3}（1e-3 已有；0.5e-3 不存在稳定性风险）。8 个运行。
2. **有效比较（1B，15,360 步，种子 0，train3/tag 3）**：A4、S256、R3、A3 × {0.5e-3, 1.5e-3}，8 个运行；1.0e-3 用 3 个种子（复用 + Stage 27 的 R3）。若某架构在步骤 1 的 1.5e-3 下发散（loss 非有限、平台规则或 2 nat 回升规则），其 1B 的 1.5e-3 运行改为 1.25e-3（预先规定）。
3. 相同：token 流、训练长度、初始化、warmup（100 步）、batch、衰减比例、优化器、clip；接口参数 wd = 0（所有 v5 kind 一致）。
4. 最强 soft mixing 基线若不属于 R3 家族，其 {0.5, 1.5}e-3 两个 1B 运行列为 P2（预算允许才做）。
5. 报告：共同 LR 表现、各架构最佳 LR、LR 敏感性（最好与最差的差）、最差情况、方法 × LR 交互、发散与优化失败。只用 dev5 选择各方法的 LR；confirm5 上的结果不能改变 LR。

## 9. Stage 31：3B 长训练确认（35.7M 模型，train4/tag 4，种子 3–5，45,776 步）

- **复用**（逐项核对：初始化与种子、数据与顺序、LR、schedule、实现）：v4 Stage 24 的 A4、S256、B256、A3-FM-B256（种子 3–5，lr 1e-3）。复用 checkpoint 在 confirm5/cross5 上是“新评测文档上的复核”，不是新的训练重复，报告中分开写。
- **P0**：最强已有 input injection 基线（默认 R3；§11.1 规则），种子 3–5，lr 1e-3（除非 §11.1 的 LR 规则触发）。保存 10%/33%/50%（300M、1000M、1500M token）的仅模型 checkpoint 与 stable 末端，用于机制的时间进程。
- **P1a**：**A3-FM-S**：3 轮模型，训练 FLOPs 严格匹配 S256：57,867 步（3,792,371,712 token；与 S256 的训练 FLOPs 相差 −0.0005%），种子 3–5。A3-FM-B256 保留为历史参考。
- **P1b（条件）**：只有在提交时预估总消耗 ≤ 24.5 GPU-h 才执行；优先级：(i) 若 §11.1 的 A4-LR 规则触发，A4@最佳 LR × 3；否则 (ii) O0 或 O50 中 1B 种子平均 dev5 与 S256 差距绝对值更大者 × 3（机制区分能力最大），在任何 3B 结果之前确定。
- 评测点与 v4 Stage 24 相同（100/250/500/750/1000/1500/2000/2500M、stable 末端、最终；A3-FM-S 另加 3000/3500M），训练期间评测 dev5、dev4、dev3。
- 等 token、等训练 FLOPs、等实测训练时间、推理 FLOPs、推理延迟分别报告；“同等训练预算下的质量优势”与“实际硬件加速”分开。

## 10. Stage 32：Lexical–Contextual Specialization（机制）

模型：3B 最终 checkpoint（种子 3–5）的 A4、S256、B256、R3（P0）；overlap 系列在 1B（种子 0–2）：S256（O100）、O50、O0、A4；100M 的 O75/O25（单种子，只看趋势）；若 P1b 执行则加入其 3B 模型。时间进程：R3 的 10/33/50/80/100%，A4/S256/B256 的 33/80/100%。

### 10.1 Probe（probe5，按文档 60/20/20）
位置：b（第一轮输出）、y₁ / x₁（第二轮输出，切分前 / 后）、y₂ / x₂（第三轮输出，切分前 / 后）、h₄（最终输出）。特征组：Full hidden（512）、Static（256）、Dynamic（256）、A4 的固定随机等维划分（两个 256）、A4 的初始 embedding e。**主比较只在等维特征之间进行**（256 vs 256）；Full（512）只作参考，另报告其 256 维 PCA 投影的结果。
任务：P1 当前 token（top-1000 频率 token；每类最多 200 个训练样本，类别均衡；macro 与 micro accuracy）；P2 前一个 token（同上）；P3 下一个 token（top-1000 目标，同上）；P4 当前 token 频率桶（5 个对数频率桶，均衡）；P5 位置桶（8 个桶，均衡）；P6 上下文相关的词汇属性（§10.2）。
线性 probe：多项 logistic 回归，全批量训练（L-BFGS 或 Adam，固定 epoch 数与相同参数预算），L2 正则从 {1e-4, 1e-3, 1e-2, 1e-1} 中按 probe-dev 选择，所有特征组同一规则；在 probe-test 上报告，按文档 bootstrap 给出 CI。

### 10.2 上下文相关词义任务（P6）
本地没有 WiC 等标注数据（计算节点无外网），使用**可审计的规则**在 sense5 自然语料中构造：一组单 token 的多义词（候选如 bank、bat、crane、mouse、seal、bass、plant、cell、spring、trunk、mole、palm、pitch、organ、match、current 等，只保留在词表中为单个 token、且两个义项都有足够样本者），义项标签由**目标 token 之前 64 个 token 中**的义项关键词集合决定（只看前缀，无未来信息；两种义项关键词同时出现或都不出现的样本丢弃）。
- 当前 token ID 相同（逐词项建任务）；位置桶与前缀长度在两类之间均衡；
- **关键词不相交切分**（template-disjoint 的自然语料版本）：probe 在一半关键词标注的样本上训练，在另一半关键词标注的样本上测试，排除“探测到某个关键词出现”的捷径；
- **词项不相交切分**（额外泛化）：统一的二值属性“有生命/自然义 vs 人造物/抽象义”，在一部分词上训练，在另一部分词上测试；
- 基础能力检查：完整最终表示（h₄）的 probe 在关键词不相交测试上必须比随机高至少 10 个百分点，否则 P6 判为 INCONCLUSIVE；
- 词项与关键词列表在看到任何 probe 结果之前冻结（写入 `configs/pilot_v5/sense_lexicon.json` 并推送），不根据结果增删。

### 10.3 Donor 干预（2 × 2）
因子 A：donor 与接收位置的当前 token 是否相同；因子 B：上下文是否相似。D1 同 token + 相似上下文；D2 同 token + 不同上下文；D3 不同 token + 相似上下文；D4 不同 token + 不同上下文。
- 上下文相似度只用**接收位置之前**的文本：前 32 个 token 的 TF-IDF 词袋余弦（不含目标 token），与被干预的表示无关；“相似” = 候选中余弦最高的 10%，“不同” = 最低的 50%。
- 匹配：位置桶、序列长度、token 频率桶（不同 token 的 donor 取同频率桶）；对被替换的通道组做范数匹配（donor 子向量缩放到接收者的范数），并记录原始扰动范数 ‖x_donor − x‖ 与状态范数变化。
- 对照：A4 的固定随机等维划分；同一干预作用于动态通道。
- 主要模型：S256、A4、O0 或 O50、R3（以及 B256）。
- 回归：ΔNLL ~ 同 token + 相似上下文 + 同 token × 相似上下文 + log 扰动范数（+ 位置桶固定效应），检验同 token 在控制几何距离之后是否仍有解释力；另做按扰动距离分桶的比较。
- 干预 NLL 在 confirm5 窗口上评测（确认冻结之后），donor 与上下文统计来自 stat5。

### 10.4 双重分离
Lexical gap = Static 的词汇任务表现 − Dynamic 的词汇任务表现（P1、P2）；Context gap = Dynamic 的上下文任务表现 − Static 的上下文任务表现（P3、P6）；两个 gap 都与 A4 随机等维划分的对应 gap 比较。只有两个方向分别有可靠证据时才使用 double dissociation 的表述。动态通道 donor 恢复率为负不能直接推出“动态通道不含 token 身份”。

### 10.5 机制与性能
overlap 系列上：词汇特化、上下文特化、静态 / 动态同 token donor 恢复、验证 NLL；相关只作线索，不作因果中介。时间进程：特化与性能优势各自出现的时间。

## 11. 预注册选择规则与研究决策

### 11.1 选择规则（只用 dev5；100M 只用种子 0 的最终 checkpoint）
1. **进入 1B（种子 0）**：标量家族中最好的一个（R1 四个、R2、R6r、R6n 中 dev5 NLL 最低者）；R5；历史注入家族中最好的一个（R7s2/R7c2/R7c1）；若 R6c 在 100M 比 R3 好 > 0.3% 则加入。**R3 无论 100M 排名如何都进入 1B 种子 0–2。**
2. **最强已有 input injection 基线（3B P0）**：默认 R3；若另一个 R 变体在 1B 种子 0 上比 R3 种子 0 好 > 0.2%（dev5 relPPL），该变体追加种子 1–2（条件运行），P0 取三种子 dev5 平均更好者。
3. **Soft 进入 1B（种子 0）**：25 个 H 运行中 dev5 最好者；另加 HA-lc（若不是最好者）与 H7 中最好者（若不是最好者）。若最好的 soft 在 1B 种子 0 上相对 S256-s0 的 dev5 relPPL ≤ +0.3%（有竞争力），追加种子 1–2（条件运行）。
4. **Overlap**：O50、O0 固定进入 1B 种子 0–2；P1b 的 overlap 变体见 §9。
5. **LR 规则**：A4、S256、R3 各自的最佳 LR = 1B 种子 0 的 dev5 NLL 最低的 LR（1.0e-3 用种子 0 的值配对比较）。若 R3 的最佳 LR ≠ 1e-3 且比 1e-3 好 ≥ 0.3%，R3 的 3B 运行使用其最佳 LR（最强基线原则，对 S256 不利）。若 A4 的最佳 LR ≠ 1e-3 且比 1e-3 好 ≥ 0.3%，P1b 改为 A4@最佳 LR × 3。S256 的 3B 运行不重训（复用 v4，lr 1e-3），该不对称对 S256 不利，并在报告中说明。
6. 预算优先级：P0 > P1a > 条件追加种子（规则 2、3）> P1b > soft 的 LR 扫描（§8.4）> O75/O25 的 1B。任何一项因预算不能执行，记为 Not Run 并写明原因。

### 11.2 决策（阈值是本项目的判断标准，不代表领域公认要求）
统计单位见 §12。“三种子同向”指三个配对种子差的符号一致；“跨语料复现”指 cross5 上同方向且 95% CI 不跨 0。

- **Decision A（已有注入能否解释）**，3B，S256 vs P0 基线（confirm5 主、cross5 复现）：
  - *Strong evidence*（S256 更好）：relPPL ≤ −0.3%，95% CI 上界 < 0，三种子同向，cross5 复现；
  - *Equivalent*：TOST 90% CI 在 ±0.3% 内且三个种子点估计都在 ±0.3% 内（主界限）；另报告 ±0.5%；
  - *Existing method sufficient*：基线等价或更好（等价，或 relPPL ≥ +0.3% 且 CI 下界 > 0）；
  - 否则 *Inconclusive*。等价时只能主张“零参数简化”，不能主张独立性能优势；同时报告参数量与实测实现成本。
- **Decision B（Hard vs Soft）**，1B，S256 vs {最好的 soft、HA-lc、最好的 H7}（confirm5；Holm 校正 3 个比较）：每个比较按 A 的阈值判定（种子数按实际）；若只有平均系数对照被超过、能量匹配后差异消失，则不能把收益归因于二值分工；若面对最强 soft 对照仍稳定更好，支持结构化硬分工。100M 的全部 H 结果（含 ε 插值曲线）为 Exploratory。
- **Decision C（稳定通道分配）**，1B，O100 vs O50、O100 vs O0（三种子，confirm5，Holm 2 个比较，cross5 复现）：端点效果、趋势、种子一致性；若 O100 更好但曲线不单调，只能主张“固定集合有益”。anchor-reset 与 carry-over 分开分析（100M，Exploratory）。
- **Decision D（LR 稳健性）**，1B（confirm5）：(i) 共同 LR 1e-3：S256 vs A4（三种子）；(ii) 各自最佳 LR：S256@最佳 vs A4@最佳；(iii) 在所有未发散的 LR 上的平均与最差情况（Holm 校正 3 个 LR 点）。*Robust*：S256 在每个未发散 LR 与最佳对最佳比较中都优于 A4（CI 上界 < 0）；若只在单一 LR 成立则降级为 *Not robust*；若 A4@最佳 ≤ S256@最佳，明确报告“优化后的 A4 解释了差距”。R3、A3 同样报告。
- **Decision E（词汇–上下文特化）**，四项分别判定（每项都要求三个 3B 种子同向、probe-test 的文档 bootstrap 95% CI 不跨 0、且超过 A4 随机划分的对应 gap）：
  - E1 Static lexical specialization：S256 静态通道在 P1/P2 上优于动态通道；
  - E2 Dynamic contextual specialization：S256 动态通道在 P3 与 P6 上优于静态通道（P6 若基础能力检查失败则 E2 只基于 P3 并注明）；
  - E3 Donor robustness：静态通道的同 token 效应在控制扰动距离后仍显著（回归系数 CI 不跨 0），且大于 A4 对照；
  - E4 Double dissociation：E1 与 E2 都成立且交互（通道组 × 任务类型）显著。
  不得因其中一项成立而宣称完整机制成立。
- **Decision F（等计算质量）**，3B，S256 vs A3-FM-S（confirm5，cross5）：*Strong* = 严格等训练 FLOPs、relPPL ≤ −0.3%、三种子同向、CI 上界 < 0、跨语料复现；若 A3-FM-S 未训练，历史结果（vs A3-FM-B256）保持 *qualified*。
- **Decision G（是否扩大到 100M）**：*Strong Go*：(1) LR 优化后 S256 仍稳定优于 A4（D Robust）；(2) 面对最强已有注入基线有性能优势（A Strong），或等价且有明确简化价值（A Equivalent + 零参数 + 实测开销更低）；(3) 同等或更低训练计算量下对强循环基线仍有竞争力（F Strong 或 S256 ≥ A3-FM-S 在 ±0.3% 内）；(4) 至少一项稳定的通道分工 / 功能特化 / 其他有解释力的独立发现（C 或 E 中至少一项成立）。*Conditional Go*：方法优势小，但有稳定的机制发现与清晰的创新性区别。*No-Go*：已有注入或简单幅度调整完全解释全部质量收益，且没有新的机制证据或工程优势。无论结果如何，本轮不启动 100M 训练，只给出下一阶段的建议与预算估计。

### 11.3 冻结
- **冻结 1（推送后才提交任何 3B 运行）**：`configs/pilot_v5/confirm_plan.json`：选出的基线、各架构 LR、种子、3B 矩阵、主指标、决策规则、分析脚本 sha256、数据 manifest 与 confirm5/cross5 的 sha256。此时没有任何作业读取过 confirm5/cross5。
- **冻结 2（推送后才提交任何 confirm5/cross5 评测）**：`configs/pilot_v5/confirm.json`：所有待确认 checkpoint 的 sha256 与训练状态、评测数据 sha256、分析代码 sha256。每个确认作业启动时重新校验全部 sha256，不一致则中止。
- 所有修订 append-only（§R），写明修订时已经看到哪些结果。

## 12. 统计规范

- 主指标：按有效 token 加权的 NLL；PPL；relative PPL = exp(ΔNLL) − 1；配对 ΔNLL。
- 数据抽样不确定性：原始文档级 cluster bootstrap（B = 2000），在种子平均的逐文档 NLL 上配对重采样；训练随机性单独报告：每个种子的原始值、配对种子差、均值、标准差、t 区间（n = 3 只作参考）、方向一致数。两者不混同。
- Probe：probe-test 按文档 bootstrap；不同种子分别报告。
- 比较分层：primary（A、F、C 的两个端点、D(i)）、secondary（B、D(ii)(iii)、1B 的 R 变体）、exploratory（100M 全部、机制的事后分析）。同一假设族内用 Holm 校正（bootstrap 双侧 p = 2 min(P(Δ ≤ 0), P(Δ ≥ 0))）。
- 等价性用预设界限的 TOST（90% CI + 所有种子点估计在界限内），不把不显著解释为等价。
- 冻结项见 §11.3。

## 13. 预算（GPU-h；按 v4 实测：100M 0.043、1B 0.41（A3 0.34）、3B 1.21（A3-FM 1.23））

| 项目 | 运行 | 估计 |
|---|---|---|
| Stage 27 100M | 14 | 0.60 |
| Stage 28 100M | 25 | 1.07 |
| Stage 29 100M | 9 | 0.39 |
| Stage 30 100M 稳定性 | 8 | 0.33 |
| GPU 审计、HE 校准、复用 checkpoint 的 dev5 评测 | — | 0.25 |
| Stage 27 1B：R3 × 3，标量 / R5 / R7 各种子 0 | 6 | 2.46 |
| Stage 28 1B：soft 三个 × 种子 0 | 3 | 1.23 |
| Stage 29 1B：O50、O0 × 3 | 6 | 2.46 |
| Stage 30 1B：A4/S256/R3/A3 × {0.5, 1.5}e-3 | 8 | 3.14 |
| Stage 31 3B P0：R3 × 3 | 3 | 3.63 |
| Stage 31 3B P1a：A3-FM-S × 3 | 3 | 3.68 |
| 确认评测 | — | 0.10 |
| Stage 32 机制 | — | 0.80 |
| **基础合计** | | **20.1** |
| 条件：R 追加种子 0.82；soft 追加种子 0.82；P1b 3.6；soft LR 0.82；O75/O25 1B 0.82 | | |

与题述建议分配的差异：3B 每个运行约 1.21 GPU-h，10 GPU-h 只能买约 8 个运行；本计划基础只有 6 个 3B 运行（P0 + P1a），P1b 视实际消耗决定；1B 阶段（含 LR）多于建议，因为 Decision B、C、D 在 1B 判定。不为了覆盖更多次要条件而缩短主要模型的训练长度。预估总量 > 24.5 时不提交（§0）。

## 14. 交付物与推送节点

`PILOT_V5_PLAN.md`、`PILOT_V5_REPORT.md`、`PILOT_V5_MODEL_AUDIT.md`、`RELATED_WORK_V5.md`；`configs/pilot_v5/`；`results/pilot_v5/{audit,screen,train,confirm,mechanism,analysis}/`、`RUN_LOG.md`、`budget.json`、`jobs.csv`；`figures/v5/`（Fig 1–11，PDF + PNG，不为未运行的实验作图）；`manifests/pilot_v5/`。

推送节点：(1) 审计与初始计划；(2) 新架构与基线实现；(3) 正确性测试与 screening 配置冻结；(4) Stage 27–29 初筛结果；(5) 学习率结果；(6) 确认配置冻结（冻结 1）；(7) 长训练完成；(8) 机制与统计分析；(9) 最终中文报告。

---

## §R 修订记录（append-only）

- **R1（2026-12-21 13:10；尚无任何 v5 训练或评测结果，数据准备作业仍在运行）**：查重结果（`RELATED_WORK_V5.md`）发现一个零参数的已有“更新幅度缩小”方法：Rectified Looped Transformer（arXiv 2611.16265），x_{k+1} = (1 − η_k) x_k + η_k F(x_k)，η_k = 1/(K − k)。新增 Stage 28 运行 **HR-rect**（公式级适配：第一轮与最后一轮完整，两个中间边界 η = 1/3、1/2；不含时间步输入），实现为 H 的 energy_fixed（residual，α = (1/3, 1/2)）。Stage 28 的 100M 运行由 25 个变为 26 个（+0.04 GPU-h）。HR-rect 参与 §11.1 规则 3 的“最好的 soft”选择。Parcae / Done-Right 的对角注入（R3 为其无约束超集）与输入相关门、时间步条件化记为 Not Run（理由见 `RELATED_WORK_V5.md` §4）。
- **R2（2026-12-21 13:10；尚无任何 v5 结果）**：Stage 32 实现细节在看到任何 probe / donor 结果之前补充固定：(a) Decision E 的**主读出位置**为 x₂（送入最后一轮的状态，即最后一次受限边界之后）；b、y₁、x₁、y₂、h₄ 与 e 全部报告但为 exploratory。(b) “超过 A4 随机划分的对应 gap” 用同一测试样本上的差中差：(S − D)_{S256} − (rand_a − rand_b)_{A4，同种子}，按文档配对 bootstrap（B = 2000）。(c) E4 的交互：(S − D)_{P1} − (S − D)_{P3}（同一 probe5 文档集合上联合 bootstrap）> 0 且 CI 不跨 0。(d) E3 的回归在每个模型、每个通道组上单独拟合 ΔNLL_pos ~ same + sim + same×sim + log(原始扰动范数) + 位置桶固定效应；“同 token 效应” = same 的系数（负值 = 同 token donor 伤害更小），按接收文档 bootstrap；与 A4 rand_a 组的差值配对 bootstrap。(e) probe 正则化 λ 路径从 1e-1 到 1e-4 热启动，L-BFGS 每个 λ 最多 100 次迭代。实现：`scripts/v5_mechanism.py`。
- **R3（2026-12-21 14:30；已看到 100M screening 结果，尚无任何 1B / 3B v5 结果）**：只调整执行顺序，不改任何选择规则或决策阈值。(a) 100M LR 稳定性：A4 与 R3 在 1.5e-3 和 2.5e-3、A3 在 2.5e-3 触发预设的 step-300 平台规则（loss ≥ 7.0，停止）；按 §8 规则，1B 的高 LR 点 A4、R3 改用 1.25e-3，S256、A3 用 1.5e-3。WSD 的前 300 步在 100M 与 1B 完全相同（同种子、同数据顺序），所以 1.25e-3 若再次触发平台规则，就记为发散，不再继续降低（不追加新的 LR 点）。(b) 1B 分两期提交：第一期包含决定规则 2、3、5 所需的运行（R3-s0、R1-0.25-s0、R6c-s0、R5-s0、R7c2-s0、HE-tok-s0、HA-lc-s0、A4 与 R3 的 LR 点、S256-lr1.5e-3）；第二期是 R3-s1/s2、O50/O0 三种子、其余 LR 点与规则 2、3 触发的条件种子。冻结 1 在 P0 与 LR 规则全部确定后写入，然后才提交任何 3B 运行。
- **R4（2026-12-21 14:40；1B 第一期正在训练，只有 R3-s0 与 R5-s0 的 200M 中间评测可见，没有任何 1B 最终结果）**：澄清 §11.1 规则 2 在多个 R 变体同时触发时的处理（原文是单数，§13 只预算了一个变体的 0.82 GPU-h）：触发者（1B 种子 0 dev5 比 R3-s0 好 > 0.2%）按种子 0 dev5 排序，**最多前两名**追加种子 1–2；第三名以后只报告种子 0，记为 Not Run（预算）。P0 取 R3 与追加了种子的变体中三种子 dev5 平均最好者。理由：P1b（3.6 GPU-h）按当前消耗估计已无法放进 24.5 的自用上限，规则 6 的优先级本来就把条件种子排在 P1b 之前；两名的上限使最坏情况的总预估（约 22.6 GPU-h）仍留出确认评测与机制分析的余量。
- **R5（2026-12-21 20:05；Stage 32 尚无正式 probe 结果。唯一看过的是旧 P6 求解器下 S256-s3 一个模型的 x2 层 P1 准确率：static 0.998、dynamic 0.739、random half 0.993。该结果已作废，因为求解器改了，见下文）**：
  (a) **深度匹配对照**（探索性，不改变 Decision E 的预注册判据）：S256 的 x2 static 通道逐元素等于 loop-1 输出 b，dynamic 通道等于 loop-3 输出。§10 的 DiD（S256 的 static − dynamic 对 A4 在 y2 的随机半区）因此混入了深度差异。新增对照：S256 x2|static 对 A4 b|随机半区，S256 x2|dynamic 对 A4 y2|随机半区，在相同 probe 测试样本上做文档 bootstrap。该对照用于回答问题 12（机制能否超出简单几何 / 深度解释）。
  (b) **probe 层数**：GPU 预算有限，只有 3B 的种子 3（S256、A4、B256、P0）拟合全部层；其余 3B 种子、1B overlap 系列和时间进程只拟合 b、y2、x2、h4（x2 是主读出，b 与 y2 用于深度匹配，h4 用于 P6 能力检查）。1B 与时间进程不做 P6。
  (c) **P6 求解器**：P6 的 22 个（词 × 方向）二分类 probe 改为联合求解。目标函数按块可分，最优解与逐个求解相同（`tests/test_v5_mech_blocks.py`）。逐个求解每个模型要 5 分钟以上，主要耗在 GPU 启动延迟上。所有模型使用同一个求解器。
- **R6（2026-12-21 21:20；冻结 1 之后、冻结 2 之前；没有任何作业读过 confirm5 / cross5）**：按 R4 选出的 P0 是 R7c2，不是 R3。`scripts/v5_analyze_confirm.py` 在 1B 上只预写了 “S256 vs R3” 一个 A 的次要比较，因此补充 1B 三种子的报告性比较：S256 vs P0（R7c2）、S256 vs R5、S256 vs A3-FM、S256 vs B256，以及 P0 vs R3（confirm5，cross5）。这些比较只报告，不进入任何决策，也不改 A–G 的判据或 Holm 家族。冻结 1 记录的分析代码 sha256 对应修改前的版本；冻结 2 会记录修改后的版本。另外记录一个限制：规则 5 的 LR 扫描只针对 R3，R7c2 没有扫描，3B 使用 1e-3（与 S256 相同）。
- **R7（2026-12-22 01:15；冻结 2 已推送（484642e），没有任何作业读过 confirm5 / cross5）**：`scripts/v5_analyze_confirm.py` 的 3B 报告性 context 比较补充 B256 vs A4、A3-FM-B256 vs A4、P0（R7c2）vs A3-FM-S、P0 vs B256（confirm5，cross5），用于图 2 的 3B 面板（各架构相对 A4）与问题 15（最强竞争方法）。只报告，不进入任何决策，不改 A–G 判据或 Holm 家族。冻结 2 记录的分析代码 sha256 对应修改前的版本，修改见本条与 git 历史。
