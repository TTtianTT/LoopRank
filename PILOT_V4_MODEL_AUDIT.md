# Pilot v4 模型与实现审计（Stage 21–22）

分支 `cc/pilot-v4`。所有检查都经 Slurm 运行（CPU 测试 job 87779，GPU 审计 job 87780），登录节点不做计算。
原始输出：`results/pilot_v4/audit/pytest_cpu.{log,xml}`、`results/pilot_v4/audit/gpu_audit.json`。

## 1. 新增架构（`src/looprank/pretrain/model.py`）

所有架构共享 v3 的主干：d = 512，6 个共享 pre-norm 层，8 × 64 heads，SwiGLU 1408，RMSNorm + 共享的 loop-boundary RMSNorm，RoPE，tied embedding，bf16 autocast（主权重与残差流 fp32），只编译共享栈 F。T = 4：b = h1 = F(e)，第 2 轮读入 b，两个受限边界（进入第 3、4 轮的状态），第 4 轮输出给 LM head。

| 架构 | 受限边界上的状态 | 新增参数 | 新增前向 FLOPs / token |
|---|---|---|---|
| A4 | x = y | 0 | 0 |
| B_r（v3） | x = b + P(y − b)，P = UUᵀ，U = QR(Ũ) | d·r | 8dr（两个边界） |
| Bu_r（v4） | x ← x + P(y − x) | d·r | 8dr |
| D1_r（v3） | x = b + P y | d·r | 8dr |
| D2_legacy（v3 的 `D2`） | x = P(y − b) | d·r | 8dr |
| D2_correct（v4 的 `D2c`） | x = P y | d·r | 8dr |
| D_r（v3） | B_r，U 冻结为 Haar 随机正交框架 | 0（可训练） | 8dr |
| **S_r（v4）** | x = concat(x[:d−r], y[d−r:]) | **0** | **0**（切片与拼接是内存操作） |

- v3 的代码路径保持不变：v3 的架构在不传边界 hook（`bhook`）时仍走原路径。新架构以及任何带 `bhook` 的前向走新的 `_hidden_v4` 路径。CPU 测试验证新路径对 A、B（含 fixed U、r = 0）、D1、D2 与原路径逐位相同。
- `bhook(t, x, info)` 可以在两个受限边界上修改完整的 d 维状态，用于 Stage 25 的干预。info 含读入状态 x_prev、block 输出 y 与 b。
- S 的边界：r = 0 时返回读入状态（恒为 b），r = d 时返回 y；`split='last'` 用 `torch.cat`，`first` 同理，`interleave`/`perm` 用 `torch.where` 与非持久的布尔掩码 buffer（不进入 state_dict，checkpoint 与 A4 的键集合完全相同）。
- 参数量：S_r 与 A4 都是 35,658,240；B256/Bu256/D2c-256/D1-256/D2-256 为 35,789,312（+131,072，+0.37%）。

## 2. CPU 单元测试（`tests/test_v4.py`，fp64 toy：vocab 97，d 32，2 层，4 heads；job 87779：**109/109 通过**，含 v3 的 61 项回归）

| 项 | 测试 | 结果 |
|---|---|---|
| Stage 21：公式 | B、D1、D2_legacy、D2_correct、Bu 分别与从头写出的参考公式一致（≤ 1e-10） | 通过 |
| Stage 21：D2 勘误 | v3 的 `D2` 等于 P(y − b)，与计划的 P y 相差 > 1e-3 | 通过（勘误确认） |
| Stage 21：引理 | (I − P)x = (I − P)b；非正交 U（缩放 1.3）下等价失效 | 通过 |
| Stage 21：B ≡ Bu | r ∈ {1, 8, 16, 31}：每轮状态 h1–h4、x1、x2 与 logits ≤ 1e-12；backbone 与 Ũ 梯度相对差 < 1e-9 | 通过 |
| Stage 21：U 梯度 | U 作为自由叶子时，欧氏梯度不同（相对差 > 1e-4），Stiefel 切向分量相同（< 1e-9） | 通过 |
| Stage 21：边界 | Bu 的 r = d（U = I）≡ A4，r = 0 ≡ A2 | 通过 |
| 代码路径 | 新路径对 v3 的 A/B/D1/D2/B0/D 逐位相同 | 通过 |
| S-A/B | S512 与 A4 的前向、梯度逐位相同 | 通过 |
| S-C/D | S0 与 A2 的前向、梯度逐位相同；r ∈ {0, d} 不触发 `-0` 切片 | 通过 |
| S-E | S_r ≡ B_r ≡ Bu_r（U = 动态坐标的单位基，对角 0/1 投影），r ∈ {8, 16, 24} | 通过（≤ 1e-12） |
| S-F | last/first/interleave/perm 掩码的位置与参考展开（`torch.where`）一致，perm 由种子决定 | 通过 |
| S-G/H | 静态通道 = h1（两个边界都不变）；动态通道 = 本轮 y；block 内部确实改写了静态通道（边界丢弃这部分更新） | 通过 |
| S-I | 第 3、4 轮对静态与动态输入通道的梯度都非零；每轮 block 的输入输出都是 d 维；参数与 FLOPs 等于 A4 | 通过 |
| S-J | 因果性（改变未来 token 不影响过去）与 batch 独立 | 通过 |
| S-K | 最后一轮完整：logits = F(x3)·Eᵀ；h4 的静态通道被重新计算 | 通过 |
| S-L | 参数名与 A4 完全相同；optimizer 无重复参数；掩码不在 state_dict 中 | 通过 |
| S-M | 扰动 y2、y3 的静态通道，输出逐位不变；扰动动态通道，输出改变 | 通过 |
| S-N | checkpoint 中断续训与不中断训练的 loss 逐位相同（CPU fp32，AdamW） | 通过 |
| S-P | 固定小 batch 过拟合（300 步，loss < 0.5） | 通过 |
| 对称性 | S16-first 取 S16-last 的通道置换初始化：前向相同，AdamW + 裁剪 5 步后参数逐元素一致（≤ 1e-9） | 通过 |
| 对称性 | 一般旋转在初始化时保持函数，但 AdamW 5 步后轨迹分离（> 1e-4） | 通过 |
| 逐调用梯度 | 每次 F 调用使用独立参数副本；Σ_t g_t = 真实总梯度（A4、S16、B8） | 通过 |
| FLOPs/参数 | S 与 A4 相同；Bu/D2c/D2/D1/B 的接口 FLOPs 为 8dr；命名 | 通过 |
| 数据流 | train4 = 两个文件拼接后的窗口与直接索引一致；tag 改变排列 | 通过 |

第一次运行（job 87778）有 1 个失败：测试中的 hook 在两个边界都切断了计算图，导致第一个边界的梯度为 None。这是测试本身的错误，修正后通过。

## 3. GPU 审计（`scripts/v4_gpu_audit.py`，真实配置，B300，job 87780：**全部通过**）

### 3.1 S 架构（bf16）
| 检查 | 结果 |
|---|---|
| 同种子 backbone 跨 14 种架构逐位相同 | 通过（指纹 `0da21c9267fb912a`，与 v3 种子 0 相同） |
| 14 种架构前向、反向有限 | 通过，初始 loss ≈ 10.47 |
| S512 前向 ≡ A4，S0 前向 ≡ A2 | maxdiff = 0（逐位） |
| S0 / S512 梯度 vs A2 / A4 | 相对差 0.0034 / 0.0036，同一模型重跑噪声 0.0030 / 0.0039（Flash 反向不确定，在噪声内） |
| 静态通道保持、动态通道来自本轮（S256、S256-perm、S128） | 通过；block 对静态通道的内部改写量为 11% 相对范数，在边界被丢弃 |
| S 无新增参数 | 35,658,240 |
| compile ≡ eager（A4、S256、Bu256、D2c-256） | logits 相对 L2 0.0066–0.0068（bf16 kernel 融合误差量级） |
| 过拟合（S256、D2c-256，300 步） | 最终 loss ≈ 5e-6 |
| 训练循环中断续训（S256，40 步，20 步处恢复） | 第 21–40 步 loss 最大差 1.1e-4；最终 dev3 NLL 7.50053 vs 7.50045 |

### 3.2 Stage 21：B ≡ Bu（v3 的 1B checkpoint，种子 0）
| | B16 | B64 | B256 |
|---|---|---|---|
| ‖UᵀU − I‖_F（fp32） | 6.3e-7 | 2.9e-6 | 8.5e-6 |
| FP64 logits 相对差 / ΔNLL / backbone 梯度 / Ũ 梯度 | ≈ 7e-16 / ≈ 1e-15 / ≈ 5e-16 / ≈ 1e-15 | 同量级 | 同量级 |
| FP32 x2 相对差 → h4 相对差 | 1.2e-7 → 5.9e-7 | 2.1e-7 → 5.9e-7 | 3.9e-7 → 6.6e-7 |
| FP32 ΔNLL / KL / backbone 梯度（重跑噪声） | 0 / 2e-12 / 2.4e-7（7e-8） | 0 / 2.5e-12 / 2.4e-7（7e-8） | 0 / 2.4e-12 / 3.2e-7（7e-8） |
| BF16 批内 ΔNLL / KL / top-1 一致 | — | 1.2e-4 / 1.4e-4 / 99.4% | 2.8e-4 / 1.4e-4 / 99.5% |
| BF16 dev3 全集 |ΔNLL| | ≤ 3e-5 | 2.9e-5 | 1.5e-6 |
| 欧氏 dL/dU 相对差（U 为自由叶子，fp64） | 23% | 33% | 44% |
| 切向分量相对差 | 1.1e-15 | 1.2e-15 | 1.8e-15 |

- 第一个边界 x1 在两种实现中逐位相同（此时 x_prev = b，两个公式的运算完全一样）；差异只从第二个边界开始，来源是 fp32 舍入与 U 的正交误差（~1e-6）。BF16 下 h4 的相对差约 3.5e-3，是 bf16 舍入把 1e-7 级输入差放大的结果，同一实现的重跑梯度噪声为 6.5e-4（不同实现 1.3e-3）。
- **Decision A 的数值判据（PLAN §3.3）在三个 checkpoint 上全部满足。**
- 性能（B256 vs Bu256，编译共享栈，bf16，3 次交错重复的中位数）：前向 bs 64 为 13.23 vs 13.27 ms；前向 + 反向 bs 128 为 95.4 vs 95.5 ms；推理峰值 3.41 GB 与训练峰值 54.58 GB 完全相同。去掉显式锚点不改变实测显存：autograd 保存的激活远大于跨轮状态。
- v4 代码对 v3 checkpoint 的 dev3 NLL 逐值重现（B16 3.064731、B64 3.050238、B256 3.041159、A4 3.056436、A3-FM 3.043948）。这同时是 Stage 23 复用 v3 checkpoint 的“实现版本”可比性核查。

## 4. 已知限制
1. Flash 反向在 GPU 上非确定：GPU 上的梯度等价以“同一实现的重跑噪声”为基准，逐位一致只在 CPU fp64 下检验。
2. S 的边界在 eager 中执行（与 v3 的接口一致，只编译共享栈）；Stage 26 另测整模型编译。
3. 没有实现带 KV cache 的增量解码（Stage 26 视预算决定）；teacher-forced 前向吞吐不等于自回归解码速度。
