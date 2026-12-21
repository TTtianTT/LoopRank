# Pilot v5 模型与实现审计

分支 `cc/pilot-v5`。所有检查经 Slurm 运行（CPU 测试 `l5-pytest2` job 88452；GPU 审计见 §4），登录节点不做计算。原始输出：`results/pilot_v5/audit/`。

## 1. v4 实现复核（代码逐项核对，结论写入 `PILOT_V5_PLAN.md` §1）

| 项目 | 位置 | 结论 |
|---|---|---|
| backbone 初始化 | `LoopLM._init_backbone` | CPU generator，种子 = 训练种子，创建顺序固定且与架构无关；同种子下所有架构初始 backbone 逐位相同（`backbone_fingerprint`，v4 测试 SL） |
| loop boundary norm | `Stack.forward` | 6 个 pre-norm block 之后一个共享 RMSNorm，每次调用 F 都经过它（含最后一轮） |
| 第一轮 / 最后一轮 | `_hidden_v4`、`_hidden_v5` | b = F(e) 完整；最后一轮 F(x₂) 完整送入 tied head；只有进入第 3、4 轮的两个边界受限 |
| 动态通道掩码 | `split_mask(d, r, 'last')` | S256 的动态坐标 = 256–511；`dyn_mask` 为非持久 buffer |
| 参数共享 | `stack_fn` 别名 | 4 次调用同一个 Stack（compile 后同一参数）；`stack_fn` 不进入 state_dict |
| tokenizer | `data/raw/tok_llama2_32k/tokenizer.json` | sha256 bcd04f0e…，v3–v5 未变（v5 prep 重新校验） |
| optimizer | `make_optimizer` | AdamW(0.9, 0.95, eps 1e-8, fused)；backbone 2D wd 0.1，1D wd 0；接口参数（不以 emb./stack. 开头）单独一组 wd 0 |
| LR schedule | `lr_at` | WSD：100 步 warmup，恒定，最后 20% 线性衰减到 0 |
| batch / token | `RunConfig` | 128 × 512 = 65,536 token/步；100M 1,536 步；1B 15,360；3B 45,776；A3-FM（等 S256 FLOPs）3B 57,867 |
| 数据切分 | `data.TrainStream` | 种子 + stream_tag 决定窗口排列；同种子同 tag 下所有架构看到相同 batch；单 epoch 内不重复（超过即报错） |
| checkpoint 选择 | `train()` | 总是最终 checkpoint |
| FLOPs | `flops.py` | 只计 matmul 与注意力核心；训练 = 3 × 前向；A4 = S256 = 598,548,480 / token |

## 2. v5 新增架构（`src/looprank/pretrain/model.py`，kind R / H / O，独立前向路径 `_hidden_v5`）

| kind | 边界状态（t = 1, 2；x₁ = b） | 新增参数 | 新增前向 matmul FLOPs / token |
|---|---|---|---|
| R scalar_fixed | y + α s | 0 | 0 |
| R scalar | y + α s（α 可学） | 1 | 0 |
| R channel（R3） | a ⊙ y + c ⊙ s | 2d = 1,024 | 0 |
| R channel_res（R4） | (1 + δa) ⊙ y + c ⊙ s | 2d | 0 |
| R dense（R5） | y + ΔW_y y + W_b s（= W_y y + W_b s，W_y = I + ΔW_y） | 2d² = 524,288 | 2 × 4d² = 2,097,152（+1.05%） |
| R hist_scalar / hist_channel（R7） | y + Σ_{j≤m} B_j ⊙ (h_{ℓ−j} − y) | w / w·d | 0 |
| H anchor / residual | (1 − g) ⊙ b + g ⊙ y / (1 − g) ⊙ x + g ⊙ y | 0、1 或 d | 0 |
| H energy_* | x + α (y − x)，α = ‖M ⊙ δ‖/(‖δ‖ + 1e-6) 或常数 | 0 | 0 |
| O | where(M_t, y, x)（carry）或 where(M_t, y, b)（anchor） | 0 | 0 |

s ∈ {b, e, e/rms(e)}。所有边界算术在 autocast 之外以 fp32 进行（与 v4 的 B 相同）；逐元素运算按 v3/v4 惯例不计入 FLOPs，`flops_per_token` 另给出 `fwd_elementwise_interface`（≤ 8d × 2 = 8,192 / token，约为前向的 0.004%）。

- 所有 v5 接口参数进入 `iface` 组（weight decay 0）；掩码、固定门、评测掩码都是非持久 buffer，checkpoint 的键集合 = A4 的键 + 可学接口参数。
- 随机掩码模式（O 的 step_random / step_random_indep / cycle4）：训练循环在每步前调用 `set_train_step(step)`，掩码由 (mask_seed, step) 决定；评测时用 4 个固定评测掩码，`train.evaluate` 返回 4 个掩码的逐文档 NLL 平均并记录每个掩码的 NLL。
- v3/v4 的所有 kind 不走 v5 路径，新字段都有默认值（旧 checkpoint 的 cfg 可直接构建）。

## 3. CPU 单元测试（`tests/test_v5.py`，fp64 toy：vocab 97，d 32，2 层，4 heads；job 88452：**156/156 通过**，含 v4 的 48 项与 v3 的 61 项回归）

第一次运行（job 88451）有 11 项失败，全部是测试本身的问题：(1) 用 `zip(named_parameters())` 按位置配对参数，而 v5 模型自身的接口参数注册在子模块参数之前，位置错开；改为按名称配对；(2) A3-FM-S 的步数断言写成 57,868，正确值为 57,867（与 v4 的 A3-FM 相同，FLOPs 差 −0.0005%）。模型代码未改。

| 测试 | 内容 |
|---|---|
| `test_injection_at_init_is_exactly_A4_*` | R 的 10 个变体在初始化时前向与 A4 逐位相同，backbone 梯度差 < 1e-13 |
| `test_learned_gates_at_g_one_are_A4_*` | 固定 g = 1 的 anchor/residual 逐位等于 A4 |
| `test_S256_is_a_point_of_channelwise_injection` | R3 取 a = M、c = 1 − M 时逐位等于 S256（恒等式） |
| `test_S256_is_bimodal_eps0_anchor_and_residual` | 双峰 ε = 0 的 anchor 与 residual 都逐位等于 S256 |
| `test_O100_is_S256` | ρ = 1 的 carry 与 anchor 都逐位等于 S256 |
| `test_learned_channel_gate_saturated_at_M_approaches_S256` | σ(±60) 的通道门与 S256 相差 < 1e-10 |
| `test_injection_formulas_against_independent_unroll` | R1/R2/R3/R4/R5/R6r/R6n 与独立展开一致（< 1e-12） |
| `test_history_injection_formula` | R7（标量/通道，w = 1, 2）与 arXiv 2609.36636 Eq. 3 的展开一致 |
| `test_soft_mixing_formulas_and_anchor_vs_residual` | 5 种门 × 2 种形式与展开一致；anchor ≠ residual |
| `test_random_pair_gate_*`、`test_bimodal_gate_values` | 随机配对门均值 0.5（< 1e-7）且两两和为 1；双峰门取值正确 |
| `test_energy_matched_update` | 逐 token / 截断 / 固定 α 的公式；截断版本前向相同、梯度不同；anchor 形式被拒绝 |
| `test_overlap_masks_and_channel_counts` | ρ ∈ {0, .25, .5, .75, 1}：从未更新 = 两次更新 = 256ρ 的比例，更新一次 = 512(1 − ρ) 的比例；ρ = 0 时 M₂ = ¬M₁ |
| `test_overlap_carry_and_anchor_formulas_differ_below_one` | ρ ∈ {0, 0.5} 的两种语义与展开一致且彼此不同 |
| `test_random_mask_modes_*` | 每步掩码可复现、步间不同、indep 两边界不同、cycle4 周期为 4；评测掩码固定 |
| `test_R3_and_R4_follow_the_same_AdamW_trajectory_with_weight_decay_zero` | wd = 0 时 6 步后 a = 1 + δa（< 1e-12）、backbone 相同；wd = 0.1 时不同 |
| `test_v5_parameters_go_to_the_iface_group_*` | 接口参数在 wd = 0 组；无参数的 v5 kind 与 A4 参数名集合相同；buffer 不进 state_dict |
| `test_param_and_flop_accounting` | 各 kind 参数量；只有 R5 增加 FLOPs（2 × 4d²）；A3-FM-S = 57,867 步 |
| `test_causality_and_batch_independence` | 6 个 kind |
| `test_trace_and_bhook_and_state_dict_roundtrip` | trace 键、恒等 bhook、state_dict 往返 |
| `test_v4_kinds_unchanged_by_v5_fields` | v3/v4 kinds 不受新字段影响 |

## 4. GPU 审计（`scripts/v5_gpu_audit.py`）

作业 88459（screening chain A 的第一步），NVIDIA B300，torch 2.11.0+cu128，166 s，**42/42 项通过**（`results/pilot_v5/audit/gpu_audit.json`）。

| 检查 | 结果 |
|---|---|
| 真实尺寸 bf16 初始点：R2、R3、R5、R6r、R6n、R6c、R7s2、R7c2、R7c1 的前向与 A4 **逐位相同**；R1-0.1（固定 α ≠ 0）与 A4 不同 | 通过 |
| 恒等式：R3 取 a = M、c = 1 − M；HA/HR bimodal ε = 0；O100 carry / anchor —— 前向与 S256 **逐位相同** | 通过 |
| compile ≡ eager（接口参数加扰动后）：R3、R5、R7c2、HA-lc、HE-tok、O0、RM-step，相对 logits 差 0.0062–0.0067（bf16 kernel 差异，与 v4 同量级） | 通过 |
| v5 代码重算复用 checkpoint 的已记录 NLL：v3 screen A4-s0、v4 screen S256-s0、v3 s18 A4-s0、v4 s23 S256-s0（dev3），v4 s24 S256-s3、A4-s3（dev4） | 6/6，差值 **0.0** |
| 随机掩码（RM-indep）：掩码在 GPU 上、同一步可复现、M1 ≠ M2；4 个评测掩码的平均 NLL = 逐掩码平均 | 通过 |
| HE-cal 校准（stat5，128 窗口，65,536 位置；α = ‖M ⊙ δ‖ / ‖δ‖ 的均值）：100M（v4 screen S256-s0）α = (0.717, 0.596)，std (0.041, 0.072)；1B（v4 s23 S256-s0）α = (0.680, 0.595)，std (0.046, 0.071) | 写入 `he_calibration.json`；`HE-cal-s0.json` 使用 100M 值 |
| 冒烟训练（40 步，eager）：R3、R5、R7c2、R6n、HA-lc、HR-ls、HE-tok、HA-rp、O0、O50a、RM-step、RM-cyc4 的损失都从 ≈ 9.99 降到 7.46–7.58，无 NaN | 通过 |

参数量（冒烟记录）：R3 35,659,264（+1,024）；R5 36,182,528（+524,288 = 2 × 512²）；R7c2 35,659,264；R6n 35,658,241（+1）；HA-lc 35,658,752（+512）；其余与 A4 相同（35,658,240）。训练 FLOPs/token：R5 604,839,936（+1.05%），其余 598,548,480（逐元素接口运算单列，不计入）。冒烟吞吐是未编译的 eager 数值，不作为成本依据；成本以各 screening 运行的实测 `tokens_per_s_train` 为准。

说明：HE 校准值说明 S256 的更新能量在边界 1 有约 72%（> √0.5）落在动态半区，所以 HE-sqrt（α = 0.707）与 HE-cal 在边界 1 接近、在边界 2 不同（0.707 vs 0.596）。
