# Pilot v3 模型与实现审计（Stage 14–15）

分支 `cc/pilot-v3`。所有检查都通过 Slurm 运行（CPU 测试 job 87599，GPU 审计 job 87604，smoke job 87606），没有在登录节点上执行计算。
原始输出位置：
- CPU 测试：`results/pilot_v3/audit/pytest_cpu.{log,xml}`
- GPU 审计：`results/pilot_v3/audit/gpu_audit.{json,log}`
- smoke：`results/pilot_v3/smoke/`

## 1. 模型规格（已实现，`src/looprank/pretrain/model.py`）

| 项 | 值 |
|---|---|
| d / 层数 / heads | 512 / 6 个共享层 / 8 × 64 |
| FFN | 1408，SwiGLU，gate 与 up 合并为一个矩阵 |
| norm | RMSNorm pre-norm（ε = 1e-6），加一个共享的 loop-boundary RMSNorm（每轮 F 的输出都经过它，与 Ouro 一致） |
| 位置编码 | RoPE，θ = 10000 |
| attention | causal SDPA。B300 上 cuDNN 后端报错（"No valid execution plans built"），已全局关闭，实际使用 Flash 后端 |
| embedding | tied，N(0, 0.02²)，无缩放 |
| 其他 | 无 dropout，无 bias |
| 序列长度 | 512 |
| tokenizer | Llama-2 32K SentencePiece-BPE（TinyLlama/TinyLlama_v1.1@ff3c701，`data/raw/tok_llama2_32k/`）。词表 32,000，BOS = 1 |
| 初始化 | backbone 用 CPU 生成器（seed）初始化，不依赖架构（同种子下各架构的 backbone 指纹逐位相同：`0da21c9267fb912a`）。接口参数用 seed + 1000003 |
| 输出投影 | o_proj 与 down_proj 按 0.02 / √(2·6) 缩放（GPT-2 风格；对所有架构相同） |
| 精度 | bf16 autocast；fp32 主权重与残差流；loop 接口（Uᵀ、U z、门控）在 autocast 外用 fp32 计算；U 由 Ũ 经 sign-fixed QR 在 fp32 中得到 |
| U 的维护 | 前向中 U = QR(Ũ)，严格正交；每个 optimizer step 后再执行一次 Ũ ← QR(Ũ) 回缩，使 Ũ 保持良态。D3 的 U 冻结为 Haar 随机正交框架，是 buffer，不进入 optimizer |
| torch.compile | 只编译共享栈 F_θ（`model.stack_fn`）；接口、门控与 loss 保持 eager |

### 1.1 参数量（`looprank.pretrain.flops.param_counts`；单元测试与手算核对）

| 架构 | 总参数 | 循环共享参数 | 接口参数 |
|---|---|---|---|
| A2 / A3 / A4 | 35,658,240 | 19,274,240 | 0 |
| B64 / D64（D 的 U 不可训练） | 35,691,008 | 19,274,240 | 32,768 |
| C64 token | 35,699,264 | 19,274,240 | 41,024（U 32,768 + 门控 8,256） |
| C64 const | 35,691,072 | 19,274,240 | 32,832 |

embedding 占总参数的 45.9%。所有 B、C、D 变体的接口参数都不超过总参数的 0.12%。

### 1.2 每 token FLOPs（L = 512，因果注意力按全矩阵计）

- 前向：A_T = 41,687,040·T + 32,768,000。
  - A4 = 199,516,160
  - A3 = 157,829,120
  - A2 = 116,142,080
- 训练 = 3 × 前向：A4 = 598,548,480，A3 = 473,487,360，比值 1.2641。
- B_r 比 A4 多 3 · 8 · d · r；B64 多 786,688 / token（+0.13%）。C64 token 还要加门控的 3 · 2 · (2r·r)。
- A3-FM（与 A4 同训练 FLOPs）：A3 训练 1.2641 倍的 token，即 19,417 步，对应 A4 的 15,360 步。

## 2. CPU 单元测试（`tests/test_v3.py`，job 87599：**60/60 通过**，20.4 s）

测试使用 toy 配置（vocab 97，d 32，2 层，4 heads），精度为 fp64，除非另有说明。

| 审计项 | 测试 | 结果 |
|---|---|---|
| A causal mask | 与显式下三角 mask 的参考注意力比较 | 通过 |
| B 未来 token 不影响过去 | A2/A3/A4/B/C(token/const/scale)/D/D1/D2，共 10 个参数化用例 | 通过 |
| C 循环共享参数 | 前向 hook 计数（每个 Block 被调用 T 次）；参数对象唯一 | 通过 |
| D 梯度经过所有循环 | 每轮 F 调用的输入都有非零梯度 | 通过 |
| E anchor b 未被 detach | 梯度来自后续所有边界 | 通过 |
| F z 未被 detach | ∂loss/∂z ≠ 0，并与有限差分一致 | 通过 |
| G U 可训练；D3 的 U 冻结 | D3 的 U 不在 optimizer 中，且没有梯度 | 通过 |
| H/I r = d 且 U = I 时等于 A4 | 前向与 backbone 梯度一致 | 通过 |
| J r = 0 等于 A2 | 前向与梯度一致 | 通过 |
| K 闭环与显式展开一致 | B/C/D/D1/D2，≤ 1e-6 | 通过 |
| L 无高维旁路 | 扰动 y 中与 U 正交的分量，输出不变 | 通过 |
| M 门控 | 梯度非零，g ∈ (0, 1)；初始化不饱和 | 通过 |
| N labels / mask / BOS / padding | 评测 padding 不计 loss；labels 右移一位 | 通过 |
| O checkpoint 续训 | fp32 CPU 上逐位一致（A4、C8） | 通过 |
| P batch 之间无污染 | 单样本与 batch 内同一样本前向一致 | 通过 |
| Q/R optimizer 无重复；tied embedding | 只出现一次，同时接收输入端和输出端的梯度 | 通过 |
| S 过拟合小 batch | A4/B8/C8 | 通过 |
| 额外：同种子跨架构 backbone 相同 | 指纹一致 | 通过 |
| 额外：U 正交与 QR 回缩 | ‖UᵀU − I‖ ≈ 0；回缩不改变 U 的列空间 | 通过 |
| 额外：参数 / FLOPs 计数 | 与解析值一致（主配置） | 通过 |

第一次运行（job 87597）有 8 个失败。原因是 loss 把 fp64 logits 强制转成 fp32，导致有限差分测试不准。修复为只把半精度转成 fp32（`_hi`）。这是测试精度问题，不影响 bf16 训练路径。

## 3. GPU 审计（`scripts/v3_gpu_audit.py`，真实配置，bf16，B300；job 87604：**全部通过**）

| 检查 | 结果 |
|---|---|
| 同种子 backbone 跨架构逐位相同 | 通过（指纹 `0da21c92…`） |
| cuDNN SDPA 已关闭，Flash 可用 | 通过 |
| 12 种架构前向和反向有限 | 通过。初始 loss 都约为 10.47 ≈ ln 32000 |
| bf16：B512（U = I）前向 ≡ A4 | maxdiff = 0（逐位一致） |
| bf16：B0 前向 ≡ A2 | maxdiff = 0（逐位一致） |
| bf16：B0 梯度 ≈ A2 | 相对差 0.00300，同一模型重跑的噪声为 0.00304，在噪声范围内（Flash 反向在 GPU 上非确定，因此不要求逐位一致） |
| D64 的 U 无梯度；B64 的 U 梯度非零 | 通过 |
| compile 与 eager 一致（A4/B64/C64） | logits 相对 L2 0.0066–0.0069（bf16 kernel 融合误差量级） |
| 过拟合（A4/B64/C64，固定 4 × 128 token，300 步） | 最终 loss 约 5e-6 |
| 中断续训 ≡ 不中断训练（O 的 GPU 版本） | 第 21–40 步 loss 最大差 4.2e-4；最终 dev NLL 7.40716 vs 7.40709 |

失败与修复记录：
- job 87600：cuDNN SDPA 报错，已关闭 cuDNN 后端。
- job 87601：B0 梯度检查不是逐位一致（Flash 反向非确定），已改为"在重跑噪声内"；overfit 中 labels 用 `.view` 处理非连续张量报错，已改为 `reshape`。

## 4. Smoke 与吞吐量（job 87606，B300，batch 128 × 512 = 65,536 token / step，40 步）

| 运行 | tokens/s | 实际 TFLOPs | 峰值显存 | fwd / bwd / opt / QR (ms) | GPU 利用率 |
|---|---|---|---|---|---|
| A4 eager | 303,257 | 182 | 64.1 GB | 86.0 / 130.8 / 1.6 / 0.03 | 99.6% |
| A4 compile | **715,002** | **428** | 53.3 GB | 32.3 / 59.8 / 1.9 / 0.03 | 99.1% |
| B64 compile | 700,363 | 420 | 53.6 GB | 32.8 / 60.3 / 1.2 / 0.38 | 99.8% |
| C64 compile | 697,627 | 418 | 53.7 GB | 32.9 / 60.7 / 1.2 / 0.38 | 99.4% |

- compile 带来 2.33–2.36× 加速，且数值等价（见第 3 节），因此所有正式运行都使用 compile。
- 第一个模型的编译时间约 14 s；同一作业中后续模型复用编译缓存（< 1 s）。
- B/C 相对 A4 的吞吐差距（2.0–2.4%）主要来自 eager 部分的 QR 回缩和接口计算。它是实测的实现开销，不是 FLOPs 差异（FLOPs 只多 0.13–0.15%）。
- **T（短训练无 NaN/Inf）**：smoke 40 步 loss 从约 10.47 降到 7.74–7.87，梯度范数有界，全部有限，通过。

## 5. 已知实现限制

1. **Flash attention 反向非确定。** 同一配置重跑不会逐位一致，因此在 GPU 上不能把"逐位一致"作为续训和等价性检查的标准。我们改用"在重跑噪声内"，并在 CPU 上保留逐位一致的测试。
2. **teacher-forced 吞吐量不等于自回归解码速度。** 本 pilot 没有实现带 KV cache 的增量解码，Stage 20 只报告 teacher-forced 前向和训练吞吐量，以及解析的状态和 KV cache 大小。
3. **低维状态不等于显存压缩。** B/C 在循环之间携带 b（d 维）+ z（r 维），共 d + r 维，多于 A 的 d 维。另外 T = 4 时每轮仍有完整的 d 维 F 计算和 KV cache，KV cache 不变。因此低秩只压缩了动态部分，不节省激活或 KV 显存。
4. **存储位置偏离计划。** /dataset1 的用户配额已满，v3 的大文件放在 `/export/home4/zailong/looprank_v3/`，通过符号链接挂在 `data/raw/*` 和 `cache/pilot_v3` 下。
