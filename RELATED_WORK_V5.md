# Pilot v5 相关工作与查重（RELATED_WORK_V5）

检索日期 2026-12-21。方法：两篇指定论文由一个只读子代理抓取 arXiv HTML 全文（arXiv 2609.36636v1、2610.23036v1）；其余由另一个子代理用网络搜索（约 25 种查询表述）并逐篇抓取 arXiv abs/html/ar5iv 页面核实存在性与公式。**公式来自页面文本的抽取，引用前需对照 PDF 复核**；标注“页面”的公式取自论文页面，标注“转述”的是我们的重述。原始检索记录（含未读全文的条目）不提交（含大量网页摘录），结论汇总于此。没有找到不代表不存在：2026 年 looped LM 文献增长很快，且未使用 Google Scholar / Semantic Scholar 全文检索。

我们的方法（参照）：b = F(e)；在两个中间循环边界 x' = (1 − M) ⊙ b + M ⊙ F(x)，M 为固定二值掩码（一半通道），零额外参数。

## 1. 结论

1. **没有找到**在 looped / 权重共享 Transformer 中用固定二值通道掩码、把一部分隐藏通道跨循环固定在第一轮（或 embedding / prelude）表示上、只更新其余通道的工作。
2. **但函数形式是已有参数化的特例**：S256 是 Zhuang et al.（arXiv 2609.36636）channel-wise 初始状态注入 a ⊙ h + b ⊙ h₀ 在 a = M、b = 1 − M（固定、二值、互补）处的一个点，区别是我们的 h₀ = F(e)（第一轮输出）且作用于 F 之后的边界。因此**仅凭函数形式的新颖性为低到中等**；贡献必须来自实验（硬二值约束是否优于或等价于可学习的连续注入、等计算下的质量）与机制（静态 / 动态通道的功能分工）。v5 的 R3 就是该方法的公式级适配，必须作为主要对照。
3. “只更新一部分单元、其余保持”的思想在 looped LM 之外很早就有（Clockwork RNN、Zoneout、NICE/RevNet 的交替半通道耦合、ShuffleNet V2 / CSPNet / FasterNet 的部分通道计算）。v5 的 O0（两个边界更新互补的两半）在结构上与 NICE/RevNet 的交替耦合相近，应明确对比。
4. 术语：Mixture-of-Recursions 的 “partial recursion” 指 token 维度的部分递归，更常见；论文中应写作 “channel-partial recurrence” 或 “static/dynamic channel partition”，避免混淆。

## 2. 指定的两篇论文（全文阅读）

### 2.1 What Makes Recurrence Effective in Looped Language Models?
- Zhuang, Wang, Razzak, Liu；arXiv 2609.36636（2026-09-29，v1）；https://arxiv.org/abs/2609.36636
- 设置（正文）：Llama3.1-1B 与 Qwen3-0.6B 的层配置，从头训练，FineWeb-Edu，序列 2048，Chinchilla 20 token/参数；Muon（隐藏矩阵）+ AdamW（embedding、head、bias）。
- **Eq. 2（状态条件化 / 初始状态注入，页面原文）**：I_scalar(h, h₀) = h + α h₀；I_channel(h, h₀) = a ⊙ h + b ⊙ h₀（a, b ∈ R^d）；I_res(h, h₀) = (1 + δa) ⊙ h + b ⊙ h₀；I_dense(h, h₀) = W_h h + W₀ h₀。这些映射“在每个 token 位置作用于隐藏维度，并在每次执行共享栈之前施加”，“与 backbone 联合学习，初始化使 I(h, h₀) = h”。循环为 h_{ℓ+1} = F_θ(I_φ(h_ℓ, h₀))，h₀ = P(e(x))（prelude 输出；BaseLoop 中为 token embedding）。正文说明 Huginn 的 concat + 线性投影即 Dense 形式。
- **Eq. 3（history-state 注入，页面原文）**：h_{ℓ+1} = F_θ(h_ℓ + Σ_{j=1}^{m_ℓ} B_j(h_{ℓ−j} − h_ℓ))，m_ℓ = min{w, max(ℓ − 1, 0)}；窗口只含已完成的循环状态 h₁…h_{ℓ−1}（不含 h₀）；B_j 跨迭代共享，可为标量、通道向量或稠密矩阵；w ∈ {1, 2, 4}。
- 时间步条件化（Loop Gating、Branch Gating、AdaLN）：公式只来自附录摘要抽取，未逐字核对。
- 结论（正文）：Dense 初始状态注入在循环外推时导致知识准确率崩溃；Scalar 与 Channel-wise “相对无注入的 BaseLoop 净收益可以忽略”；dense 的 history-state（w = 1）可挽救崩溃；摘要推荐 channel-wise history-state 注入 + 时间步条件化。我们读到的部分没有分析学到的 a、b 是否趋于二值。
- 与 S256 的共同点：对当前状态与初始锚点做逐通道线性混合后送入共享块；几乎零参数；语言模型预训练。
- 实际区别：a、b 可学习、无约束（非二值、非互补、非固定）；锚点是 embedding / prelude 输出而不是第一轮输出 F(e)；每次循环都注入；评价指标是下游 benchmark 与循环外推，不是同规模的困惑度对比；没有静态 / 动态或词汇 / 上下文分析。
- **对创新性的影响：高（决定框架表述）**。审稿人可以说“S256 是 Zhuang et al. channel-wise 注入族中的一个固定点”。它没有预先提出固定二值掩码本身。v5 实现：R1/R2（scalar）、R3（channel）、R4（residual channel，经证明在 wd = 0 时与 R3 训练等价，不单独训练）、R5（dense）、R7（history，标量 / 通道，w = 1, 2）；全部是**公式级适配**（只在两个中间边界、锚点为 b、AdamW），不称为复现；时间步条件化不实现（Not Run，需要改动 backbone 的归一化 / 分支）。

### 2.2 Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design
- Huang, Shi, Chen, Wen, Liu, Xing, Ma；arXiv 2610.23036（2026-10-16，v1）；https://arxiv.org/abs/2610.23036；代码 github.com/ifm-ai/xllm-loop
- 设置（正文）：730M 存储参数（展开约 2.9B），TxT360，序列 8192，AdamW，LR ∈ {4e-4, 6e-4, 8e-4}，42B–336B token；Ouro 式（整栈共享 4 次）与 Huginn 式（prelude 8 + 共享核心 12 × 8 + coda 8）。
- **持续注入算子（页面，§3.4.2，引自 Parcae）**：D(z_t, v) = α ⊙ z_t + δ ⊙ W_in v，δ = softplus(b_δ)，α = exp{−δ ⊙ exp(a)}；中间循环写入 prelude 输出 v = e，整栈循环写入原始 token embedding v = x₀。初始化与参数量在我们读到的部分没有给出。
- 递归状态设计（页面，§3.4.3）：输入初始化 z₀ = e、随机初始化 z₀ = ξ、共享模块的 H/L 两级状态（全宽，H 保持时 L 迭代 3 步）。结论：随机初始化“不是必要成分”，共享模块的 H/L 层级“没有一致的收益”。
- 共同点：逐通道的“保留 vs 写入输入”门；有一个状态成分（H）在另一个（L）迭代时保持。
- 区别：门连续、可学；H/L 是两个全宽张量相加，不是通道划分；H 每个周期更新；没有固定二值掩码。
- **影响：中等**。它的 H/L 负结果值得与 S256 的静态 / 动态划分并列讨论；它的对角注入算子在 W_in = I 时落在 R3 的函数类之内（R3 无约束），v5 不单独训练（Not Run，理由：R3 是其无约束超集，R5 覆盖稠密 W_in）。本文没有定义 history-state、时间步或门控注入变体。

## 3. 其他已核实的相关工作

| 论文 | 年份 | 链接 | 核心公式（页面 / 转述） | 与 S256 的共同点 | 实际区别 | 对创新性的影响 |
|---|---|---|---|---|---|---|
| Parcae: Scaling Laws for Stable Looped LMs（Prairie et al.） | 2026 | arXiv 2604.12946 | h_{t+1} = Ā h_t + B̄ e + R̄(h_t, e)，Ā = exp(ΔA)，A = Diag(−exp(log_A))（页面） | 逐通道保留 + 注入固定输入表示 | 连续可学的衰减；注入相加而非替换；每轮所有通道都被 R 更新；无掩码 | 中（最强的已扩大规模的竞争族） |
| Rectified Looped Transformer（Li et al.） | 2026 | arXiv 2611.16265 | x_{k+1} = (1 − η_k) x_k + η_k h_{k+1}，η_k = 1/(K − k) 固定，无可训练反馈参数（页面） | 零参数修改循环反馈、减小更新幅度 | 每轮一个标量、作用于所有通道、混合的是上一轮输入而非固定锚点 | 中：直接对应“单纯减小更新幅度能否复现收益”；v5 加入 HR-rect（§R1） |
| How to build and train your recurrent-depth model: a fixed-point perspective（Pethick） | 2026 | arXiv 2611.31513 | Halpern 迭代 z^{k+1} = β_k u + (1 − β_k) T(z^k)；“加性输入注入恰是 Halpern 迭代”（页面） | 锚点与更新的凸混合 | 标量 β，理论 / 优化器视角；S256 相当于逐通道 β ∈ {0, 1} | 中（理论框架） |
| Gated Recurrent Transformers（Hegazy et al.） | 2026 | arXiv 2608.15062 | h(r) = g(r) ⊙ h(r−1) + (1 − g(r)) ⊙ o(r)，g 由小 FFN 根据当前状态与 prelude 输出产生（页面） | 逐 token、逐通道的保留 vs 更新 | 连续、可学、输入相关；保留上一轮而非固定锚点；有额外参数 | 中（可学门控对照；v5 的 H4 是输入无关的版本，输入相关门 Not Run） |
| Looped Transformers with Source-Centered State Evolution（Kim et al.） | 2026 | arXiv 2607.27656 | 锚点 h⋆ = e + a_ω(e)；Δ_{t+1} = Δ_t + m_t s G(Δ_t)；h_T = h⋆ + Δ_T（页面） | 整个展开过程中固定的输入锚点 | 全宽锚点 + 全宽偏差（相加），没有冻结任何通道子集 | 中 |
| The Dual-Stream Transformer（Kerce, Fox） | 2026 | arXiv 2603.07461 | x = x_t + x_e；冻结 token 流模式下 x_t(ℓ) = Embed(tokens) 对所有层成立，loss 2.66 vs 2.67（页面，29M 模型） | 残差状态的一部分在深度上固定为词汇表示，另一部分承担上下文计算 | 非循环；全宽相加分解，不是通道划分；锚点是原始 embedding | 中（对 RQ5 机制叙述）；对架构主张低 |
| Looped Transformers are Better at Learning Learning Algorithms（Yang et al.） | 2023 / ICLR 2024 | arXiv 2311.12424 | Y_{t+1} = M(Y_t + P)（页面） | 每轮重新引入输入 | 全宽相加；P 为输入而非第一轮输出 | 中（经典基线；v5 的 R1/R2 是其公式级适配） |
| Huginn: Scaling up Test-Time Compute with Latent Reasoning（Geiping et al.） | 2025 | arXiv 2502.05171 | s_i = R(e, s_{i−1})，R 以 [s; e] 的 2h → h 适配器开头（页面） | 每轮都可访问固定的 prelude 表示 | 可学稠密适配器（原则上可学到把 e 路由到部分通道，但没有冻结）；随机初始状态 | 中（v5 的 R5 = concat + 线性投影） |
| A Clockwork RNN（Koutník et al.） | 2014 | arXiv 1402.3511 | 隐藏层分成周期 T_i 的模块，只在 t mod T_i = 0 时更新，其余“保持上一步的值”（页面 / 转述） | 固定、人为设计的单元划分，每步只更新一部分 | 时间方向的 RNN；慢模块周期性更新而非永久固定在初始表示 | 中（固定子集不同更新节奏的先例） |
| Zoneout（Krueger et al.） | 2016 / ICLR 2017 | arXiv 1606.01305 | h_t = d_t ⊙ h_{t−1} + (1 − d_t) ⊙ h̃_t，d_t ~ Bernoulli；测试时用期望（页面） | 逐单元的二值保留 / 更新掩码 | 随机、每步重采样、只在训练时作为正则；保留上一时刻值而非锚点 | 中（审稿人会问“这是不是确定性的 zoneout”；v5 的 RM-step / RM-indep 是其在循环深度上的对照） |
| NICE（Dinh et al.）/ RevNet（Gomez et al.） | 2014 / 2017 | arXiv 1410.8516；1707.04585 | y₁ = x₁，y₂ = x₂ + m(x₁)，交替层交换两个子集（NICE，页面）；y₁ = x₁ + F(x₂)，y₂ = x₂ + G(y₁)（RevNet，页面） | 固定通道两半，一半保持、一半更新，角色交替 | 目的是可逆 / 省显存；更新为相加；非权重共享循环；保持的是上一层值 | 对 O0 中等，对 S256 低 |
| Mixture-of-Recursions（Bae et al.） | 2025 | arXiv 2507.10524 | 被选 token：H^{r+1} = g f(H^r) + H^r；未选：H^{r+1} = H^r（页面） | 每次递归只更新部分状态 | 沿 token 维度、路由器可学；无通道划分 | 低–中（术语冲突） |
| StateLoop（Song et al.） | 2026 | arXiv 2610.35544 | S̃^{k+1} = g ⊙ S^k + (1 − g) ⊙ P^k，g = exp(−λ ⊙ Δ)（页面） | 逐通道跨轮保留 | 独立的持久状态，连续门，无第一轮锚点 | 低–中 |
| MeSH: Memory-as-State-Highways（Yu et al.） | 2025 / ICLR 2026 | arXiv 2510.07739 | B 个全宽槽，槽 0 = 原始 embedding，逐迭代 softmax 读写路由（页面） | 分离长期（输入）与短期信息的动机 | 槽是全宽副本，由可学路由混合 | 低–中 |
| Revisiting Implicit Models: Sparsity Trade-offs（Song et al.） | 2023 | arXiv 2307.08013 | x_{i+1} = f_{w⊙m_i}(x_i)，静态、不可训练的布尔掩码（页面） | 权重共享模型中的固定二值掩码，零参数 | 掩码作用于**权重**而非隐藏通道；视觉任务 | 低–中 |
| Highway Networks（Srivastava et al.） | 2015 | arXiv 1507.06228 | y = H(x)·T(x) + x·(1 − T(x))（页面） | 变换与携带信号的逐元素凸门 | 门可学且输入相关；携带当前输入。S256 = 固定二值 T、携带 b | 低–中 |
| LoopDAS（Ding et al.） | 2026 | arXiv 2612.15005 | 推理时按输入变化选择每步要更新的投影输入通道，其余复用缓存（摘要 / 页面） | looped LM 中跨轮的通道级复用 | 推理近似、数据相关的逐步选择，不是架构 | 低–中 |
| ShuffleNet V2 / CSPNet / FasterNet（PConv） | 2018 / 2020 / 2023 | arXiv 1807.11164；1911.11929；2303.03667 | 通道分成两支、一支恒等；一部分绕过 dense block；只对部分通道做卷积（页面） | 固定通道划分、只变换一部分、其余恒等、零参数 | 前馈 CNN、效率动机、无循环与锚点 | 低–中（部分通道原则早已知） |
| HRM（Wang et al.）/ TRM（Jolicoeur-Martineau） | 2025 | arXiv 2506.21734；2510.04871 | 高层状态保持时低层状态迭代（转述） | 一部分状态保持、另一部分迭代 | 独立模块 / 张量、高层周期更新 | 低–中 |
| DiscoLoop / Recurloop / How to Loop Your Transformer | 2026 | arXiv 2607.00341；2612.03907；2610.40325 | 跨轮重新暴露词汇身份（解码 embedding 相加；不受扰动的 token 通路；单独归一化当前 token embedding）（页面 / 摘要） | 跨循环保留 token 身份的动机 | 全宽相加或独立流，不是通道划分 | 低–中 |
| Phased LSTM；HM-RNN；Skip RNN；Universal Transformer；Saunshi et al.；Ouro；Relaxed Recursive Transformers；Hyper-Connections；Hyperloop；DenseFormer；ReZero、Value Residual（仅搜索结果） | 2016–2026 | 1610.09513；1609.01704；1708.06834；1807.03819；2502.17416；2510.25741；2410.20672；2409.19606；2604.21254；2402.02622；2003.04887；2410.17897 | 逐单元周期门、整层复制、整状态跳过、循环 backbone、可学的流混合、标量更新衰减等 | 循环 / 部分更新 / 访问早期表示的一般思想 | 无固定通道划分 | 低 / 无 |

另有约 14 篇只在搜索列表中出现、未读全文的 2026 年 looped LM 论文（如 2610.07591、2610.06833、2608.18230、2610.00673、2611.31094、2611.29704、2605.23872、2605.26797、2607.13491、2609.24196、2605.26733、2604.11791；PartialFormer 2310.14921）；它们的摘要片段没有描述固定二值通道划分，但全文未核实。

## 4. 对 v5 实验设计的影响

1. R3（channel-wise 初始状态注入）是 Decision A 的默认主对照；S256 落在它的函数类之内，所以“S256 优于 R3”只能说明**固定二值约束（及零参数）比从 A4 初始化出发学习系数更好**，不能说明 R3 的函数类表达力不足。
2. 新增 HR-rect（Rectified Looped Transformer 式的零参数标量阻尼，公式级适配：第一轮与最后一轮保持完整，两个中间边界用 η = 1/3、1/2，即 RLT 的 η_k = 1/(K − k) 在 K = 4、k = 1, 2 处的值；不含时间步输入 t_k），作为“单纯减小更新幅度”的已有方法对照（PLAN §R1）。
3. Parcae / Done-Right 的对角注入算子：R3 是其无约束超集（W_in = I），R5 覆盖稠密 W_in；不单独训练（Not Run）。输入相关的逐通道门（Gated Recurrent Transformers）与时间步条件化（Zhuang et al. §5.2）属于需要额外网络的方案，本轮 Not Run。
4. O0 与 NICE/RevNet 的交替耦合并列讨论；RM-step / RM-indep 与 Zoneout 并列讨论（区别：Zoneout 训练时随机、测试时用期望；RM-* 在评测时使用固定的评测掩码，规则预先规定）。
