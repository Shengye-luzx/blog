---
layout: post
title: "图解 Q-NeuS：冻结 LLM，用一个共享小门控放大 FFN 神经元"
subtitle: "从当前 query 的激活算出逐神经元系数 c = 1 + 0.7σ(g)：只放大、不抑制；Neu-GRPO 在 4 个低重叠掩码的 rollout 之间学"
date: 2026-12-29 15:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "激活干预"]
---

> **关于本文**
>
> 这是一篇读 Q-NeuS 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。公式编号与论文一致；关键步骤附上[官方代码](https://github.com/YanxiP/Q-NeuS)的删节片段（标注「精简」）。本文只做论文与代码的整理，不含我们自己的复现实验。
>
> - 论文：[Query-Adaptive Neuron Steering for LLMs](https://arxiv.org/abs/2610.14519)（arXiv:2610.14519v1 [cs.LG]，2026-10-10；论文标注日期 2026-10-14）
> - 作者：Yanxi Pan, Jingwen Wu, Yan Ma, Xiang Chen, Xinyi Zeng, Xuetong Wang, Yunyan Zhang, Yue Zhang, Yu Tian\*, Jianfeng Pan\*, Hongyi Zhou（东北大学、圣路易斯华盛顿大学、南京航空航天大学、清华大学、360 安全能力中心、腾讯、北京邮电大学；\* 通讯作者）
> - 代码：<https://github.com/YanxiP/Q-NeuS>
> - 基准：MMLU-Pro、SuperGPQA、WildSci（各按学科分层 70/10/20 划分，seed 42）；跨数据集：GPQA-Main / GPQA-Diamond、LiveBench、AGIEval、GSM8K、ARC-Challenge

## 1. 先看全貌

「模型其实会，只是没把本事拿出来」——怎样在不改模型一个参数的前提下，让它把已有的知识和推理多激发一点？

Q-NeuS 的答案很克制：**LLM 完全冻结**；在每个 Transformer 层的 FFN 里，down projection 之前有一个中间激活 $h_l \in \mathbb{R}^{d_{\mathrm{ff}}}$，每一维算一个 neuron；训练一个跨层共享的轻量 **Query-Adaptive Gate**，读入当前 query 在这些位置上的激活，给每个 neuron 算一个系数

$c_{l,j} = 1 + 0.7 \sigma(g_{l,j}) \in [1, 1.7]$

再乘回 $h_l$——**只放大、不抑制**。怎么学这个 Gate？作者提出 **Neu-GRPO**：对同一道训练题构造 $K=4$ 个「每层抽 60% 候选神经元」的干预配置，各跑一次前向，按组内相对 reward 只更新 Gate。推理时不需要任何 subject / task 标签。

![Figure 1：三类激发模型潜在能力的范式]({{ site.baseurl }}/img/in-post/qneus/fig1-paradigms.png)
*原论文 Figure 1：(a) 基于 prompt 的方法靠人工设计 prompt 决定模型行为；(b) 预定义 steering 方法在动手前就把 steering 目标定死；(c) Q-NeuS 按每个 query 的激活动态调神经元系数，❄ 冻结、🔥 可训练。*

![Figure 3：Q-NeuS 总览]({{ site.baseurl }}/img/in-post/qneus/fig3-overview.png)
*原论文 Figure 3：左半是推理——冻结 LLM 每层 FFN 的中间激活 $h_l$ 经 LayerNorm 与层嵌入后送入共享 Gate，得到逐神经元系数 $c_l = 1 + \alpha \sigma(\mathrm{Gate}(z_l))$；右半是训练——① 学科候选神经元空间 → ② 每题 $K$ 个 rollout → ③ 正确性、边际、强度三项 reward → ④ Neu-GRPO 只更新 Gate。*

整篇论文可以记三个数字：

- **+1.07 到 +6.94 pp**：7 个模型 × 3 个基准、共 21 格全部提升（Table 2）。
- **35 / 4 / 10**：只在 MMLU-Pro 上训练的 Gate，直接测 7 个目标基准 × 7 个模型共 49 格：35 格升、4 格持平、10 格降（Table 3）。
- **0.32%–1.46%**：共享 Gate 的参数量占主模型的比例；Qwen3-8B 上是 50.41M 参数（0.62%）。

## 2. 问题在哪：两条老路都「预先定死」

让 LLM 在推理时多发挥一点已有能力，已有路线和它们卡住的地方：

| 路线 | 做法 | 代表 | 卡在哪 |
| --- | --- | --- | --- |
| Context engineering | 改输入：手工 prompt、自动 prompt 优化、示例选择 | 自动 prompt 优化（Ramnath et al., 2025）、RL 选示例（Wang et al., 2025）等 | 干预发生在 token 层面；同一套上下文模板很难同时匹配所有查询，且对措辞敏感 |
| 固定 steering | 直接改内部激活：加方向向量、编辑表征、用 SAE 引导 | CAA（Rimsky et al., 2024）、ITI（Li et al., 2023）、SAE 引导（Cho & Hockenmaier, 2025）等 | steering 的方向或目标在动手前就定了；难适配要求各异的异质查询 |
| Q-NeuS | 读「当前 query 激起的内部激活」，现算逐 neuron 的放大系数 | 本篇（arXiv:2610.14519） | 系数只放大不抑制（上限 1.7）；评测目前集中在选择题 |

> **核心问题**
>
> 不改冻结 LLM 的一个参数，能不能只用当前 query 自己激起的内部激活，决定「放大哪些 FFN neuron、各自放大多少」，让同一个 Gate 适配千差万别的查询？

作者的回答分两步：先用预实验确认「激活里确实有可用信号 + 放大确实有效」（第 3 节），再提出可学习的 Gate 与 Neu-GRPO（第 4 节）。

## 3. 预实验：激活里有学科结构，放大也真的有用

设置：Qwen2.5-3B-Instruct，MMLU-Pro 全部 14 个学科，每科按 70%/10%/20% 划分训练 / 验证 / 测试。对每层取**最后一个输入 token 在 FFN down projection 之前的激活** $h_l$，用训练集里同一学科样本的平均激活给 neuron 排序。

**Observation 1：学科神经元有结构，且随层变化。**

- 每层取 Top-500 激活 neuron，两两算重叠。Figure 2 是 layer 25 的 14×14 热图：语义相近的学科重叠高（Phys–Chem 0.91、Psych–Bio 0.88、Bio–Econ 0.87、Math–Phys 0.82），不相近的低（Math–Law 0.45、Math–Psych 0.44）。
- 层间差异（Figure 5）：浅层（layer 5）几乎所有学科对都在 0.83–0.98，共享成分大；中间层（15、25）块状结构最强；深层（layer 35）又趋同（0.62–1.00）。
- 附录 A.2 还有一个对照：把每层所有 neuron 的平均绝对激活按学科画出来（Figure 6），14 条线几乎重合——浅层低、深层强。也就是说**学科差异不在「激活幅度」，而在「激活的是哪些 neuron」**。

![Figure 2：layer 25 的学科 Top-500 激活神经元重叠矩阵]({{ site.baseurl }}/img/in-post/qneus/fig2-overlap-layer25.png)
*原论文 Figure 2：MMLU-Pro 14 个学科在 layer 25 的 Top-500 高激活 neuron 两两重叠率（Qwen2.5-3B-Instruct）。*

![Figure 5：不同层的学科神经元重叠矩阵]({{ site.baseurl }}/img/in-post/qneus/fig5-overlap-layers.png)
*原论文 Figure 5：layer 5 / 15 / 25 / 35 的重叠矩阵。浅层所有学科大面积共享，layer 25 的学科块状结构最明显，layer 35 又趋同。*

**Observation 2：放大高激活 neuron 有效，但各层、各学科极不均匀。**

- 对每层把该学科平均激活最高的 Top 1–100 个 neuron 乘 1.5、第 101–500 个乘 1.2，其余不动；逐层在验证集上试：36 层里 **21 层有正收益**，单层最好的是 layer 18（+1.17 pp）。
- 同时干预这 21 层：测试集 31.56% → 32.92%（**+1.36 pp**）。
- 反过来，不选层、把全部 36 层一起干预：**29.41%（−2.15 pp）**——比不干预还差。干预不是越多越好。

| 学科 | Baseline | Fix | ∆ (pp) |
| --- | ---: | ---: | ---: |
| Math | 20.66 | 21.40 | +0.74 |
| Busi. | 20.75 | 20.13 | −0.63 |
| Phys. | 19.54 | 22.61 | +3.07 |
| Chem. | 12.78 | 18.06 | +5.29 |
| Eng. | 28.21 | 33.33 | +5.13 |
| CS | 30.49 | 34.15 | +3.66 |
| Other | 36.02 | 35.48 | −0.54 |
| Health | 44.85 | 46.06 | +1.21 |
| Psych. | 49.69 | 52.17 | +2.48 |
| Bio. | 59.31 | 57.93 | −1.38 |
| Econ. | 51.76 | 51.18 | −0.59 |
| Phil. | 33.66 | 28.71 | −4.95 |
| Hist. | 46.75 | 46.75 | 0.00 |
| Law | 22.62 | 23.53 | +0.90 |
| **Overall** | **31.56** | **32.92** | **+1.36** |

*原论文 Table 1：Qwen2.5-3B-Instruct 上预实验式固定干预（Fix）的学科级结果（MMLU-Pro 测试集，%）；粗体为 Overall。*

- 涨得最多的：Chem +5.29、Eng +5.13、CS +3.66、Phys +3.07；跌得最多：Phil −4.95、Bio −1.38、Busi −0.63、Econ −0.59。
- 为什么涨跌差这么多：预实验里「选哪些 neuron、放大多少、作用在哪层」全是人定死的——Top-100 乘 1.5 对化学合适，对哲学可能就是过度放大。

> **Motivation**
>
> 放大与学科相关的 neuron 有效，但最优干预随层、随学科变化。预实验靠人工指定 neuron 数量、固定放大系数和预定选层，无法适配单条查询——那就交给一个可学习的门控，从每个 query 自己的激活里现算「调谁、调多少」。

## 4. 方法

### 4.1 推理时：Query-Adaptive Neuron Gating（式 1–5）

大多数 LLM 每层都有一个 FFN。给定第 $l$ 层最后一个输入 token 的隐藏状态 $x_l$：

$h_l=\mathrm{SiLU}\left(W_l^{\mathrm{gate}}x_l\right)\odot\left(W_l^{\mathrm{up}}x_l\right),\qquad y_l=W_l^{\mathrm{down}}h_l$

$h_l \in \mathbb{R}^{d_{\mathrm{ff}}}$ 是 down projection 之前的中间激活，每一维当作一个 FFN neuron；Q-NeuS 直接调制 $h_l$：

$\tilde h_l=\mathrm{LayerNorm}(h_l),\qquad z_l=[\tilde h_l; e_l]$

$g_l=W_2 \mathrm{SiLU}\left(W_1 z_l+b_1\right)+b_2$

$c_l=1+\alpha \sigma(g_l)$

$\hat h_l=c_l \odot h_l$

其中 $e_l$ 是第 $l$ 层的可学习层嵌入（32 维），$\alpha$ 控制最大调制强度（主实验 $\alpha=0.7$，所以 $c_l \in [1, 1.7]$）。$\hat h_l$ 送入原来的 down projection；其余结构、权重全部不变。三个设计点：

- **只放大、不抑制**：$c_l \ge 1$，最坏退化成原模型（$c \approx 1$），不会把有用的激活压掉；代价是它不能「关掉」某个 neuron。
- **全层共享一套权重**：所有层用同一个 Gate（同一组 $W_1, W_2$），层与层的区别只通过 $e_l$ 注入——参数量因此比「每层一个 Gate」省 34–64 倍（Table 8）。
- **推理无标签**：喂给 Gate 的只有当前 query 的激活；不看学科标签、不做检索。训练时只探索候选神经元子集，而推理（评测）时是对**所有层的所有 neuron** 都施加 Gate 的系数。

![自绘：Query-Adaptive Gate 的推理结构]({{ site.baseurl }}/img/in-post/qneus/fig-gate-arch.svg)
*自绘：推理时 Gate 怎么工作。上：单层视角——$h_l$ 经 LayerNorm 与层嵌入 $e_l$ 拼成 $z_l$，过两层 MLP 得到 $c_l = 1 + 0.7\sigma(g_l)$，逐神经元乘回 $h_l$ 再送进原 down_proj。下：所有层共享同一个 Gate，层与层只差一个 32 维的 $e_l$。*

**Gate 长什么样（代码）。** `gate.py` 里的 `GateNetwork` 与式 (2)–(4) 一一对应（精简）：

```python
# src/qneus/training/gate.py（精简）
class GateNetwork(nn.Module):
    def __init__(self, activation_dim, layer_embed_dim, hidden_dim,
                 num_layers, coef_min, coef_max):
        super().__init__()
        ...
        self.layer_embedding = nn.Embedding(num_layers, layer_embed_dim)
        self.fc1 = nn.Linear(activation_dim + layer_embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, activation_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-4)
        nn.init.constant_(self.fc2.bias, -4.0)

    def forward(self, activations, layer_indices):
        normalized = F.layer_norm(activations, (self.activation_dim,))
        embedded = self.layer_embedding(layer_indices)
        z = torch.cat([normalized, embedded], dim=-1)
        logits = self.fc2(F.silu(self.fc1(z)))
        # 论文里 c = 1 + alpha * sigmoid(g)，alpha 即 coef_max - coef_min
        alpha = self.coef_max - self.coef_min
        return self.coef_min + alpha * torch.sigmoid(logits)
```

- 论文的 $\alpha$ 在代码里是 `coef_max - coef_min`：`configs/training/mmlu_pro.json` 给 `coef_min = 1`、`coef_max = 1.7`，返回的就是 $c = 1 + 0.7 \sigma(g)$。
- `fc2` 权重初始化 std 1e-4、**bias 恒为 −4.0**：训练一开始 $c \approx 1 + 0.7 \sigma(-4) \approx 1.013$，几乎不干预——模型从 Base 旁边出发，而不是先被随机系数打乱。

**挂在哪里（代码）。** Gate 不改模型结构，而是给**每一层的 `mlp.down_proj` 注册一个 `forward_pre_hook`**，在 down projection 真正执行之前改掉它的输入（精简）：

```python
# src/qneus/training/gate.py（精简）—— 挂在每层 mlp.down_proj 上
def apply(module, args):
    mlp_input = args[0]                     # (batch, seq, d_ff)
    mask = self.sample_masks.get(layer_index)
    if not self.full_intervention and mask is None:
        return args
    # 只改最后一个 token；克隆整段激活在长 prompt 下会多花几十 MiB
    activation = mlp_input[:, -1, :].clone()
    ...
    coefficients = self.gate_network(gate_activation, layer_ids)
    applied = coefficients.to(mlp_input.device)
    if self.full_intervention:              # 评测：所有层、所有神经元
        replacement = activation * applied
    else:                                   # 训练：只乘掩码内的神经元
        replacement = GateNetwork.apply_mask(activation, applied, mask)
    mlp_input[:, -1, :] = replacement
    return (mlp_input,) + tuple(args[1:])

# GateNetwork.apply_mask（精简）
def apply_mask(activations, coefficients, mask):
    effective = 1.0 + mask.to(dtype=coefficients.dtype) * (coefficients - 1.0)
    return activations * effective
```

- `activation = mlp_input[:, -1, :]`：**只改序列最后一个位置的激活**；预填充阶段就是最后一个 prompt token。
- 两种模式：训练时只乘采样掩码内的 neuron（`apply_mask` 让掩码外的有效系数恒为 1）；验证 / 测试时 `set_full_intervention()`，所有层所有 neuron 都乘 Gate 的系数。
- `apply_mask` 的写法 `1 + mask * (c − 1)`，把「未选中 = 保持 1」变成一次张量乘法。

### 4.2 训练时：Neu-GRPO（式 6–11）

推理公式里没有可学的「选谁」；Gate 在训练时也没有现成的「标准干预」可抄。作者的办法：不要求 rollout 生成完整答案，而是**对同一道题造 $K$ 个不同的神经元子集干预**，比较它们的相对好坏，用类似 GRPO 的组内相对优势去更新 Gate（LLM 全程冻结）。分四步：

**① 学科候选神经元空间。** 对学科 $c$ 的 $N_c$ 道训练题：

$\bar h_{c,l,j}=\frac{1}{N_c}\sum_{i=1}^{N_c}h_{l,j}^{(i)}$

$S_{c,l}=\lbrace j \mid \bar h_{c,l,j} \gt \tau \rbrace$

阈值 $\tau=0.1$。预实验用的是固定 Top-100/500，这里改成「平均激活超过阈值的全部 neuron」，候选集随学科、随层自适应。

**② 采 $K$ 个神经元子集，各跑一次 rollout。** rollout $k$ 在第 $l$ 层只调制 $M_l^{(k)}$：

$M_l^{(k)} \subseteq S_{c,l},\qquad \lvert M_l^{(k)} \rvert = \left\lfloor \rho \lvert S_{c,l} \rvert \right\rfloor,\qquad k=1,\dots,K$

$\rho=0.6$、$K=4$。掩码内的 neuron 用 $c_{l,j}=1+\alpha \sigma(g_{l,j})$ 放大，掩码外 $c=1$。

**③ 三类奖励合成 $R^{(k)}$。**

$R^{(k)}=R_{\mathrm{correct}}^{(k)}+\lambda_m R_{\mathrm{margin}}^{(k)}-\lambda_s R_{\mathrm{strength}}^{(k)}$

$R_{\mathrm{margin}}^{(k)}=\log \pi_\phi^{(k)}(y \mid q)-\max_{a^{\prime} \neq y}\log \pi_\phi^{(k)}(a^{\prime} \mid q)$

$R_{\mathrm{strength}}^{(k)}=\frac{1}{\lvert V^{(k)} \rvert}\sum_{l \in V^{(k)}}\frac{1}{\lvert M_l^{(k)} \rvert}\sum_{j \in M_l^{(k)}}\left(c_{l,j}^{(k)}-1\right)^2$

$\lambda_m=1.0$、$\lambda_s=0.1$。$\pi_\phi^{(k)}$ 是第 $k$ 个 rollout 的调制模型在问题 $q$ 上的输出分布；$V^{(k)}$ 是 rollout $k$ 里含被采样神经元的层集合。

- $R_{\mathrm{correct}}$：采样到的答案选项对不对（0/1）；
- $R_{\mathrm{margin}}$：对正确选项的偏好比最强干扰项高多少——4 个 rollout 都对或都错时，它还能区分「信心的差异」；
- $R_{\mathrm{strength}}$：被掩码 neuron 上 $(c-1)^2$ 的均值，放大越猛扣分越多，防止 Gate 无脑顶到 1.7。

**④ Neu-GRPO 更新。** 同一道题的 4 个 reward 做组内标准化得到优势 $A^{(k)}$，再用策略梯度只更新 Gate：

$A^{(k)}=\frac{R^{(k)}-\mathrm{mean}(R)}{\mathrm{std}(R)+\epsilon}$

$\mathcal{L}=-\frac{1}{K}\sum_{k=1}^{K}A^{(k)}\log \pi_\phi^{(k)}(a^{(k)} \mid q)$

没有 critic、没有 KL 项、没有重要性采样 ratio / clipping——代码就是单步的 $-\bar A \log \pi$，梯度穿过冻结的 LLM 反传到 Gate。学科标签只用在这里：选候选集 $S_{c,l}$ 和组同科 batch 时才看学科；推理路径里没有任何标签。

![自绘：Neu-GRPO 的训练流程]({{ site.baseurl }}/img/in-post/qneus/fig-neu-grpo.svg)
*自绘：Neu-GRPO 四步。① 冻结 LLM 在学科训练集上的平均激活得到候选集 $S_{c,l}$；② 每个 (题, 层) 把候选集打乱切 4 段当掩码（低重叠），每份掩码一次前向、对选项字母 softmax 采样一个答案；③ 正确性 + 边际 − 0.1×强度 合成 reward；④ 同题 4 个 reward 组内标准化，只把优势回传给 Gate。*

**rollout 在代码里到底做什么。** 这是读代码时最反直觉的一点：rollout 不是「让模型生成一段推理再判对错」，而是一次前向 + 在选项字母上采样（精简）：

```python
# src/qneus/training/rollout.py（精简）
def make_low_overlap_masks(candidate_sets, num_layers,
                           activation_dim, sample_ratio,
                           batch_size, num_rollouts, device):
    masks = [dict() for _ in range(num_rollouts)]
    for layer_index in range(num_layers):
        neurons = list(candidate_sets.get(layer_index, []))
        ...
        sample_count = max(1, int(len(neurons) * sample_ratio))
        for _ in range(batch_size):
            shuffled = neurons.copy()
            random.shuffle(shuffled)
            remaining = shuffled.copy()
            for rollout_index in range(num_rollouts):
                selected = remaining[:sample_count]
                remaining = remaining[sample_count:]
                if len(selected) < sample_count:   # 切完了就随机补采
                    selected.extend(random.sample(
                        shuffled, sample_count - len(selected)))
                mask = torch.zeros(activation_dim, dtype=torch.bool,
                                   device=device)
                mask[selected] = True
                allocated[rollout_index].append(mask)
        ...
    return masks

# 每个掩码一次前向（sample_rollouts 精简）
for masks in all_masks:
    wrapper.set_sample_masks(masks)
    with torch.no_grad():
        outputs = wrapper(**inputs, **final_kwargs)  # 一次前向
        logits = option_logits_from_outputs(outputs, ids, valid)
        actions = torch.multinomial(F.softmax(logits, dim=-1),
                                    num_samples=1).squeeze(1)
        rewards = compute_reward(actions, answers, logits, valid,
                                 wrapper.layer_coefficients, masks,
                                 lambda_margin, lambda_strength)
    infos.append(RolloutInfo(..., masks=masks, actions=actions.detach(),
                             rewards=rewards.detach()))
    wrapper.clear_state()
```

- `make_low_overlap_masks`：对每个 (样本, 层) 把候选集打乱，**依次切成长度 $\lfloor \rho \lvert S \rvert \rfloor$ 的 4 段**分给 4 个 rollout，切完不够就随机补采——尽量让 4 份掩码不重叠（论文正文只说 diverse neuron subsets，代码函数名直接叫 low_overlap）。
- `option_logits_from_outputs` 取最后位置的 logits、只保留选项字母 token（`" A"` … `" J"`，必须是单 token）；`torch.multinomial` 按 softmax 采样一个选项，这就是 rollout 的「动作」$a^{(k)}$。
- reward 的实现（精简）：

```python
# src/qneus/training/reward.py（精简）
def compute_reward(actions, answer_indices, option_logits, option_valid,
                   coefficients, masks, lambda_margin, lambda_strength):
    correctness = (actions == answer_indices).to(torch.float32)
    log_probs = F.log_softmax(option_logits, dim=-1)
    correct_log_probs = log_probs.gather(
        1, answer_indices.unsqueeze(1)).squeeze(1)
    wrong = option_valid.clone()
    wrong.scatter_(1, answer_indices.unsqueeze(1), False)
    highest_wrong = log_probs.masked_fill(~wrong, float("-inf")).max(
        dim=1).values
    margin = correct_log_probs - highest_wrong
    strength = compute_strength_penalty(coefficients, masks)
    return (correctness + lambda_margin * margin
            - lambda_strength * strength).detach()
```

- 优势与策略损失（精简）：

```python
# src/qneus/training/train.py（精简）
def advantages(rollouts):
    rewards = torch.stack([r.rewards for r in rollouts])
    return ((rewards - rewards.mean(dim=0))
            / (rewards.std(dim=0, unbiased=False) + 1e-8)).detach()

def policy_loss(wrapper, tokenizer, batch, info, advantage,
                input_device, final_kwargs):
    wrapper.set_sample_masks(info.masks)
    outputs = wrapper(**inputs, **final_kwargs)    # 这里不包 no_grad
    logits = option_logits_from_outputs(outputs, info.option_token_ids,
                                        info.option_valid)
    actions = info.actions.to(logits.device)
    log_probs = F.log_softmax(logits, dim=-1).gather(
        1, actions.unsqueeze(1)).squeeze(1)
    return -(advantage.to(logits.device) * log_probs).mean()
```

四个 rollout 用 `std(dim=0, unbiased=False)`（总体标准差）加 1e-8；reward 全相同时优势全 0，这道题就不产生梯度。

## 5. 数据流水线与训练实现

流水线与仓库里的文件能一一对上：

| 阶段 | 入口 | 产出 |
| --- | --- | --- |
| 划分 | `scripts/prepare_paper_splits.py` + `configs/splits/*.json` | 各基准按学科分层 70/10/20（seed 42）的 train / validation / test |
| 候选集 | `python -m qneus.training.candidate_neurons` | `candidate_neurons.json`（每学科每层的 neuron 下标 + 元数据） |
| 训练 | `python -m qneus.training.train` | `best_gate_network.pt`、`metrics.jsonl`、checkpoints |
| 评测 | `python -m qneus.evaluations.evaluate mmlu-pro --mode both` | baseline 与 gated 的准确率 |
| 预实验 / Fix | `python scripts/run_preliminary.py --config configs/preliminary.json` | 学科重叠、逐层干预、Fix 基线 |
| GRPO-LoRA 基线 | `python -m torch.distributed.run ... -m qneus.lora.train` | `configs/lora/qwen3-8b.json` |

**训练超参（`configs/training/mmlu_pro.json`，精简）**：

```json
{
  "activation_threshold": 0.1,
  "num_rollouts": 4,
  "sample_ratio": 0.6,
  "lambda_margin": 1,
  "lambda_strength": 0.1,
  "coef_min": 1,
  "coef_max": 1.7,
  "learning_rate": 0.0001,
  "batch_size": 1,
  "num_epochs": 3,
  "max_grad_norm": 1,
  "max_length": 2048,
  "layer_embed_dim": 32,
  "hidden_dim": 2048
}
```

- 三个训练 config（mmlu_pro / supergpqa / wildsci）只有 `max_length` 不同：MMLU-Pro 是 2048，SuperGPQA 与 WildSci 是 8192；其余完全相同。论文正文里的 $\tau=0.1$、$K=4$、60%、$\lambda_m=1.0$、$\lambda_s=0.1$、最大调制系数 1.7、Adam lr 1e-4、最多 3 epochs、hidden 2048、层嵌入 32 都能在文件里逐项对上。
- `batch_size = 1` 且 batch 强制同科（`subject_batches` 先按学科分组再打乱）；`execution.dtype = bfloat16`。

**候选集怎么抽**（`candidate_neurons.py` 精简）：

```python
# src/qneus/training/candidate_neurons.py（精简）
def hook(module, args, layer_index=index):
    act = args[0][:, -1, :].detach().float().cpu()  # 最后 token
    self.sums[self.current_subject][layer_index] += act.sum(0)
...
mean = accumulator.sums[subject][layer] / len(values)
selected = torch.where(mean > threshold)[0].tolist()
```

产出的 `candidate_neurons.json` 在元数据里写明：`activation_definition: "down_proj_input"`、`token_position: "last_token"`、`selection_method: "mean_activation_threshold"`、`activation_threshold: 0.1`。训练开始前会校验这些元数据（模型名、层数、阈值、max_length、dtype、训练集哈希），任何一项对不上直接报错——所以换模型或换划分必须重抽候选集。

**一条命令链（README 精简）**：

```bash
export PYTHONPATH="$PWD/src"
python -m qneus.training.candidate_neurons \
  --config configs/training/mmlu_pro.json --model-name models/qwen3-8b \
  --gate-device cuda:0 --train-file outputs/data/mmlu_pro/train.json \
  --output outputs/qwen3-8b/candidate_neurons.json
python -m qneus.training.train \
  --config configs/training/mmlu_pro.json --model-name models/qwen3-8b \
  --gate-device cuda:0 --train-file outputs/data/mmlu_pro/train.json \
  --validation-file outputs/data/mmlu_pro/validation.json \
  --candidate-file outputs/qwen3-8b/candidate_neurons.json \
  --output-dir outputs/qwen3-8b/training
python -m qneus.evaluations.evaluate mmlu-pro \
  --config configs/evaluation/mmlu_pro.json --model-name models/qwen3-8b \
  --device cuda:0 --mode both \
  --gate-checkpoint outputs/qwen3-8b/training/best_gate_network.pt \
  --test-file outputs/data/mmlu_pro/test.json --output outputs/eval.json
```

## 6. 实验

### 6.1 设置

- 7 个模型：Qwen2.5-3B、Qwen3-4B / 8B / 14B / 32B、Ministral3-8B / 14B。
- 3 个主基准：MMLU-Pro（14 学科）、SuperGPQA、WildSci；各做 70/10/20 划分，在训练集训 Gate，在测试集报 Accuracy。
- 基线：Base（不干预）、Fix（预实验式固定干预）、GRPO（LoRA + GRPO）。
- 跨数据集：只拿 MMLU-Pro 训练的 Gate，直接测 GPQA-Main、GPQA-Diamond、SuperGPQA、LiveBench（2024-11-25 版 1000 题）、AGIEval（v1.1 单选 17 任务）、GSM8K（main/test）、ARC-Challenge（test）。

### 6.2 主结果：21 格全涨（Table 2）

| 模型 | MMLU-Pro（Base → Q-NeuS） | ∆ | SuperGPQA（Base → Q-NeuS） | ∆ | WildSci（Base → Q-NeuS） | ∆ |
| --- | :---: | ---: | :---: | ---: | :---: | ---: |
| Qwen2.5-3B | 31.43 → 38.37 | **+6.94** | 19.58 → 24.37 | +4.79 | 33.95 → 39.51 | +5.56 |
| Qwen3-4B | 44.86 → 45.93 | +1.07 | 26.29 → 29.79 | +3.50 | 43.20 → 45.52 | +2.32 |
| Qwen3-8B | 44.20 → 48.53 | +4.33 | 26.83 → 30.95 | +4.12 | 42.91 → 45.78 | +2.87 |
| Qwen3-14B | 50.89 → 54.03 | +3.14 | 30.35 → 35.46 | +5.11 | 46.91 → 49.58 | +2.67 |
| Qwen3-32B | 54.56 → 59.11 | +4.55 | 33.97 → 38.73 | +4.76 | 49.64 → 52.56 | +2.92 |
| Ministral3-8B | 44.82 → 49.03 | +4.21 | 24.50 → 28.68 | +4.18 | 45.05 → 50.01 | +4.96 |
| Ministral3-14B | 50.48 → 53.45 | +2.97 | 27.45 → 32.23 | +4.78 | 49.71 → 53.22 | +3.51 |

*据原论文 Table 2：7 个模型 × 3 个基准的测试集 Accuracy（%）；每格写「Base → Q-NeuS」，∆ 单位为 pp，粗体为全表最大增益。*

- 21/21 全部提升，幅度 +1.07 到 +6.94 pp。
- 小模型涨得最猛：Qwen2.5-3B 三基准 +6.94 / +4.79 / +5.56。
- 大模型也没饱和：Qwen3-32B +4.55 / +4.76 / +2.92；跨家族（Ministral3-8B）同样 +4.21 / +4.18 / +4.96。
- 最弱一格是 Qwen3-4B 的 MMLU-Pro（+1.07），但它在 SuperGPQA / WildSci 仍有 +3.50 / +2.32。
- 一个小对不上：Table 1 里 Qwen2.5-3B 的 Overall 是 31.56%，Table 2 的 Base 是 31.43%——同一模型两个 Base 差 0.13 pp，论文没有解释（大概是预实验与主实验的划分 / 评测细节不同）。

### 6.3 跨数据集泛化：49 格里 35 升 4 平 10 降（Table 3）

只在 MMLU-Pro 上训练，直接测 7 个目标基准。下表是相对 Base 的 Accuracy 变化（pp）：

| 模型 | MMLU-Pro | GPQA-M | GPQA-D | Super<br>GPQA | Live<br>Bench | AGIEval | GSM8K | ARC-C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-3B | +6.94 | +2.91 | +4.55 | +0.13 | −0.48 | +0.31 | −2.27 | +0.17 |
| Qwen3-4B | +1.07 | 0.00 | +2.53 | +1.30 | −0.26 | −0.63 | +0.30 | −0.60 |
| Qwen3-8B | +4.33 | +0.22 | +3.03 | +1.11 | +0.63 | −0.37 | +0.60 | +0.68 |
| Qwen3-14B | +3.14 | +2.45 | +4.04 | +3.23 | +0.36 | +0.14 | +0.23 | +0.42 |
| Qwen3-32B | +4.55 | −1.12 | 0.00 | +4.14 | −0.61 | +0.04 | +0.53 | +0.26 |
| Ministral3-8B | +4.21 | +1.34 | +5.05 | +2.82 | −1.80 | +0.10 | 0.00 | +0.25 |
| Ministral3-14B | +2.97 | +1.11 | +4.04 | +1.66 | 0.00 | +0.12 | −0.08 | +0.60 |
| 胜 / 平 / 负 | 7/0/0 | 5/1/1 | 6/1/0 | 7/0/0 | 2/1/4 | 5/0/2 | 4/1/2 | 6/0/1 |

*据原论文 Table 3 改写：原表每格是 Accuracy 与括号内的 ∆，这里只列 ∆（pp，相对各模型 Base）；最左列 MMLU-Pro 为域内基准，其余 7 列为跨数据集目标。末行「胜 / 平 / 负」为 7 个模型在该列的计数，7 个目标列合计 49 格：35 升、4 平、10 降。*

- GPQA-Diamond 最稳：7 个模型 6 升 1 平，升幅 +2.53 到 +5.05（Qwen3-32B 为 0.00）。
- SuperGPQA 7/7 全升（+0.13 到 +4.14）；ARC-C 6 胜 1 负。
- 最弱是 LiveBench：2 胜 1 平 4 负（−0.26 到 −1.80）。论文归因：LiveBench 含 coding、data analysis 等任务，格式与能力需求和 MMLU-Pro 学科题差得远，候选空间和调制策略都迁移不好。
- 小模型 GSM8K 掉 2.27 pp（Qwen2.5-3B），论文未单独讨论；其余 6 个模型在 −0.08 到 +0.60 之间。

### 6.4 和 GRPO 比：换数据集时更稳（Table 4）

| 方法 | MMLU-Pro | GPQA-M | GPQA-D | Super<br>GPQA | Live<br>Bench | AGIEval | GSM8K | ARC-C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 44.20 | 36.16 | 33.84 | 28.43 | 51.33 | 59.65 | 92.65 | 90.96 |
| GRPO（LoRA） | 48.33 | 35.71 | 33.84 | 30.77 | 51.36 | 60.07 | 93.18 | 91.21 |
| **Q-NeuS** | **48.53** | **36.38** | **36.87** | 29.54 | **51.96** | 59.28 | **93.25** | **91.64** |

*原论文 Table 4：Qwen3-8B，双方都只用 MMLU-Pro 训练集训练，直接测其余基准（Accuracy，%）；粗体为列内最优。*

- 域内（MMLU-Pro）：GRPO 44.20 → 48.33（+4.13），Q-NeuS 44.20 → 48.53（+4.33），基本打平（+0.20 pp）。
- 7 个没见过的基准里 Q-NeuS 赢 5 个：GPQA-M（36.38 vs 35.71）、GPQA-D（36.87 vs 33.84，+3.03 对 0.00）、LiveBench（51.96 vs 51.36）、GSM8K（93.25 vs 93.18）、ARC-C（91.64 vs 91.21）；输 2 个：SuperGPQA（29.54 vs 30.77）、AGIEval（59.28 vs 60.07）。
- 作者的解读：GRPO 学到的是源域上固定的一组参数更新，换分布容易水土不服；Q-NeuS 的主模型没动，每个新 query 到来时由激活现算干预——干预模式随题变，跨数据集更稳。
- 顺带看一眼这个 GRPO 基线有多重：TRL `GRPOTrainer` + DAPO loss，LoRA（r=16、α=32、dropout 0.05、all-linear），lr 1e-5，1 epoch，每题 4 个生成、温度 1.0、`max_completion_length 16`，奖励只有 correctness（`configs/lora/qwen3-8b.json`）。

### 6.5 学科级：13/14 学科提升（Table 5）

| 学科 | Base Acc | Fix ∆ | GRPO ∆ | Q-NeuS ∆ |
| --- | ---: | ---: | ---: | ---: |
| Bio. | 70.34 | −1.38 | +2.07 | +3.45 |
| Bus. | 33.96 | −1.26 | +13.84 | +5.03 |
| Chem. | 25.11 | −0.44 | +11.45 | +7.49 |
| CS | 50.00 | +1.22 | +3.66 | +1.22 |
| Econ. | 60.59 | +1.76 | +4.12 | +5.88 |
| Eng. | 43.59 | +3.59 | +1.54 | +3.59 |
| Health | 53.94 | +1.21 | +6.67 | **+13.94** |
| Hist. | 58.44 | −1.30 | −1.30 | +1.30 |
| Law | 32.58 | −0.90 | −0.45 | +4.07 |
| Math | 36.53 | +2.58 | −0.74 | −0.74 |
| Other | 42.47 | +0.54 | +5.91 | +4.30 |
| Phil. | 38.61 | 0.00 | +2.97 | +2.97 |
| Phys. | 41.38 | −0.77 | +3.07 | +2.30 |
| Psych. | 60.25 | 0.00 | +4.35 | +5.59 |
| **Avg.** | **44.20** | **+0.45** | **+4.13** | **+4.33** |

*据原论文 Table 5 转置：Qwen3-8B 在 MMLU-Pro 各学科的 Base Accuracy（%）与三种方法的 ∆（pp）；粗体为 Q-NeuS 列最大值（Overall 即 Avg. 行）。*

- Q-NeuS 14 个学科里 13 个提升，只有 Math −0.74；最大 Health +13.94，其次 Chem +7.49、Econ +5.88、Psych +5.59、Bus +5.03。
- Fix 只有 6 个学科正收益、2 个持平、6 个下降（均 +0.45）。
- GRPO 11 个学科提升，但 Hist −1.30、Law −0.45、Math −0.74 三个下降；Q-NeuS 在这三科是 +1.30、+4.07、−0.74——只有 Math 没救回来。
- 平均分 Q-NeuS 48.53（+4.33）只比 GRPO 48.33（+4.13）高 0.20 pp：优势不在均值，而在「收益面更宽」。

### 6.6 消融：三项 reward 都有用，采样比例 60% 最好

奖励消融（Qwen3-8B / MMLU-Pro，基线 44.20%）：

| 变体 | λc | λm | λs | Acc. (%) | ∆ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 去掉边际项 | 1.0 | 0 | 0.1 | 48.04 | +3.84 |
| 去掉强度项 | 1.0 | 1.0 | 0 | 47.83 | +3.63 |
| 去掉边际项和强度项 | 1.0 | 0 | 0 | 47.50 | +3.30 |
| **Full Neu-GRPO** | **1.0** | **1.0** | **0.1** | **48.53** | **+4.33** |

*据原论文 Table 6：λc / λm / λs 是正确性、边际、强度三项的权重。*

- 只留正确性（47.50，+3.30）→ 加边际（48.04，+3.84）或加强度（47.83，+3.63）→ 三项齐全最好（48.53，+4.33）。相对 Full：边际约贡献 +0.49，强度约贡献 +0.70，两项合计 +1.03。
- 论文的解读：正确性相同（都对或都错）时，边际项还能把 4 个 rollout 分开；强度项压住「无脑放大」。

采样比例 $\rho$（Qwen3-8B / MMLU-Pro）：

| 采样比例 | Acc. (%) | ∆ (pp) |
| --- | ---: | ---: |
| 0%（Base） | 44.20 | +0.00 |
| 10% | 46.76 | +2.56 |
| 20% | 47.13 | +2.93 |
| 30% | 47.38 | +3.18 |
| 40% | 48.24 | +4.04 |
| 50% | 48.16 | +3.96 |
| **60%** | **48.53** | **+4.33** |
| 70% | 48.29 | +4.09 |
| 80% | 48.29 | +4.09 |
| 90% | 46.80 | +2.60 |

*据原论文 Table 7 转置。*

- 10%–90% 全部高于 Base；40%–80% 稳定在 +3.96 到 +4.33；60% 最好；90% 回落到 +2.60。
- 论文的解释：采样率太低覆盖不够，太高（90%）则 rollout 间的多样性下降，对比信号变差。读代码可以补一句：4 份掩码是按「打乱后连续切段、不够再随机补采」构造的，$\rho=90\%$ 时第二份起就得靠补采凑数，4 份掩码必然高度重叠——组内差异被抹平了。

### 6.7 案例研究：同一学科的化学题，Q-NeuS 给出不同的 neuron（Figure 4）

![Figure 4：Fix 与 Q-NeuS 的案例研究]({{ site.baseurl }}/img/in-post/qneus/fig4-case-study.png)
*原论文 Figure 4：5 个 query 下 Fix 与 Q-NeuS 的 Top-100 被调制 neuron 两两重叠率（左、中），5 道题的内容与正确率（右）。Q1 原化学题、Q2 语义改写、Q3 同科不同概念、Q4 相关学科 Math、Q5 无关学科 Economics。*

- Fix：Q1 = Q2 = Q3 完全相同（两两重叠 1.00）——它只看学科，三道化学题拿的是同一套 neuron；对 Q1 答对，Q2、Q3 都答错。
- Q-NeuS：Q1–Q2 0.96（改写几乎是同一套）、Q1–Q3 0.88（同科但概念不同，已有分化）、Q1–Q4 0.81（相关学科）、Q1–Q5 0.45（无关学科）。语义关系越远、重叠越低，区分度比 Fix（1.00 / 0.79 / 0.67）清晰得多。
- 正确率：Q-NeuS 5/5，Fix 1/5。
- 附录 C（Figure 7）把 layer 1 / 15 / 18 的重叠矩阵分别画出来：这种 query 级重叠模式也随层变化，与预实验的逐层结构一致。

### 6.8 参数效率（Table 8）

| 模型 | Gate 参数 | 占主模型 | BF16 存储 |
| --- | ---: | ---: | ---: |
| Qwen2.5-3B | 45.17M | 1.46% | 90.34MB |
| Qwen3-4B | 39.92M | 0.99% | 79.85MB |
| Qwen3-8B | 50.41M | 0.62% | 100.83MB |
| Qwen3-14B | 71.39M | 0.48% | 142.78MB |
| Qwen3-32B | 104.95M | 0.32% | 209.91MB |
| Ministral3-8B | 58.80M | 0.69% | 117.61MB |
| Ministral3-14B | 67.19M | 0.50% | 134.39MB |

*原论文 Table 8：共享 Query-Adaptive Gate 的参数量、占主模型比例与 BF16 权重体积。*

- Gate 只有 39.92M–104.95M 参数（BF16 下 79.85–209.91MB），占主模型 0.32%–1.46%；模型越大占比越低。
- 如果每层各配一个独立 Gate，参数会多 34–64 倍。
- 复算一下 Qwen3-8B 的 50.41M：$d_{\mathrm{ff}}=12288$、36 层，`fc1` 权重 (12288+32)×2048 加 `fc2` 权重 2048×12288 加两个 bias（2048 + 12288）加层嵌入 36×32，合计 50,412,672，与 Table 8 对得上。

## 7. 和 PPlug 放在一起看：「冻结主模型 + 小插件」的两种插法

| 维度 | PPlug（ACL 2025） | Q-NeuS（arXiv 2026） |
| --- | --- | --- |
| 冻结的主模型 | Flan-T5-XXL（11B） | Qwen2.5-3B、Qwen3-4B/8B/14B/32B、Ministral3-8B/14B |
| 可训练插件 | 问题 BGE + 两个 MLP + 指令向量，约 1.49 亿 | 共享 Query-Adaptive Gate，39.92M–104.95M（0.32%–1.46%） |
| 插件改哪里 | T5 输入层两个新增占位符的嵌入 | 每层 FFN `down_proj` 之前的 hₗ，逐 neuron 乘 c ∈ [1, 1.7] |
| 看什么来算 | 用户历史（离线向量表）+ 当前输入 | 当前 query 自己激起的内部激活 |
| 怎么训 | 答案 token 的交叉熵 | Neu-GRPO：同题 4 个神经元掩码 rollout 的组内相对 reward |
| 下游形态 | LaMP 个性化（分类 + 自由生成） | MMLU-Pro 等选择题（只看最后位置选项 logits） |

- 两篇都是「大模型一个参数不动，只训一个小插件」；差别在插件**改的是哪里**：PPlug 把外部历史压成 1 个向量塞进输入层的 2 个新位置；Q-NeuS 不碰输入，读内部激活、在每层 FFN 里乘一个逐 neuron 的放大系数。
- 两者都靠「梯度穿过冻结的 LLM」训插件（冻结指不改参数，不是不反传），只是训练信号不同：PPlug 用答案交叉熵，Q-NeuS 用组内相对 reward 的强化式目标。
- 之前几篇：[Memorilla]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/)、[Persona-CAPS]({{ site.baseurl }}/2026/12/28/persona-caps-illustrated/)、[PPlug]({{ site.baseurl }}/2026/12/29/pplug-illustrated/)。

## 8. 局限，与读代码时容易忽略的细节

**论文自己承认 / 数据能看出的局限：**

- **评测集中在选择题**：MMLU-Pro、SuperGPQA、WildSci 都是看最后位置选项字母 logits 的多选题，rollout 和评测都不是自由生成（README 里跨数据集的 AGIEval、LiveBench 也按选项抽取）；GSM8K（短答案）上 Qwen2.5-3B 掉了 2.27 pp。
- **跨域最弱在 LiveBench**：2 胜 1 平 4 负；作者归因分布偏移——coding、data analysis 这类任务不在 MMLU-Pro 的学科空间里。
- **训练依赖学科标签**：推理不用标签，但候选集与「同科 batch」都要用训练集的 subject 标注。
- **涨得并不悬殊**：Qwen3-8B 上平均分比 GRPO 高 0.20 pp（48.53 vs 48.33），优势更多体现在「14 个学科里 13 个提升」的覆盖面上。
- **超参只在一个模型上扫过**：Table 6、Table 7 的消融只在 Qwen3-8B 上做；τ、ρ、K 没有逐模型调。

**读代码时容易忽略的细节（据公开仓库）：**

- **只改最后一个 token**：hook 里 `mlp_input[:, -1, :]`——每个前向只改序列最后一位（预填充 = 最后一个 prompt token；若逐 token 解码，则是当前生成的 token）。代码注释说克隆全量 MLP 输入在长 prompt 下要多花几十 MiB，24 GiB 的卡可能撑不住。预实验、候选集提取也都是 last token。
- **初始几乎不干预**：`fc2` 权重 std 1e-4、bias 恒 −4.0，初始 $c \approx 1.013$——Gate 从「接近 Base」开始学。
- **低重叠掩码**：`make_low_overlap_masks` 把候选集打乱后连续切 K 段分给 4 个 rollout（不够就随机补采），刻意压低组内重叠；论文式 (8) 只说采样子集。每样本抽取数量是 `max(1, int(len(neurons) * ρ))`（与 $\lfloor \rho \lvert S \rvert \rfloor$ 一致，但至少 1 个）。
- **rollout 不是生成**：单次前向 + `logits_to_keep=1`（模型支持时）取最后位置 logits，只在选项字母 token（`" A"`…`" J"`，须为单 token）上做 softmax 和采样；$\pi$ 只定义在这 10 个选项上，不是全词表。
- **策略梯度很素**：没有 KL、没有 ratio / clipping、没有参考模型；`advantages` 用 `std(unbiased=False)` 加 1e-8，4 个 reward 相同时优势全 0；每个 rollout 单独 backward（`loss / len(rollouts)`）。
- **选 best 用全量干预**：每个 epoch 末在验证集 `set_full_intervention()`（所有层所有 neuron 乘 $c$，不再掩码）测准确率；`best_gate_network.pt` 只保存 `validation_intervention_scope = "all_neurons"` 且验证分严格更高的 checkpoint；测试集 `--mode both` 同样全量干预 + 选项 argmax。
- **候选集元数据校验很严**：`train.py` 会核对候选集的模型名、revision、层数、激活维度、阈值、max_length、dtype 和训练集 sha256，任何一项对不上直接报错——换模型 / 换划分必须重跑 `candidate_neurons`。
- **加载细节**：tokenizer 左 padding、左截断，`pad_token` 缺省回退 `eos`；超长样本直接过滤进 `excluded_*.json`；`final_logits_only: "auto"` 且始终 `use_cache=False`。Ministral3 要走专门的 adapter：依次尝试 `Mistral3ForConditionalGeneration` / `AutoModelForImageTextToText` / `AutoModelForVision2Seq`，FP8 权重先 `FineGrainedFP8Config(dequantize=True)` 反量化，再在 `language_model` 里 BFS 找带 `mlp.down_proj` 的 layers。
- **两个 Base 不是同一组数**：Table 1 的 31.56% 与 Table 2 的 31.43%（都是 Qwen2.5-3B / MMLU-Pro），论文未解释。
- **Fix 基线同样只改最后一个 token**：`intervention_multi_layer.py` 里 `modified_input[i, -1, top_indices] *= top_coef`，Top-100 乘 1.5、其后 400 个乘 1.2；与 Q-NeuS 共用同一个 down_proj hook 位置，比较是公平的。

## 9. 小结

Q-NeuS 的想法可以压成三句话：

1. **冻结 LLM，在每个 Transformer 层的 FFN 中间激活 $h_l$ 上乘一个逐 neuron 的系数** $c_{l,j}=1+0.7\sigma(g_{l,j}) \in [1, 1.7]$——只放大、不抑制；系数由跨层共享的小 Gate 从当前 query 的激活现算，层与层只差一个 32 维层嵌入。
2. **训练靠 Neu-GRPO**：每道训练题看 4 个「每层抽 60% 候选神经元、彼此低重叠」的干预 rollout，reward = 正确 + 边际 − 0.1×强度，组内标准化后只更新 Gate。
3. **7 个模型 × 3 个基准 21 格全涨（+1.07 到 +6.94 pp）；MMLU-Pro 训练的 Gate 跨 7 个基准 49 格里 35 升 4 平 10 降；Gate 只占主模型 0.32%–1.46% 的参数。**

| 项目 | 设置 |
| --- | --- |
| 主模型 | Qwen2.5-3B、Qwen3-4B/8B/14B/32B、Ministral3-8B/14B；全部冻结 |
| 调制位置 | 各层 FFN 的中间激活 hₗ（down projection 之前）逐 neuron 乘 cₗ 后送回原 down projection；每层只改最后一个 token |
| Gate | LayerNorm(hₗ) + 层嵌入 eₗ（32 维）→ fc1（`d_ff`+32 → 2048）→ SiLU → fc2（2048 → `d_ff`）→ c = 1 + 0.7σ(g)；全层共享；fc2 初始 bias −4.0 |
| 候选集 | 每学科每层：训练集平均激活超过 τ = 0.1 的全部 neuron |
| rollout | 每题 K = 4 个；每层每样本抽 ⌊0.6·∣S∣⌋ 个，打乱后连续切段（低重叠）；单次前向，对选项字母 softmax 采样 |
| reward | R = 正确 + 1.0·边际 − 0.1·强度；边际 = log π(y∣q) − max log π(a′∣q)；强度 = 掩码内 (c−1)² 的均值 |
| 优化 | 组内标准化优势 A；loss = −mean A·log π；Adam lr 1e-4、batch=1（同科）、最多 3 epochs、grad clip 1.0；bf16；A800 |
| 选择 | 验证集每 epoch 全量干预（所有层所有 neuron）测准确率，存最高 |
| 评测 | 选项字母 logits 取 argmax；指标 Accuracy；70/10/20 划分（seed 42） |

如果只记一张图，就记那张共享 Gate 示意图：同一个约 50M 的小网络服务所有层，读当前 query 的激活，给每个 FFN neuron 一个 1 到 1.7 之间的系数——把「调哪些 neuron、放大多少」从人手定死，变成按 query 现算。

**参考**

- Pan, Y., Wu, J., Ma, Y., Chen, X., Zeng, X., Wang, X., Zhang, Y., Zhang, Y., Tian, Y., Pan, J., & Zhou, H. *Query-Adaptive Neuron Steering for LLMs*. arXiv:2610.14519v1 [cs.LG], 2026. <https://arxiv.org/abs/2610.14519>
- 代码：<https://github.com/YanxiP/Q-NeuS>
- Shao, Z., et al. (2024)（DeepSeekMath：GRPO 出处）；Hu, E. J., et al. (2022)（LoRA）；Rimsky, N., et al. (2024)（CAA）；Li, K., et al. (2023)（ITI）；Wang, Y., et al. (2024)（MMLU-Pro）；Du, X., et al. (2026)（SuperGPQA）；Liu, T., et al. (2026)（WildSci）。
- 图源：Figure 1–5 来自原论文；其余两张（Gate 结构、Neu-GRPO 流程）为自绘 SVG。
