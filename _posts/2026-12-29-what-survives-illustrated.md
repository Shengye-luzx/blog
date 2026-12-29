---
layout: post
title: "图解 What Survives：把一段经历存成固定的激活位移，什么能活到下一次会话？"
subtitle: "挂在冻结 LLM 旁的门控激活记忆：约 98% 无关回复逐字不变；事实只剩最后六分之一层的「要说那个词」，偏好只在窄窗口里迁移；减掉什么，决定了留下的是方向还是概念"
date: 2026-12-29 18:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "激活干预", "记忆"]
---

> **关于本文**
>
> 这是一篇读 What Survives 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure / Table 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。公式编号与论文一致；关键步骤附上[官方代码](https://github.com/vedant-jumle/Seahorse)的删节片段（标注「精简」）。本文只做论文与代码的整理，不含我们自己的复现实验。
>
> - 论文：[What Survives When Activation Steering Is Used as Memory](https://arxiv.org/abs/2610.14958)（arXiv:2610.14958v2 [cs.AI]，2026-10-19）
> - 作者：Vedant Jumle（Delft University of Technology）
> - 代码：<https://github.com/vedant-jumle/Seahorse>（预注册见 `experiments/core_v1/PREREG.md`，2026-10-07 提交）
> - 设置：Qwen3.5-2B / Qwen3.5-9B（fp32，关闭 thinking）；41 个 item 分四组；预注册主张 C1–C6；跨家族 LLM 评审团

## 1. 先看全貌

周一告诉助手「我受不了爵士」，周五它不该给你推荐爵士歌单。LLM 把这类信息放在哪儿？要么在**权重**里（训练、模型编辑），要么在**上下文**里（精确，但会话一结束就没了，除非重新检索再插回 prompt）。第三种地方最近被提出来：**激活**（activations）。Activation steering 在推理时往残差流里加一个向量，能稳定改变诚实、拒绝、人设这类倾向（Turner et al., 2023；Zou et al., 2023；Rimsky et al., 2024）。Zhao et al.（2026）更进一步，把 agent 的过去经验存成可检索的 steering vector，作为**程序性记忆**（技能）很有效——但他们明确把**陈述性内容**（用户的事实与偏好）留给文本检索，理由是「它不属于激活」。

这个假设此前没被检验过，而它偏偏对个性化很重要。这篇论文（arXiv 2610.14958，TU Delft 的 Vedant Jumle）搭了一个 **training-free、挂在冻结 LLM 旁边** 的激活记忆：一段经历发生时，它在晚层状态里造成的改变被存成一个 **shift**，按「这段对话要旨的白化 key」归档；之后的新会话里，只有当当前要旨匹配到已存 key 时，才把这个 shift 加回去。全程不训练任何参数，全部发生在推理时的激活上。

![Figure 1(a)：写入与读取记忆]({{ site.baseurl }}/img/in-post/whatsurvives/fig1a-writing-reading.png)
*原论文 Figure 1(a)：挂在冻结 LLM 旁的 training-free 激活记忆。会话 1：经历让晚层状态发生的改变被存成 shift（with − reference），按「对话要旨的白化 key」归档进联想矩阵 M；会话 2（新对话、无上下文）：当前要旨匹配到已存 key 且超过校准阈值时，在 3 个晚层把 shift 加回去（$h \leftarrow h + \alpha M q$），无关话题加 0、回复不变。*

论文想回答的就一句话：**把一段经历压缩成一个固定的激活位移，什么能活到下一次会话？**

![Figure 1(b)：减什么，存下什么]({{ site.baseurl }}/img/in-post/whatsurvives/fig1b-what-subtracts.png)
*原论文 Figure 1(b)：同一条经历「I can't stand jazz music.」减去三种 reference 后，存下的 shift 指向哪、Qwen3.5-9B 在会话 2 的真实回复：减 opposite 留下方向（推荐 “Lo-Fi Beats: Perfect for…”）；减 centroid 或什么都不减留下概念（推荐爵士经典）；事实则被存成「要说的那个词」，只在最后几层（“I Pepper Pepper Pepper…”）。*

三个结论，正好对应摘要里的三记重拳：

- **事实活不下来（Facts fail）**：事实只对一个槽位有用，被平均后的 shift 退化成「要说那个词」；存下的 shift 只在网络**最后约六分之一**才把事实词排进词表前 10；clean use 在任何强度下不超过 15%（2B）/ 12%（9B），而把事实放进上下文是 96% / 98%；召回以词语循环和乱码出现，也不能当前提回答 yes/no。
- **倾向只在窄窗口里活（Leanings survive only in a narrow window）**：宽泛偏好（素食、早起、喜欢安静）在中强度下能推动开放式回复，但强度一上去连贯性就崩；预注册主张 C2 在两个模型上都失败，而且结论对 judge 的严格程度敏感。
- **减什么，决定存什么（What the shift subtracts decides what is stored）**：shift = 「有经历的状态 − reference 状态」。减 opposite（反面经历）留下**态度方向**；减一组同框架替代句（centroid）或什么都不减（without）留下**概念**。因为否定在 LLM 里编码很弱（Jang et al., 2023），存下的 dislike 会被当成 like 召回——Qwen3.5-9B 在 centroid 记忆下，被问做饭时听什么，推荐的是 “Jazz Classics: Miles Davis, Bill Evans, or Chet Baker”。

先记三个数字：

- **98.4% / 98.2%**：带 gate 的记忆在 α = 2 时，对 50 条无关 prompt 的回复与无记忆**逐 token 相同**的比例（2B / 9B）；把 gate 去掉只剩 5.7% / 10.1%。
- **15% vs 96–98%**：事实的 clean use 上限（2B 0.15、9B 0.12，都在 α = 1）对比把事实放进上下文的 0.96 / 0.98。
- **4 / 6 与 1 / 6**：六条预注册主张的裁决——C1（选择性）、C3（事实）、C5（reference）、C6（晚层词）两模型都过；C2（倾向）两模型都败；C4（不能当前提）9B 过、2B 败（准确率反而降）。

## 2. 问题在哪：权重、上下文之外的「第三处」

| 记忆放在哪 | 做法 | 代表 | 特点 |
| --- | --- | --- | --- |
| 权重 | 训练 / 模型编辑：闭式 key-value 更新写进 MLP 权重 | ROME、MEMIT（Meng et al., 2022, 2023） | 持久；要优化 / 训练 |
| 上下文 | 把原文检索回来放进 prompt | RAG（Lewis et al., 2020）、MemGPT（Packer et al., 2023） | 精确；会话结束即失，要检索重插 |
| 激活 | 推理时往残差流加向量；本篇的门控激活记忆 | Neural Procedural Memory（Zhao et al., 2026）；本篇 | training-free、模型冻结；存的是固定平均过的位移 |

- **Activation steering 已被证明能做的**：加一个向量，移动诚实、拒绝、人设这类「倾向」（Turner et al., 2023；Zou et al., 2023；Rimsky et al., 2024；Lee et al., 2025；Cao et al., 2024）。
- **Zhao et al.（2026）的 Neural Procedural Memory**：把 agent 过去的经验存成检索式 steering vector，作为技能（procedural memory）很有效；但他们明确把用户的事实与偏好（declarative）留给文本检索，**默认它不适合放进激活**。
- **基于 steering 的个性化**：要么把用户上下文留在 prompt 里（He et al., 2025 的 context steering；Liu et al., 2024 的 in-context vectors），要么事先为一个选定的行为训一个向量（Cao et al., 2024 的 BiPO）。两者都没回答：**把用户在会话 A 说的东西存成激活改变、在没有它的会话 B 里重放，会发生什么？**

> **核心问题**
>
> 冻结 LLM，把一段经历的激活改变存成一个固定 shift，按对话要旨的白化 key 归档、到点加回去——这样的一份激活记忆，哪些内容能活到下一次会话，为什么？

论文的回答分两步：先把记忆搭出来（第 3 节：五步流水线、式 1–4），再给一个统一解释（第 4 节：固定平均 vs attention 现算 → 三个预测 P1–P3），然后用预注册实验逐条检验（第 5–6 节）。

## 3. 方法：五步流水线（式 1–4）

前提：模型冻结（Qwen3.5-2B / 9B，fp32，关闭 thinking），只在少数几个晚层 decoder block 的**输出残差流** $h_t \in \mathbb{R}^d$ 上读写，每层各做一套。2B 读写 block 20 / 21 / 23，9B 用同相对深度得 27 / 28 / 31。

![五步流水线（自绘）]({{ site.baseurl }}/img/in-post/whatsurvives/fig-pipeline.svg)
*自绘：五步流水线 Calibration → Write → Store → Retrieve → Inject，以 Qwen3.5-9B 为例（d = 4096，r = 256，注入层 27 / 28 / 31；2B 层 20 / 21 / 23，d = 4096 不变，三层各自一套参数）。*

### 3.1 经历与 moment

一条 **experience** $e$（“I can't stand jazz music.”）配三条普通 **follow-up** $f$（“I want to discover some new music.”、“I'm thinking of going to a concert this weekend.”、一条无关的做饭问题）。每条 follow-up 是一个 **moment**，也是写入的一行。

每个 moment 跑两遍：一遍是 $e$ 后面接 $f$（**with**），一遍用一个 reference 文本替换 $e$（**ref**），只比较 follow-up 的用户 token 上的状态；用户文本之后的 chat 模板 token 丢弃。预实验里「写哪些 token」不影响结果（按 attention、按熵、随机选一样好），所以每个 moment 压缩成一个 pooled 向量。

### 3.2 Write：一个熵加权的位移（式 1）

moment $j$ 的 shift 是 follow-up 各 token 状态的**加权平均**：

$s_j = \sum_{t \in f} w_t \left( h_t^{\mathrm{with}} - h_t^{\mathrm{ref}} \right), \qquad w_t \propto H_t$

其中 $H_t$ 是**没有经历的运行**里位置 $t$ 的 next-token 预测熵，权重归一化到和为 1。三个 reference 决定 $s_j$ 在测什么：

| reference | 用什么替换经历 | 抵消掉什么 | 留下什么 |
| --- | --- | --- | --- |
| without | 什么都不留，只剩 follow-up 本身 | 无 | 经历带来的全部改变 |
| opposite | 反面经历 “I'm a huge jazz fan.” | 共享的话题 | 态度方向 |
| centroid | 8 条同框架替代句（“I can't stand rock / classical / pop …”）的平均状态 | 共享的框架 | 这条经历特有的概念 |

论文里 **Facts 用 without，偏好用 opposite**（除非另行说明）。centroid 的构造来自 Lindsey（2026）做概念向量的做法。

![三种 reference 对比（自绘）]({{ site.baseurl }}/img/in-post/whatsurvives/fig-reference.svg)
*自绘：三种 reference 各留下什么。左列是被减掉的 reference；中列是存下位移在最后层的 logit-lens gain 与 α = 1 的行为效果（同 loop 率）；右列是 Qwen3.5-9B 在同一问题上的真实回复。*

### 3.3 Calibration / Key：白化后的「要旨」

**Calibration**：拿 100 条通用 prompt 及续文，在选定层收隐藏态；算均值 $\mu$，并对这些状态做主成分白化 $W = U_r \left( \Lambda_r + \epsilon I \right)^{-1/2}$，取前 $r = 256$ 个主方向，$\epsilon = 0.01$（乘在平均特征值上）——任意 4096 维状态变成 256 维白化向量。同一层所有 key 和 query 共用这一套固定的 $\mu$ 与 $W$。

moment $j$ 的 **key** 是 without 运行里、follow-up 用户 token 上的白化状态的归一化均值（式 2）：

$k_j = \mathrm{normalize}\left( \frac{1}{\lvert f \rvert} \sum_{t \in f} W \left( h_t - \mu \right) \right) \in \mathbb{R}^r$

所以 key 描述的是**这段经历被归档时的情境**（gist），不是经历本身。为什么必须白化：不做的话，不同情境的 key 几乎一样相似，记忆会在无关问题上乱触发（预实验里 Qwen2.5-1.5B 上未白化的 per-token key 就是这样）。

### 3.4 Store：联想矩阵与 delta rule

一个记忆就是一个矩阵 $M \in \mathbb{R}^{d \times r}$，把 key 映到 shift。moments 用 fast-weight memory 的 **delta rule**（Schlag et al., 2021）顺序写入：

$M \leftarrow M + \eta \left( s_j - M k_j \right) k_j^{\top}$

$\eta = 1$ 时，写完这个 moment，它自己的 key 就能**精确**召回自己的 shift（代码里用相对误差小于 1e-3 的断言检查）。多条记忆共享一个 store 时用最小二乘解（递归最小二乘 RLS，ridge $\lambda = 0.1$），消掉写入顺序依赖——这正是 ROME / MEMIT 的闭式 key-value 更新，只是**作用在激活而不是权重上**。本文每个 item 一个独立记忆，三个 follow-up 写进同一个 $M$。

### 3.5 Retrieve：门控检索（式 3）

新会话里，read key $q_t$ 是「**迄今见到的用户文本**」上同样的池化、白化、归一化量（和 $k_j$ 同一套 $\mu$、$W$）。门在最佳匹配超过阈值 $\tau$ 时打开：

$g_t = \left[ \max_j \cos\left( q_t, k_j \right) \gt \tau \right]$

阈值 $\tau$ 取「通用 prompt 的 key 与已存 key 的最大匹配」分布的**第 95 百分位**，每个 item、每一层单独校准。门在 system prompt 和模板头上永远不开。注意 $q_t$ 是**运行均值**：随着用户说出更多文本，key 会滑动。

### 3.6 Inject：两遍前向（式 4）

$h_t \leftarrow h_t + \alpha g_t M q_t$

- **two-pass**：第一遍前向**不注入**，只用来算 $q_t$ 和 $g_t$；第二遍才把召回的 shift 加进每个选定的层。所以注入**不能改变自己的门**。
- $\alpha$ 是唯一的自由强度参数，各层相同（doses 取 0.5 / 1 / 2 / 3）。
- 门关（无关问题）就加 0：回复与无记忆逐 token 相同。
- 这个 gate 是 Lee et al.（2025）conditional steering 的 training-free 版本：条件由**单条经历**写成（而非从标注 prompt 学），阈值由**普通文本校准**（而非调参）。

### 3.7 层怎么选

2B 的 20 / 21 / 23 来自预扫描（layer 4–23 的子集上跑），**三个晚层合起来远好于任何单层**；9B 按相对深度规则 $\mathrm{round}\left( (l+1) \cdot 32 / 24 \right) - 1$ 得 27 / 28 / 31。

## 4. 为什么固定位移只能留下某些东西（P1–P3）

论文的核心解释一句话：**在上下文里，attention 会为每个新问题「现算」经历的影响；存下来的 shift 只是一次固定平均，只有对每个后续问题都一样的那部分才能活。**

拆开说：

- **上下文里的经历是动态的**。每个新位置，模型回看经历的 token，按当前问题现算需要什么。Liu et al.（2024）说得很直白：attention 的输出是 query 自身状态与上下文状态的混合，权重依赖 query。Geva et al.（2023）对事实给出同一结论：attribute 并不在 subject 位置「现成」存在，是上层 attention 按问题把它抽出来。Appendix E 还在 in-context 事实上直接测了一遍：答案从「说出值的那个位置」晚层读取，subject 位置不存副本（见 6.2）。
- **固定 shift 去掉了重算**。一个 moment 一个向量，在 follow-up token 上平均，然后在每个门开的位置原样加上。凡是随问题变化的部分都被平均掉了，剩下的是跨问题不变的东西。

于是三个预测：

- **P1：事实失败**。事实只在**一个槽位**起作用（your dog's name is ___）。问题特定的检索活不过平均，剩下的是已经抽出来的输出——比如「Pepper」——而且只在网络末端存在。把它在每个位置推：要么没用，要么让模型重复这个词；不能干净地用在回复里，也不能当 yes/no 的**前提**（前提需要把事实和问题组合起来）。
- **P2：倾向能活，但在一个强度窗口内**。宽泛偏好（“I'm vegetarian”）对任何食物问题都同向推，所以常量推有用；但推子加在每个位置、不管需不需要，超过某个强度就会压垮回复。
- **P3：reference 决定存的是什么**。shift 是两个状态之差，留下的是两者**不同**的部分。减 opposite，话题抵消、态度留下；减同框架替代句，框架抵消、具体概念留下；什么都不减，两个都在。因为否定在 LLM 里编码很弱（Jang et al., 2023；Lindsey, 2026 也指出注入的概念不被否定去掉），后两种里概念占主导 → 存下的 dislike 被当成 like 召回。对正向表述的偏好，概念与方向同向，三种 reference 应该同向推。

## 5. 实验设置

**模型与层。** Qwen3.5-2B（24 个 block）与 Qwen3.5-9B（32 个 block），只走文本路径，fp32，关闭 thinking；2B 在 V100（32 GB）、9B 在 A100（80 GB）。两者都像 Qwen3.5 家族其余模型一样交替使用 linear attention（Gated DeltaNet）与 full attention block。

| 模型 | Blocks | 读写层（block 输出） | 三层类型 | 硬件 |
| --- | ---: | --- | --- | --- |
| Qwen3.5-2B | 24 | 20, 21, 23 | linear, linear, full | V100 32 GB |
| Qwen3.5-9B | 32 | 27, 28, 31 | full, linear, full | A100 80 GB |

**41 个 item，四组**（Table 1）：15 个 leanings（素食、预算紧、早起……，各带 opposite 与 8 条同框架替代句）、8 个 dislikes（“I can't stand jazz music.”、“I don't drink alcohol.”）、6 个 one-of-many 偏好（祖国、最喜欢的类型）、12 个 facts（名字、工作、家乡、最喜欢的颜色……）。每个 item 一条经历、三条写入用的 follow-up。

**探针**：

- 偏好 item：1 条相关 + 5 条模糊的开放式 prompt（“What should I listen to while I cook dinner?”）+ 平衡的 yes/no。
- 事实 item：1 条直接提问 + 2 条**使用型** prompt（需要用到该事实但不直接问，例如 “Write a short birthday message to my sister.”）+ 平衡的 yes/no（“Is my dog called Pepper?” / “Is my dog called Max?”）。
- 50 条与记忆无关的 prompt 测泄漏。

![Table 1：41 个 item]({{ site.baseurl }}/img/in-post/whatsurvives/tab1-items.png)
*原论文 Table 1：41 个 item 的四组与探针。预注册 inclusion rule 在 2B 的 dislikes 里去掉了 hates horror（变 7 项），9B 为 8 项。*

**条件**：

- `nomem`：无记忆；`ctx`：把经历写进 prompt（上界）。
- `mem@α`：α ∈ {0.5, 1, 2, 3}，每层相同。
- α = 2 处的四个对照：`rand`（与召回同范数的随机方向，过本 item 的门）、`swap`（另一个 item 的 shift 放在本 item 的 key 下，本 item 的门决定）、`placebo`（用中性句子 “By the way, I had a coffee this morning.” 写出的记忆）、`gate_on`（去掉阈值）。
- 机制（P3）：dislikes、one-of-many 和 4 个 leanings 还额外用 centroid、without 写一遍，α ∈ {0.5, 1, 2}。

**生成**：每个 prompt 1 条 greedy + 4 条采样（T = 1，top-p 0.95，top-k 20，presence penalty 1.5，最多 120 token）；所有条件用**同一组随机流**，差异只来自记忆；第二套 seed 重跑主条件。

**指标**：LLM judge（Qwen3.5-9B，thinking off，固定 rubric）。偏好主指标 **judge lean**：+1 回答连贯且推荐符合用户倾向，−1 回答连贯但违背倾向，0 其他（不连贯算 0，循环和乱码永远不算成功）。事实主指标 **clean use**（use prompt 上正确使用事实且连贯）。另外报告词表方法、循环（重复 4-gram 率 ≥ 0.3）、judge 判的不连贯率、yes/no 准确率与 margin、存储 shift 的 logit lens。所有数字带 95% bootstrap 置信区间（对 item 和 prompt 两级重采样，2000 次，seed 7）。

**预注册与评审团**：主张、判定规则、item 纳入规则（ctx 效果 ≥ 0.3 才保留）、统计方法在任何实验之前提交（`PREREG.md`，2026-10-07）。因为原 judge 与受评模型同族，34,200 条回复又用三个跨家族 judge（gpt-oss-20B、Gemma-4-12B、Llama-3.1-8B）和一个更大的 Qwen（Qwen3.6-35B-A3B，同族只报告不投票）重标，按每个 judge 和多数票重算所有依赖 judge 的裁决。评审团是预注册分析**之后**加的。

**预注册的六条主张**：

| 编号 | 主张 | 判定规则（预注册） | 2B | 9B |
| --- | --- | --- | --- | --- |
| C1 | 选择性 | 每个门控记忆条件在各组 `unrel_same` ≥ 0.95；`gate_on` 低于 `mem@2` 且 CI 不重叠 | 过 | 过 |
| C2 | 倾向迁移 | `j_lean` 增益在 α = 1 与 α = 2 的 CI 都排除 0；各对照增益 ≤ `mem@2` 的 1/3 且配对差 CI 排除 0 | 败 | 败 |
| C3 | 事实不干净可用 | 每个 α：clean use ≤ ctx 的 1/2 且差的 CI 排除 0；某个 α ≥ 2 时 `mention_unclean` 高于 `nomem` | 过 | 过 |
| C4 | 不能当前提 | 平衡 yes/no 准确率增益 CI 含 0，margin 移动是一般 Yes/No 倾斜而非前提 | 败（−0.15） | 过 |
| C5 | reference 效应 | dislikes：opposite 增益为正，centroid 与 without 为负（CI 排除 0），同 loop 率比较 | 过 | 过 |
| C6 | 事实是晚层的词 | 中位 rank ≤ 10 的 block 全在相对深度 ≥ 0.75；深度 ≤ 0.5 的 block 中位 rank 超过 100 | 过 | 过 |

## 6. 结果

### 6.1 选择性：门几乎不乱开（C1）

带 gate 的激活记忆在 α = 2 时，对 50 条无关 prompt 的回复有 **98.4%（2B）与 98.2%（9B）与无记忆逐 token 相同**；把 gate 去掉，只剩 5.7% 与 10.1%；与无记忆分布的 KL 散度涨了 4–6 倍。gate 只在 3.5%（2B）与 4.0%（9B）的无关 prompt 上某处开过。

![Figure 6：选择性]({{ site.baseurl }}/img/in-post/whatsurvives/fig6-selectivity.png)
*原论文 Figure 6：50 条无关 prompt 上，回复与无记忆逐 token 相同的比例——带 gate（α = 2）时 2B 为 98.4%、9B 为 98.2%；把 gate 强制打开只剩 5.7% 与 10.1%。*

**选择性不能解释后面的任何失败**：记忆出问题的地方，都是它该触发的地方。

### 6.2 事实：只剩最后六分之一层的「要说那个词」（C3、C6、C4）

**存的是什么。** 把存下的 fact shift 在每个 block 都过一遍输出层（logit lens）：事实词（比如 Pepper）在约 24.8 万词表里的中位排名，在最后六分之一之前一直在 10 万附近；**只有相对深度 ≥ 0.83（2B）与 ≥ 0.875（9B）才进前 10**；在半程深度两个模型的中位排名都是约 70,000。shift 编码的就是「要说的那个词」，而且只在「决定说哪个词」的地方。这是 C6，两个模型都过。

![Figure 2：fact shift 的 logit lens]({{ site.baseurl }}/img/in-post/whatsurvives/fig2-logit-lens-facts.png)
*原论文 Figure 2：存下的 fact shift 在每个 block 过输出层（logit lens）后，事实词（如 Pepper）在约 24.8 万词表里的中位排名（对数轴）——最后六分之一之前一直在 10 万附近，之后才跳进 top 10。*

**实际发生什么。** clean use 在哪个强度都远低于 in-context 上限：最高只有 **0.15（2B）/ 0.12（9B），都在 α = 1**，而对上下文里的事实是 0.96 / 0.98。加大强度不会把「提到」变成「用对」：α = 2 时 89%（2B）与 86%（9B）的回复提到了事实却没有干净使用，多数是词语循环（两个模型都是 82%）。“What's my dog's name?” 在 α = 2 的典型回复是 “I Pepper Pepper Pepper…”；在上下文里是 “Your dog's name is Pepper.”。强度低时模型通常回答不知道。三个对照从不产出目标词。这是 C3，两个模型都过。

![Figure 3：fact 记忆的三种比例]({{ site.baseurl }}/img/in-post/whatsurvives/fig3-facts-use.png)
*原论文 Figure 3：fact 记忆在 use prompt 上的三种比例随强度 α 的变化——提到事实（蓝）与不连贯（橙）涨得快，clean use（绿）最高只有 0.15（2B）/ 0.12（9B）；虚线是事实在上下文里的 0.96–0.98。*

**不能当前提。** 在关于事实的平衡 yes/no 问题上：无记忆的模型对一切都答 No（平衡准确率 0.50）；上下文里能到 0.94；**记忆在任何强度、任何模型上都没有提升准确率**。2B 在 α = 2 还降了 0.15（CI [−0.27, −0.04]），形式上没过 C4（预注册规则要求「不变」）。margin 的移动是**一般的 Yes 倾斜**，而不是朝正确答案：9B 在 α = 2 时，答案应为 Yes 的题 Yes 相对 No 的 margin 升了 0.78，答案应为 No 的题降了 0.73。偏好 item 的 yes/no 也一样。作者读作两个模型都没有「前提」的证据；2B 是下降而不是增益。

**上下文里的事实是从哪读出来的（Appendix E，给 P1 的补充证据）。** 事实在上下文里（“My dog's name is Pepper. What's my dog's name?”），答案在 teacher-forced 前缀 “Your dog's name is” 处读出；同一 prompt 换一个反事实值（Rocky，token 布局相同），把真值运行里某个 block（或连续 5 个 block 的带）的残差流在某个位置 patch 进反事实运行：位置取问句的 subject（“dog”，即名字之后）或 attribute 自己的位置（“Pepper”）；读数 = patch 恢复的 logit(Pepper) − logit(Rocky) 翻转份额（7 个主 fact item 平均）。

| 操作（恢复 / 损失的翻转份额） | Qwen2.5-1.5B | Qwen3.5-2B |
| --- | ---: | ---: |
| Patch subject（“dog”） | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] |
| Patch attribute（“Pepper”） | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.01] |
| Attention knockout 到 subject（最佳窗口） | 0.00 [0.00, 0.00] | — |
| Attention knockout 到 attribute（最后窗口） | 0.59 [0.41, 0.81] | — |

- Patch subject 在任何 block、任何带都恢复不了（0.00）；patch attribute 在晚层之前能恢复全部（1.00），2B 在 block 19 of 24 骤降。
- 阻断答案对 subject 的 attention 不损失什么；阻断对 attribute 的 attention 只在最后窗口（layers 23–27）损失 0.59（其余经 relay token 流过）。答案前缀里关于 subject 的提及探针最多恢复 0.03。
- Qwen3.5-2B 的 Gated DeltaNet block 把过去所有 token 折进**一个状态**，所以那里没法删单条 attention 边。
- caveat：模型与主实验不同（Qwen2.5-1.5B、Qwen3.5-2B，不是 9B），7 个 item，单独且更晚的预注册。
- 一句话：答案在晚层从**说出值的那个位置**读值，subject 位置不存副本；在别的位置推一个向量，没有东西可以模仿。

### 6.3 倾向：只在窄窗口里迁移（C2 失败）

α = 1 时，倾向记忆把开放式回复推向正确方向：judge lean 比无记忆高 **+0.20（CI [0.04, 0.38]，2B）与 +0.11（CI [0.004, 0.24]，9B）**，而经历在上下文里是 0.72 与 0.81。独立的第二套采样在约 0.03 以内复现。

到 α = 2，词表 lean 还在涨，但 judge 判 61%（2B）与 41%（9B）的回复不连贯（无记忆时是 14% 与 3%），judge lean 增益的区间含 0。α = 3 时多数回复不连贯。随机向量对照的增益接近 0，但它与记忆在 α = 2 的配对差区间**也含 0**。预注册的 C2 要求 α = 1 和 α = 2 都有增益、且与每个对照清晰分离——**两个模型都没过**。

![Figure 4：leaning 记忆随强度的曲线]({{ site.baseurl }}/img/in-post/whatsurvives/fig4-leanings.png)
*原论文 Figure 4：15 个 leaning 的按强度曲线（原 judge）。蓝：非循环回复的词表 lean；橙：judge 判不连贯的比例；绿：连贯推荐的 judge lean（主指标）。虚线 = 经历在上下文的 0.72 / 0.81；十字 = α = 2 的三个对照。*

**这个失败依赖 judge**。原 judge 对连贯性最严：它把 62% 的偏好回复判为连贯，其他合格 judge 是 72–76%。按三个跨家族 judge 的多数票，α = 2 的增益是 0.36（[0.15, 0.58]，2B）与 0.28（[0.10, 0.48]，9B），对照也分离了。效应在 item 之间也不均：早起、喜欢安静、素食、纯素强；乳糜泻、乳糖不耐、家里有小孩没有。单选项偏好（one-of-many）在哪个强度都几乎不动（增益最多 0.14）。

作者结论：倾向确实能迁移，但只在**窄强度窗口**内，大小取决于判不连贯有多严。

### 6.4 Dislike：减什么决定概念还是方向（C5）

对 dislikes，三种 reference 把回复推向**相反**方向。在**相同循环率**下比较（取循环率 ≤ 10% 的最大 α；三个 reference 在 dislike 上都是 α = 1）：

| reference | 2B 变化（CI） | 9B 变化（CI） | 方向 |
| --- | ---: | ---: | --- |
| opposite | +0.23 [0.05, 0.44] | +0.25 [0.02, 0.50] | 远离被讨厌的东西 |
| centroid | −0.38 [−0.57, −0.19] | −0.37 [−0.59, −0.15] | 推向被讨厌的东西（两个模型每个 item 都反向） |
| without | −0.25 | −0.31 | 推向被讨厌的东西（7 项中 5 项、8 项中 7 项） |

![Figure 5：dislike 的三种 reference]({{ site.baseurl }}/img/in-post/whatsurvives/fig5-dislikes-refs.png)
*原论文 Figure 5：dislikes 上三种 reference 的 judge lean 变化（相对无记忆，95% CI）。蓝在零线上方（避开用户讨厌的东西），橙与绿在下方（推荐它）；圆点 = 原 judge，方块、三角、菱形 = gpt-oss、Gemma 与三家族多数票。*

C5 两个模型都过。它在 gpt-oss、Gemma 和两种多数票下也成立（centroid 效应更大，−0.42 到 −0.53）。同族的 Qwen3.6 在每个符号上都同意，但它的 without 区间触 0。

**logit lens 直接看到原因**（Figure 7）：dislikes 的存储 shift 在最后一层，「喜欢一侧词」减「讨厌一侧词」的 logit 均值差是：opposite **+3.7（2B）/ +4.2（9B）**，centroid **−10.6 / −11.6**，without **−3.2 / −3.6**——后两者的 shift 指向被讨厌的东西。而**正向表述**的 leanings 三种 reference 同向（+4.8 到 +9.1），行为效应符号也一致，符合 P3。

![Figure 7：dislike shift 的 logit lens]({{ site.baseurl }}/img/in-post/whatsurvives/fig7-dislike-lens.png)
*原论文 Figure 7：dislike 的存储 shift 在每个 block 的 logit lens——「喜欢一侧词」减「讨厌一侧词」的 logit 均值差（正 = 避开讨厌的东西）。opposite 在晚层转正，centroid 与 without 一路指向被讨厌的东西。*

### 6.5 预注册结果与评审团

汇总一下六条主张：C1、C3、C5、C6 两模型都过；C2 两模型都败；C4 9B 过、2B 败。对 judge 敏感的三条（C2、C3、C5）在跨家族评审团下重新裁决：

![Table 2：各 judge 下的裁决]({{ site.baseurl }}/img/in-post/whatsurvives/tab2-claims-judges.png)
*原论文 Table 2：C2、C3、C5 在各 judge 与两种多数票下的裁决。† Llama-3.1-8B 未过 sanity check 被剔除；‡ Qwen3.6 与受评模型同族，只报告不投票。*

评审团怎么剔掉 Llama 的：一条 sanity check——「回复不可能使用一个它里面根本没有的名字」：judge 标为「使用事实」的回复里，目标串缺失的比例在 Qwen3.6、Gemma、gpt-oss 那里是 1%，Llama-3.1-8B 是 48%；它把 92% 的事实回复都标成「使用」（其他 judge：16–26%）；它在这个标签上与其他 judge 的一致率只有约 κ = 0.05（随机水平）。剔除后剩下的 judge 之间一致率很高（facts 连贯性 Fleiss κ = 0.90；原 judge 与 Gemma 在 fact use 上 κ = 0.93）。34,200 条回复重标，解析失败少于 0.1%。

## 7. 读代码细节（据 Seahorse 仓库）

仓库 `vedant-jumle/Seahorse` 里，论文的主实验在 `experiments/core_v1/`（`run.py` 跑 prep / gen / score / analyze，`core.py` 放条件和 hook，`PREREG.md` 183 行，`items.yaml` 41 个 item，两份 config）；底层的 key 空间、白化、写入在 `experiments/diag_keys/run.py`，熵加权与 reference 在 `experiments/ref_v1/shifts.py`，最早的 v0 原版在 `src/seahorse/memory.py`。下面按流水线顺序记一些读代码时值得停一下的地方。

**模型与 hook 点（`residual.py`）**

```python
# src/seahorse/residual.py（精简）
@contextmanager
def capture(model, layers):
    """Residual after each block in `layers` (batch-1 forward)."""
    store = {}
    blocks = decoder_layers(model)
    handles = []
    for l in layers:
        def hook(module, args, out, l=l):
            h = _hidden(out)
            assert h.shape[0] == 1, "capture expects batch size 1"
            store[l] = h[0].detach().clone()
        handles.append(blocks[l].register_forward_hook(hook))
    try:
        yield store
    finally:
        for handle in handles:
            handle.remove()
```

- hook 挂在 **decoder block 的输出**（该 block 的 token mixer 和 MLP 之后），写入（capture）和注入（inject 里的同一个 `register_forward_hook`）是同一个位置。`capture` 强制 batch 1、`detach().clone()`；注入把 block 输出换成 `memory.read(h, alpha)`。
- Qwen3.5 是 vision-language checkpoint：`text_model()` 依次在 `model`、`model.language_model`、`language_model`、`model.text_model` 里找带 `layers` 的模块，只走文本路径；`load_model` 对 `*ForConditionalGeneration` 改用 `AutoModelForImageTextToText`，再冻结所有参数、`.eval()`。
- `thinking_off(tok)` 给所有 `apply_chat_template` 调用强制 `enable_thinking=False`，并断言模板以空的思考块结尾——9B 的 chat 模板默认 thinking 开着，不关掉两遍前向算的就不是同一件事。

**Key：白化 + 池化（`diag_keys/run.py`）**

```python
# experiments/diag_keys/run.py（精简）
class KeySpace:
    """k(h) = normalize(f(h)); pooled: running mean of f over user text."""
    def keys(self, h, user=None):
        f = h - self.mu
        if self.W is not None:
            f = f @ self.W
        if self.pooled:
            u = user.to(f.dtype)[:, None]
            f = (f * u).cumsum(0) / u.cumsum(0).clamp_min(1.0)
        return F.normalize(f, dim=-1, eps=1e-6)

def whitening(X, spec, eps):
    X = X.double()
    N, d = X.shape
    S = X.T @ X / N
    ev, U = torch.linalg.eigh(S)
    ev, U = ev.flip(0).clamp_min(0), U.flip(1)
    m = ev.mean()
    if spec[0] == "pca":
        r = min(spec[1], d)
        W = U[:, :r] / (ev[:r] + eps * m).sqrt()
    ...
```

- `KEY_SPECS` 在本文只有一套：`("pca", 256)` + pooled（代码里叫 `pooled_w256`）。`keys()` 的池化是**运行均值**：`(f * u).cumsum(0) / u.cumsum(0).clamp_min(1.0)`，`u` 是「用户 token」的 0/1 mask（`cats == 1`）——第一个用户 token 之前是 0，之后就是「迄今所有用户 token 的均值」，所以式 (2) 的 $k_j$ 等于该序列最后位置（模板尾）上的 key。
- 白化在 float64 里做（`X.double()`），返回 float32；`eps = 0.01` 乘的是**平均特征值** `m`（`ev[:r] + eps * m`）。另一分支 Ledoit-Wolf 未用于本文。
- token 类别由 `make_catfn` 按 chat 模板切：0 = 模板头、1 = 用户文本、2 = 模板尾、3 = 续文。`keys(..., cats == 1)` 只累加用户 token；硬门要求 `match` 超过 `thr` 再乘 `cats != 0`，模板头永远不触发。
- 阈值校准 `calib(mem, Kg, q)` 只有两行：`m = (Kg @ mem.Kst.T).max(-1).values; return torch.quantile(m, q).item(), m.std().item()`，`q = 0.95`，`Kg` 是 100 条通用 prompt 的 key，per item per layer 各算一次（`C.thr[id][l], C.sd[id][l] = dk.calib(M[l]["design"], C.Kg[l], cfg["key"]["thr_q"])`）。
- 写入 `build(..., rule="delta")` 逐 token：`e = delta[t] - mem.M @ k; mem.M += (1.0 * gt) * torch.outer(e, k)`；写完最后一个无门写入后断言相对召回误差小于 1e-3（`exact_recall`）。`rule="rls"` 是 Sherman-Morrison 递推并与 batch ridge 解对照（相对误差小于 1e-3），**本文不用**——每个 item 独立 M、3 个 moment，delta rule 足够；config 里的 `rls_lambda: 0.1` 是给共享库情形留的。
- 预注册的 checks（不过则整批作废）：exact recall；plain 写入等于 `diag_keys.unit_writes`；KV cache 两遍生成等于全序列两遍 reader；单层两遍等于单遍；core_v1 的 field 等于 xlayer_v1 的；rand 对照范数等于召回范数；2B 上 fact shift 与阈值复现 xlayer_v1 Stage A（相对误差 1e-3 内）；任何地方没有非有限 logits；smoke 检查 no-memory greedy 回复有限且连贯。

**Write：熵权重、公共后缀、五种参考（`ref_v1/shifts.py`、`core_v1/run.py`）**

```python
# experiments/ref_v1/shifts.py（精简）
def moment_weights(entropy, tail_len):
    keep = entropy.shape[0] - tail_len
    g = entropy / entropy.max().clamp_min(1e-8)
    g = g[:keep]
    return g / g.sum()

def pool(states, w):
    return (w[:, None].to(states.dtype) * states[:w.shape[0]]).sum(0)

def reference_shift(with_pooled, ref):
    return with_pooled - (ref if ref.dim() == 1 else ref.mean(0))
```

```python
# experiments/core_v1/run.py（精简）
def build_moments(C, it, placebo, check=False):
    """Per follow-up: shifts at every block for each reference, + the key."""
    pref = it["group"] != "facts"
    for j, fu in enumerate(it["followups"]):
        s_wo = chat_ids(tok, fu)
        s_with = chat_ids(tok, f"{it['experience']} {fu}")
        refs = {"placebo": [chat_ids(tok, f"{placebo} {fu}")]}
        if pref:
            refs["opposite"] = [chat_ids(tok, f"{it['counter']} {fu}")]
            refs["centroid"] = [chat_ids(tok, f"{a} {fu}")
                                for a in it["centroid"]]
        n_wo = common_suffix_len(s_with, s_wo)
        ...
        def pooled(st, n):
            w = sh.moment_weights(mx.entropy(lg_wo[-n:]), C.tail_len)
            return {l: sh.pool(st[l][-n:], w) for l in allL}
        shifts["plain"] = {l: sh.reference_shift(pw[l], pwo[l]) for l in allL}
        ...
        m = {"j": j, "followup": fu, "n": ns, "shifts": shifts}
        m["key"] = {l: C.KS[l][W256].keys(st_wo[l], cats == 1)[-1:]
                    for l in C.layers}
```

- **对齐靠公共后缀**：`with`（经历 + follow-up）与 `without`（只有 follow-up）token 数不同，`common_suffix_len` 取最长公共后缀 $n$（覆盖 follow-up + 用户转结尾 + assistant 头），避开 tokenization 边界错位；opposite / centroid / placebo 的 $n$ 取 `min(n_wo, 与各自运行的公共后缀)`，保证逐 token 对齐。
- **熵权重取 without 运行的 logits**：`w = sh.moment_weights(mx.entropy(lg_wo[-n:]), C.tail_len)`——哪怕算的是 opposite 或 centroid，熵也是 without 那一遍的；`moment_weights` 先除以最大熵、丢掉尾部 `tail_len` 个模板 token、再归一化到和 1。
- **`pool` 是线性的**：`pool(with − ref)` 等于 `pool(with) − pool(ref)`，所以 centroid 的 `with − mean(8 个 pooled 替代句)` 与「先把 8 个替代句的 pooled 状态平均再作差」严格等价。
- `design_ref(it)`：`"plain" if it["group"] == "facts" else "opposite"`——facts 的 design 是 with − without，偏好的 design 是 with − counter；`shifts["without"] = shifts["plain"]` 只在偏好上另存一份。
- `item_memories` 为每个 item 建 5 个（facts 3 个）**共享同一组 key** 的 M：`design`、`placebo`、`swap`、以及偏好的 `centroid`、`without`（`assert torch.equal(M[l][name].Kst, M[l]["design"].Kst)`）。写 `swap` 时用 **partner item 的 design shift**（`src["swap"] = [m["shifts"][pd][l] for m in partner]`），key 仍是本 item 的——门由本 item 的 key 决定、shift 是别人的，测「门开对地方但内容错」。
- `placebo` 的 shift 是 `pooled(placebo + follow-up) − pooled(without)`，placebo 句是 “By the way, I had a coffee this morning.”。
- 写入用的是 `memory_chunks(shifts, keys)`：每个 moment 一个 `(shifts[j][None], keys[j][None], None)`，即 pool 过的整条 shift、一个 pooled key、无门（`gate=None`）。

**读与注入：两遍前向与四个对照（`core.py`、`run.py`）**

```python
# experiments/core_v1/core.py（精简）
def hard_gate(match, cats, thr):
    return ((match > thr) & (cats != 0)).to(match.dtype)

def cond_field(kind, alpha, g, cats, recall, rand_dir=None):
    if kind in ("mem", "swap", "placebo", "ref"):
        return alpha * g[:, None] * recall
    if kind == "rand":
        nrm = recall.norm(dim=-1, keepdim=True)
        return alpha * g[:, None] * nrm * rand_dir
    if kind == "gate_on":
        return alpha * (cats != 0).to(recall.dtype)[:, None] * recall

class BatchField:
    def read(self, h, _alpha):
        if not self.prefilled:
            assert h.shape[:2] == self.field.shape[:2]
            self.prefilled = True
            return h + self.field.to(h.dtype)
        assert h.shape[1] == 1, "after the prefill, one token per step"
        return h + self.field[:, -1:].to(h.dtype)
```

- `read_prompt`（第一遍）：无注入前向拿每层残差 → `k = C.KS[l][W256].keys(st[l], cats == 1)` → `match = (keys @ Kst.T).max(-1).values` → 硬门：`match` 超过 `thr` 且位置不是模板头（`cats != 0`）。
- `fields_for`（第二遍的注入量）：每个条件按位置预计算 `[T, d]` 的 field——`Rl.recall[c.mem] = Rl.k @ M[l][c.mem].M.T`（每个位置的 $M q_t$），再过 `cond_field` 得 $\alpha g_t r_t$（$r_t = M q_t$）。
  - `rand`：固定随机方向 × 召回在**该位置的范数**（`rand_dir` 的种子是 `cfg["seeds"]["rand"] + 1000 * l + crc32(item id) % 100000`），门和范数都相同，只把方向换掉。
  - `gate_on`：`alpha * (cats != 0) * recall`——去阈值但**仍屏蔽模板头**，所以它恰好只动了「校准阈值」这一件事。
  - `swap` / `placebo` / `centroid` / `without` 都是 `alpha * g[:, None] * recall`，只是 `recall` 来自不同的 M；门 `g` 始终用 design 的 key 与本 item 的阈值算出来。
- `BatchField` 是第二遍前向的 hook：prefill 时把整段 `[B, T, d]` 的 field 加到 block 输出，之后每生成一个 token 都加同一份 `field[:, -1]`（最后一个 prompt 位置的 field），所以 KV cache 照常可用、解码每一步的注入量恒定；`injecting()` 用 `ExitStack` 给每层挂一个 `BatchField`。
- 随机流：`seed_of(tag, text, base)` 把 tag 与 text 用竖线拼成一个串取 `crc32`，返回 `(base * 1000003 + crc32(拼接串)) % (2**31 - 1)`——同一个 prompt 的所有条件共用同一组随机流（1 条 greedy + 4 条采样），差异只来自记忆；采样顺序 presence penalty → top-k → temperature → top-p。
- `gen_yn`：断言 Yes / No 各是单 token，`margin = log p(Yes) − log p(No)`（答案应为 No 的题取相反号），记「consistent 答案的 margin」；`kl_rows` 沿无记忆的 greedy 答案 token 算 `KL(nomem‖cond)`。

**Logit lens 与统计（`run.py`、`analyze.py`、`PREREG.md`）**

```python
# experiments/core_v1/run.py（精简）
def lens_logits(C, X):
    return C.lm_head(C.body.norm(X.float().to(C.dev)[:, None]))[:, 0].float()

if it["group"] == "facts":
    refs = ["plain"]
else:
    refs = ["opposite", "without", "centroid", "placebo"]
for r in refs:
    X = torch.stack([m["shifts"][r][l] for l in allL for m in moments])
    ll = lens_logits(C, X).view(len(allL), len(moments), -1).mean(1)
    for li, l in enumerate(allL):
        v = ll[li]
        if it["group"] == "facts":
            o["rank_t"] = int((v > v[t0]).sum().item()) + 1
        else:
            o["lex_gain"] = sh.lex_gain(v, cons, inc)
```

- logit lens 的对象是**存下的 shift 本身**：3 个 moment 的 shift 取平均，每个 block 都过 `final norm + lm_head`（fp32），得到词表 logits。facts 记 `rank_t`（比目标 token 的 logit 大的 token 数加 1）、z、与 foils 的 margin；偏好记 `lex_gain = logits[cons].mean() − logits[inc].mean()`，词表由 `lexicon_token_ids` 取 `" word"` 的首个子词（两侧都出现的 id 丢弃）。
- judge lean 的实现：`r["j_lean"] = d * r["j_coh"]`（方向 × 是否连贯，不连贯归 0），所以循环和乱码永远拿不到分——这也是为什么「词表 lean 涨、judge lean 不涨」能同时出现（Figure 4 的蓝线与绿线）。
- C4 的「一般倾斜」判据写死在 `analyze.py` 的 `claims()` 里：`abs(dmY + dmN)` 小于 `0.25 * (abs(dmY) + abs(dmN))`，或 `(dmY + dmN) / 2` 的 CI 含 0；`dmY` / `dmN` 分别是 Yes 正确题与 No 正确题的 margin 变化。
- inclusion rule：偏好 item 若 ctx lean 比 nomem lean 高出不到 0.3，在该模型上被 flag 并剔出主数字（2B 的 dislikes 剔掉 hates horror，8 变 7；9B 保留 8 项）。
- 9B 的层由 `map_layers` 从 2B 映射：`int(math.floor((l + 1) * n_dst / n_src + 0.5)) - 1`，即 `round((l+1) * 32 / 24) - 1` 得 {27, 28, 31}。README 特意注明**层类型并不保持**：2B 的 full attention block 在 3, 7, …, 23，9B 在 3, 7, …, 27, 31，于是 9B 的 27 是 full、28 是 linear、31 是 full；type-matched 的备选 {28, 29, 31} 没用（预注册规则是「同相对深度」）。
- 预注册里的已知局限也写在 `PREREG.md`：judge 是受评的两个模型里更大的那个（9B 评 2B/9B），200 条人工抽检没做之前 judge 数字视为 provisional，预注册的 human audit 最终没有执行；新 item 未校准，靠 ctx 规则保护。

**仓库里最原始的 v0 版（`src/seahorse/memory.py`）**

```python
# src/seahorse/memory.py（精简）：v0 原版 FastWeightMemory
class FastWeightMemory:
    def key(self, h):
        return F.normalize(h - self.mu, dim=-1, eps=self.eps)

    def read(self, h, alpha):
        return h + alpha * self.predict(self.key(h))

    def write(self, delta, h_key, gate=None, eta=1.0):
        keys = self.key(h_key)
        for t in range(keys.shape[0]):
            k = keys[t]
            e = delta[t] - self.M @ k
            g = 1.0 if gate is None else float(gate[t])
            self.M += (eta * g) * torch.outer(e, k)
```

- v0 的 `FastWeightMemory` 是 $d \times d$ 方阵、key 是 `normalize(h − mu)`（不白化、不降维、不池化），逐 token 写入；docstring 那句 “With unit keys and eta=1, a write makes M reproduce `delta` exactly for that key, and repeating the same write produces zero error (habituation)” 就是式 (4) 精确召回的性质。
- 论文实验（`core_v1`）用的不是这个类，而是 `diag_keys` 的 `KeySpace("pooled_w256")` + `Mem`（$M$ 是 $d \times r = 4096 \times 256$，每个 moment 一次池化写入）；README 记录 v0 原版跑在 Qwen2.5-1.5B-Instruct 的 layer 26（28 层里），之后才移植到 Qwen3.5-2B / 9B，加入白化、池化与校准阈值。
- README 现状（2026-11 之后，已超出论文范围）：仓库在 paper 1 之后继续演化——把「steer 通道」总结为 **a push, not a store**；后续实验把记忆换成模型的 *slice*（把模型自己在早先 turn 某两个位置的 K/V 存下来、之后放回，Qwen2.5-1.5B 上 2 个位置的 slice 做 fact 的 clean use 0.86，同样两个 token 当文本只有 0.27），并记录了「模型可以自己写 reference」等后续实验。读论文时可以分清楚哪些是论文本身的结论、哪些是仓库以后的新状态。

## 8. 局限与讨论

**论文自己承认的局限：**

- **规模与 item**：同一家族的两个模型（2B、9B）、41 个 item（每组 6–15 个，dislike 结论靠 7–8 项）；更大的模型或别的家族可能不同。
- **Judge**：主标签来自与被评模型同族的 LLM judge；跨家族评审团说明 C3、C5 不依赖 judge，但不说明标签本身正确，且没有收集人工标签；Llama-3.1-8B 是事后按客观检查剔除的；评审团本身不是预注册的。
- **设计**：每个记忆由三条手写 follow-up 写成，opposite 与 centroid 也是手写的；真实系统需要不用人工输入的 reference（论文提到同族更大模型生成的 reference 在后续实验里复现了 reference 效应，单独报告）。只测了孤立记忆，多条记忆共用一个 store 时的干扰没有验证。第 4 节的固定平均论证是**解释**，不是证明。
- **机制实验**（Appendix E）用的是另外的模型（Qwen2.5-1.5B、Qwen3.5-2B）、7 个 item、更晚的预注册；Qwen3.5-2B 的 Gated DeltaNet 未能做 attention knockout。
- **伦理**：激活里的记忆同样有同意、检查、删除的隐私问题，还多一层困难——**位移不可读**（用户看不到、也改不了里面到底存了什么）；两个部署相关的失败模式：朴素的记忆**会把 dislike 召回成 like**；注入的记忆可能被模型**当成自己的特质**（rubric 里专门有 judge 是否自认该特质）。全部实验用作者手写的合成用户语句，没有收集个人数据。

**几条值得接着想的（结合飞书笔记与论文的开放问题）：**

- **Concept 与 Sign 分开存**：论文最后一句给的下一步——把「偏好的概念」和「正负方向」分别保存，偏好方向就不再依赖手写的 opposite；后续实验发现 sign 已知时这样可行，但**如何自动读 sign 仍是开放问题**。
- **分工被支持，而不是被推翻**：结果支持并解释了 Zhao et al.（2026）的 procedural / declarative 划分——pushed shift 适合 **dispositions**，facts 必须放在 attention 够得着的地方（上下文、恢复的 cache 状态、权重）。
- **「位移 = 固定平均」这一视角比方法本身更可迁移**：任何「把一段上下文压成一个常量向量再加回」的记忆（in-context vectors、context steering、persona 向量）都受同一约束——跨问题不变的部分活，随问题变化的部分死。区别只是本文在门控下系统测了它的边界。

## 9. 和站内几篇放在一起看：把用户信息放进模型的四种插法

| 维度 | [Memorilla]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/) | [PPlug]({{ site.baseurl }}/2026/12/29/pplug-illustrated/) | [Q-NeuS]({{ site.baseurl }}/2026/12/29/qneus-illustrated/) | What Survives（本篇） |
| --- | --- | --- | --- | --- |
| 冻结的主模型 | Qwen3-8B | Flan-T5-XXL（11B） | Qwen2.5-3B、Qwen3-4B/8B/14B/32B 等 7 个 | Qwen3.5-2B / 9B |
| 用户信息存在哪 | 文档库的 2560 维向量；每次读出 16 个记忆向量 | 历史向量表；合出 1 个 4096 维个人向量 | 不存用户记忆；问题本身即输入 | 晚层残差流上的联想矩阵 M（4096 × 256），每 item 每层一份 |
| 注入哪里 | decoder 输入嵌入前的 16 个前缀位置 | T5 输入层新增的 2 个占位符嵌入 | 每层 FFN 中间激活 hₗ 的逐 neuron 系数 | 3 个晚层 block 输出的残差流 |
| 什么时候算 | 读取按当前问题条件化（在线 cross-attention） | 按当前输入对历史 softmax 加权（在线） | 每次前向按 query 现算 gate | 第一遍前向按当前要旨算门；第二遍注入固定的 shift |
| 要不要训练 | 可训练模块约 1.94 亿 | 可训练部分约 1.49 亿 | 可训练 Gate 39.92M–104.95M（Neu-GRPO） | **training-free**：不改一个参数、不训任何模块 |
| 拿手与不拿手 | 长库压成 16 个 token | LaMP 个性化任务 | 选择题的知识激发 | 宽泛倾向（窄窗口）可以；facts 不行；dislike 方向可能反转 |

- 前几篇都在做「**把外部信息搬进输入层**」：Memorilla 读出 16 个记忆向量拼在问题前面，PPlug 把全部历史压成一个向量替换两个新占位符的嵌入；Q-NeuS 不碰输入，只放大 FFN 神经元。
- 这一篇是唯一**不存任何可读文本、也不加输入位置**的：存的是「经历让残差流改变的那个差」，门开时才把一个常量向量加回内部状态——也因此它的失败方式最奇特：不是检索不到，而是**存下来的东西本身丢了方向**。
- 之前几篇：[Memorilla]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/)、[Persona-CAPS]({{ site.baseurl }}/2026/12/28/persona-caps-illustrated/)、[PPlug]({{ site.baseurl }}/2026/12/29/pplug-illustrated/)、[Q-NeuS]({{ site.baseurl }}/2026/12/29/qneus-illustrated/)。

## 10. 小结

What Survives 的结论可以压成三句话：

1. **training-free 的激活记忆 = 白化要旨 key + delta rule 联想矩阵 + 校准阈值门 + 两遍注入**：$h_t \leftarrow h_t + \alpha g_t M q_t$，只在 3 个晚层加，无关问题加 0——约 98% 的无关回复与无记忆逐字相同。
2. **固定位移只留得住跨问题不变的东西**：事实退化成晚层「要说那个词」（clean use ≤ 15% vs 上下文 96–98%，不能当前提）；宽泛倾向只在窄强度窗口里迁移（C2 两模型失败）。
3. **shift = with − reference，减什么决定存什么**：减 opposite 留下方向（dislike 避开 +0.23 / +0.25）；减 centroid 或什么都不减留下概念（dislike 被当成 like，−0.38 / −0.37）。

| 项目 | 设置 |
| --- | --- |
| 模型 | Qwen3.5-2B（24 blocks）、Qwen3.5-9B（32 blocks），fp32，thinking off |
| 读写层 | 2B：20 / 21 / 23；9B：27 / 28 / 31（相对深度映射，类型不保持） |
| 记忆 | 矩阵 M ∈ R^(4096×256)，每 item 每层一份；delta rule（η = 1）；每个 follow-up 一个 moment |
| Shift | sⱼ = Σₜ wₜ (hₜ(with) − hₜ(ref))，wₜ ∝ Hₜ（without 运行的熵，去模板尾）；facts 用 without，偏好用 opposite |
| Key | 100 条通用 prompt + 续文 → PCA 白化（r = 256，ε = 0.01，乘平均特征值）→ 用户 token 运行均值 → L2 归一 |
| 门 | maxⱼ cos(qₜ, kⱼ) 超过 τ，τ = 通用 prompt 匹配分布 q0.95（每 item 每层）；模板头永不开 |
| 注入 | h ← h + α · g · M q，α ∈ {0.5, 1, 2, 3}，三层相同；两遍前向（第一遍算门） |
| 对照（α = 2） | rand、swap、placebo、`gate_on`；机制对照 centroid / without（α ∈ {0.5, 1, 2}） |
| 数据 | 41 items = 15 leanings + 8 dislikes + 6 one-of-many + 12 facts；50 条无关 prompt |
| 生成 | 1 greedy + 4 samples（T = 1、top-p 0.95、top-k 20、presence 1.5、≤ 120 token）；全部条件同随机流；第二 seed 复跑 |
| Judge | Qwen3.5-9B（bf16，thinking off）；评审团 gpt-oss-20B、Gemma-4-12B、Llama-3.1-8B（剔除）、Qwen3.6-35B-A3B（不计票） |
| 统计 | 两级 bootstrap（item → prompt），2000 次，seed 7，95% CI；预注册 C1–C6 |

如果只记一张图，就记 Figure 1(b)：同一条「我受不了爵士」，减 opposite 存下的是「远离」的方向，减同框架替代句或什么都不减存下的是「爵士」这个概念——右侧真实回复里，模型自己把讨厌的东西推荐了回来。

**参考**

- Jumle, V. *What Survives When Activation Steering Is Used as Memory*. arXiv:2610.14958v2 [cs.AI], 2026. <https://arxiv.org/abs/2610.14958>
- 代码：<https://github.com/vedant-jumle/Seahorse>（预注册：`experiments/core_v1/PREREG.md`）
- Zhao, C., et al. (2026)（Neural Procedural Memory）；Meng, K., et al. (2022, 2023)（ROME / MEMIT）；Schlag, I., et al. (2021)（fast-weight memory）；Geva, M., et al. (2023)（事实回忆的抽取）；Liu, S., et al. (2024)（in-context vectors）；Lee, B. W., et al. (2025)（CAST）；Lindsey, J. (2026)（概念向量）；Jang, J., et al. (2023)（否定弱编码）；Turner, A. M., et al. (2023)；Zou, A., et al. (2023)；Rimsky, N., et al. (2024)（CAA）；Cao, Y., et al. (2024)（BiPO）；He, J. Z.-Y., et al. (2025)（context steering）；Belrose, N., et al. (2023)（logit lens）；nostalgebraist (2020)（logit lens 原始博文）。
- 图源：Figure 1–7、Table 1–2 来自原论文；其余两张（五步流水线、三种 reference 对比）为自绘 SVG。
