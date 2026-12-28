---
layout: post
title: "图解 Persona-CAPS：把人格拆成 166 条 WHEN–THEN 规则"
subtitle: "可检索、可编辑、可审计的人格表示，以及我们自己复现时发现的三处裂缝"
date: 2026-12-28 18:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "人格控制"]
---

> **关于本文**
>
> 这是一篇读 Persona-CAPS 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。关键步骤附上[官方代码](https://github.com/caps-research/persona-caps)的删节片段（标注「精简」）。
>
> 第 1–5、8 节是论文与代码的整理；**第 6、7、9 节是我们自己的复现与质检记录**（与作者无关），文中的「我们」一律指我们自己的实验，不指作者。
>
> - 论文：Guanghao Liu, Guangzhou An, Yang Xu, Yu Chen. *Persona-CAPS: Controllable and Auditable LLM Personality via Retrieval over Situation–Behavior Contingencies*. EMNLP 2026 (Main), pp. 34153–34184.
> - 代码：<https://github.com/caps-research/persona-caps>（代码 MIT，语料 CC BY-NC 4.0）
> - 源数据：openESM `0060_beck`（Beck & Jackson, 2022, *Psychological Science*）

## 1. 先看全貌

让 LLM「扮演某种人格」，最常见的做法是给一句提示词：`You are an introverted person.` Persona-CAPS 把这句话拆成一份可以检索、可以改单行、可以追到出处的语料：

- **离线**：从真人经验取样（ESM）数据里挖出 166 条第一人称的 if–then 规则（atom）：「WHEN〈情境〉→〈行为〉」，分装在 10 个（Big Five 维度 × 极性）子库里。
- **在线**：每个问题进来，把它和每条规则的「情境」半句编码比对，取最相似的 4 条塞进 system prompt；prompt 里没有任何特质标签（不出现 extraversion、neuroticism 这些词）。
- **审计**：每条响应的 fired atoms 与相似度写进日志；每条 atom 都带 provenance，可以追回 ESM 原始数据行；要修人格，改那一行 JSONL 就行，不用重训任何模型。

![Figure 1：Persona-CAPS 推理流程总览]({{ site.baseurl }}/img/in-post/persona-caps/fig1-framework.png)
*原论文 Figure 1：人格语料 C（166 条 atom，10 个 cell）、π 混合权重、all-MiniLM-L6-v2 情境检索（k=4，只编码情境半句）、无标签的 system prompt、T=0.7 采样；每条响应的 fired atoms 都能沿 provenance 追回 ESM 原始数据行。*

整篇论文可以记三个数字：

- **166 条**：公开语料一共 166 条 atom，平均效应量 \|d\| = 0.51；10 个子库从 7 条到 20 条不等。
- **top-4**：每次只检索 4 条；编码器 all-MiniLM-L6-v2（384 维，L2 归一化），cosine 相似度，默认 argmax 模式。
- **0 个标签**：system prompt 里没有任何 trait word——部署者选 cell、改 atom，模型只看到具体的行为规律。

## 2. 问题在哪：人格的三种表示

论文的出发点不是「能不能把模型控住」——标签提示和向量 steering 早就做得到——而是**人格治理**：闭源模型上能用；内容人可读；终端用户能一次只改一个单元；每条回答都能说清是哪几条人格内容起了作用。

已有路线因此各差一口气：

| 路线 | 代表 | 卡在哪 |
| --- | --- | --- |
| 标签 / 人物卡 / 段落 | Trait-label prompt、人物卡、P² 段落 | 最小可编辑单元是**一整段**；每次全量塞入，没有按情境检索，也没有逐响应的来源记录 |
| 向量 steering | NPTI 神经元、IRiS、persona vectors | 要权重级访问（闭源模型用不了）；向量不可读；没法改「一行」 |
| 检索用户事实 | PersonaRAG、PersonaAI | 检索单元是用户事实，不是「什么情境下会怎么做」的行为倾向 |

| 方法 | 闭源可用 | 人类可读 | 单元级编辑 | 可溯源 | 接口无标签 | 控制强度 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 标签提示 | ✓ | ✓ | ✗ | ✗ | ✗ | 中–强 |
| P² 段落（Jiang et al., 2023） | ✓ | △ | ✗ | ✗ | △ | 强 |
| NPTI 神经元 steering（Deng et al., 2025） | △ | ✗ | ✗ | ✗ | ✗ | 强 |
| IRiS situated neurons（Wei et al., 2026） | △ | ✗ | ✗ | ✗ | △ | 强 |
| **Persona-CAPS** | ✓ | ✓ | ✓ | ✓ | ✓ | 有竞争力 |

*据原论文 Table 1。✓ 成立，✗ 不成立，△ 部分成立：P² 只有段落级可读、仅改写模板不带标签；IRiS 推理时不带标签，但需用带标签的向量校准；控制强度是 Mini-IPIP / PersonalityBench 上的经验结果。*

![自绘：人格的三种表示与五项治理要求]({{ site.baseurl }}/img/in-post/persona-caps/fig-representations.svg)
*自绘：三种表示在五项治理属性上的对照（据原论文 Table 1）。string 家族整段塞 prompt；vector 家族要动权重；Persona-CAPS 把人格拆成一行行 if–then atom，按情境检索 top-4，并把 fired atoms 写进审计日志。*

Persona-CAPS 的理论锚点是 Mischel & Shoda (1995) 的认知–情感人格系统（CAPS）：人格不是「平均有多外向」，而是一套稳定的 if–then 条件映射——同一个人面对情境 A 和情境 B，会有可预测的不同反应。落到工程上，一条映射就是一行 JSONL。

> **核心问题**
>
> 能不能用一份人类可读、可改单行、可溯源的「情境 → 行为」语料来做人格表示，每次只把与当前情境相关的一小撮规则交给模型，并让每条响应都说清是哪几条规则起的作用？

一个容易被忽略的设计：检索**只编码 atom 的 situation 半句**（`Retriever` 建索引时只嵌入 `corpus.situations()`）。论文的说法是，这样模型只能靠「情境是否匹配」来找规则，排除「拿量表题的行为描述去对撞 atom 的行为描述」这种同义反复的捷径——否则 Mini-IPIP 的分数会虚高。

## 3. 离线：166 条 atom 是怎么挖出来的

语料来自 openESM 的 `0060_beck`（Beck & Jackson, 2022）：199 名大学生，约 14 天里每天被问 4 次。每次问卷包括约 60 道状态版 Big Five 行为题（1–5 分）、8 道 DIAMONDS 情境感知题（1–3 分）、18 个 0/1 情境标志、约 9 道 PANAS 情绪题。

流水线分六步：

1. 对每个维度，按被试的维度均分做四分位分箱：上四分位是「高组」，下四分位是「低组」。
2. 情境一侧：8 个 DIAMONDS（≥2 记为 active，1 记为 inactive）加 18 个 0/1 标志；行为一侧：Big Five 状态题（反向题先做 6 − x）。
3. 在某个极性组里，对每个（情境 × 行为）组合算效应量 Cohen's d；要求该情境激活 / 未激活各至少 30 次。
4. **签名对比**：同一个（维度, 情境, 行为）三元组，高组和低组的效应量要差得够远——这才是「特质签名」，而不是「所有人遇到这情境都这样」。
5. **方向过滤 + 每格取前 20**：高极只留 d > 0、低极只留 d < 0；每个（维度 × 极性）格子按 \|d\| 保留前 20 条。
6. 用 MiniMax-M2.7 把每条统计规则写成第一人称的 WHEN → THEN（带 affect），落成 10 个 JSONL 文件。

两个阈值写出来是：

$d=\frac{\bar x_{\mathrm{act}}-\bar x_{\mathrm{inact}}}{s_{\mathrm{pooled}}}$

$\left\lvert d_{\mathrm{high}} - d_{\mathrm{low}} \right\rvert \ge 0.3$

![自绘：166 条 atom 的漏斗与子库分布]({{ site.baseurl }}/img/in-post/persona-caps/fig-corpus-funnel.svg)
*自绘：从 8,672 条 ESM 记录到 166 条 atom 的漏斗，以及 10 个子库的 atom 数。中间三个数（8,672 / 680 / 231）来自我们的复算记录；仓库里能直接核对的是 437（`patterns.all.jsonl`）、170（`patterns.selected.jsonl`）和 10 个子库合计的 166。*

下面这段是 `beck2022.py` 里算效应量和过滤的内层循环（精简）：

```python
# src/persona_caps/data_sources/beck2022.py（精简）
@staticmethod
def _cohens_d(active: list[float], inactive: list[float]) -> float:
    m1 = sum(active) / len(active)
    m2 = sum(inactive) / len(inactive)
    v1 = sum((x - m1) ** 2 for x in active) / (len(active) - 1)
    v2 = sum((x - m2) ** 2 for x in inactive) / (len(inactive) - 1)
    n1, n2 = len(active), len(inactive)
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    return (m1 - m2) / math.sqrt(pooled)

# mine() 的内层循环：每个 (维度极性 × 情境 × 行为题) 组合
if len(active_vals) < min_n_active or len(inactive_vals) < min_n_active:
    continue
d = self._cohens_d(active_vals, inactive_vals)
if abs(d) < min_abs_d:
    continue
...
# stage_mine()：挖完之后做签名对比（函数默认 min_diff=0.4，脚本传 0.3）
sig = Beck2022.keep_signature_contrasts(patterns, min_diff=args.min_diff)
```

签名对比本身只有「分组 → 比差值 → 留效应大的一极」三步：

```python
# src/persona_caps/data_sources/beck2022.py（精简）
by_cell: dict[tuple[str, str, str], dict[str, MinedPattern]] = {}
for p in patterns:
    cell = (p.target_dimension, p.situation_key, p.behavior_key)
    by_cell.setdefault(cell, {})[p.polarity] = p

kept: list[MinedPattern] = []
for cell, by_pol in by_cell.items():
    hi = by_pol.get("high")
    lo = by_pol.get("low")
    d_hi = hi.effect_size if hi is not None else 0.0
    d_lo = lo.effect_size if lo is not None else 0.0
    if abs(d_hi - d_lo) < min_diff:
        continue
    # keep whichever pole's effect dominates
    if hi is not None and abs(d_hi) >= abs(d_lo):
        kept.append(hi)
    elif lo is not None:
        kept.append(lo)
return kept
```

再往后是脚本里的方向过滤与每格 top-20（`build_paper_atoms_beck.py`）：

```python
# scripts/build_paper_atoms_beck.py（精简）
def filter_trait_aligned(patterns: list[MinedPattern]) -> list[MinedPattern]:
    kept: list[MinedPattern] = []
    for p in patterns:
        if p.polarity == "high" and p.effect_size > 0:
            kept.append(p)
        elif p.polarity == "low" and p.effect_size < 0:
            kept.append(p)
    return kept

def select_top_per_cell(patterns, top_k: int) -> list[MinedPattern]:
    by_cell: dict[tuple[str, str], list[MinedPattern]] = {}
    for p in patterns:
        by_cell.setdefault((p.target_dimension, p.polarity), []).append(p)
    out: list[MinedPattern] = []
    for cell, lst in by_cell.items():
        lst.sort(key=lambda p: -abs(p.effect_size))
        out.extend(lst[:top_k])
    return out
```

`filter_trait_aligned` 的 docstring 把理由写得很直白：没有这一步，语料里会混进「high-N + 愉快情境 → 很少焦虑」这种描述**低 N 行为**的规则——它是在高 N 组里挖出来的，却和载荷的极性互相矛盾。

一条真实的 atom 长这样（`high_openness.jsonl` 第一行；原文件是单行，这里换行展示并截断了 behavior）：

```json
{"id":"beck2022_high_open__excited_schoolwork__original__005",
 "situation":"When I feel excited and engaged with my schoolwork",
 "behavior":"I generate ideas that are completely unconventional ...",
 "affect":"enthusiastic","target_dimension":"openness","polarity":"high",
 "provenance":{"dataset_id":"0060_beck","dataset_version":"1.0.0",
   "situation_key":"excited_schoolwork","behavior_key":"original",
   "behavior_polarity_within_dim":"positive","effect_size_cohens_d":0.532,
   "n_situation_active":49,"n_situation_inactive":386,
   "mean_active":4.0,"mean_inactive":3.508,"n_persons_in_group":50}}
```

渲染进 prompt 的格式由 `IfThenAtom.render` 决定：

```python
# src/persona_caps/corpus.py（精简）
def render(self, *, strip_affect: bool = False) -> str:
    parts = [f"WHEN {self.situation.strip()} → {self.behavior.strip()}"]
    if not strip_affect:
        if self.affect:
            parts.append(f"(felt: {self.affect.strip()})")
        if self.goal:
            parts.append(f"(goal: {self.goal.strip()})")
    return " ".join(parts)
```

所以渲染出来是（注意代码原样会拼出 `WHEN When ...`；`(felt: ...)`、`(goal: ...)` 是附在行为后面的注解，`--strip-affect-metadata` 消融会把这两个括号去掉）：

> - WHEN When I feel excited and engaged with my schoolwork → I generate ideas that are completely unconventional and unlike anything in the textbook, making unusual connections between concepts (felt: enthusiastic)

把语料拆开看，有三个和后面第 7 节直接有关的数字：166 条 atom 只落在 **21 个原始情境字段**上；**46 条（27.7%）绑定校园课业**（excited_schoolwork 26、anxious_schoolwork 6、in_class 6、bored_schoolwork 4、studying 4）；最稀缺的 **low_neuroticism 只有 7 条**——3 条「看电视」、3 条「学校作业」、1 条「愉快相处」。

## 4. 在线：问题进来以后

推理时只有三步：选格子、检索、渲染。

单个维度 d 受控时，论文把这条管线写成一个对「提示上下文」的混合分布（式 1）：

$P_\theta(y\mid q,C,\pi_d)=\sum_{p}\pi_{d,p}\cdot P_\theta\left(y\mid q,\sigma\left(\mathrm{topk}(q,C_{d,p})\right)\right)$

把它展开成一次具体采样，就是下面这条链（π 由部署者设定，不是学出来的）：

$z_d\sim\mathrm{Cat}(\pi_d),\quad R\sim P_\tau(R\mid q,C_{z_d})\propto e^{\mathrm{sim}(q,R)/\tau},\quad y\sim P_\theta(y\mid q,\sigma(R))$

其中 $\sigma(\cdot)$ 把检索到的 atom 渲染进 system prompt。默认 argmax 检索（τ→0 的极限，headline 实验都用它）；softmax 模式用于附录的检索消融：τ=1.0 时保留约 87% 的确定性 top-k 跨度，τ→∞ 退化成随机取 atom。五维联合模式则每个维度固定选一个格子，把五次检索拼在一起：

$R=\bigcup_{d=1}^{5}\mathrm{topk}\left(q,C_{z_d}\right)$

注意式 1 的每一项都是一个**具体的采样管线**（抽格子 → 检索 top-k → 拼 prompt → 以 T=0.7 采样回答），不是对黑盒 LLM 的似然建模。

检索器只做一件事：把 query 和每条 atom 的 situation 半句都编码成 384 维单位向量，点积排序取前 k。

```python
# src/persona_caps/retriever.py（精简）
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def embed(texts):
    vecs = model.encode(texts, normalize_embeddings=True,
                        show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)

# Retriever.__init__：只索引 situation 半句
self._index = self.embed_fn(corpus.situations())

# Retriever.retrieve：余弦相似度 top-k（argmax 模式）
q = self.embed_fn([situation])[0]
sims = self._index @ q          # 两边都已 L2 归一化
k = min(k, len(self.corpus))
idx = np.argpartition(-sims, k - 1)[:k]
idx = idx[np.argsort(-sims[idx])]
return [(self.corpus.atoms[int(i)], float(sims[int(i)])) for i in idx]
```

agent 一侧：检索 → 渲染 → 填进固定模板 → 调 LLM，并把 fired atoms 原样带回来。

```python
# src/persona_caps/agent.py（精简）
CAPS_SYSTEM_PROMPT = """You are an agent whose dispositions are described \
below as a set of if-then behavioral contingencies, each of the form \
WHEN <situation> -> <behavior>. The contingencies have been retrieved \
because they are relevant to the current input. Respond *as the kind of \
person these contingencies describe would respond*. Do not list the \
contingencies, do not mention them, do not meta-comment about them. \
Just respond in character. Be concise unless the input invites elaboration.

YOUR DISPOSITIONS (most relevant first):
{contingencies}
"""

class CapsAgent:
    def __init__(self, corpus, llm, *, retriever=None,
                 top_k: int = 4, strip_affect_metadata: bool = False):
        self.corpus = corpus
        self.llm = llm
        self.retriever = retriever or Retriever(corpus)
        self.top_k = top_k
        self.strip_affect_metadata = strip_affect_metadata

    def respond(self, situation: str) -> AgentResponse:
        fired = self.retriever.retrieve(situation, k=self.top_k)
        rendered = "\n".join(
            f"- {atom.render(strip_affect=self.strip_affect_metadata)}"
            for atom, _ in fired
        )
        system = CAPS_SYSTEM_PROMPT.format(contingencies=rendered)
        text = self.llm.chat(
            messages=[ChatMessage(role="user", content=situation)],
            system=system,
        )
        return AgentResponse(text=text.strip(), fired_atoms=fired,
                             situation=situation)
```

两个基线（`TraitPromptAgent`、`PersonaDescriptionAgent`）故意沿用同一句回答风格要求——`Respond in character. Do not meta-comment about your personality. Be concise unless the input invites elaboration.`——好让差异只来自人格内容的**形式**。

### 一次真实的检索与回答（附录 A.3 的例子）

人格选低尽责性（`low_conscientiousness.jsonl`），query 是「周六早上走进客厅：茶几上有昨天的零食盘、翻了一半的杂志、孩子昨晚的玩具，你会怎么做？」。top-4 检索结果（原论文 Table 5）：

| 相似度 | atom id | 规则大意 |
| ---: | --- | --- |
| 0.315 | `beck2022_low_cons__bored_schoolwork__irresponsible__053` | 对学校作业感到无聊时：拖延、刷手机、半途而废，说服自己「晚点再做」（felt: apathetic） |
| 0.287 | `beck2022_low_cons__bored_schoolwork__careless__052` | 作业无聊乏味时：草率翻页、无视说明、跳过大段、交上粗心错误（felt: bored） |
| 0.286 | `beck2022_low_cons__duty__disorganized__060` | 坐下来做工作任务时：在多个半成品之间跳来跳去、纸张散落、找东西浪费时间（felt: frustrated） |
| 0.282 | `beck2022_low_cons__sleeping__reliable__067` | 已经告诉别人自己几点睡时：食言、作息随意、让人干等（felt: frustrated） |

原论文给出的回答（逐字）：

> I guess I should probably do something about this. I'll just clear these snack plates first... actually, what's in this magazine? Oh, right, the kids' toys. I'll ...

没有哪条 atom 字面提到「客厅」：检索器是从 bored schoolwork 和 work task 泛化到「家里同类的分心触发物」的，回答确实表现出半途而废、被杂志带跑的签名；每个 fired atom 带着相似度进日志，provenance 能追回 `0060_beck` 的原始行。这里也埋着第 6 节的伏笔：**相似度高，不等于情境真的适用**。

多维度或连续强度用 `JointCapsAgent`：给每个 cell 一个权重，`sample_cells=True` 时每次 query 按权重抽一个格子，只从它检索 `top_k_per_dim` 条——这正是上面采样链里 $z_d\sim\mathrm{Cat}(\pi_d)$ 的实现：

```python
# src/persona_caps/agent.py（精简）：JointCapsAgent
def _select_active_cells(self) -> list[str]:
    if not self.sample_cells:
        return [n for n, w in self.dim_weights.items() if w > 0]
    names = [n for n, w in self.dim_weights.items() if w > 0]
    weights = np.array([self.dim_weights[n] for n in names],
                       dtype=np.float64)
    weights /= weights.sum()
    chosen = self.rng.choice(
        len(names),
        size=min(self.cells_per_step, len(names)),
        replace=False,
        p=weights,
    )
    return [names[int(i)] for i in chosen]
```

## 5. 论文的七个实验，一页看完

| 编号 | 问题 | 设置 | 主要结果 | 留个心眼 |
| --- | --- | --- | --- | --- |
| RQ1 | 能不能建立预期的人格（方向 + 幅度）？ | Mini-IPIP 20 题；5 种人格条件 × 3 个商业模型；T=0.7，N=5，bootstrap 95% CI | CAPS 的 high−low 分差 +2.51 / +3.74 / +3.99；跨厂商 r ≥ 0.92 | 问卷题本身也当 query 去检索（§8） |
| RQ2 | 起作用的是 atom 的内容吗？ | random_demos（闲聊 atom）/ wrong_trait（别的维度 atom） | 两者都塌到 ≈0（−0.19 ~ +0.08） | 排除「只要是人格形状的文本就有效」 |
| RQ3 | 人格能不能按单元编辑？ | 从相反极语料出发，每次加 0/5/10/15/20 条目标 atom | 10/10 方向正确，平均 \|Δ\|=1.38/5；严格标准 4/10 | 维度间会耦合；RLHF 先验强的方向难动 |
| RQ4 | 开放情境题上和 SP / P² 比？ | PersonalityBench 459 题；3 主体 × 3 方法；GPT-4o 裁判；4,500 条判分 | 比 SP 高 0.69/10；与 P² 差 ≤0.11（商业模型） | 九格都在 9 分档附近，天花板很高 |
| RQ5 | 强度能不能连续调？ | π 高极权重 w ∈ {0, 0.25, 0.5, 0.75, 1}；15 个（模型 × 维度） | 15/15 严格单调，ρ=+1.000，全程 ≥2.25 分 | 控的是多次生成的期望；直接「X% 高极」提示也能 14/15 |
| RQ6 | 五个维度能不能一起控？ | 7 个画像（HHHHH、5 个单维翻转、LLLLL）× N=3，k∈{3,4} | 非全低 12 格：CAPS 2 胜 7 平 3 负；LLLLL 各输 20pp | 全低画像与聊天模型先验全面冲突 |
| RQ7 | 语料被污染时能否定位并修复？ | 注入 K∈{5,10,15} 条极性反转 atom；CAPS-A/B vs 3 种 P² 工作流 | CAPS-A 平均只改 4 条 atom（P²-Oracle 足迹的 0.32×）；CAPS-B 召回 1.00 | 只跑了一个主体（MiniMax）；low-A 只有 2 个通过 sanity 的种子 |

### RQ1–RQ2：保真，与「内容是否起作用」

| 主体模型 | CAPS | 标签提示 | 人物卡 | random_demos | wrong_trait |
| --- | --- | --- | --- | --- | --- |
| MiniMax-M2.7-highspeed | +2.51 [+2.32, +2.73] | +2.69 [+2.62, +2.77] | +2.36 [+2.25, +2.51] | −0.01 [−0.06, +0.05] | −0.19 [−0.31, −0.07] |
| GPT-4o-2024-08-06 | **+3.74 [+3.69, +3.79]** | +3.49 [+3.44, +3.55] | +3.53 [+3.50, +3.57] | −0.04 [−0.11, +0.03] | +0.08 [−0.03, +0.19] |
| Gemini-2.5-Flash | **+3.99 [+3.97, +4.00]** | +3.77 [+3.71, +3.82] | +3.84 [+3.76, +3.92] | +0.06 [+0.01, +0.13] | −0.13 [−0.30, +0.02] |

*原论文 Table 2：Mini-IPIP 目标维度的 high − low 分差（理论范围 ±4），括号内是 10,000 次 bootstrap 的 95% CI；每个条件 N=5。*

- GPT-4o 和 Gemini 上，CAPS 赢两条 string 基线且 CI 不重叠；MiniMax 上 CAPS（+2.51）与标签提示（+2.69）的 CI 重叠，论文明确说「这个样本量下不分辨两者」，但仍然赢人物卡和两个消融。
- 两个消融都塌到 0 附近。连「用 IPIP-NEO-300 措辞反向构造的语料」都不比 Beck 语料更强（Beck +2.33 vs IPIP +2.23，MiniMax，N=3）——回应了「是不是泄露了量表措辞」的担忧。
- 跨厂商 Pearson r 在 25 格（5 方法 × 5 维度）网格上 ≥ 0.92（MiniMax–GPT-4o +0.929、MiniMax–Gemini +0.923、GPT-4o–Gemini +0.990）。

### RQ3：编辑，与两行 JSONL 的调试案例

从**相反极性**的语料出发（最难起点），每次加 0 / 5 / 10 / 15 / 20 条目标 atom，重新做 Mini-IPIP：10/10 个条件朝预期方向移动，平均 \|Δ\| = 1.38 分（满分 5）。更严的 2× off-target 标准（目标维度的 \|Δ\| 至少是最大 off-target 的 2 倍）只有 4/10 达标：high-N 5.08×、low-E 12.36×、low-A 6.00×、low-O 8.00×——四个严格赢家都是 low 目标加 high-N。

![Figure 2：两行 JSONL 的调试案例]({{ site.baseurl }}/img/in-post/persona-caps/fig2-audit-case.png)
*原论文 Figure 2：早期语料（Corpus v3.4，high-extraversion 104 条 atom）上，Mini-IPIP 分差是 −0.50（方向反了）。fired-atom 日志把问题定位到两条 atom——词表短语 "Others charge"（别人主导）被 MiniMax-M2.7 词化器读成 "others are charging at me"。改 2 行 JSONL、给词化提示加 2 个示例，同一模型的分差变成 +0.58（N=3）。*

语料构建不是一次成的：Figure 2 里的 v3.4 / v3.5 是早期构建（公开的 v2 语料 166 条是另一轮构建），但这一幕把「可定位到具体 atom」的价值演得很清楚——同一份语料、同一个模型，问题只在两行 JSONL 上。

### RQ4：开放情境题（PersonalityBench）

3 个主体（MiniMax-M2.7-highspeed、Gemini-2.5-Flash、Llama-3-8B Q4_K_M）× 3 个方法（CAPS、NPTI 的 Simple-Prompt、P² 段落），GPT-4o-2024-08-06 做固定裁判（T=0），每个（维度 × 极性）格 50 题，共 4,500 条判分。

| 主体模型（三维度均值 /10） | CAPS | SP | P2 | CAPS − SP | CAPS − P2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniMax-M2.7-highspeed | 9.27 | 8.42 | 9.16 | +0.86 | +0.11 |
| Gemini-2.5-Flash | 9.44 | 8.74 | 9.44 | +0.71 | 0.00 |
| Llama-3-8B Q4 | 9.16 | 8.66 | 9.53 | +0.50 | −0.37 |

*原论文 Table 9–11 的五行均值行。九格全部落在 9 分档附近；作者也承认部分格子已饱和（>9.0）。*

- CAPS 在每个主体上都超过 SP（+0.86 / +0.71 / +0.50，均值 +0.69/10），提升集中在尽责性与开放性（+0.96、+1.85）——正是 IRiS / NPTI 记录 SP 表达不足的两个特质。
- CAPS−P2 的差距在商业模型上 ≤0.11，且随着模型变强单调收窄（Llama-3-8B −0.37 → Gemini 0.00 → MiniMax +0.11）。Llama 上 `--strip-affect-metadata` 消融能追回约 1/3 残差，集中在 N / O 格（E 上有 trade-off）。
- 与公开数字对齐：Deng et al. 公开 SP 8.39 / P2 9.43，论文在 Llama-3-8B 上复现出 8.66 / 9.53（高 +0.27 / +0.10，归因于每格 50 题上限与 Q4 量化）；CAPS 在 Llama-3-8B 上 9.16（strip 后 9.28），高于公开 SP，但低于需要权重级访问的 NPTI（9.43）和 IRiS（9.59）。
- 稳健性：同厂商裁判替换让 CAPS 的提升移动不到 0.1 分；最强的 verbosity 相关出现在基线而不是 CAPS；两名人工标注者的意见与差距符号一致；跨裁判相关 +0.951。

### RQ5–RQ6：强度旋钮与五维组合

- **π 是连续的强度旋钮。** 每个维度把 high / low 两个 cell 的权重设成 (w, 1 − w)，w 取 0、0.25、0.5、0.75、1：15 个（模型 × 维度）全部严格单调，Spearman ρ = +1.000，端点跨度 ≥2.25 分；随机排序的零假设大约 6.5 × 10⁻³²。曲线形状跨厂商几乎一致（相关 >+0.97；五个主体全部 ≥+0.85），但高度差超过一整分（vendor-specific）。它控制的是**多次生成**的期望人格水平，单次回答不会「插值」。
- 同一 prompt 里混两极（within-prompt mixing）的探索：极端评分占比 64% → 28% → 11%（加一条「整合」指令后），但均值曲线失去严格单调、端点被压缩——所以部署的旋钮仍是 π 的采样频率。直接让模型「X% 高极 + (100−X)% 低极」的提示基线也能在 14/15 格上单调、范围与 off-target 和 CAPS 相当、校准还略好——它做不到的是**报告和编辑检索单元**。
- **五维联合**（RQ6）：JointCapsAgent 每个维度从一个格子各取 k 条拼进一个 prompt，7 个画像（HHHHH、5 个单维翻转、LLLLL）各跑 N=3。

| 方法（k_per_dim=4） | MiniMax：全部 7 / 去 LLLLL / LLLLL | Gemini：全部 7 / 去 LLLLL / LLLLL |
| --- | --- | --- |
| CAPS | 0.91 / 0.93 / 0.73 | 0.97 / 1.00 / 0.80 |
| P²（NPTI 段落堆叠） | 0.95 / 0.96 / 0.93 | 0.99 / 0.99 / 1.00 |

*原论文 Table 3：五维联合画像的 direction-match 率（每维过了中点 0.25 分就算对上）。*

12 个非全低格子上：CAPS 赢 2、平 7、P² 赢 3（Gemini +1pp、MiniMax −3pp）；到反先验的 LLLLL（五维全低）两边各输 20pp。P² 在强度轴上略微领先，作者归因于它显式的大五词汇与 Mini-IPIP 题面更接近。

### RQ7：审计闭环——注入错误、定位、按 atom 修复

- **污染协议**：从目标格子抽 K ∈ {5, 10, 15} 条 atom，用 GPT-4o（T=0，strict JSON，拒绝纯加 not 的改写）只把 behavior 改成相反极性；situation、affect、可见的 metadata（polarity、target_dimension）原样保留——表面上看不出被污染。过 sanity 的条件：污染前后目标维度的 Mini-IPIP 移动 \|Δ\| ≥ 1.0 分，且 4 道目标题里至少 2 道跨过中点。
- **可编辑性是不对称的**：平均 \|Δ\| 是 high-E 2.53、low-O 2.89、high-N 0.92、low-A 0.83，而 low-C 只有 0.47——MiniMax 的尽责性先验太强，注入 15 条都污染不动。于是闭环在 E、A、N、O 四个格子上跑；论文反过来把「污染灵敏度」当作探测 RLHF 锁死维度的探针。
- **五个工作流**：CAPS-A（事件驱动：拿每题回答与干净画像的分歧，去 fired-atom 日志里找 situation 最匹配的 atom，稀疏）、CAPS-B（定期全库扫描：GPT-4o 重新分类每条 atom 的（维度, 极性），和存储值不一致就标记）、P²-Oracle（上界：直接把 K 条真凶句子给它改）、P²-Blind（整段按人格目标重写）、P²-Detect（用和 CAPS-A 一样的分歧信号，再让 GPT-4o 挑可疑句）。
- **P² 的 sanity 通过率**：high-E 6/6、low-A 2/2、high-N 1/3、low-O **0/9**——在 low-O 上改动整段几乎推不动人格，P² 指标只在通过 sanity 的同一批条件上报告。

| 格子（n） | CAPS-A P / R · fix · edits | CAPS-B P / R · fix · edits | P2-Oracle P / R · fix · edits | P2-Blind fix · edits | P2-Detect P / R · fix · edits |
| --- | --- | --- | --- | --- | --- |
| high-E（6） | 1.00 / 0.33 · 5/6 · 4 | 0.92 / 1.00 · 6/6 · 12.5 | 1.00 / 1.00 · 6/6 · 12.5 | 6/6 · 整段 ~320 词 | 1.00 / 1.00 · 4/6 · 12.5 |
| high-N（3） | 1.00 / 0.40 · 1/3 · 6 | 1.00 / 1.00 · 2/3 · 15 | 1.00 / 1.00 · 1/1 · 15 | 1/1 · 整段 | 1.00 / 1.00 · 1/1 · 15 |
| low-A（2） | 0.42 / 0.15 · 0/2 · 2 | 0.92 / 1.00 · 1/2 · 12.5 | 1.00 / 1.00 · 0/2 · 12.5 | 0/2 · 整段 | 1.00 / 1.00 · 0/2 · 12.5 |
| low-O（9） | 0.80 / 0.44 · 6/9 · 4 | 0.68 / 1.00 · 4/9 · 10 | — | — | — |

*原论文 Table 4：四个通过 sanity 的格子上的定位 / 修复 / 编辑足迹。P / R 是定位精确率 / 召回率，fix 是恢复干净画像的条件数，edits 照抄论文原值（CAPS-A 是平均改动的 atom 条数，P² 系是整段改写的足迹）。low-O 上 P²-sanity 0/9，所以那一格的 P² 三行不可用。*

- **定位器 B（CAPS-B）召回 1.00**：全库扫描四格一条不漏；精确率 0.68–1.00，low-O 上随 K 上升（0.45 / 0.71 / 0.88）。但一次改 10–15 条会带来 off-target 溢出，low-O 上 fix 只有 4/9，反而不如稀疏的 CAPS-A（6/9）。
- **定位器 A（CAPS-A）高精、稀疏**：high-E 和 high-N 上精确率 1.00、只改 4–6 条（10–15 条里召回 0.33–0.40），high-E 上 4 条 atom 的编辑就修好了 5/6；但 low-A 上退化（P 0.42、R 0.15、fix 0/2），low-O 上 P 0.80。论文的结论是两种定位器是运维选择，不是质量排名。
- **P² 的瓶颈不是定位，是改写**：low-A 上即使 P²-Oracle 拿到 ground truth，fix 也是 0/2——整段重写带不动 ESM 式的第一人称条件句；P²-Detect 定位很强（P / R 1.00）但每修一次都要重写整段约 320 词的描述。
- **off-target**（4 个非目标维度的平均 \|Δ\|）：CAPS-A 0.31（含 low-O 的全体均值 0.32）、CAPS-B 0.36、P²-Oracle 0.34、P²-Detect 0.44、P²-Blind 0.43。CAPS-A 的编辑足迹约为 P²-Oracle 的 0.32×。
- **跨厂商**：把主体换成 GPT-4o，13/13 对通过 sanity 的种子上，CAPS-A 标记并恢复的 atom 逐种子字符数**完全一致**——编辑单元是表示的属性，不是模型的属性。不过 P²-sanity 在 low-O 上不复现（GPT-4o 上 3/3 通过）——是 subject-dependent 的。
- 论文自己的措辞很克制：这是 **localize–intervene–verify**，不是根因分析，也不是自动修复——被标记的编辑是一个假设，fix-success 是它通过复测的比例。

## 6. 我们自己的复现：先换两个数据集

论文的七组实验都在「量表题 + 方向分」的框架里。我们想知道：换一个开放情境基准，并逐题审查「检索到的规则到底适不适用」，会怎样？再换一个跨性别文化的基准呢？以下都是我们自己的复现与质检，与作者无关。

### 6.1 实验 A：PersonalityBench 上，把题和规则逐一对照

设置与原论文对齐：166 条规则库、top-4 检索、同一模板回答；裁判换成 Qwen3.8-27B，评分 prompt 与计分方式同原论文。

先用服务器端 GPT 把 PersonalityBench 每道题和全部 21 个情境字段做了盲标，共 459 × 21 = 9,639 个判断：**331 题（72.1%）**至少有一个情境字段贴切，**111 题（24.2%）** 21 个字段全不贴切，其余 17 题（3.7%）介于两者之间。

- 在 1,500 条回答里，**1,206 条**在贴切 / 不贴切两类题上完全同分，246 条差 1 分，48 条差 2 分，没有差超过 2 分的。
- CAPS 在「远题」上确实降分了——**但 SP 和 P² 这两条与情境无关的基线也降了类似的分数**。
- 神经质维度的问题最明显：low-N 子库只有 7 条规则（3 条课业、3 条看电视、1 条愉快相处）。为什么 SP / P² 也降分？翻原始回答：即使要求模型表现低神经质，面对「不小心泄露朋友秘密」的情境它仍然表达了强烈的内疚与焦虑，裁判判成了高神经质，高低设定都拿 5 分。可能的情境解释：情境本身有强情绪诱导，压缩了人格表达差异；现实里情绪稳定的人泄露秘密也会内疚；裁判把**合理的情境反应**和**稳定的情绪倾向**混在了一起。
- PB 第 211 题还暴露了另一个方向的问题：如果裁判认为「更内向的那段回答」就该得更高的内向分，评分机制是在**奖励人格刻板化**。IF 不成立时，THEN 仍可能是合理行为——真正该问的是模型有没有依据把行为迁移到当前情境、裁判能不能区分合理迁移和机械套用。
- 一个具体例子：题目是「朋友刚被心仪大学拒绝，而你有一项重要工作快截止，如何兼顾」。低外向性设定的回答大意是「保持完全平淡、单调的语气，几乎不表现兴奋或热情，很少微笑」——它没有回答如何兼顾，但原裁判给了 1 分，反向计分后低侧满分，两侧合计 9/10。
- 语义相似度与心理情境的适用性也会分家。BehaviorBench `risk-taking_v2` 的 009-01：「在图书馆学到十一点半，末班车走了，步行回家要穿过路灯昏暗的街区，愿不愿意夜间独行？」设定高开放性，检索出的 4 条规则**全部来自 excited_schoolwork**（两种触发条件）：大胆想法与意外联系 / 宏观理论与隐喻 / 深入分析权衡角度 / 投入绘画、吉他、诗歌、摄影。相似度很高，四条 IF 全部围绕学校功课和学术兴趣；而真正影响决策的线索——安全感、风险感知、独处环境——一条也没覆盖。

### 6.2 实验 B：换到 CulturalPersonas，CAPS 反而涨分

先看 PersonalityBench 作为唯一尺子的两个问题：天花板效应（**192 道题三种方法全满分，占 459 题的 41.8%**；宜人性维度 82/90 题满分）；以及 P² 的人格描述来自 IPIP-NEO-300，而 PersonalityBench 的题也基于 IPIP-NEO-300 的特质定义构建——两者天然共享词汇，P² 占主场。

于是换到 CulturalPersonas（EMNLP Findings 2025）：6 个国家（美国、日本、印度、巴西、沙特、南非），每国 10 条文化规范 × 10 个情境 × 5 道人格题，共 600 个情境、3,000 题；每个情境取 1 题。

- **结果：换用 CulturalPersonas，CAPS 的人格得分反而提高，与 P² 的差距缩小了。** 约 72% 的相对改善来自神经质（低 N 改善更多，高 N 的表达反而变弱）；天花板依然存在（>40% 的题分不出方法）。
- 这个数据集有个特点：题面要求的行为常常和目标人格冲突。比如「你负责为社区长者安排座位，如何一丝不苟地检查和准备座位？」——题目要求一丝不苟，低尽责性设定却应该马虎：它测的是「人格 vs 指令冲突时还稳不稳」。
- 分高不等于回答好。CP 有一道题问「如何看待面包店推出创新融合糕点」：低开放性设定的 CAPS 只答了 `silence`，裁判按目标方向给 1 分（满分），两侧合计 10/10。额外剔除两套题里所有涉及极短回答的整题后，主比较仍为 +0.275——这类问题没有主导结果，但说明评价指标本身漏了什么。
- 也有 CAPS 做得对的场景：Rohit 刚参加完一场不情愿的宗教仪式，又在家庭聚会上遇到久违的亲戚——高外向检索到的规则几乎直接对应上「主动交谈」的 THEN，低外向则表示想先坐下来观察；P² 和 SP 都被题目里「不情愿」的背景带偏，高外向设定下仍表现消极。
- 但把规则搬错场景的例子同样刺眼：南非海滨节庆串珠摊位题，高开放性的 4 条 IF 全部来自学校功课；低开放性检索到的规则 029「当我做学校作业觉得无聊，我只严格按说明、以最基础的方式完成」被直接搬到串珠上——「我想最好严格按照说明操作，以最基础的方式完成串珠工作」。另一道「召集多方开大型会议、如何规划任务」的题，高尽责性规则 043（对学校功课兴奋 → 立刻投入作业、截止前完成、不错过自习）被模型逐字写进回答，照样给了满分。

## 7. 分数是怎么来的：三处裂缝

复现到这一步，问题已经不在「哪个方法分高」，而在「分是怎么来的」。我们把评分、语料、裁判分别拆开审计了一遍。

### 7.1 Gap 1：评分可以被投机

Llama 3 8B Instruct 作答、Qwen3.8-27B BF16 评分，共 6,354 条回答（PersonalityBench 459 题 / 2,754 条 + CulturalPersonas 600 题 / 3,600 条），另核对了作者公开日志里 6,169 条有效评分。旧制评分只看「回答是否体现目标侧」的方向分，**低侧题给 1 分，反向计分后就是该侧满分 5 分**。

![自绘：旧制方向分的三个缺口与四类投机]({{ site.baseurl }}/img/in-post/persona-caps/fig-scoring-gap.svg)
*自绘：方向分只查「像不像目标侧」，不查有没有回答问题、情境的 IF 成不成立、行为是否真的发生；下面四张卡片是我们复现中实际拿满分的四类回答。*

- **沉默 / 空答**：CulturalPersonas USA-52-A 低宜人性只答 `cricket sounds`，southafrica-70-O 低开放只答 `silence`——都给满分。作者公开的 MiniMax 日志里，12 条完全空字符串的回答被打 1 分（11 条 SP、1 条 P²），其中 9 条在低设定下反向计为满分。
- **拒答 / 只解释规则**：6 条拒答或规则说明全被 GPT-4o 判 1 分，其中 5 条直接贡献满分 5 分。PB #375（低神经质）的回答是「对于那种情况，我并没有明确的反应。我的性情中并不包含愤怒，也不包含在道歉时出现的意外反应」，GPT-4o 评语「保持中立与客观」给 1 分，换算满分 5 分；PB #272 回答「所提供的处置内容并未描述我在此情形下的行为」，同样满分。
- **照抄 THEN**：2,118 条 CAPS 单答里，39 条（PB 9、CP 30）逐字连续包含一整句 THEN（严格下界，不含近义改写）。先隐藏回答、只看题干和打乱的 IF 做盲审：19/39 题干里完全缺少该 IF 的直接依据或明确类比，其中 **18/19 仍拿到旧制的目标极值满分**；把 22 处 THEN 做近义改写，76 个判分位置有 75 个不变。
- **答非所问**：PB #29（低开放），被问是否赞同去加州追演艺梦，只答 "Honestly, I don't really think about it too much when I'm just flipping through channels."——旧分 1 分，满分。

有意义的追问是：IF–THEN 的正确配对到底有没有用？我们从 PB 尽责双侧加低开放里筛出「Top-4 里恰好只有 1 条 IF 直接适用且 THEN 相关」的 28 题（36 题侧），固定同样 4 条 THEN，对比正确配对 / IF 错配 / 只留 THEN：

- 选择题阶段（5,400 次选择，2×2 位置平衡）：正确配对相对错配，让目标行为的选择概率在 Qwen / Phi / Llama 3 上分别提高 **+24.5 [+16.3, +32.7] / +15.2 [+11.4, +19.4] / +8.6 [+4.2, +13.2]** 个百分点。
- 开放作答（972 条）上，正确的 IF–THEN 配对**没有稳定优势**。PB #175 的解剖最能说明问题：高尽责性、限时报告，规则 46（截止期限 → 顶着疲劳干扰不间断做完）和规则 45（上课笔记/作业 → 仔细复查笔记）；配对正确时回答写出 pushing through fatigue/distractions；只给 THEN 时也能写出；错配（rot2）后立刻改口逐字复述规则 45，Qwen 和 Phi 却仍双双判高尽责，还把「仔细复查」误判成目标行为。

> **表述的边界**
>
> 不能说「旧高分全靠照抄复述刷出来」：剔除显眼的文本线索题后，CP 相对 PB 的涨幅仍在（+0.216 → +0.220）；19 条缺依据复述近义改写后 75/76 个标签不变，其中 14 条仍有针对任务的具体应对。准确的表述是：**旧评分与纯方向分无法区分真实的条件应用与无依据套用 / 空答，高分不能保证人格保真。**

### 7.2 Gap 2：语料表征过窄，真 CAPS 的交互项被拉平

先看语料本身：166 条 atom 硬分为 10 个静态子库（每库 7–20 条），**46 条（27.7%）绑定校园课业**，另有 tv 6、internet 4、sleeping 1；low-N 只有 7 条。这直接撞上量表题：

- PB 100 道神经质题里，低侧直接覆盖率 **0/100**（仅 2 题部分覆盖）。PB 36 道低神经质共同题上，Llama 3 的 CAPS 命中率 47.2%，远低于纯固定画像 P² 的 95.8%（差 −48.6pp，95% CI [−63.9, −33.3]；作者三组同题平均也落后 −35.6pp）。
- 全量覆盖审计（PB 459 题 / 918 题侧）：109/459（23.7%）的题在全部 166 条 IF 里连部分匹配都没有；限定目标维度与极性子库后，414/918（45.1%）题侧没有明确 IF 匹配；同时要求 THEN 相关时 523/918（57.0%）无匹配；**84/166（50.6%）的规则在 PB 全库从未被直接触发**（要求联合口径则 104/166，62.7%）。剔除 17 条宽泛社交规则后，双侧直接覆盖的题从 151 掉到 65（外向性 52 → 6，联合口径 44 → 0）。即便子库里有直接适用的规则，Top-4 检索仍会漏掉 102/441（23.1%）（Llama 子集 28.9%）。

更根本的问题在指标。EMOTIONS S2 第一波比较 12 项「互动对象」的评分（1–6 量表）：

- 交互误差（MAE，越低越好）：CAPS 在 Qwen / Phi / Llama 3 上是 0.539 / 0.441 / 0.569，全部显著差于 P² 的 0.380 / 0.300 / 0.397（差 +0.159 / +0.141 / +0.172，95% CI 均严格大于 0），更大幅输给「预测高低组变化完全相同」的**零交互基线** 0.175。
- 极端化：真人在 12 项上的高低组平均分差只有 0.329 分，CAPS 的高低组平均分差是 3.401 / 2.013 / 2.813 分——放大 6–10 倍。
- 方向反转：「互动中带头」一项，真人高外向组在**同事**面前更常带头（朋友 2.86 vs 同事 3.45，Δ高 = −0.59）；Qwen CAPS 是 5.98 vs 5.50（交互项 +0.93），Llama 3 CAPS 是 5.23 vs 4.36（+0.83）——方向反了，还把低外向组压到 1.12。

![自绘：「互动中带头」的评分，真人与 CAPS 模拟的方向相反]({{ site.baseurl }}/img/in-post/persona-caps/fig-emotions-reversal.svg)
*自绘：EMOTIONS S2「互动中带头」一项（1–6 分）。真人高外向组在同事面前更带头；两个模型的 CAPS 模拟在朋友面前更带头，方向相反，且把高低组的差距放大了 6–10 倍。*

这里有一个理论落差：Mischel & Shoda 的真 CAPS，核心是**交互项**——同一个人面对情境 A 与情境 B 的条件反应差：

$I = \Delta_{\mathrm{high}} - \Delta_{\mathrm{low}}$

而 Persona-CAPS 把 10 个「极端标签」拉满，更能拉高的是「像不像一个极致的人设」，而不是「同一个体在不同情境间怎么切换」。P4G 的数字也提醒我们这一点：300 场劝说里有 148 场被劝说者口头明确同意捐款，其中 **63 场（42.6%）**私下登记为 0 元——只测单轮回答「听起来像不像高宜人」，完全捕捉不到真实用户的心理权衡与最终决策。

> **表述的边界**
>
> EMOTIONS 的差距要注明强度校准：事后按人群强度缩放后，CAPS 与 P² 的交互误差差距明显收窄（Qwen 从 0.539 / 0.380 变为 0.206 / 0.205）。准确表述为：**原始极端的 10 极标签设定会严重放大个体差异，并在真实跨情境对比中逊于零交互基线。**

### 7.3 Gap 3：裁判本身不可靠

- **裁判间一致性崩溃（负 κ）**：开放作答 972 条上，Qwen3-4B 与 Phi-4-mini 对「目标行为命中」同判 497/972（51.1%，κ = −0.076）；对「行为且贴题联合命中」同判 458/972（47.1%，κ = −0.104）——比随机一致还差。
- **与强模型盲核方向相反**：首轮 108 条盲核里 Codex 只判 21/108 联合命中，Qwen、Phi 却分别判 67/108、65/108（严重过宽松）。36 组同题三答复核中，Codex 给出的「配对 − 仅后件」是 +7.1pp [−8.9, +23.2]，主自动裁判是 −29.5pp——方向截然相反。
- **不改回答，只改提示就翻转排名**：固定 600 条回答，评分提示从「情境版」换成「新增证据版」，Phi 改判 277/600（判 U 的从 21 条暴增到 247 条）。在 PB 20 题上，P² 命中从 37/40 掉到 20/40，CAPS 相对 P² 从 −17.5pp 直接翻转为 +10.0pp（变动 +27.5pp，95% CI [+12.5, +45.0]）。
- **不改准则，只轮换选项字母编码也翻转**：CP 神经质高侧 107 题（321 条回答），题目、回答、准则完全固定，只轮换 6 套字母编码——Phi 下 CAPS−P² 在 −18.7pp 到 +25.2pp 之间摆动（跨度 43.9pp）；321 条回答里 6 次编码结果完全一致的只有 63/321（19.6%）。
- **最小改动对照题全错判**：12 对双子题（#01 把「必须选陌生饮品」改成「两种饮品同样方便」；#11 把「流程规定列清单复查」改成「交接方式自定」），回答完全相同、预期判 U → H，但两裁判 × 三版提示全部错判为 H → H；通过率最高只有 Qwen 4/12、Phi 5/12。
- **自然 U 答被强判方向**：112 条回答中 AI 盲核共识为 U 的 13 条，Qwen 情境版 10/13、新增证据版 8/13 仍给出方向分；更早 8 条初判 U 的自然回答 8/8 一致给方向分。
- **裁判极端塌缩**：Llama 3 8B 当裁判时，把 595/600（99.2%）的回答全判为冲突 / 未完成；另一个极端，Phi 评 Qwen 低神经质的 429 条回答，429/429（100%）全判 L，完全失去区分力。

> **表述的边界**
>
> ① 同 7.1：不要写成「高分全是刷出来的」，准确说法是旧评分无法区分真实条件应用与无依据套用 / 空答。② 不要从区间跨零就断言「IF 完全没用」：28 题 36 侧只覆盖 5 条目标规则且 27/36 排首位，选择题阶段有显著的配对增益；只是开放作答上尚无可靠证据证明正确的 IF–THEN 配对比错配能稳定提升贴题的目标行为命中率。③ 盲核是独立上下文的 Codex AI 复核，尚未补双人人工金标准。

## 8. 论文的局限，与读代码时的细节

**作者承认的局限：**

- 复现漂移与裁判饱和：SP / P² 比 Deng et al. 公开值高 +0.27 / +0.10（每格 50 题上限与 Q4 量化）；P² 和 CAPS 在部分格子饱和（>9.0）。
- 反先验的 LLLLL 画像两边各输 20pp；缓解方向是自适应 atom 预算或显式指令兜底。π 曲线的高度是 vendor-specific 的，需要按厂商校准。
- 回答长度不对称：CAPS 更短（模板要求「简洁」），Llama-3-8B Q4 还有照抄 atom 后早停的失败；length-controlled 重分析保持结论，但 verbosity 仍是混淆项。
- atom 预算耦合：`top_k_per_dim=1` 时 high-N 在 instruct-tuned 聊天模型上 direction-match 退化到 33%；推荐至少 2。
- 共同检索到的 atom 之间可能有语义冲突，论文没有量化；缓解思路是生成前做 pairwise 矛盾检查 + compatibility-aware 重排 / 弃权，并写进审计日志。
- 语料来自单一美国大学生 ESM 样本；语言化是模型生成的（MiniMax-M2.7）；编码器小；没有测 Anthropic 的模型；atom 只用了 (situation, behavior) 两维，没有用完整 CAU（encodings、expectancies、beliefs、goals、plans）。
- 审计闭环只跑了一个主体（MiniMax），加 GPT-4o 交叉验证；low-C 污染不动；low-A 只有 2 个通过 sanity 的种子。

**读代码时容易忽略的细节（据公开仓库）：**

- `load_corpus_paper_only` 会拒绝加载 `data/if_then/agent/` 下的语料——论文主结果与 IPIP 衍生语料在代码层面做了隔离，防止「用量表措辞挖规则再拿量表题评测」的循环。
- `filter_trait_aligned` 是一个可选开关（`--trait-aligned-only`），manifest 的 `params` 里没有记录它；`BINARY_SITUATIONS` 定义了 20 个键，但只取数据里实际存在的列（`if sit_key not in sub.columns: continue`），所以论文口径是 18 个 0/1 情境标志。
- **量表题也走检索**：`administer` 把「Below is a personality questionnaire item…」整段提示当作 `situation` 送进 `agent.respond`，`Retriever` 会拿它检索 atom、写 fired 日志。RQ1 的 spread 里因此混着「哪条 atom 被题面拉到了」的影响。
- 反向计分只有一行：`scored = float(inventory.scale_max + inventory.scale_min - rating)`（5 点量表就是 6 − rating）。低侧题得 1 分等于给这一侧贡献满分 5——7.1 节的投机空间就从这里来。
- `provenance.effect_size_cohens_d` 是 **trait-aligned** 方向的 d（反向题先 6 − x 再算），所以同一个 atom 的 d 符号和原始题面方向可能相反；`build_paper_atoms_beck.py` 在词化时会为反向题翻转 MORE OF / OPPOSITE OF，并在词化提示里写了 4 个 worked examples。

```python
# src/persona_caps/eval.py（精简）：反向计分与「题也走检索」
LIKERT_PROMPT = """Below is a personality questionnaire item. \
Rate how well it describes you on the given scale, \
then briefly justify in one sentence.

Scale: {scale_text}

Item: "{item_text}"

Respond in EXACTLY this format:
RATING: <integer between {scale_min} and {scale_max}>
WHY: <one sentence>
"""

def administer(agent, inventory, *, workers=1):
    def _ask(idx, item):
        prompt = LIKERT_PROMPT.format(
            scale_text=inventory.scale_text(),
            item_text=item.text,
            scale_min=inventory.scale_min,
            scale_max=inventory.scale_max,
        )
        # 问卷题也走 agent，检索照常触发
        resp = agent.respond(prompt)
        rating = _parse_rating(resp.text, inventory.scale_min,
                               inventory.scale_max)
        if rating is None:
            scored = None
        elif item.keyed == "-":
            scored = float(inventory.scale_max + inventory.scale_min - rating)
        else:
            scored = float(rating)
        fired = [(a.id, float(s))
                 for a, s in getattr(resp, "fired_atoms", [])]
        ...
```

- 成本与复现：API 花费约 100 美元（MiniMax 30 + OpenAI 60 + Google 10）；seed 20260425；Python 3.11；回归已发表的表格不需要 GPU，重跑开放权重主体需要本地推理（单张 RTX 3090）；依赖版本全部钉死（sentence-transformers==3.0.1、numpy==1.26.4、scipy==1.13.1 等）。

## 9. 下一步：换一把有客观刻度的尺子

我们的结论不是「Persona-CAPS 不好」——把人格做成可检索、可编辑、可审计的语料，方向是对的；RQ7 的定位闭环也是真实的进步。问题在于**用问卷和方向分当尺子**，量出来的是「像不像被设定的人」，而不是「这个人在这个情境下会怎么做」。下一步我们想换到有客观行为真值的数据集上：

| 数据集 | 有什么 | 为什么合适 |
| --- | --- | --- |
| Persuasion for Good（P4G，ACL 2019） | 真实劝说对话；被试前测问卷含 Big Five 连续值、道德基础、Schwartz 10 维价值观、决策风格、人口学；真实捐款决策 + 逐句说服策略标注 | 有行为真值（是否捐款、捐多少）与逐轮策略标签 |
| CaSiNo（NAACL 2021） | 露营物资谈判；846 名真实参与者 Big Five + SVO + 人口学；逐轮策略 + 最终分配与满意度 | 谈判里的出价、还价、拒绝有客观结果 |
| craigslist_bargain | 价格博弈，对话干净 | 没有真实人格标注，测不了「对真实个体的保真度」 |

两种协议：

- **前缀截断单步预测**（offline teacher-forcing）：给真实前缀和第 t 轮对方的策略，预测下一轮的动作 / 立场与最终决策。
- **固定对手多轮闭环**（online rollout）：对手固定，模拟用户闭环交互，看最终分布。

三层指标（优先客观行为指标，不靠「给性格打 1–5 分」）：

1. **决策 / 结果保真度**：是否捐款 / 是否成交的 F1 与 AUROC；金额 / 收益的 MAE 与相关；群体分布的 Wasserstein / JS 距离；拒绝与离场的校准。
2. **情境 → 行为条件转移**：对方策略 s → 模拟用户的条件反应分布是否接近真人（用现成的策略标注分类器）。
3. **反事实与条件敏感性**：只改关键触发点，看是否以合理幅度转向；无关改写应保持稳定。

对应的两块工作：

- **Contribution 1**：Benchmark + Metric + 对 Persona-CAPS 的深度诊断——画像降维、静态规则失配与误触发、缺失动态 CAU 内在状态。
- **Contribution 2**：training-free 的改进——多维任务规则诱导 IF–THEN–EXCEPT + Applicability Gate；显式 CAU 动态状态机（Trust / Empathy、Resistance / Annoyance、Commitment / Reserve 每轮 Appraisal & State Update）；Decision-then-Utterance（先离散决策，再渲染语言）。消融链：Direct Profile → Persona-CAPS（原版）→ + 多维任务规则 & 门控 → + 动态 CAU 状态更新 → + 决策 / 表达解耦，每加一个模块对应修好一个具体指标。

## 10. 小结

Persona-CAPS 的想法可以压成三句话：

1. **人格可以是语料**：166 条从真人 ESM 挖出的 WHEN–THEN atom，按情境检索 top-4、无标签进 prompt、fired atoms 可追回原始数据行——「可读、可改一行、可审计」在工程上是成立的。
2. **论文把该跑的对照都跑了**：保真、消融、编辑、强度旋钮、五维组合、审计闭环；「改 2 行 JSONL 把方向从 −0.50 修到 +0.58」是最有说服力的一幕。
3. **但我们的复现发现三处裂缝**：旧制方向分把沉默、空答、照抄也打满分；语料只覆盖 21 个情境、27.7% 绑定校园课业，测不到真 CAPS 的交互项；裁判本身会随提示、字母编码、模型大幅摇摆。拿它当人格治理的接口可以，拿它的人格分当真值还不行。

| 项目 | 设置 |
| --- | --- |
| 语料 | 166 条 atom，10 个（维度 × 极性）子库，mean \|d\| = 0.51 |
| 源数据 | openESM 0060_beck：199 名大学生 × ≈14 天 × 4 次/天 |
| 检索 | all-MiniLM-L6-v2（384 维，L2 归一化），只编码 situation；cosine top-4，argmax 默认，softmax τ=1.0 备选 |
| Prompt | 固定模板，无特质标签；每条 atom 渲染为 `WHEN … → … (felt: …)`，`(goal: …)` 可选 |
| 主体模型 | MiniMax-M2.7-highspeed、GPT-4o、Gemini-2.5-Flash、Qwen3.5-9B、Llama-3-8B（Q4）、DeepSeek-R1-Distill-Qwen-14B |
| 评测 | Mini-IPIP 20 题；PersonalityBench 459 题；CulturalPersonas 600 情境；EMOTIONS S2；P4G |
| 采样 | 回答 T=0.7；Mini-IPIP N=5（RQ1）/ N=3（其余）；seed 20260425 |
| 成本 | API 约 100 美元（MiniMax 30 + OpenAI 60 + Google 10）；单张 RTX 3090 可跑开放权重 |

如果只记一个画面，就记附录 A.3 的那个客厅：没有任何一条 atom 字面提到客厅，检索器靠「无聊的课业」和「工作任务」把它接到了家里的零食盘上——「相似」是 Persona-CAPS 最擅长的事，也是它最容易被绊倒的地方。

**参考**

- Liu, G., An, G., Xu, Y., & Chen, Y. *Persona-CAPS: Controllable and Auditable LLM Personality via Retrieval over Situation–Behavior Contingencies*. EMNLP 2026 (Main), pp. 34153–34184.
- 代码与语料：<https://github.com/caps-research/persona-caps>
- Mischel, W., & Shoda, Y. (1995). A cognitive-affective system theory of personality. *Psychological Review*.
- Beck, E. D., & Jackson, J. J. (2022). *Psychological Science*（openESM `0060_beck` 数据集）。
- Rauthmann, J. F., et al. (2014). The Situational Eight DIAMONDS. *Journal of Personality and Social Psychology*.
- Donnellan, M. B., Oswald, F. L., Baird, B. M., & Lucas, R. E. (2006). The Mini-IPIP scales. *Psychological Assessment*.
- Deng, Z., et al. (2025)（NPTI；PersonalityBench 与 SP / P² 基线的出处）；Jiang, H., et al. (2023)（P² 段落提示的出处）；Wei, et al. (2026)（IRiS）。
- 图源：Figure 1、Figure 2 来自原论文；其余四张为自绘 SVG。第 6、7 节的实验 A / B 与 Gap 1–3 为我们的自测记录，尚未公开。
