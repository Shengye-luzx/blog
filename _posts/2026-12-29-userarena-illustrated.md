---
layout: post
title: "图解 UserArena：换一套商品排序，模拟用户能代表真人吗？"
subtitle: "11,010 名真实用户的长程购物轨迹、13 个动作的离线界面、五层 10 项指标；OPTD 用整段意图按信任域逐 token 教学生，离线复现了线上改版效应的 71.3%，仍低估 28.7%"
date: 2026-12-29 22:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "用户模拟", "推荐系统", "评测"]
---

> **关于本文**
>
> 这是一篇读 UserArena 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure / Table 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。公式编号与论文一致：OPTD 是式 (1)–(10)，评测指标是附录 A.3 的式 (11)–(24)；关键步骤附上[官方代码](https://github.com/RecGPT-Team/UserArena)的删节片段（标注「精简」）。第 9 节的本地复核只用公开的 535 条会话与仓库自带的 `outputs/` 脚本，不训练模型、不跑推理，也没有线上 A/B 的原始记录。
>
> - 论文：[USERARENA: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents](https://arxiv.org/abs/2610.30932)（arXiv:2610.30932v1 [cs.IR]，2026-10-22）
> - 作者：Jujia Zhao（Leiden University）、Jiakai Tang（中国人民大学）、Jing Yu（阿里巴巴集团）为共同一作；Wen Chen、Jian Wu、Han Zhu（阿里巴巴集团）、Fei Sun（中国科学院计算技术研究所）、Suzan Verberne、Zhaochun Ren（Leiden University）
> - 代码：<https://github.com/RecGPT-Team/UserArena>（复核用 commit `d37e3c0`；非商业研究许可）
> - 项目页：<https://recgpt-team.github.io/UserArena-Page>
> - 数据：一家亚洲大型电商平台的去标识真实日志；全量 11,010 用户、64,729 会话、577,670 动作、566,102 商品、13 种动作类型；公开评测集 535 条会话（不含跨会话记录）
> - 设置：统一底座 Qwen3.5-2B、32k 上下文；OPTD 学生与冻结教师同一 SFT 起点；数据按用户 8:1:1（seed 42）；线上 A/B 固定 10,000 用户池；盲评 3 名标注者

## 1. 先看全貌

如果要在上线前判断一次推荐改版的好坏，最直接的证据是线上 A/B：把一部分真实用户随机分到新策略，看 PV-CTR 变化多少。真人 A/B 慢、贵、有风险，于是有了「模拟用户」：让一个 LLM 扮演购物者，在商品目录里走一遍，用它预测「改版之后用户行为会怎么变」。问题是——**这个模拟用户，凭什么代表真人？**

UserArena（Leiden University、中国人民大学、阿里巴巴、中科院计算所）的回答是：别只比谁的生成像人，先把「像」拆成十个可算的问题。论文从一家亚洲大型电商平台的真实日志出发做了三件事：

- **数据**：11,010 名真实用户、64,729 条会话、577,670 个动作、566,102 件商品、13 种动作类型；其中跨会话子集 5,768 名用户、59,378 条会话（人均 10.29 次访问、86.36 个动作）。每次动作都带着当时的截图、可见商品、滚动偏移和界面状态。
- **离线环境**：402 × 874 的手机屏，推荐页是一张可以滚动的长图，详情页按内容块布局；13 个动作全部要落成像素，每个动作先过「能解析、合法、目标可定位」三关，无效动作被拒并给理由。
- **评测**：两种计分模式（Replay 站在记录状态上只问下一步，Rollout 自己走下去），五层共 10 项指标——L0 格式合规（RVA、OVA）、L1 局部行为（Macro-F1、Acc）、L2 序列行为（DM-JSD、TE）、L3 人群保真（PF）、L4 结果保真（ΔCTR、ΔACR、T-JSD），**不合成总分**。
- **训练方法 OPTD**：学生先自己写响应，两个「冻结教师」在同一前缀上各给一份分布（一份看得到整条轨迹的意图、一份看不到），用信任域把带意图的教师限制在无意图分布的 KL 球（ε = 0.02）里，再逐 token 蒸馏给学生；另外用金标 teacher-forcing 项（权重 0.1）锚住行为。

![Figure 1：UserArena 总览]({{ site.baseurl }}/img/in-post/userarena/fig1-overview.png)
*原论文 Figure 1：UserArena 的三件套与五层评测。左：长程历史（同一用户多次访问）、逐步对齐（画像、观察、商品上下文、动作）、线上 A/B（两套策略下真实用户的结果对比）；右：从下到上的五层——L0 环境合规（可执行、合法的动作）、L1 局部行为保真（真实用户下一步）、L2 序列行为保真（长程动态）、L3 个性化人群保真（个体特质与多样性）、L4 结果保真（点击、购买与漏斗）。底栏是平台数据：11,010 名用户、566,102 件商品、64,729 条会话、577,670 个动作、13 种动作类型。*

先记四组数字：

- **8 / 8 与 5 项第一**：单会话主表里 OPTD 在 L1–L4 的 8 项指标全部第一；跨会话 8 项里 5 项第一、2 项第二（Macro-F1 和 ΔCTR 归 STA）。
- **0.713× / 0.287**：线上 A/B 任务上，OPTD 模拟出的 PV-CTR 改版效应是真实效应的 0.713 倍（效应误差 0.287），是唯一超过 0.5× 的模拟器。
- **38.7% / 26.3%**：盲评里 OPTD 被认出是机器的比例最低（38.7%）、把机器误认成真人的比例最高（26.3%）；A/B Agent 被认出的比例是 73.5%。
- **0.3204 / 0.2969**：单次 / 跨次的 Acc（去掉滚动动作后的宏平均）；最好的 Macro-F1 只有 0.4178（单次 OPTD）/ 0.3556（跨次 STA）——「下一步做什么」远没解决。

## 2. 问题在哪：五个维度，两个缺口

已经有不少 benchmark 在测「LLM 能不能模拟用户」：RecAgent、Agent4Rec、SimUSER 用文本轨迹，OPeRA、USB 给了视觉页面，OmniBehavior 有长程，A/B Agent 用合成用户做界面。论文用五个维度把它们排开（Table 1）：**真实轨迹、视觉上下文、完整动作空间、长程（跨会话）、线上 A/B**——只有 USERARENA 五项全占。

![Table 1：相关基准的五个维度]({{ site.baseurl }}/img/in-post/userarena/table1-benchmarks.png)
*原论文 Table 1：相关基准在五个维度上的对比（Real Traces 真实轨迹、Visual Context 视觉上下文、Full Action Space 完整动作空间、Long-Horizon 长程、Production A/B 线上 A/B）。只有 USERARENA 五项全勾：OPeRA、USB 有视觉与完整动作空间但不跨会话；OmniBehavior 长程但没有视觉；A/B Agent 有视觉与动作空间但用户是合成的。*

**为什么「长程」这件事绕不开？** 看论文里那个美妆用户的三次访问（Figure 7(a)，第 8 节细讲）：第一次访问（9 步）加购了睫毛膏和眼霜，第二次（7 步）只点了妆前乳就结束，第三次（10 步）点了眼影后直接购买、又加购。单看任何一次会话，你只能看到「加购」「结束」「购买」这样的孤点；把三次连起来才看得出她在同一个品类里逐步试色、攒清单、最后下单。只模拟单次会话的数据集（OPeRA、USB），测不到这种跨访问的连续性。

![Table 4：跨会话规模对比]({{ site.baseurl }}/img/in-post/userarena/table4-horizon.png)
*原论文 Table 4：跨会话规模对比。OPeRA（51 用户、527 会话）与 USB（5,222 用户、5,274 会话）都是单会话（人均 1.00 次、11.11 / 13.24 个动作）；USERARENA 的跨会话部分有 5,768 名用户、59,378 条会话，人均 10.29 次访问、86.36 个动作。*

论文在 Introduction 里把现状总结为两个缺口：

- **数据缺口**：带真实画像、跨会话历史、视觉界面、且能对上线上结果（点击、加购、购买）的用户行为数据，基本没有公开的；合成用户的数据再大，也没有「真人到底怎么做」这把尺子。
- **评测缺口**：既有评测要么只看文本轨迹（没有视觉 grounding），要么只看单会话（没有长程），要么只有一个总分（看不出是格式坏了还是意图错了）。

于是这篇论文的口径是：**被模拟的是用户，不是导购**。给定画像、历史与当前页面，模型要预测「这个人下一步会做什么、为什么」，而它好不好，由「像不像这个真人群体」的十个分工不同的分数来回答——以及最终的检验：能不能复现一次线上 A/B 的效应。

## 3. 数据与行为画像

数据来自平台正常运营中的去标识日志：11,010 名用户、64,729 条会话、577,670 个动作、566,102 件商品、13 种动作类型、6 个用户画像字段；73,717 次商品点击覆盖 41 个一级品类。图 4 是两张最基本的分布。

![Figure 4：动作与品类分布]({{ site.baseurl }}/img/in-post/userarena/fig4-behavior.png)
*原论文 Figure 4：平台真实轨迹的分布。(a) 13 类动作占比：Feed 下滑 38.34%、点击商品 12.76%、结束会话 11.21%、返回 Feed 10.62%、详情页下滑 10.08%、详情页上滑 4.09%、加购 3.90%、翻图 2.81%、点评论 2.24%、打开评论 1.73%、购买 1.02%、Feed 上滑 0.89%、点规格 0.31%；(b) 被点商品的品类：Apparel 54.90%，其后是 Jewelry 5.77%、Bags 4.83%、Daily goods 4.59%，长尾 Other (31) 12.16%。*

- 动作分布是典型的长尾：下滑类占了快一半，**购买只占 1.02%**。这意味着「把购买预测对」本身就是小概率事件，后面几个指标对「少掉一次购买」并不敏感（第 9 节的对照 ② 会量化）。
- 品类高度集中：Apparel 一家超过一半，但点击覆盖 41 个一级品类——模拟器不能只学会一种购物路径。

![Figure 5：行为统计]({{ site.baseurl }}/img/in-post/userarena/fig5-stats.png)
*原论文 Figure 5：行为统计。(a) 会话长度 CDF：单会话中位 14 个动作、跨会话中位 8 个；(b) 每用户的会话数，均值 10.29；(c) 画像字段可得率（Age 99.3%、City 99.7%、Gender 99.0%、Child 99.9%、Vehicle 99.9%、Brand 99.6%）与被点商品频次（92.0% 只点一次、8.0% 重复点）；(d) 会话内动作路径：按六个语义组（Feed 导航、点击、探索、承诺、返回、结束）行归一化的转移百分比；(e) 相邻两次访问的时间间隔：不到 5 分钟 34.6%、5–30 分钟 10.5%、30 分钟–2 小时 14.6%、2–12 小时 27.1%、12 小时以上 13.3%。*

几个值得记住的统计（论文正文与图 5）：

- **单次会话中位 14 个动作，跨会话中位 8 个**——单次会话平均比跨会话里的单次访问更长；跨会话不是把会话简单拼起来，而是更短、更零碎的访问。
- **画像字段可得率几乎都在 99% 以上**（Age 99.3%、City 99.7%、Gender 99.0%、Child 99.9%、Vehicle 99.9%、Brand 99.6%）——真人画像基本齐全，模拟器却未必用得上（见第 8 节的 prompt 细节）。
- **一行归一化的会话内转移矩阵**（图 5(d)）：Feed 导航有 68% 还是 Feed 导航，点击后有 68% 进入「探索」（详情页浏览/翻图/看评论/看参数），探索之后 50% 继续探索、31% 返回 Feed；「承诺」（加购/购买）之后 48% 返回 Feed、40% 回到探索。
- **相邻会话 53,610 对**：57.8% 的相邻会话会回到上一次会话出现过的品类；两次访问之间不到 5 分钟的占 34.6%，隔 2–12 小时的占 27.1%——既有连续逛的，也有隔夜再来的。

**伦理与界面图像**：论文声明数据使用经平台隐私政策与数据治理授权、删除了可直接识别用户的信息、生产 ID 换成不可关联的顺序 ID；**论文里所有界面图都不是真实用户的 GUI 截图**，而是用去标识会话与商品池在离线 React 环境里重建两列 Feed 与详情页后批量渲染的（Figure 7(b) 的图注也写明了这一点）。数据以非商业研究许可发布。

## 4. 离线环境：13 个动作怎么落成像素

UserArena 的模拟器是一个**会拒绝你的状态机**：每一步先校验动作在当前状态下能不能做，再改状态、给出新的观察（截图 + 文字）。它和日志数据一样大还是小，全由 `simulator/geometry.py` 里的几个常量决定。

![离线环境的几何（自绘）]({{ site.baseurl }}/img/in-post/userarena/fig-env-geometry.svg)
*自绘：离线环境的几何（常量取自 simulator/geometry.py）。左：推荐页 Feed 是 402×874 屏幕上的长图，顶部 chrome 126.734 px、底部 chrome 53.766 px，视口 693.5 px，卡片默认 328 px，滚动距离 1..694（日志缺 distance 时用 331）；可见度 ≥ 0.5 的卡片进 visible_items 写进观察，任何像素在屏内就能点。右：详情页 IPV 是块布局长页，视口 837 px，7 种块（hero、price、sku、params_entry、review、detail_heading、detail_image），最大滚动 = 总高 − 837，实测块与捕获页总高相差不超过 93 px 才采用；13 个动作（feed 4 个 + ipv 10 个，end 共用），每次详情页访问只记一个「首个关键决定」（return / cart / buy / end，其余记 open）。*

```python
# simulator/geometry.py（精简）
SCREEN_WIDTH, SCREEN_HEIGHT = 402, 874
CHROME_TOP, CHROME_BOTTOM = 126.734, 53.766   # 渲染取整后 127 / 54
FEED_VIEWPORT_HEIGHT = SCREEN_HEIGHT - CHROME_TOP - CHROME_BOTTOM  # 693.5
SCROLL_STEP = 331                              # 日志缺 distance 时的步长
MIN_SCROLL_DISTANCE = 1
MAX_SCROLL_DISTANCE = int(round(FEED_VIEWPORT_HEIGHT))   # 694
EXPOSURE_VISIBLE = 0.5
DEFAULT_CARD_HEIGHT = 328.0


def visible_height(bbox, scroll_y, viewport_height=FEED_VIEWPORT_HEIGHT):
    if not bbox:
        return 0.0
    top = float(bbox.get("y", 0.0))
    height = float(bbox.get("height", DEFAULT_CARD_HEIGHT))
    view_bottom = float(scroll_y) + float(viewport_height)
    bottom = min(top + height, view_bottom)
    return max(0.0, bottom - max(top, float(scroll_y)))


def exposure_ratio(bbox, scroll_y, viewport_height=FEED_VIEWPORT_HEIGHT):
    if not bbox:
        return 0.0
    height = float(bbox.get("height", DEFAULT_CARD_HEIGHT)) or 1.0
    return visible_height(bbox, scroll_y, viewport_height) / height


def is_visible(
    bbox, scroll_y, viewport_height=FEED_VIEWPORT_HEIGHT
) -> bool:
    return exposure_ratio(bbox, scroll_y, viewport_height) >= EXPOSURE_VISIBLE


def is_clickable(
    bbox, scroll_y, viewport_height=FEED_VIEWPORT_HEIGHT
) -> bool:
    return visible_height(bbox, scroll_y, viewport_height) > 0.0
```

两个门槛（`≥ 0.5` 写进观察，大于 0 就能点）解释了一个现象：在 Feed 上只要卡片的任何像素在屏里，它就可以被点——所以模型可以点一件「真人从没点过、但此刻在屏上」的商品；这也是第 9 节里「未记录支路」测试能成立的原因。动作的校验理由最后会被归成五类拒绝原因、再映射成三关：

```python
# simulator/actions.py（精简）
CANONICAL = (
    'parse_failure', 'fallback_substituted', 'unknown_action',
    'illegal_in_state', 'target_unresolved',
)


def classify(reason: str) -> str:
    text = (reason or "").strip()
    if not text:
        return ""
    if text in CANONICAL:
        return text
    lowered = text.lower()
    for pattern, canonical in (("not available", "illegal_in_state"),
                               ("resolve", "target_unresolved"),
                               ("unknown action", "unknown_action")):
        if pattern in lowered:
            return canonical
    return text


def gates(reason: str):
    canonical = classify(reason)
    if not canonical:
        return (True, True, True)          # 三关全过
    if canonical in ('parse_failure', 'fallback_substituted'):
        return (False, False, False)       # 连解析都没过
    if canonical in ('unknown_action', 'illegal_in_state'):
        return (True, False, False)        # 能解析，但不合法
    return (True, True, False)             # 合法，但目标定位失败
```

注意 `fallback_substituted`（解析失败后兜底替换出的动作）在三关里按**解析失败**处理：有动作可执行，但这一条输出在 RVA 里记 0。

```python
# simulator/environment.py（精简）
def _feed_actions(self):
    actions = []
    if ((self.logged_replay and not self.evaluation_mode)
            or self._scroll_position < self._max_scroll_y):
        actions.append("scroll_down")
    if self._scroll_position > 0:
        actions.append("scroll_up")
    if self.visible_items:
        actions.append("click")
    actions.append("end")
    return tuple(actions)


def validate_action(self, action):
    if action.action not in self.available_actions():
        layer = "Feed" if self._screen_type == "feed" else "IPV"
        return ActionValidation(
            False, "action is not available on {}".format(layer))
    if not self.logged_replay or self.evaluation_mode:
        if action.action in FEED_SCROLL_ACTIONS + IPV_SCROLL_ACTIONS:
            layout = (self.current_layout()
                      if self._screen_type == "ipv" else None)
            maximum = (geometry.MAX_SCROLL_DISTANCE
                       if self._screen_type == "feed" else
                       layout.viewport_height if layout
                       else geometry.IPV_VIEWPORT_HEIGHT)
            if (type(action.distance) is not int
                    or not 1 <= action.distance <= maximum):
                return ActionValidation(
                    False, "cannot resolve scroll distance")
    if ((not self.logged_replay or self.evaluation_mode)
            and self._screen_type == "feed"
            and action.action in FEED_SCROLL_ACTIONS):
        distance = action.distance
        position = self._scroll_position
        target = (min(position + distance, self._max_scroll_y)
                  if action.action == "scroll_down"
                  else max(0, position - distance))
        if target == position:
            reason = ("action is not available on Feed: "
                      "scroll has no displacement")
            return ActionValidation(False, reason)
    if self._screen_type == "feed" and action.action == "click":
        item = self._resolve_click(action)
        if item is None:
            return ActionValidation(False, "cannot resolve click target")
        return ActionValidation(True, resolved_target=item)
    ...
    return ActionValidation(True, resolved_item_id=current_item_id)
```

读代码能确认的几条「动作规则」：

- **滚动距离是硬约束**：在评测（`evaluation_mode`）里，滚动距离必须是整数且在 `[1, maximum]` 内——Feed 上限 694，IPV 上限是当前布局的视口高（缺省 837）。跳过日志回放时，`logged_replay` 不做这条校验（日志里什么距离都有）。
- **滚不动就是非法**：在 Feed 上贴着底继续 `scroll_down`、或贴着顶 `scroll_up`，`target == position` → 理由是 `action is not available on Feed: scroll has no displacement`。Rollout 里环境会把拒绝理由回给模型让它重试，**无效响应不占步数预算**。
- **Feed 上点商品**必须有可见卡片（`visible_items` 非空才有 `click` 候选），目标解析失败 → `cannot resolve click target`；`end` 永远可用。
- **详情页 IPV**：若当前商品没有记录到的 IPV 状态，`ipv_click_comment` 直接不可用，`ipv_scroll_up` 只在 `scroll_y` 大于 0 时可用；有 IPV 状态时，打开评论/点评论要求「有评论且（在评论子页，或主页面里 review 块可见）」；`ipv_scroll_down` 要求 `scroll_y` 小于 `max_scroll_y`。
- **评论子页与参数面板**：在评论子页做其他动作会隐式回到主页面（`implicit_return`）；点评论、打开评论会关掉参数面板（`params_open = False`）。
- **布局的采用有容差**：`with_measured_blocks(pixel_layout, measured, tolerance=93)`——从渲染长图量出来的块，只有在总高与捕获页相差不超过 93 px 时才采用，否则退回只有页面级高度的布局。

## 5. 两种计分模式与五层评测（式 11–24）

![两种计分模式与五层指标（自绘）]({{ site.baseurl }}/img/in-post/userarena/fig-modes.svg)
*自绘：两种计分模式与五层 10 项指标。Replay：每一步由日志重建状态，π 的输出过「能解析、合法、目标可定位」三关，计 L0 RVA 与 L1 Macro-F1、Acc；Rollout：模型自己走，环境只接受能执行的动作（无效给反馈重试、不计步），计 L0 OVA、L2 DM-JSD 与 TE、L3 PF、L4 ΔCTR、ΔACR、T-JSD，上限单会话 31 步、跨会话 42 步。左下角手算例：三步真值都是点 A，预测点 A、点 B、不可见的 X，得 RVA 0.667、F1 0.800、Acc 0.333。*

**Replay** 考的是「站在真人走过的状态上，下一步预测得像不像」：每一步的初始状态 $x_{t}$ 都由日志重建（截图 + 元素 + 历史），单步独立计分，不回写环境。**Rollout** 考的是「自己走下去有多像真人」：从初始状态出发，之后只靠环境接受的动作推进，直到 `end` 或到上限（single 31 / cross 42 步，即记录里最长动作数加一）。

**L0 · 格式合规（式 11）**：

$VA_{m} = \frac{1}{N_{m}} \sum_{j=1}^{N_{m}} V_{m,j}$

一次输出所有三关都过 $V_{m,j} = 1$，否则 0；**所有输出都进分母**（解析失败、兜底替换都是 0）。Replay 记 RVA、Rollout 记 OVA。

**L1 · 局部行为（式 12–16，仅 Replay）**：Macro-F1 按动作类型算精确率、召回率、F1，再对 $C$（真实类型与有效预测类型的并集）等权平均；无效预测按空预测算。Acc 先去掉四类滚动动作（`scroll_down`、`scroll_up`、`ipv_scroll_down`、`ipv_scroll_up`），再对剩下动作类型算**严格命中率**，等权平均：点击要比对商品 ID（缺 ID 才比精确标题），点评论要比对 review 序号。

$Precision_{c} = \frac{TP_{c}}{TP_{c} + FP_{c}}, \quad Recall_{c} = \frac{TP_{c}}{TP_{c} + FN_{c}}, \quad F1^{(c)} = \frac{2 Precision_{c} Recall_{c}}{Precision_{c} + Recall_{c}}$

$F1 = \frac{1}{\lvert C \rvert} \sum_{c \in C} F1^{(c)}$

$\mathrm{Acc} = \frac{1}{\lvert C_{NS} \rvert} \sum_{c \in C_{NS}} \frac{h_{c}}{n_{c}}$

**L2 · 序列行为（式 17–19，仅 Rollout）**：DM-JSD 比较两边「首个关键决定」的分布（每次详情页访问只记第一个承诺动作：回首页 → return、加购 → cart、购买 → buy、结束 → end，翻图/看参数/看评论/滚动 → open）；TE 比较平均已执行动作数（含终止动作，截断按已执行长度计）。

$\mathrm{JSD}(P, Q) = \frac{1}{2} \sum_{d \in D} P(d) \log_{2} \frac{P(d)}{M(d)} + \frac{1}{2} \sum_{d \in D} Q(d) \log_{2} \frac{Q(d)}{M(d)}, \quad M(d) = \frac{1}{2} (P(d) + Q(d))$

$\mathrm{DM}\text{-}\mathrm{JSD} = \mathrm{JSD}(q_{R}, q_{S})$

$\mathrm{TE} = \lvert \bar \ell_{S} - \bar \ell_{R} \rvert, \quad \bar \ell_{X} = \frac{1}{\lvert X \rvert} \sum_{s \in X} \ell_{s}$

**L3 · 人群保真（式 20–21，仅 Rollout）**：每个组给一个 $F_{g}$，是 8 块行为签名的平均距离的补——会话长度、动作分布、信息深度分布、详情页进入率、详情页返回比例、转化（加购率差与购买率差取均值）、商品品类分布、商品价格分布；分布块用底为 2 的 JSD，比率块用绝对差。三个分层方案（活跃度、购买倾向、品类广度）各自把用户分组，组内真实与模拟各至少 30 条会话才计入；PF 是三个方案得分的等权平均。

$F_{g} = 1 - \frac{1}{8} \sum_{b=1}^{8} d_{g,b}$

$\mathrm{PF} = \frac{1}{\lvert K \rvert} \sum_{k \in K} F_{k}, \quad F_{k} = \frac{1}{\lvert G_{k} \rvert} \sum_{g \in G_{k}} F_{g}$

**L4 · 结果保真（式 22–24，仅 Rollout）**：ΔCTR 是两边「点击 / Feed 动作」之差的绝对值；ΔACR 是「加购 / 点击」之差；T-JSD 是四类结局（purchase、truncated、cart_only、browse_only，按 purchase 优先的优先级归类）分布之间的 JSD。

$\Delta \mathrm{CTR} = \lvert v_{S}^{\mathrm{click}} - v_{R}^{\mathrm{click}} \rvert, \quad v_{X}^{\mathrm{click}} = c_{X} / f_{X}$

$\Delta \mathrm{ACR} = \lvert v_{S}^{\mathrm{cart}} - v_{R}^{\mathrm{cart}} \rvert, \quad v_{X}^{\mathrm{cart}} = a_{X} / c_{X}$

$\mathrm{T}\text{-}\mathrm{JSD} = \mathrm{JSD}(T_{R}, T_{S}), \quad T_{X}(o) = n_{X}(o) / \lvert X \rvert$

### 5.1 三个手算例子

官方仓库的 `outputs/metric_walkthrough.py` 里就带了一个 Replay 手算例：三步真值都是「点 A」，预测分别是点 A、点 B、点不可见的 X——三关过后只有 A 有效所以 RVA = 2/3；类型都对（三类的预测动作都是 click）但 B 目标错、X 无效，Macro-F1 = 0.8；严格命中只有第一步，Acc = 1/3：

```python
# outputs/metric_walkthrough.py（精简）
steps = [
    ReplayStep(
        session_id=f"demo-{i}", step_index=1, layer="feed",
        gt_action="click", gt_target_item_id="A",
        pred_action="click", pred_target_item_id=target,
        target_resolved=(target != "X"),
        reject_reason="target_unresolved" if target == "X" else "",
    )
    for i, target in enumerate(("A", "B", "X"))
]
score = headline(replay_report(ReplayTrace(steps)))
assert score == {"RVA": round(2/3, 4), "F1": 0.8, "Acc": round(1/3, 4)}
```

另外两个指标各有一个「盲区」例子（来自笔记里的手算）：

- **DM-JSD 只看首个关键决定**：一次访问「点眼影 → 看参数 → 加购 → 购买 → 返回」，加购是第一个承诺动作，这条访问在 DM-JSD 里只记一次 `cart`——后面的购买不进这个指标。
- **TE 只看平均长度**：真实两条轨迹长为 5 和 15，模拟两条都是 10，平均都是 10 → TE = 0，哪怕逐条长度全错。
- **PF 是组内平均**：它比的是「组内平均签名」，同组两条轨迹互换不会改变组内任何一项平均（第 9 节的对照 ③ 就靠这一点）。

### 5.2 公开样本的漏斗与三个「购买」数字

公开的 535 条会话刚好能走一遍漏斗（`outputs/audit.json`）：

| 阶段 | 计数 | 比率 |
| --- | ---: | ---: |
| 已执行 Feed 动作 | 4,261 | — |
| 点击（进入详情页） | 735 | CTR = 17.25% |
| 详情页访问 | 735 | — |
| 加购 `ipv_cart` | 315 | ACR = 42.86% |
| 购买 `ipv_buy` | 83 | — |

这三个「购买」数字别搞混：**83** 是 `ipv_buy` 动作的个数（一次访问里可以买多次）；**73** 是「首个关键决定 = buy」的访问数（735 次访问的首决定分布：return 381、cart 264、buy 73、end 17、open 0）；**72** 是终局为 purchase 的会话数（535 条会话的终局：purchase 72、cart_only 234、browse_only 229）。同一个人先加购再购买，这次访问的首决定记 cart；一条会话里买过任何东西，终局就按 purchase 优先归类。

### 5.3 读表建议

- **先看 L0**：主表里几乎所有方法 RVA / OVA 都在 0.95 以上，格式合规不是难点；唯一例外是 GUI 的 A/B Agent（单会话 OVA 0.6302）——它连「返回一个可执行动作」都经常做不到，看它的其他指标意义有限。
- **L1 看绝对水平**：最好的 Macro-F1 0.4178 / 0.3556，Acc 0.3204 / 0.2969。「站在真实状态上预测下一步」在 13 类动作、上千件商品上仍然很难；这是全文最诚实的数字。
- **L2 看粒度**：DM-JSD 本身很小（最好 0.0156 / 0.0284），因为它只比 5 类首决定的分布；TE 最好 1.72（单次）/ 0.72（跨次）个动作。
- **L3 普遍偏高**：PF 在 0.80–0.89 之间，因为组内平均签名（平均长度、购买率……）相对好凑；它测的是群体画像的均值像不像，不是个人（第 9 节对照 ③）。
- **L4 看方向**：T-JSD 单次最好 0.0387、跨次 0.0077（四类粗结局）；ΔCTR / ΔACR 更细，而且在下一篇线上 A/B（表 3）里换成了「改版效应比」来直接对照。
- **单次与跨次分开看**：跨会话对人更难（Acc、F1 都掉），别拿单次第一去推断跨次。

## 6. OPTD：两个冻结教师，一个信任域（式 1–10）

为什么不能直接 SFT 或 GRPO？论文 Figure 2 给了三句话：SFT 用 teacher forcing 学单一金标，有训练与测试不一致（训练见的是金标前缀，推理时见的是自己的前缀）、会惩罚其他合法动作、目标只看一步；GRPO 采样 rollout 解掉了不一致，但一个轨迹一个标量奖励，信用分配太粗，而且奖励看不见「整段会话的意图」；OPTD 想两头都要：采样学生的 rollout，让一个带着轨迹意图的教师逐 token 指导，但用信任域防止教师跑太远。

![三种监督信号对比]({{ site.baseurl }}/img/in-post/userarena/fig2-supervision.png)
*原论文 Figure 2：三种监督信号。SFT 用 teacher forcing 学单一金标——训练与测试不一致、惩罚其他合法动作、目标只看一步；GRPO 采样 rollout 但只给一个标量奖励——没有训练与测试不一致，但信用分配粗、奖励看不见会话意图；OPTD 在采样 rollout 上用轨迹意图增强的教师给出逐 token 的稠密指导——没有训练与测试不一致、稠密 token 级信用、与整条轨迹的意图对齐。*

![OPTD 四阶段（自绘）]({{ site.baseurl }}/img/in-post/userarena/fig-optd.svg)
*自绘：OPTD 的四个阶段（式 1–10）。学生从真实状态 x_t 出发生成自己的响应；意图 z_u 由整条训练轨迹抽出（typed anchors），只给教师、不进学生输入；两个冻结教师在同一前缀上分别给出带意图的分布与不带意图的分布；信任域取 KL(q^λ 与 q^0) ≤ ε = 0.02 的最大 λ（8 次二分，精度 ≤ 1/256，上限 λ = 1）；总损失 = 蒸馏项 + 0.1 × 金标项，梯度只进学生。*

**① 学生自己写前缀（式 1）**：从真实状态 $x_{t}$ 出发，用当前策略采样一整条响应（rationale + 动作 + 终止 token），教师只在这个**学生自己写出来的前缀**上打分——这对应推理时的情形（推理时模型只接自己的前缀），也是「on-policy」。

$\tilde y_{t} = (\tilde y_{t,1}, \ldots, \tilde y_{t,\lvert \tilde y_{t} \rvert}) \sim \pi_{\theta}(\cdot \mid x_{t})$

**② 意图监督（式 2–4）**：$z_{u} = E(u)$ 由一条**完整的训练轨迹**（跨会话则是多次访问）抽出，$E$ 是 Qwen3.5-397B。表 5 与 Figure 8(b) 的口径：它是带类型的锚点（偏好、比较标准、信息需求等），排除具体动作、商品、价格、结局、未来页面与证据步号；**只给教师，不进学生输入**（学生既看不到 $z_{u}$，也看不到未来观察）。同一份冻结的 SFT checkpoint 被问两次：不带意图得到 $q_{t,k}^{0}$，带意图得到 $q_{t,k}^{I}$。两者只在同一前缀上差一个 $z_{u}$，差值就是「意图」想推动的漂移。

$z_{u} = E(u)$

$q_{t,k}^{I}(v) = P(v \mid x_{t}, z_{u}, \tilde y_{t,\lt k}), \quad q_{t,k}^{0}(v) = P(v \mid x_{t}, \tilde y_{t,\lt k})$

**③ 信任域（式 5–6）**：沿「几何路径」在无意图与意图两个分布之间插值，取值 $q_{t,k}^{\lambda} \propto (q_{t,k}^{0})^{1-\lambda} (q_{t,k}^{I})^{\lambda}$——在对数空间里就是 $\mathrm{softmax}(\log q^{0} + \lambda (\log q^{I} - \log q^{0}))$。$\lambda_{t,k}$ 取「$\mathrm{KL}(q_{t,k}^{\lambda} \parallel q_{t,k}^{0}) \le \epsilon$ 的最大 $\lambda$」：当意图教师的 KL 本来就小于 $\epsilon$ 时直接取 $\lambda_{\max} = 1$（完全信意图）；超过预算就退回预算边界（最多只信这么多）。沿路径 KL 对 $\lambda$ 单调不减，可行集是一个区间，所以可以逐 token 二分——代码是固定 8 次（区间宽度 1/256）。

$q_{t,k}^{\lambda}(v) = \frac{q_{t,k}^{0}(v)^{1-\lambda} q_{t,k}^{I}(v)^{\lambda}}{\sum_{v^{\prime} \in V} q_{t,k}^{0}(v^{\prime})^{1-\lambda} q_{t,k}^{I}(v^{\prime})^{\lambda}}$

$\lambda_{t,k} = \max \left\lbrace \lambda \in [0, \lambda_{\max}] : D_{\mathrm{KL}}\left( q_{t,k}^{\lambda} \parallel q_{t,k}^{0} \right) \le \epsilon \right\rbrace$

**④ 训练目标（式 7–10）**：在**同一批状态** $x_{t}$ 上算两个损失。$L_{\mathrm{dist}}$ 是学生分布 $p_{t,k} = \pi_{\theta}(\cdot \mid x_{t}, \tilde y_{t,\lt k})$ 与信任域教师 $q_{t,k}^{\lambda}$ 的广义 JSD（$\beta = 0.5$ 时就是标准 JSD），每条响应内先对 token 平均、再对状态平均；$L_{\mathrm{GT}}$ 是金标 $y_{t}$ 的 teacher-forcing 交叉熵（前缀换成记录里的回答，包含 rationale、动作与终止 token）；总损失 $L = L_{\mathrm{dist}} + \beta L_{\mathrm{GT}}$，这里的 $\beta = 0.1$ 是 grounding 权重。**注意论文里有两个 $\beta$**：式 (7) 里乘 $L_{\mathrm{GT}}$ 的是 0.1，式 (8) 里 JSD 的混合系数是 0.5；代码里分别叫 `gold_coefficient` 与 `beta`。$\lambda$ 由二分算出后当常数用，教师输出只当常数，梯度只进学生。

$L = L_{\mathrm{dist}} + \beta L_{\mathrm{GT}}$

$\mathrm{JSD}(q_{t,k} \parallel p_{t,k}) = \beta D_{\mathrm{KL}}(q_{t,k} \parallel m_{t,k}) + (1-\beta) D_{\mathrm{KL}}(p_{t,k} \parallel m_{t,k}), \quad m_{t,k} = \beta q_{t,k} + (1-\beta) p_{t,k}$

$L_{\mathrm{dist}} = \mathbb{E}\left[ \frac{1}{\lvert \tilde y_{t} \rvert} \sum_{k=1}^{\lvert \tilde y_{t} \rvert} \mathrm{JSD}(q_{t,k} \parallel p_{t,k}) \right]$

$L_{\mathrm{GT}} = \mathbb{E}\left[ -\frac{1}{\lvert y_{t} \rvert} \sum_{k=1}^{\lvert y_{t} \rvert} \log \pi_{\theta}(y_{t,k} \mid x_{t}, y_{t,\lt k}) \right]$

### 6.1 读代码：信任域教师怎么二分

`optd/objective.py` 的 `trust_region_teacher` 把上面三条公式写成了一个逐 token 的二分：先在 log 概率里求 `residual = privileged − base`（即 $\log q^{I} - \log q^{0}$），`interpolate(scale)` 就是带温度的 softmax；每条 token 各自维护 `lower` / `upper`，8 次循环后 `scale` 取 `lower`（可行侧），没超预算的 token（`constrained` 为假）直接用满 `maximum_scale`。全程 `float64`、所有教师输入先 `detach`，返回的 guided 是不带梯度的 log 概率。

```python
# optd/objective.py（精简）
def trust_region_teacher(privileged_logits, base_logits, *,
                         kl_budget=0.02, maximum_scale=1.0,
                         search_steps=8, temperature=1.0):
    dtype = torch.float64 if torch.float64 in (
        privileged_logits.dtype, base_logits.dtype) else torch.float32
    privileged = F.log_softmax(
        privileged_logits.detach().to(dtype) / temperature, dim=-1)
    base = F.log_softmax(
        base_logits.detach().to(dtype) / temperature, dim=-1)
    residual = privileged - base
    scale_shape = (*privileged.shape[:-1], 1)

    def interpolate(scale):
        return F.log_softmax(base + scale * residual, dim=-1)

    upper = privileged.new_full(scale_shape, maximum_scale)
    full = privileged if maximum_scale == 1 else interpolate(upper)
    full_kl = (full.exp() * (full - base)).sum(-1).clamp_min(0)
    constrained = full_kl > kl_budget
    lower = torch.zeros_like(upper)
    for _ in range(search_steps):              # 每条 token 各自二分
        middle = (lower + upper) * 0.5
        candidate = interpolate(middle)
        kl = (candidate.exp() * (candidate - base)).sum(-1)
        feasible = (kl <= kl_budget).unsqueeze(-1)
        lower = torch.where(feasible, middle, lower)
        upper = torch.where(feasible, upper, middle)
    scale = torch.where(constrained, lower.squeeze(-1),
                        torch.full_like(full_kl, maximum_scale))
    guided = torch.where(constrained.unsqueeze(-1),
                         interpolate(scale.unsqueeze(-1)), full)
    kl = (guided.exp() * (guided - base)).sum(-1).clamp_min(0)
    return guided, scale.detach(), kl.detach()
```

广义 JSD 则在对数域凑混合分布：`m = β q + (1−β) p` 用 `logaddexp(student + log(1−β), teacher + log β)` 一次算出，`β = 0` 退化成 $\mathrm{KL}(\text{teacher} \parallel \text{student})$、`β = 1` 退化成 $\mathrm{KL}(\text{student} \parallel \text{teacher})$；`_action_mean` 是「先按行除 token 数、再跨行平均」，与式 (9) 的「响应内先平均 token、再平均状态」一致。

```python
# optd/objective.py（精简）
def generalized_jsd_loss(student_logits, teacher_log_probs,
                         response_mask, *, beta=0.5):
    mask = response_mask.bool()
    dtype = (torch.float64 if torch.float64 in (
        student_logits.dtype, teacher_log_probs.dtype) else torch.float32)
    student = F.log_softmax(student_logits.to(dtype), dim=-1)
    teacher = teacher_log_probs.detach().to(dtype)
    if beta == 0:
        divergence = F.kl_div(student, teacher, reduction="none",
                              log_target=True)
    elif beta == 1:
        divergence = F.kl_div(teacher, student, reduction="none",
                              log_target=True)
    else:
        mixture = torch.logaddexp(student + math.log1p(-beta),
                                  teacher + math.log(beta))
        divergence = beta * F.kl_div(mixture, teacher, reduction="none",
                                     log_target=True)
        divergence += (1 - beta) * F.kl_div(mixture, student,
                                            reduction="none",
                                            log_target=True)
    return _action_mean(divergence.sum(-1), mask)
```

### 6.2 读代码：一次 OPTD 更新长什么样

`optd/adapter.py` 是单进程的参考实现（用真实模型时由调用方提供 `prepare` 回调，把图像、mask、position 都重建好）。构造函数里把教师冻住并设成 `eval()`；`step()` 对每条状态依次：学生 `generate()` → 教师两个前向都在 `torch.no_grad()` 里 → 学生带梯度 `score()` → 蒸馏项 `backward()` → 算金标项再 `backward()`。显存上每步只留一条响应的计算图（`del` 掉中间量），最后检查所有学生梯度有限，否则抛 `FloatingPointError` 并且不执行更新。

```python
# optd/adapter.py（精简）
def __init__(self, student, teacher, *, gold_coefficient=0.1,
             beta=0.5, trust_region_kl=0.02):
    self.student, self.teacher = student, teacher
    self.gold_coefficient = gold_coefficient
    self.beta, self.trust_region_kl = beta, trust_region_kl
    teacher.model.requires_grad_(False)
    teacher.model.eval()


# TorchBackend 的默认生成参数（单进程示例的默认值）
self.generation_kwargs = dict(generation_kwargs or {
    "max_new_tokens": 512, "do_sample": True, "temperature": 0.8})

# OptdAdapter.step 的循环体
for i, state in enumerate(states):
    response = self.student.generate(state.context)
    with torch.no_grad():
        base = self.teacher.score(state.context, response)
        privileged = self.teacher.score(state.privileged_context, response)
        guided, _, kl = trust_region_teacher(
            privileged, base, kl_budget=self.trust_region_kl)
    student = self.student.score(state.context, response)
    mask = torch.ones(student.shape[:2], dtype=torch.bool,
                      device=student.device)
    kd = generalized_jsd_loss(student, guided.to(student.device),
                              mask, beta=self.beta) / len(states)
    kd.backward()
    gold = self.student.score(state.context, state.gold_token_ids)
    gold_ids = state.gold_token_ids.to(gold.device).unsqueeze(0)
    gold_mask = torch.ones_like(gold_ids, dtype=torch.bool)
    gt = supervised_action_loss(gold, gold_ids, gold_mask) / len(states)
    (self.gold_coefficient * gt).backward()
```

两点读代码的细节：

- **`generation_kwargs` 的默认值是温度 0.8、不设 top-p**；论文的 Rollout 评测用的是温度 1.0、top-p 0.95。单进程示例的默认值不是论文实验配置——真实训练的采样参数由 RL 引擎（ROLL + vLLM）或调用方给出。
- **金标项可选按动作类别加权**：`action_class_weights(actions, frequencies, power=0.5, cap=2.0)` 给低频动作（如购买）更高的权重——先取 `freq^(−0.5)`，再 64 步二分把「截顶 2.0 后」的均值归一到 1。README 说这是可选项，式 (10) 的原定义不加权。而 `optd/framework.py` 给 ROLL / verl 提供的 `worker_loss` 把同一批行分成两类：`kind = 0`（学生采样行）算蒸馏，`kind = 1`（金标行）算 teacher forcing，`paired_row_weights` 在拆 microbatch **之前**就把每行权重定成 `1 / state_count`（GT 行再乘类别权重），所以归一化是在整个 update 上，而不是每个 microbatch 上。

```python
# optd/framework.py（精简）
def paired_row_weights(state_count, gold_weights=None):
    weights = torch.full((2 * state_count,), 1 / state_count,
                         dtype=torch.float64)
    if gold_weights is not None:
        weights[state_count:] *= gold_weights.to(weights)
    return {
        "optd_kind": torch.tensor(
            [0] * state_count + [1] * state_count, dtype=torch.long),
        "optd_weight": weights,
    }


# worker_loss 的核心循环：sampled=0 蒸馏、GT=1 teacher forcing
for i in range(len(logits)):
    size = int(mask[i].sum())
    row, active = aligned[i:i+1, :size], mask[i:i+1, :size]
    if int(kinds[i]) == 0:                     # 学生自己写的 -> 蒸馏
        with torch.no_grad():
            guided, _, kl = trust_region_teacher(
                privileged, base, kl_budget=config.trust_region_kl)
        kd = kd + weights[i] * generalized_jsd_loss(
            row, guided, active, beta=config.beta)
    else:                                      # 金标行 -> teacher forcing
        gt = gt + weights[i] * supervised_action_loss(
            row, targets[i:i+1, :size], active)
total = kd + config.gold_coefficient * gt
if not torch.isfinite(total):
    raise FloatingPointError("Nonfinite OPTD loss")
```

**超参与训练配置（论文附录 B）**：底座 Qwen3.5-2B、32k 上下文；SFT warm-up 的 rationale 由 Qwen3.5-397B 生成（第一人称），之后把 SFT checkpoint 同时当学生初始化和冻结教师；Adam 峰值学习率 2e-8、零 weight decay、线性 warmup + 线性 decay；$\epsilon = 0.02$、$\lambda_{\max} = 1$、8 次二分；JS 混合 $\beta = 0.5$、grounding $\beta = 0.1$；基础设施 ROLL + vLLM + Megatron-Core，BF16、TP/SP、activation recomputation。GRPO 基线：batch 64、组 8、KL 初值 0.001、KL loss 0.01、温度 0.99、top-p 0.95。推理评测：Replay 用 greedy，Rollout 温度 1.0、top-p 0.95，单步至多 512 token，上限单会话 31 步、跨会话 42 步。

## 7. 实验

**主实验（Table 2）**：9 个方法——文本侧是 RecAgent、Agent4Rec、SimUSER（已有模拟器）与 Shop-R1、Customer-R1、AlignUSER（推荐 / 用户建模方法的移植），GUI 侧是 A/B Agent、STA 与 OPTD；全部统一 Qwen3.5-2B、32k 上下文，数据按用户 8:1:1（seed 42）。

![Table 2：主结果]({{ site.baseurl }}/img/in-post/userarena/table2-results.png)
*原论文 Table 2：主结果。9 个方法 × 单会话 / 跨会话 × 10 项指标；粗体为列内最优、下划线为次优。单会话里 OPTD 在 L1–L4 的 8 项全部第一（F1 0.4178、Acc 0.3204、DM-JSD 0.0156、TE 1.72、PF 0.8692、ΔCTR 0.0026、ΔACR 0.0430、T-JSD 0.0387）；跨会话里 Acc、DM-JSD、TE、PF、T-JSD 五项第一，Macro-F1 与 ΔCTR 归 STA，ΔACR 归 A/B Agent，OPTD 的 ΔCTR、ΔACR 排第二。GUI 组里 A/B Agent 的单会话 OVA 只有 0.6302。*

把 STA 与 OPTD 摘出来（单次 / 跨次）：

| 指标 | 单次 STA | 单次 OPTD | 跨次 STA | 跨次 OPTD |
| --- | ---: | ---: | ---: | ---: |
| RVA ↑ | 0.9856 | 0.9773 | 0.9563 | 0.9578 |
| OVA ↑ | 0.9768 | 0.9712 | 0.9830 | 0.9792 |
| Macro-F1 ↑ | 0.4030 | **0.4178** | **0.3556** | 0.3456 |
| Acc ↑ | 0.2899 | **0.3204** | 0.2919 | **0.2969** |
| DM-JSD ↓ | 0.0245 | **0.0156** | 0.0465 | **0.0284** |
| TE ↓ | 1.77 | **1.72** | 0.81 | **0.72** |
| PF ↑ | 0.7958 | **0.8692** | 0.8911 | **0.8929** |
| ΔCTR ↓ | 0.1080 | **0.0026** | **0.0099** | 0.0357 |
| ΔACR ↓ | 0.1880 | **0.0430** | 0.1577 | **0.1399** |
| T-JSD ↓ | 0.1519 | **0.0387** | 0.0173 | **0.0077** |

读法：OPTD 对 STA 的优势集中在 L2–L4（DM-JSD 单次 0.0156 对 0.0245、T-JSD 0.0387 对 0.1519、PF 0.8692 对 0.7958）；跨会话上 STA 的 Macro-F1 与 ΔCTR 更好，但 OPTD 的 Acc、DM-JSD、TE、PF、T-JSD 都领先。一个容易忽略的点是 RVA / OVA 这类 L0 指标在强方法之间几乎没差（0.97–0.98），**真正的区分度都在 L1 以下**。

**线上 A/B 效应复现（Table 3）**：任务设置是固定 10,000 用户池 + 冻结商品目录，两套策略各分 5,000 用户、同一分配与同一目录；PV-CTR = 总点击动作数 / 总曝光页次数（重复曝光计入）；策略效应 = treatment − control；效应比 = 模拟效应 / 线上效应，效应误差 = 效应比与 1 之差。五个任务专用 checkpoint 都在这个任务上重训过。

![Table 3：线上 A/B 效应复现]({{ site.baseurl }}/img/in-post/userarena/table3-ab.png)
*原论文 Table 3：线上 A/B 效应复现。五列是任务专用 checkpoint、未微调的 Qwen3.5-2B、以及两个前沿模型；左边是模拟出的 PV-CTR 效应与线上真实效应之比（越接近 1 越好，低于 1 是低估），右边是效应误差（越接近 0 越好）。OPTD 0.713×、误差 0.287，是唯一一档超过 0.5× 的模拟器；GPT-6 系的零样本模型高估（1.576×、2.154×）。论文正文：OPTD 仍低估 28.7% 的生产效应，效应误差比次近的模拟器低 50.2%。*

- 其它任务专用模拟器普遍把效应缩到几乎看不见（Shop-R1 0.162×、Customer-R1 0.191×、STA 0.297×、AlignUSER 0.020×）；未微调的 Qwen3.5-2B 只有 0.004×。
- 零样本前沿模型反过来**高估**：GPT-6-Sol 1.576×、GPT-6-Luna 2.154×——会「模拟」，不等于校准过效应量。
- OPTD 的 0.713× 是唯一过 0.5× 的：能复现约七成的改版效应。但论文自己强调 **仍低估 28.7%**——这既是方法的最好成绩，也是当前模拟用户离「能替代真人 A/B」还差的距离。

**消融与盲评（Figure 3）**：五个变体——w/o on-policy（蒸馏改在记录前缀上）、w/o intent（教师不看 $z_{u}$）、w/o trust region（教师直接用带意图的 $q^{I}$）、w/o grounding（金标项权重 0）、w/o SFT（教师与学生都从 base 初始化）。

![Figure 3：消融与盲评]({{ site.baseurl }}/img/in-post/userarena/fig3-ablation-turing.png)
*原论文 Figure 3：消融（左）与盲评（右）。左：Full 与五个去掉一个组件的变体，纵轴是相对 Full 的表现（Full = 1.0；L1 轴截到 0.98–1.00，w/o SFT 的 0.316 用箭头标出）。去掉 on-policy、intent、trust region、grounding 都会在至少一项指标上掉分：L1 上 w/o intent 掉得最多（约 0.980），L4 Terminal JSD 上五个变体都掉到约 0.55–0.66（w/o SFT 只剩约 0.2）；w/o SFT 在 L1–L3 也掉得最狠。右：盲评票占（Human win 认出机器、Model win 把机器认成人、Unsure 弃权）：A/B Agent 73.5% / 24.5% / 2.0%，STA 42.0% / 33.7% / 24.3%，Customer-R1 42.5% / 10.5% / 47.0%，OPTD 38.7% / 26.3% / 35.0%。*

- 消融结论（论文原文）：去掉任何一个组件，都会在至少一项指标上掉分；**w/o SFT 退化最明显**（L1 Macro-F1 相对值只剩 0.316、L2 约 0.33、L4 约 0.2）；w/o intent 在 L1 上掉得最多（0.980），w/o trust region 与 w/o grounding 主要表现在 L4 Terminal JSD（约 0.55–0.58）。
- 盲评设置（附录 C.4）：OPTD、Customer-R1、STA、A/B Agent 四个模拟器，每个 200 对轨迹（held-out test set），3 名成年标注者逐对独立判断（匿名、顺序随机）；Human win = 正确认出模拟轨迹，Model win = 把真人误认成模拟，Unsure = 弃权。OPTD 的 Human win 最低（38.7%）、Model win 最高（26.3%）。标注者一致性 Fleiss $\kappa = 0.528$——测的是三个标注者彼此多一致，不是归因正确性。

![Figure 6：效率]({{ site.baseurl }}/img/in-post/userarena/fig6-cost.png)
*原论文 Figure 6：单会话 Rollout 的效率（第 1–31 步）。左列 A、C、E 是文本模拟器，右列 B、D、F 是 GUI 模拟器；A、B 是每步总 token 数（同一轨迹步的多次调用求和，含无效动作重试），C、D 是每步延迟（秒），E、F 是到达第 k 步的会话数。GUI 组里 STA 与 OPTD 的延迟都在 0.3 秒上下、OPTD 的 token 略少于 STA；A/B Agent 延迟 1 秒以上，且第 15 步之后几乎没有会话继续。文本组里 AlignUSER 前段 token 最高，Customer-R1 在后段最贵。*

效率（附录 C.2）：统计口径是同一轨迹步的所有模型调用（含方法内部调用与无效动作重试）先求和；每条到达第 $k$ 步的轨迹给均值加减一个样本标准差；不插补缺失的步（没有轨迹到达时曲线就结束）。结论是带上下文的 GUI 模拟器 token 随步数增长，OPTD 的 token 一般少于 STA、延迟曲线几乎重合；到达第 15 步之后 GUI 组只剩 STA 与 OPTD 还有会话（A/B Agent 因为无效响应太多而掉队）。

## 8. 案例与 prompt：模型到底看到了什么

Figure 7 与 Figure 8 是论文的定性案例，也最能说明「长程意图」是什么样。

![Figure 7(a)：跨会话动作序列]({{ site.baseurl }}/img/in-post/userarena/fig7a-sequence.png)
*原论文 Figure 7(a)：同一个用户的跨会话动作序列（三次访问、26 个动作）。Session 1（9 步）：下滑 ×2 → 点 ① Brow Mascara → 加购 → 返回 Feed → 下滑 → 点 ② Eye Cream → 加购 → 结束；Session 2（7 步）：下滑 ×4 → 点 ③ Makeup Primer → 返回 Feed → 结束；Session 3（10 步）：下滑 ×4 → 点 ④ Eyeshadow → 购买 → 加购 → 详情页下滑 → 详情页上滑 → 结束。浅灰是浏览与导航、浅蓝是商品查看、浅橙是承诺动作。*

![Figure 7(b)：四次点击前的 Feed 观察]({{ site.baseurl }}/img/in-post/userarena/fig7b-feed.png)
*原论文 Figure 7(b)：上面四次点击发生前的 Feed 观察图（① Brow Mascara、② Eye Cream、③ Makeup Primer、④ Eyeshadow），红框标出被点的卡片。这些界面不是真实用户的 GUI 截图，而是用去标识会话与商品池在离线 React 环境重建后批量渲染的。*

![Figure 8(a)：另一个用户的跨会话动作序列]({{ site.baseurl }}/img/in-post/userarena/fig8a-sequence.png)
*原论文 Figure 8(a)：另一个用户的四次访问、48 个动作。S1 点 ① Satin Dress；S2 点 ② Letter Necklace；S3 依次点 ③ Blue Scarf、④ Polka-dot Dress、⑤ Handbag，对 Handbag 在详情页下滑、加购、再下滑后返回；S4 依次点 ⑥ Linen Dress、⑦ Heart Hair Tie、⑧ UV Umbrella，对伞做了翻图。*

![Figure 8(b)：轨迹级意图锚点]({{ site.baseurl }}/img/in-post/userarena/fig8b-intent.png)
*原论文 Figure 8(b)：轨迹级意图抽取器从 (a) 的完整轨迹里抽出的六个 typed anchors：三条偏好（偏好法式、优雅、浪漫的女装与配饰；看重精品店真实性与可信购买渠道；也看重便携等实用功能）、一条比较标准（把明星关联款式当作吸引线索）、一条信息需求（决定前要看材质、设计与真实上身效果）、一条承诺信号（审美与质量达标时购买意图更强）。*

![Figure 9：盲评界面]({{ site.baseurl }}/img/in-post/userarena/fig9-interface.png)
*原论文 Figure 9：盲评界面。左 Trajectory A（Step 1/12）与右 Trajectory B（Step 1/13）并排，顶部给用户画像与最近点击、购买；每一步列出动作与红框点击对象，两边第一个动作都是点「Modern sculptural floor lamp」；底部填理由后从 A、Unsure、B 里选「哪一条是机器生成的」。*

![Table 5：学生与教师共享的 prompt 结构]({{ site.baseurl }}/img/in-post/userarena/table5-prompt.png)
*原论文 Table 5：学生与教师共享的 prompt 结构。System instruction：扮演真实购物者，从给定上下文推断下一步动作，先给简洁的第一人称 rationale 再给结构化动作；User context：画像与最近购买、最近点击（各最多 20 个标题，连续重复折叠）；Interaction history：单会话保留最近 10 个动作、跨会话 20 个；Current environment：截图、页面描述、可见元素、页面状态；Executable actions：当前状态可接受动作的 JSON 列表（含合法目标与滚动范围）；教师独有：轨迹级意图（只给训练用、从不给学生）；共享响应格式：rationale + action，动作必须匹配一个可执行候选。*

读 `simulator/prompts.py` 能确认的几个实现细节：

- **画像只拼三个字段**：`profile_block` 只取 `Age`、`Gender`、`City`（图 5(c) 的六字段里 Child、Vehicle、Brand 不进 prompt；公开数据里 `user_info` 也只有这三个键）。两个历史列表各最多 `PROFILE_ITEMS = 20` 个标题，并注明「连续重复已折叠」，空时写 `None`。
- **历史预算是硬的**：`build_prompt` 把「当前 prompt 的 token 数 + 每张图 1280 + 预留 `max(512, 响应 token 数)`」与 `cutoff_len = 32768` 比较；超了就从**最旧**的历史动作开始丢（`retained.pop(0)`），一条不剩还超就 `raise ValueError`。所以表 5 的「单会话最近 10 个、跨会话 20 个」是上限，不是保证。
- **跨会话的提示语**明说：一条轨迹含多次访问，`end` 结束一次访问，之后的动作属于下一次访问。
- **教师 prompt = 学生 prompt + 一段意图**：`teacher_prompt` 只在末尾追加 `# Trajectory-level intent (frozen teacher only; training only)` 与若干个锚点，并把意图摘要里的尖括号统一转义（换成 `&lt;` 与 `&gt;`），避免意图文本里的尖括号被当成图像占位符。
- **观察文本**是「截图 + 文本」：Feed 的文本观测形如 `1. "标题" ¥价格 (一级品类)` 并带 `scroll position k/max`；候选动作 JSON 里给每个可见商品一条 `click` 候选、每条评论一条 `ipv_click_comment` 候选，滚动候选写明允许的距离范围。

```python
# simulator/prompts.py（精简）
PROFILE_ITEMS = 20


def profile_block(raw):
    info = raw.get("user_info") or {}
    fields = [f"{label}{info[key]}"
              for key, label in (("age", "Age: "), ("gender", "Gender: "),
                                 ("city", "City: ")) if info.get(key)]
    lines = ["# User context", "## User profile",
             ", ".join(fields) or "Unknown profile"]
    for key, label in (("user_buy_list", "Recent purchases"),
                       ("user_click_list", "Recent clicks")):
        titles = history_titles(raw.get(key))
        lines.append(
            f"## {label} (up to {PROFILE_ITEMS} recent titles; "
            "consecutive duplicates collapsed)\n"
            + ("\n".join("- " + title for title in titles) or "None"))
    return "\n".join(lines)


CROSS_SESSION_INTRO = (
    SYSTEM_INSTRUCTION + "\nThis trajectory contains multiple visits "
    "at different times, each called a session. You receive your user "
    "context, up to 20 recent actions across visits, and the current "
    "observation. An end action finishes one visit; subsequent actions "
    "belong to the next visit.")


def teacher_prompt(student_prompt, intent_summaries):
    summaries = [s.strip().replace("<image>", "&lt;image&gt;")
                 for s in intent_summaries]
    return (student_prompt
            + "\n\n# Trajectory-level intent (frozen teacher only; "
            "training only)\n"
            + "\n".join("- " + s for s in summaries))


def build_prompt(profile, history, observation, candidates,
                 current_image, *, cutoff_len=32768, response="",
                 tokenizer=None, history_actions=None):
    ...
    while True:
        ...
        tokens = (count_tokens(prompt, tokenizer)
                  + len(images) * 1280 + reserve)
        if tokens <= cutoff_len:
            return (prompt, images, audit)
        if not retained:
            raise ValueError(
                "Current context exceeds cutoff_len without history")
        retained.pop(0)
```

## 9. 读代码与本地复核：指标不是每把尺子都在测它看起来在测的东西

公开仓库（commit `d37e3c0`）带了 `data/sessions.jsonl`（535 条会话、21.2 MB）与 `data/images/`（46,330 个 `.image` 缓存文件，约 6.35 GB）以及 `outputs/verify_userarena.py`、`outputs/metric_walkthrough.py` 两个脚本。在本地跑它们（不调用模型，只调用官方评分与回放函数），能核对两件事：数据长什么样，以及指标对「故意造坏的预测」有多敏感。

**数据复核（`outputs/audit.json`）**：

- 535 条会话、534 个不同 visitor（533 人 1 条、1 人 2 条）；`user_info` 只有 `age`、`gender`、`city` 三键，各 531 条非空。
- 7,947 个动作 + 859 条只有观察、没有动作的记录；动作数 min / 中位 / 均值 / max = 6 / 14 / 14.85 / 30；13 类动作的计数与图 4 的占比一致（`scroll_down` 2,951、`click` 735、`ipv_scroll_down` 807、`back_home` 688、`end` 535、`ipv_click_comment` 522、`ipv_enter_comment` 496、`ipv_scroll_up` 395、`ipv_cart` 315、`ipv_swipe_pic` 289、`ipv_buy` 83、`scroll_up` 87、`ipv_click_param` 44）。
- 商品目录 9,102 条、8,957 个不同 `item_id`；可见列表里没有坏 ID（`bad_visible_ids = 0`），点击的目标全在可见列表里（`clicks_not_visible = 0`）。
- `cross_session_records = 0`：**公开集里没有跨会话结构**（脚本会明确报告 `Dataset structure and --cross-session disagree`）；跨会话的 59,378 条只在平台内部。
- 图片 46,330 个链接、全部存在、JPEG 头全部校验通过（`--full-images`），总字节 6,351,389,754。
- 未记录支路测试：reset → 点一件「日志里从没被点过」的可见商品 → `back_home` → `end`，四步全部合法，`render()` 依次给出 402×874、402×874、402×874、结束无图——环境能走进日志之外的页面。
- 回放游标：默认（不做像素块几何）接受 7,552 个动作、395 个 `ipv_scroll_up` 被拒（其中 355 个日志距离非 0、40 个日志距离是 0 px），因为没布局时 `max_scroll_y = 0`、详情页滚动位置永远停在 0，`scroll_up` 不可用；接上长图渲染出的块几何后，接受升到 7,907，只剩 40 个日志里距离就是 0 px 的 `ipv_scroll_up` 不可用。859 条观察记录直接跳过。
- 损失函数数值检查（合成张量、CPU、seed 42）：二分的实测最大 KL 是 0.019990338（≤ 0.02 预算）；distillation 0.15744、grounding 3.51995、total 0.50944（正好等于蒸馏项加 0.1 倍金标项）；学生梯度有限、教师无梯度。

**评分函数的三组对照**：下面三组都只在「评分函数的输入」上做构造，不调用任何模型、不重新执行页面交互。

![三组本地评分对照（自绘）]({{ site.baseurl }}/img/in-post/userarena/fig-score-controls.svg)
*自绘：三组只构造评分输入的本地对照（公开 535 条会话，commit d37e3c0，不调用模型）。① 恒等：预测等于金标时 Replay 与 Rollout 全满分；把 735 次点击全换成同屏另一件可见商品，RVA 与宏 F1 不动，只有去掉滚动后的宏平均 Acc 掉到 0.8889（9 类里 click 只占 1/9）。② 把 83 次购买全改成翻图：OVA 仍是 1.0，DM-JSD 只动到 0.0531，PF 只掉到 0.9903，ΔCTR 与 ΔACR 仍是 0，T-JSD 0.0718——频繁购买组 240 条会话购买率从 0.1125 变 0，但 conversion 只占 PF 八块之一。③ 组内轮换：保留画像，在 26 个三维分层交集中把整条轨迹循环错给同组另一人，533 条会话换了人、314 条结局改变、122 条是否购买翻转，PF 仍是 1.0000。*

- **① 恒等与换目标**：预测等于金标时，Replay 的 RVA / F1 / Acc 与 Rollout 的 7 项全满分——先确认刻度。把 735 次点击的目标全换成同屏另一件可见商品（动作类型还是 `click`，有效性标记不动）：**RVA 1.0、Macro-F1 1.0** 都不动（点 A 点 B 都是 click），只有 Acc 掉到 0.8889——因为 Acc 是去掉滚动后 9 个动作类别的等权宏平均，click 只占 1/9。想测「商品偏好」，应该单独报点击目标命中率，而不是看 Acc。
- **② 83 次购买改标成翻图**：把每条轨迹里的 `ipv_buy` 全部改成 `ipv_swipe_pic`（其余动作与有效性标记不动、长度不变、不跑环境），只喂给评分函数：**一次购买都没有了，T-JSD 才动 0.0718、PF 只掉到 0.9903**（三套分层方案 0.9903 / 0.9903 / 0.9902），ΔCTR 与 ΔACR 都是 0。原因在 PF 的分解：频繁购买组 240 条会话的购买率从 0.1125 变 0，但 conversion 块的得分是「加购率差与购买率差取均值」，这里只有购买率差变了 0.1125，组得分是 $(1 - 0.05625/8) \approx 0.9920$——conversion 只是 8 块之一。
- **③ 组内轮换**：保留每个人的画像，在「活跃度 × 购买倾向 × 品类广度」三个分层的交集里（26 个交集，其中 2 个只有 1 人），把整条轨迹按 JSONL 顺序循环错给同组的下一个人：533 / 535 条会话换了主人，533 条动作序列改变，314 条结局改变，122 条是否购买翻转——但 **PF 仍是 1.0000**（Rollout 的七个 headline 全部满分）。因为 PF 比的是组内平均签名，同组两人互换轨迹，组内平均一点没变。审计脚本自己的注释也写着：「Score-level controls only. The rotated events are not a rollout in the recipient environment.」

在代码里也能看出 ② 的做法（只换 `ipv_buy` 一个标签，其他字段原样保留）：

```python
# outputs/metric_walkthrough.py（精简）
changed = [
    replace(t, source="sim", model="scorer-control", steps=[
        replace(s, action="ipv_swipe_pic") if s.action == "ipv_buy" else s
        for s in t.steps
    ]) for t in real
]
baseline = rollout_report(real, real)
control = rollout_report(real, changed)
```

本地复核的命令（仓库根目录，按 `requirements.txt` 建环境后）：

```bash
uv run --no-project --with-requirements requirements.txt \
  --with torch --with numpy python outputs/verify_userarena.py --full-images
python outputs/metric_walkthrough.py
```

**读表建议（把三组对照放在心上看 Table 2）**：L0 几乎全民满分；L1 的 Macro-F1 / Acc 是最硬、也最惨的两列（0.42 / 0.32 封顶）；L2 的 DM-JSD 只比 5 类首决定、TE 只看平均长度；L3 的 PF 是组平均、对「换人」不敏感；L4 的 T-JSD 只分四类粗结局、对「购买全没」只动 0.07、ΔCTR / ΔACR 又对「点错商品」完全无感。**这 10 项里没有一项直接测「给这个人的画像有没有被用上」**——这句是飞书笔记里读表的核心提醒，本地对照 ③ 给了它一个可检验的形态。

## 10. 局限与证据边界

**论文自己承认或数据能看出来的**：

- **离替代真人 A/B 还差 28.7%**：OPTD 在线上 A/B 任务上仍是唯一过 0.5× 的模拟器，但效应比 0.713×；未微调与零样本模型要么接近 0、要么高估，说明「用户模拟器的效应校准」本身是个开放问题。
- **绝对水平**：最好的 Macro-F1 0.42 / 0.36、Acc 0.32 / 0.30；模型只有一个底座（Qwen3.5-2B，32k 上下文），跨底座是否保持没有验证。
- **评测口径本身的粒度**：Replay 只在日志重建的状态上问下一步（不考走错之后会怎样）；Rollout 的 L4 只看粗分布；PF 是组内平均；DM-JSD 只看首个关键决定；Acc 里 click 只占 1/9（第 9 节）。单看某个高分容易高估「像」的程度。
- **数据发布范围**：公开只有 535 条单会话（没有跨会话记录）、画像只有 3 个字段、平台全量不可公开；跨会话数据与线上 A/B 的原始记录无法独立复核；A/B 只给了效应比（一次真实改版实验），五个任务专用 checkpoint 的 A/B 结果无法复现。
- **盲评的边界**：3 名标注者、每个模拟器 200 对、Fleiss $\kappa = 0.528$（中等一致）；OPTD 的 Unsure 有 35.0%，说明「像不像」这件事本身分辨不易。
- **公开代码缺两块**：轨迹级意图 $z_{u}$ 的抽取（Qwen3.5-397B 的 prompt 模板）不在仓库里，公开的只有 `teacher_prompt` 这个拼接函数；RL 训练的 rollout / 训练脚本也不在（`optd/framework.py` 只是 ROLL / verl 的两个 loss hook，单进程 `OptdAdapter` 是参考实现）。

**伦理与许可**：数据是平台正常运营中的去标识日志，经隐私政策与数据治理授权；删除直接识别信息、ID 换成不可关联的顺序 ID；商品元数据只有标题与英文一级品类；研究数据许可禁止再识别、与外部个人数据关联、未授权再分发；论文中的界面图为离线重建渲染，不含真实用户 GUI 截图；AI 使用声明（仅用于编辑润色与中文界面文字、标题翻译）也写进了附录。

## 11. 和站内几篇放在一起看

| 篇目 | 它问的问题 | 用户信息放在哪 | 怎么算「像」 |
| --- | --- | --- | --- |
| [Memorilla]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/) | 用 16 个记忆 token 读完整库 | 文档向量库，读出 16 个记忆向量进输入 | 下游问答的正确率 |
| [Persona-CAPS]({{ site.baseurl }}/2026/12/28/persona-caps-illustrated/) | 把人格拆成 166 条 WHEN–THEN 规则 | 166 条 atom + 10 个 Big Five×极性子库 | 人设一致性与选择胜率 |
| [PPlug]({{ site.baseurl }}/2026/12/29/pplug-illustrated/) | 给冻结的 LLM 插一个个人向量 | 历史压成 1 个 4096 维向量，替换 T5 输入层新增位置 | LaMP 个性化任务 |
| [Q-NeuS]({{ site.baseurl }}/2026/12/29/qneus-illustrated/) | 用共享小门控放大 FFN 神经元 | 不存用户；从当前 query 的激活算逐神经元系数 | 选择题准确率 |
| [What Survives]({{ site.baseurl }}/2026/12/29/what-survives-illustrated/) | 把经历存成固定激活位移，什么能活到下次会话 | 晚层残差流上的联想矩阵 M（4096 × 256） | 事实与偏好是否被用上 |
| UserArena（本篇） | 换一套商品排序，模拟用户能代表真人吗 | 画像 3 字段 + 最近 20 条点击 / 购买标题 + 交互历史 | 五层 10 项指标 + 线上 A/B 效应比 + 盲评 |

- 前五篇问的都是「怎么把用户信息**放进模型**」：放进输入（Memorilla、PPlug）、放进人设规则（Persona-CAPS）、放进 FFN 神经元（Q-NeuS）、放进激活（What Survives）。这一篇反过来问「放进去了之后，**像不像那个人**」——它不训练任何新模块，而是把「像」拆成十个可算的分，再用真人 A/B 当最终裁判。
- 前几篇的「像」多是单点：一条回复、一道选择题、一次选择；UserArena 的「像」是**一个群体 × 一段长程交互 × 一个线上结果**。也正因如此，它的评测里才会出现第 9 节那种「分数满分但换了人」的裂缝——**群体层面的像与个人层面的像，是两把不同的尺子**。
- 之前几篇：[Memorilla]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/)、[Persona-CAPS]({{ site.baseurl }}/2026/12/28/persona-caps-illustrated/)、[PPlug]({{ site.baseurl }}/2026/12/29/pplug-illustrated/)、[Q-NeuS]({{ site.baseurl }}/2026/12/29/qneus-illustrated/)、[What Survives]({{ site.baseurl }}/2026/12/29/what-survives-illustrated/)。

## 12. 小结

UserArena 的结论可以压成三句话：

1. **用户模拟的评测要拆开看**：同一套离线环境、13 个动作，Replay 考「站在真人走过的状态上下一步像不像」（RVA、Macro-F1、Acc），Rollout 考「自己走下去像不像」（OVA、DM-JSD、TE、PF、ΔCTR、ΔACR、T-JSD）；最好的方法 Macro-F1 只有 0.42 / 0.36、Acc 0.32 / 0.30，离解决很远。
2. **OPTD 的解是「学生自己写前缀 + 带意图的冻结教师 + KL 信任域 + 0.1 权重金标锚定」**：同一 SFT 起点，教师带 $z_{u}$ 与不带 $z_{u}$ 各算一遍，$\mathrm{KL} \le 0.02$ 的最大插值 λ 逐 token 二分，蒸馏与金标在**同一批状态**上一起回传；单会话主表 8/8 第一，跨会话 5 项第一。
3. **离替代真人 A/B 最近的一次，也仍然低估 28.7%**；而且三组本地对照（换点击目标只掉 1/9、购买全没 PF 只掉 0.01、组内换人 PF 仍 1.0）提醒：10 项指标各有盲区，**没有一项直接测「画像有没有被用上」**。

| 项目 | 设置 |
| --- | --- |
| 数据 | 平台去标识日志：11,010 用户、64,729 会话、577,670 动作、566,102 商品、13 动作类型；跨会话 5,768 用户、59,378 会话；公开评测集 535 条单会话 |
| 环境 | 402 × 874 屏幕；Feed 视口 693.5、卡片 328、滚动 1..694；IPV 视口 837、7 种块、容差 93；13 个动作，三关校验（解析 / 合法 / 目标） |
| 计分 | Replay：RVA、Macro-F1、Acc；Rollout：OVA、DM-JSD、TE、PF、ΔCTR、ΔACR、T-JSD；上限 single 31 / cross 42 步；不合成总分 |
| 模型 | 统一 Qwen3.5-2B、32k 上下文；OPTD 另加冻结教师（同一 SFT 起点）与意图抽取器 Qwen3.5-397B |
| OPTD 超参 | 峰值 lr 2e-8（Adam，0 weight decay，线性 warmup + decay）；`trust_region_kl` 0.02；二分 8 步；`beta` 0.5（JS 混合）；`gold_coefficient` 0.1；GRPO 基线 batch 64 / 组 8 / top-p 0.95 |
| 训练设施 | ROLL + vLLM + Megatron-Core，BF16，TP/SP，activation recomputation；`optd/framework.py` 是 ROLL / verl 的 loss hook |
| 线上 A/B | 固定 10,000 用户池 + 冻结目录，每策略 5,000 用户；PV-CTR 效应比与误差；OPTD 0.713× / 0.287 |
| 盲评 | 4 个模拟器 × 200 对，3 名标注者，Fleiss κ = 0.528；OPTD Human win 38.7%、Model win 26.3% |
| 生成 | Replay greedy；Rollout 温度 1.0、top-p 0.95、单步 ≤ 512 token；无效动作反馈重试、不计步 |

**飞书笔记里「对 Persona-CAPS 的启发（延伸想法）」**（原样保留思路）：UserArena 的 L3 是「组内平均像不像」，它测不出「给对这个人的画像有没有用」——这正好可以搬回 Persona-CAPS 或 P4G / CaSiNo 这类带画像的对话任务里，做两个对照实验：(1) **把「模拟人群像」与「画像被用上」分开测**——固定真实前缀，三种画像（正确 / 打乱 / 空）对照，按人配对统计增益，而不是只报一个平均像不像；(2) **固定交互对手**，比较退出时机、捐款或成交比例、金额分布这些结果量，看画像带来的差异是否配对显著。本地对照 ③ 的「组内轮换」就是这种「配对」逻辑的极端版本：只要评测比的是组平均，换人也能拿满分。

**参考**

- Zhao, J., Tang, J., Yu, J., et al. *USERARENA: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents*. arXiv:2610.30932v1 [cs.IR], 2026. <https://arxiv.org/abs/2610.30932>
- 代码：<https://github.com/RecGPT-Team/UserArena>（commit `d37e3c0`）；项目页：<https://recgpt-team.github.io/UserArena-Page>
- 基线文献（论文内引用）：RecAgent；Agent4Rec；SimUSER；Shop-R1；Customer-R1；AlignUSER；OPeRA；USB；OmniBehavior；A/B Agent（见论文 Table 1–3 与参考文献）
- 图源：Figure 1–9、Table 1–5 来自原论文；其余四张（两种计分模式、离线环境几何、OPTD 四阶段、三组本地评分对照）为自绘 SVG。
