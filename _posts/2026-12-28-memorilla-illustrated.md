---
layout: post
title: "图解 Memorilla：用 16 个记忆 token 读完整库"
subtitle: "写入与问题无关，读取由问题条件化，输出放进冻结 LLM 的输入空间"
date: 2026-12-28 10:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "记忆系统"]
---

> **关于本文**
>
> 这是一篇读 Memorilla 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。公式编号与论文一致；关键步骤附上[官方代码](https://github.com/snap-stanford/memorilla)的删节片段（标注「精简」）。
>
> - 论文：[MEMORILLA: Latent Semantic Memory for LLMs](https://arxiv.org/abs/2610.21375)（arXiv:2610.21375，2026-10）
> - 代码：[snap-stanford/memorilla](https://github.com/snap-stanford/memorilla)
> - 项目主页：[memory.stanford.edu](https://memory.stanford.edu/)；权重：[memorilla/Memorilla-Qwen3-8B](https://huggingface.co/memorilla/Memorilla-Qwen3-8B)

## 1. 先看全貌

冻结的 LLM 只能看见上下文里的东西。文档越来越多以后，一个自然的问题是：**能不能让一个问题用上整个文档库，而上下文仍然很短？**

Memorilla 把「记忆」拆成了两半：

- **写入**：所有文档先离线编码成向量，存进库里。这一步只做一次，与问题无关。
- **读取**：每来一个问题，16 个可训练的 slot 先「吸收」这个问题，再对**整个库**做 cross-attention，读出 16 个记忆向量，放在问题前面送进冻结的 LLM。

![Figure 2：Memorilla 架构总览]({{ site.baseurl }}/img/in-post/memorilla/fig2-architecture.png)
*原论文 Figure 2：冻结的编码器把文档编码进持久记忆库；对每个问题，K 个 query 条件化的 slot 在全部文档上做 cross-attention，再投影成冻结 LLM 输入空间里的记忆读出。*

整篇论文可以记三个数字：

- **16**：不管库里有 4 条还是 1,420 条 chunk，送进 decoder 的额外位置永远只有 16 个（K=16）。
- **2560 → 4096**：编码器输出 2560 维（Qwen3-Embedding-4B），decoder 输入是 4096 维（Qwen3-8B），中间的可训练模块负责「翻译」。
- **一次写入，多次读取**：新文档来了只编码、追加，既不更新记忆模块，也不更新 LLM。

## 2. 问题在哪：上下文很短，历史很长

让冻结的 LLM 用上外部历史，已有四条路线，各卡在一步：

| 路线 | 代表 | 卡在哪 |
| --- | --- | --- |
| 文本检索 / 显式记忆 | RAG、MemGPT、Mem0、A-MEM、MemoRAG | 最终仍要把**选中的文本**放进上下文；没被选中的证据用不上 |
| 与问题无关的潜在压缩 | ICAE、IC-Former、AutoCompressors、ComMer | 不看问题就压，同一组 token 得服务所有问题 |
| 与问题相关、但只压一篇 | xRAG | 先检索 top-1 文档再压成 1 个 token，保留「选文档」这一步 |
| 模型内部状态记忆 | LongMem、MemoryLLM、M+、Cartridges | 记忆与某个模型绑定，要为每个语料训练模型或单独优化缓存 |

> **核心问题**
>
> 面对一个不断增长、此前没见过的文档集合，能不能**不调整冻结的 encoder / decoder**、不把大量原文送进 decoder，只生成少量**随问题改变**的记忆向量，并且真的帮上忙？

![自绘：检索式记忆与 Memorilla 的两种读法]({{ site.baseurl }}/img/in-post/memorilla/fig-compare.svg)
*自绘：同一个库，两种读法。RAG 先按相似度挑几段原文塞进上下文；Memorilla 没有「选文档」这一步，16 个 slot 对全库加权读取，原文不进 decoder。*

## 3. 记忆模块：四步，把全库读成 16 个 token

先看输入。N 个文档 chunk 离线编码成一个矩阵：

$Z_D=\left[f_{\mathrm{enc}}^{d}(d_1),\ldots,f_{\mathrm{enc}}^{d}(d_N)\right]\in\mathbb{R}^{N\times h_e}$

其中 $h_e=2560$。$f_{\mathrm{enc}}$ 就是冻结的 Qwen3-Embedding-4B，在代码里是一次 vLLM 的 `embed` 调用：每个 chunk 单独过一遍编码器，取池化后的**一个**向量，不加 instruction 前缀，存成 float16。

```python
# memorilla/embeddings.py（精简）
def load_encoder(encoder="Qwen/Qwen3-Embedding-4B", ...):
    return LLM(model=local_model_path(encoder, ...), task="embed",
               dtype="bfloat16", ...)

def embed_texts(engine, texts, chunk_size=200_000):
    """pooled vectors, no instruction prefix"""
    for start in range(0, len(texts), chunk_size):
        # 一批 chunk 一起前向
        outputs = engine.embed(texts[start : start + chunk_size])
        for offset, output in enumerate(outputs):
            # 每个 chunk 只留 1 个池化向量
            embeddings[start + offset] = output.outputs.embedding
    return embeddings            # float16, [len(texts), 2560]
```

chunk 是数据集里预先切好的单元（论文 Table 2：PMv2 是一个对话 session，均值 280 token；FactKG 是一条三元组，13 token；TriviaQA 的证据段落按句子切到 128 token 以内）。写入是一次性的：`build_embeddings` 对每个 collection 只编码一遍，按分片存成 safetensors；之后训练和评测只读向量（`EmbeddingStore.documents(collection_id)` 返回 `[N, 2560]`），不再碰原文。

问题 $q$ 由同一个冻结编码器编码为 $z_q\in\mathbb{R}^{h_e}$，不进文档库（训练时为了省算力也预先算好，存在 `questions.safetensors`；推理时即时编码）。要学的只有一个映射：

$f_{\mathrm{mem}}:(Z_D, z_q)\longmapsto M,\qquad M\in\mathbb{R}^{K\times h_L}$

$K=16$，$h_L=4096$ 是 Qwen3-8B 的输入嵌入维度。整个模块在 8B 配置下约 1.94 亿参数，其余部分全部冻结。

![自绘：记忆模块的四步]({{ site.baseurl }}/img/in-post/memorilla/fig-memory-module.svg)
*自绘：记忆模块四步。① 16 个可学习 slot；② 用问题给每个 slot 加同一个增量，残差保留差异；③ 2 层 cross-attention 读完全部文档；④ 投影到 decoder 的输入空间。*

### ① 16 个可学习 slot

$Q_0\in\mathbb{R}^{K\times h_e}$ 是 16 个可学习向量，Xavier uniform 初始化，所有库、所有问题共享。可以把它们想成 16 个「读取通道」，初始值各不相同，为输出保留多样性。

为什么不对文档取平均？平均对问题不敏感，还会把不同实体、矛盾的信息搅在一起。

### ② 问题条件化

$Q_c=\mathrm{LayerNorm}\left(Q_0+\mathrm{CrossAttn}(Q=Q_0, K=z_q, V=z_q)\right)$

问题只有一个向量 $z_q$，所以 16 个 slot 拿到的是**同一个增量**：这是「问的是什么」这个公共信号。残差把各自不同的 $Q_0$ 加回来，$Q_c$ 仍保留 16 个 slot 之间的区别。

### ③ 读取全部文档

以 $Q_c$ 为 query，以全部 N 个文档向量 $\bar Z_D=\mathrm{LayerNorm}(Z_D)$ 为 key / value，做 $L_{\mathrm{ref}}=2$ 层 Perceiver 式 cross-attention（8 头，FFN 用 GELU）。记 $R_0=Q_c$：

$\widetilde R_\ell = R_{\ell-1}+\mathrm{CrossAttn}\left(\mathrm{LayerNorm}(R_{\ell-1}), \bar Z_D, \bar Z_D\right)$<br>
$R_\ell = \widetilde R_\ell+\mathrm{FFN}\left(\mathrm{LayerNorm}(\widetilde R_\ell)\right)$

每个 slot 都对整个集合做一次 softmax 加权读取，所以可以组合多条文档——比如 slot A 主要看第 1 篇，slot B 融合第 3 和第 7 篇。

**这正是与 RAG 的分叉点**：RAG 先离散地挑 top-k，没被选中的片段进不了答案模型；Memorilla 是对整个集合的连续软读取，并且原文不逐字进入 decoder。代价也随之而来：它可能保住跨文档的关系，却不保证保住人名、拼写这些原始 token。

### ④ 投影

$M=\mathrm{LayerNorm}\left(R_{L_{\mathrm{ref}}}\right)W_{\mathrm{proj}},\qquad W_{\mathrm{proj}}\in\mathbb{R}^{h_e\times h_L}$

线性投影既做维度适配（2560 → 4096），也在答案监督下学习「什么样的连续表示能被冻结 decoder 用上」。为余弦检索优化的 embedding 空间，并不等于 LLM 能直接读的输入嵌入空间。

把三个对象放在一起看：

| 对象 | 所在空间 | 生命周期 | 是什么 |
| --- | --- | --- | --- |
| $Z_D$：文档向量 | encoder 空间 $\mathbb{R}^{h_e}$ | 长期保存 | 持久、可追加的文档库，写入与问题无关 |
| $Q_0$：learned slots | encoder 空间 $\mathbb{R}^{h_e}$ | 作为模型参数 | 所有库共享的「读取模板」，本身不含用户事实 |
| $M$：记忆 token | decoder 空间 $\mathbb{R}^{h_L}$ | 每个问题现算 | 把当前有用的信息注入冻结 LLM |

### 四步在代码里

`MemoryModule` 就是上面四步的直译（`memorilla/memory.py`，删去了初始化与选项分支的细节）：

```python
# memorilla/memory.py（精简，①–④ 对应上面的四步）
class MemoryModule(nn.Module):
    def __init__(self, embedding_dim=2560, output_dim=4096,
                 num_memories=16, ...):
        self.memory_queries = nn.Parameter(
            torch.randn(1, num_memories, embedding_dim))       # ① Q₀
        nn.init.xavier_uniform_(self.memory_queries)
        ...
        # 以下 MultiheadAttention 均为 (embedding_dim, 8, batch_first=True)
        self.query_cond_attn = nn.MultiheadAttention(...)      # ②
        self.query_cond_norm = nn.LayerNorm(embedding_dim)
        self.doc_norm = nn.LayerNorm(embedding_dim)
        self.cross_attn_layers = nn.ModuleList(
            [nn.MultiheadAttention(...) for _ in range(2)])    # ③
        # FFN：2560 → 10240 → 2560（GELU），配一个 LayerNorm
        self.ffn_layers = nn.ModuleList([nn.Sequential(
            nn.Linear(2560, 10240), nn.GELU(), ...,
            nn.Linear(10240, 2560)) for _ in range(2)])
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.memory_projection = nn.Linear(embedding_dim, output_dim)

    def forward(self, doc_embeds, doc_padding_mask, question_embeds):
        # doc_embeds [B, N, 2560]；question_embeds [B, 2560]
        # doc_padding_mask 里 True 表示该位置是 padding
        question = question_embeds.unsqueeze(1)            # [B, 1, 2560]
        slots = self.memory_queries.expand(
            doc_embeds.size(0), -1, -1)                    # [B, 16, 2560]

        # ② 问题条件化：Q=slot, K=V=问题
        conditioned, _ = self.query_cond_attn(slots, question, question)
        slots = self.query_cond_norm(slots + conditioned)  # Q_c

        docs = self.doc_norm(doc_embeds)                   # Z̄_D
        # ③ 2 层 cross-attention + FFN（pre-norm 残差）
        for cross_attn_norm, cross_attn, ffn_norm, ffn in zip(
            self.cross_attn_norms, self.cross_attn_layers,
            self.ffn_norms, self.ffn_layers,
        ):
            attended, _ = cross_attn(cross_attn_norm(slots), docs,
                                     docs, key_padding_mask=doc_padding_mask)
            slots = slots + self.attn_dropout(attended)    # 残差
            slots = slots + ffn(ffn_norm(slots))           # 残差

        # ④ LayerNorm + 线性投影 → [B, 16, 4096]
        return self.memory_projection(self.layer_norm(slots))
```

两个容易忽略的细节：`nn.MultiheadAttention` 的前三个参数是 query、key、value，所以 `query_cond_attn(slots, question, question)` 是 slot 读问题，而不是问题读 slot；`key_padding_mask` 里 True 表示屏蔽，同一个 batch 里不同问题的库大小不同，补齐的文档不会分到注意力。另外，残差是手写的 `slots = slots + ...`，所以 LayerNorm 作用在子层输入上（pre-norm），和公式里 $\mathrm{CrossAttn}(\mathrm{LayerNorm}(R), \dots)$ 的写法一一对应。

## 4. 注入与训练：损失只算在答案 token 上

![自绘：记忆 token 的注入位置与训练损失]({{ site.baseurl }}/img/in-post/memorilla/fig-inject-loss.svg)
*自绘：16 个记忆向量放在问题 token 前面，一起进入冻结 decoder；损失只在答案 token 上计算，梯度穿过冻结 decoder 回到记忆模块。*

$X_{\mathrm{LLM}}=[m_1,\ldots,m_K; P_q]$

$P_q$ 是问题文本经 LLM 输入嵌入层得到的 token 嵌入。LLM 的层结构与注意力都不改，RoPE 照常作用于整个序列。训练目标是标准的交叉熵，但**只在答案 token 上计算**：

$\displaystyle\mathcal{L}=-\sum_{i=1}^{L}\log P\left(y_i\mid y_{\lt i},X_{\mathrm{LLM}};\theta_{\mathrm{mem}}\right)$

decoder 参数冻结，但梯度仍能穿过它，落在输入的 memory embeddings 上；可训练的只有记忆模块和投影层（$\theta_{\mathrm{mem}}$）。

注意这个损失「不监督什么」：没有信号告诉 slot 该看哪条 chunk，也不要求 slot 还原某段原文。**只要读出的向量能提高答案的条件概率，就被奖励。** 所以 slot 学到的可能是对任务有用的分布式表示，而不是可逐字还原的原文。

### 注入：16 个占位符，换成 16 个向量

记忆向量没有 token id，也不经过 decoder 的嵌入层——它们直接替换输入嵌入。数据一侧，system prompt 末尾拼上 16 个占位符 `<|memory|>`；模型一侧，`inject_memory` 找到这些位置，把嵌入换成记忆模块的输出：

```python
# memorilla/data.py & memorilla/utils.py（精简）
MEMORY_TOKEN = "<|memory|>"

def memory_placeholder(num_memories):
    # 返回 "\nMemory" + "<|memory|>" × num_memories + "Memory"
    return f"\nMemory{MEMORY_TOKEN * num_memories}Memory"

messages = [
    {"role": "system", "content": system_prompt + memory_placeholder(16)},
    {"role": "user", "content": question},
    {"role": "assistant", "content": answer},   # 训练时追加
]
```

```python
# memorilla/llm.py（精简）
def inject_memory(inputs_embeds, memory_tokens, input_ids, memory_token_id):
    hidden_size = inputs_embeds.size(-1)
    flat_embeds = inputs_embeds.reshape(-1, hidden_size)
    flat_memory = memory_tokens.reshape(-1, hidden_size)
    flat_memory = flat_memory.to(inputs_embeds.dtype)
    positions = (input_ids.reshape(-1) == memory_token_id).nonzero(
        as_tuple=False).squeeze(1)
    delta = flat_memory - flat_embeds.index_select(0, positions)
    flat_embeds = flat_embeds.scatter_add(
        0, positions.unsqueeze(1).expand(-1, hidden_size), delta)
    return flat_embeds.view_as(inputs_embeds)

class MemoryLLM(nn.Module):
    def forward(self, input_ids, attention_mask, doc_embeds, doc_padding_mask,
                question_embeds, labels=None):
        memory_tokens = self.memory(                       # [B, 16, 4096]
            doc_embeds, doc_padding_mask, question_embeds)
        inputs_embeds = self.text_model.get_input_embeddings()(input_ids)
        inputs_embeds = inject_memory(inputs_embeds, memory_tokens,
                                      input_ids, self.memory_token_id)
        return self.text_model(inputs_embeds=inputs_embeds,
                               attention_mask=attention_mask, labels=labels)
```

`inject_memory` 的做法很直接：`input_ids` 里等于 `<|memory|>` 的位置就是 16 个要替换的槽；把原嵌入和记忆向量的差（`delta`）用 `scatter_add` 写回去，整批一次算完。展平后每个样本正好有 16 个占位符，按行优先的顺序与 `memory_tokens` 的行一一对应。占位符在 system prompt 末尾、位于问题之前，这也对应了公式里 $[m_1,\ldots,m_K; P_q]$ 的顺序（两者之间只隔着 chat 模板的几个文本 token）。

### 只训练记忆模块，只在答案上算损失

```python
# train.py（精简）
self.memory.to(dtype=torch.bfloat16).train()
self.llm.text_model.requires_grad_(False).eval()   # 冻结 decoder
...
optimizer = AdamW([p for p in self.parameters() if p.requires_grad],
                  lr=..., weight_decay=0.01)

# memorilla/data.py（精简）：labels 里 prompt 和 padding 记为 -100
def _labels(input_ids, attention_mask, prompt_lengths):
    labels = torch.full_like(input_ids, -100)            # IGNORE_INDEX
    for i, prompt_length in enumerate(prompt_lengths):
        start = int((attention_mask[i] == 0).sum()) + prompt_length
        labels[i, start:] = input_ids[i, start:]         # 只有答案被监督
    labels[attention_mask == 0] = -100
    return labels
```

训练分三个阶段，权重逐级继承：

- **Stage 1 内容保留**：EnWiki 段落压进 16 个 slot，让冻结 LLM 复述原文（1,979,809 条）。先学会「把文档向量里的信息装进固定预算」。
- **Stage 2 多任务预训练**：阅读理解、摘要、开放域 QA 共 10 个来源、1,343,993 条，学会面对不同问题和答案形式读出不同信息。
- **Stage 3 下游适配**：八个 benchmark 的训练集混合（314,941 条，其中 TriviaQA 43.9%、FactKG 27.4%），微调出一个共享 checkpoint；PV4、PMv2 收敛更慢，再各加训 5 epoch。

这套设计里有三个时间尺度：**训练**只更新记忆模块（4×H100 80GB，seed 23）；**写入**新文档只需跑一遍冻结编码器、把向量追加进库；**推理**时编码问题 → 读一遍全库 → 16 个 token → 冻结 LLM 回答。

## 5. 代码主线：写入一次，读取多次

把前面的片段按调用顺序串起来，就是 `MemoryVLLM` 的三段（`memorilla/vllm.py`，精简）：

```python
# memorilla/vllm.py（精简）
class MemoryVLLM:
    def write(self, documents):                  # 写入：每个文档库一次
        embeddings = torch.from_numpy(
            embed_texts(self.encoder, documents))[None]
        return self.store(embeddings, ...)       # [1, N, 2560]

    def answer(self, question, documents, ...):  # 读取：每个问题一次
        if isinstance(documents, Collection):    # write() 的返回值
            collection = documents
            question_embeds = torch.from_numpy(
                embed_texts(self.encoder, [question]))
        else:                                    # 一次编码文档 + 问题
            embeddings = torch.from_numpy(
                embed_texts(self.encoder, [*documents, question]))
            collection = self.store(
                embeddings[None, :-1],
                torch.zeros(1, len(documents), dtype=torch.bool))
            question_embeds = embeddings[-1:]
        messages = build_messages(question, system_prompt,
                                  num_memories=self.memory.num_memories)
        prompt = apply_chat_template(self.tokenizer, messages,
                                     add_generation_prompt=True)
        # system prompt 里带 16 个 <|memory|> 占位符
        inputs = self.tokenizer(prompt, return_tensors="pt")
        # 读出 16 个记忆 token：[1, 16, 4096]
        memory_tokens = self.memory_tokens(collection, question_embeds)
        (answer,) = self.decode(inputs["input_ids"],
                                inputs["attention_mask"],
                                memory_tokens, max_new_tokens)
        return answer.strip()

    def decode(self, input_ids, attention_mask, memory_tokens, ...):
        inputs_embeds = inject_memory(self.embed_tokens(input_ids),
                                      memory_tokens, input_ids,
                                      self.memory_token_id)
        # 去掉左侧 padding 后，送给 vLLM 的是嵌入而非 token
        requests = [{"prompt_embeds": row[mask]}
                    for row, mask in zip(inputs_embeds, attention_mask)]
        sampling = SamplingParams(max_tokens=max_new_tokens,
                                  temperature=0.0)
        outputs = self.engine.generate(requests, sampling_params=sampling)
        return [output.outputs[0].text for output in outputs]
```

- **decoder 一个字都没改。** vLLM 引擎开着 `enable_prompt_embeds=True`：请求里传的不是 token id，而是把 16 个占位符替换成记忆向量、再去掉左侧 padding 后的 `prompt_embeds`。冻结的 Qwen3-8B 照常做 next-token prediction。
- **`write` / `answer` 的分界就是「一次写入，多次读取」。** 同一个库再来一个问题时，把 `write()` 返回的 `Collection` 传给 `answer()`，文档侧不再重算；`memory_tokens()` 内部有缓存就走 `read_cache`，没有才走 `forward`。
- **`memory_cache` 还把「读取」再拆了一半。** slot 读文档的 cross-attention 里，文档侧的 K、V 只跟文档有关、与问题无关：`write_cache` 每个库只算一次（每 65,536 篇一块投影），之后每个问题只剩 16 个 slot 的 query 侧（`_attend_cached`：query × K、softmax、× V，两次矩阵乘）。代码注释写明 `read_cache` 与 `forward` 的结果在浮点舍入误差内一致。

```python
# memorilla/memory.py（精简）：project_documents 是 write_cache 的内核
docs = self.doc_norm(doc_embeds[:, start : start + chunk_size])  # 只看文档
for attn in self.cross_attn_layers:                # 每层各存一份 K、V
    keys = F.linear(docs, attn.in_proj_weight[dim : 2 * dim], ...)
    values = F.linear(docs, attn.in_proj_weight[2 * dim :], ...)
```

能不能缓存也写在代码里（`supports_cache`）：只有「slot 是学出来的、没有文档 self-attention」的模块才支持——正好是论文发布的默认配置。这也是后面「单张 H100、512 篇文档时 739 ms vs 19,932 ms，单篇时两者几乎一样」那条观察的实现基础：文档侧的活，在写入时就已经干完了。

## 6. 效果：主结果

![Figure 1：平均分与文档 token 数的 Pareto 图]({{ site.baseurl }}/img/in-post/memorilla/fig1-pareto.png)
*原论文 Figure 1：八个 benchmark 主指标的平均分 vs 送进 decoder 的文档 token 数（八个任务的几何平均）。Memorilla 在 Pareto 前沿上平均分最高：16 个 token，比 Full Context 少 394 倍。*

| 任务（主指标） | Closed-book | RAG-50 | Full Context | xRAG | MemoRAG | **Memorilla** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PMv2（Acc） | 25.64 | 26.72 | 27.92 | 30.90 | 28.76 | **44.60** |
| PV4（Acc） | 58.30 | 65.78 | 59.12 | 62.64 | **67.88** | 66.65 |
| PubMedQA（Acc） | 21.00 | 67.00 | 67.00 | 36.00 | 67.00 | 59.00 |
| NarrativeQA（ROUGE-L） | 10.71 | 17.23 | 17.99 | 16.92 | **20.51** | 19.31 |
| TriviaQA（EM） | 36.00 | 55.60 | 52.60 | 47.00 | 56.60 | **57.00** |
| FactKG（Acc） | 65.97 | 78.39 | 80.43 | 78.98 | 80.38 | **84.33** |
| LaMP-4（ROUGE-L） | 12.24 | 15.09 | 14.21 | 16.10 | 15.02 | **18.15** |
| LaMP-7（ROUGE-L） | 43.13 | 43.77 | 43.71 | 46.84 | 44.00 | **48.37** |
| 八项平均 | 34.12 | 46.20 | 45.37 | 41.92 | 47.52 | **49.68** |

*数值来自论文 Table 11（此处只列部分列；全表还有 RAG-1、RAG-5、LLMLingua-2、Mem0，其中 LLMLingua-2 在 PubMedQA 上拿到全场最高的 69.00；PubMedQA 有四个方法并列 67.00）。平均分为八项主指标的算术平均。*

- **Token 最少，平均分最高。** 按八个任务的几何平均，Memorilla 的文档 token 是 16 个；Full Context 是 6,301，RAG-50 是 1,808，MemoRAG 是 784——分别少 394×、113×、49×。
- **FactKG 比 Full Context 还高**（84.33 vs 80.43）：Full Context 读到了全部三元组，仍然更低。这个差距不能解释为「把证据弄丢了」。
- **个性化任务差距最大。** PMv2 上 44.60，比第二名 xRAG 高 13.7 分，其余文本方法基本停在 closed-book（25.64）附近。
- **不是每个任务都赢。** NarrativeQA（19.31 vs MemoRAG 20.51）、PV4（66.65 vs MemoRAG 67.88）、PubMedQA（59.00 vs 69.00）落后；这些领先的 baseline 用了 Memorilla 18–690 倍的文档 token（PubMedQA 上 LLMLingua-2 用 290 个，PV4 上 MemoRAG 用 11,046 个）。PV4 的 hard 子集（629 题）上 Memorilla 41.97，低于 Mem0（44.20）和 MemoRAG（45.95），与 RAG-50 持平。

## 7. 它到底学到了什么：三个切片

![Figure 4：NarrativeQA 问题类型与 FactKG 实体数、事实链长度的细分]({{ site.baseurl }}/img/in-post/memorilla/fig4-breakdown.png)
*原论文 Figure 4：同一个模型，拆开看。(a) NarrativeQA 按问题类型相对 RAG-50 的差值；(b) FactKG 按实体个数；(c) FactKG 按需要组合的事实条数。*

- **概念 vs 事实。** NarrativeQA 里，Memorilla 在 why（+4.91）和 how（+7.02）上领先 RAG-50，在 who（−3.45）和 which（−2.93）上落后。压缩保住了叙事结构与因果，丢了逐字的实体名。
- **多跳关系。** FactKG 上，优势随实体个数单调扩大：1 个实体 +4.23pp，4 个及以上 +7.59pp。需要组合的事实从 1 条增到 4 条时，RAG-50 从 78.73% 掉到 51.75%，Memorilla 保持在 80–89%。
- **一个公平的提醒。** 73.5% 的 FactKG 命题超过 50 个 chunk，RAG-50 的差距有一部分来自「根本没检索到」；但读完全部 chunk 的 Full Context 仍低于 Memorilla（80.43 vs 84.33）。

![Figure 5：Memorilla 与 RAG-50 的互补性]({{ site.baseurl }}/img/in-post/memorilla/fig5-complementarity.png)
*原论文 Figure 5：两个方法各自答对的比例，以及「至少一个答对」的并集（oracle 上界，不是已实现的系统）。*

- FactKG 上，15.9% 的题只有 Memorilla 答对，10.0% 只有 RAG-50 答对；PMv2 上分别是 27.1% 和 9.2%。并集上界很高（FactKG 上为 94.3）。
- 论文的结论不是「用潜在记忆换掉检索」，而是两者互补：一个给全局结构与关系，一个给精确实体与原文。怎么结合，留作 future work。

![Figure 6：PersonaMem-v2 个性化案例]({{ site.baseurl }}/img/in-post/memorilla/fig6-case-study.png)
*原论文 Figure 6：一个泛泛的问题（「吃什么能让我白天更有精力？」）和用户的缺铁性贫血病史没有字面重叠——LLM-only 与 RAG 都只给出泛泛的饮食建议，Memorilla 把这段病史用上了。*

- **两者都答错的题**也提供了线索。PV4 上多数错题需要把分散在历史各处的事实连起来——错在「组合」，而不是「找不到」。FactKG 上两种方法都偏向判 False：在都答错的题里 89.5% 是真命题，在都答对的题里这个比例只有 28.7%——更像决策阈值没校准，而不是缺证据。

## 8. 消融：提升来自哪里

作者在 4B decoder 上把记忆模块拆开逐项对照（全部从头训练，数值不能和主表直接比）：

![自绘：记忆读出结构的消融]({{ site.baseurl }}/img/in-post/memorilla/fig-ablation.svg)
*自绘：Table 13 的记忆结构消融（PMv2 SA，Qwen3-4B decoder 从头训练）。灰 = 不看问题；蓝 = 按相似度硬选；黄 = 问题拼进 slot；橙 = 本文（先用问题条件化 slot，再读文档）。*

- **不看问题，光加参数不够。** 分段池化 29.68；把参数量对齐到 1.9 亿，也只有 31.10——离 44.04 很远。
- **「按相似度挑文档」不等于全库软读取。** 取与问题余弦最相似的 16 个文档向量直接当 slot（参数对齐），33.86。
- **问题必须在读文档之前参与 slot 构造。** 不看问题的 Documents-only Q-Former 34.72；把问题拼进 slot 一起做 self-attention 的 Q-Former 43.34；Memorilla 44.04。作者的说法是：收益来自「读之前先用问题条件化 slot」，而不是某一种交互本身。Q-Former 已经很接近，说明 query 条件化的实现不止一种。
- **噪声检验。** 把 FactKG 的所有文档向量换成高斯噪声：Memorilla 掉 5.93 分，Q-Former 掉 5.11，Documents-only 只变 +0.04——它本来就不看文档。
- **容量不是瓶颈。** 从头训练时 K 从 16 加到 128，八项里四项的变化不到 1 分，PMv2（45.10 → 40.84）和 PV4（64.17 → 62.14）反而下降。反过来，用 K=16 训好的模型，推理时只保留前几个 slot：PMv2 在 K=4 时几乎退回 closed-book 水平（26.58 vs 25.64），K=16 升到 44.60——个性化任务从最后几个 slot 获益最多。
- **对照 LoRA。** 在 4B decoder 上训一个 rank-130 的 LoRA（268.4M 参数，不给文档）：TriviaQA 45.20 vs Memorilla 57.00，FactKG 74.39 vs 84.33，PMv2 41.48 vs 44.60，差距最大的两项最依赖「有东西可读」。不过两边 decoder 大小不同、是否给文档也不同，不是严格的等条件对比。

## 9. 另一种用法：TextWorld 里的持续学习

前面是「16 个 token 替代原文」；在 TextWorld 里反过来——完整的历史文本仍然留在 prompt 里，8 个记忆 token 只是**补充**，训练信号从答案似然换成环境奖励（GRPO，仍然只更新记忆模块）。

- 设置：冻结的 Qwen3-4B-Instruct-2507 每回合把新观察追加进库，读出 K=8 个记忆向量放在 prompt 前面；完成游戏才给奖励。
- 结果：avg@3 从 18.6%（Full-history ICL）提到 **24.2%**，pass@3 从 25.0% 提到 **37.5%**；未训练的记忆更差（15.3% / 22.5%），说明收益来自学习，而不是多出来的 token 位置。

![Figure 8：TextWorld 结果]({{ site.baseurl }}/img/in-post/memorilla/fig8-textworld.png)
*原论文 Figure 8：随机记忆（未训练）、Full-history ICL、GRPO 训练后的记忆三组对比，均为冻结 Qwen3-4B-Instruct-2507。*

- 行为变化比分数更有意思：ICL 有 71% 的 rollout 耗尽 4,096 token 预算，Memorilla 是 58%；轨迹上它更少在已探索的房间之间绕圈，更常完成「先解锁、再打开」这类有先后要求的动作。
- 准确理解「持续学习」：一条轨迹内不断追加外部向量，靠跨轨迹的 GRPO 学到更好的读取策略；不是部署时用新奖励在线更新参数。

## 10. 局限，与读论文时容易忽略的细节

**作者承认的局限：**

- 可能丢失细粒度事实（人名、拼写等）；作者怀疑是因为文档编码器从没为「压缩」训练过。
- 只试了 Qwen 编码器配 Qwen decoder，跨模型家族没有验证；也没覆盖 coding 等领域。
- 延迟的大头仍是解码：单张 H100、512 篇文档时，端到端 739 ms vs Full Context 19,932 ms（约 27×），但只有 1 篇文档时两者没差别（740 vs 749 ms）。收益是「服务成本不随库变大」，而不是「单次更快」。
- 不过持久库本身确实小：PV4 的 200 篇文档共约 1 MB（每篇 5 KB 向量），而对应的 KV cache 是 6.9 GiB。

**对照代码时容易踩的坑（据作者公开仓库 / 数据卡）：**

- 公开代码只实现了 closed-book、RAG、Full Context 三个 baseline；并且文本 baseline 与 Memorilla 的 system prompt 每个任务都不同，「共享同一模板」只在文本 baseline 之间成立。
- 公开权重里 `pv4/`、`pmv2/` 两个文件夹写着 “fine-tuned from Stage 1”，与论文「Stage 3 之后再加训 5 epoch」的说法不一致。
- 评测口径：PV4 / PMv2 是自由生成后按 embedding 相似度看离哪个候选最近（PV4 五个候选；PMv2 实际只有四个非空候选，随机 25%）；FactKG 用余弦相似度对 `["True", "False"]`；PubMedQA 只看首词极性。训练时只最大化参考答案的似然，不判对错。
- 同一配置的两次 run 能差约 1 分：Fig. 9 的 PMv2 是 45.10，Table 13 的 Memorilla 是 44.04（同为 4B、K=16、从头训练）。看消融时别把 0.x 分当结论。

## 11. 小结

Memorilla 的想法可以压成三句话：

1. **写入与问题无关**——同一篇文档只编码一次；
2. **读取由问题条件化**——同一座库面对不同问题，读出不同的 16 个向量；
3. **输出与 decoder 兼容**——不改 LLM，只把记忆放进它的输入空间。

| 项目 | 设置 |
| --- | --- |
| 编码器 | Qwen3-Embedding-4B，冻结，2560 维 |
| Decoder | Qwen3-8B，冻结，4096 维 |
| 记忆模块 | K=16，8 头，2 层 Perceiver 式 cross-attention，slot Xavier 初始化，LayerNorm + 线性投影 |
| 可训练参数 | 194,123,776（8B decoder）；消融中 4B decoder 为 190,190,080 |
| 训练 | 只算答案 token 的交叉熵；三阶段 curriculum；4×H100 80GB，seed 23 |
| 推理 | 每个问题读一遍全库，生成 16 个记忆 token；greedy 解码 |

如果只记一张图，就记 Figure 1 的 Pareto 图：文档 token 少 394 倍，平均分最高——当然，不是每个任务都赢。

**参考**

- Fallahpour et al. *MEMORILLA: Latent Semantic Memory for LLMs*. arXiv:2610.21375, 2026. <https://arxiv.org/abs/2610.21375>
- 代码：<https://github.com/snap-stanford/memorilla>
- 项目主页：<https://memory.stanford.edu/>
- 模型权重：<https://huggingface.co/memorilla/Memorilla-Qwen3-8B>
- 数据集：<https://huggingface.co/datasets/memorilla/Memorilla-Data>、<https://huggingface.co/datasets/memorilla/PersonalizationV4>
- 图源：Figure 1 / 2 / 4 / 5 / 6 / 8 来自原论文；其余四张为自绘 SVG。
