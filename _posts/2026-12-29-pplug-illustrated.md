---
layout: post
title: "图解 PPlug：给冻结的 LLM 插一个「个人向量」"
subtitle: "同一任务一套共享插件：把用户全部历史按当前输入加权成一个 4096 维向量，替换 T5 输入层里新增的位置"
date: 2026-12-29 10:00:00
author: "luzx"
header-img: "img/post-bg.jpg"
catalog: true
mathjax: true
tags: ["论文笔记", "LLM", "个性化"]
---

> **关于本文**
>
> 这是一篇读 PPlug 论文时的图解笔记。原论文里合适的图直接保留（标注 Figure 编号）；论文没有画、但理解时容易卡住的地方，用自绘示意图补上（标注「自绘」）。公式编号与论文一致；关键步骤附上[官方代码](https://github.com/rucliujn/PPlug)的删节片段（标注「精简」）。本文只做论文与代码的整理，不含我们自己的复现实验。
>
> - 论文：[LLMs + Persona-Plug = Personalized LLMs](https://aclanthology.org/2025.acl-long.461/)（ACL 2025 Long Papers, pp. 9373–9385）
> - 作者：Jiongnan Liu, Yutao Zhu, Shuting Wang, Xiaochi Wei, Erxue Min, Yu Lu, Shuaiqiang Wang, Dawei Yin, Zhicheng Dou（中国人民大学、百度）
> - 代码：<https://github.com/rucliujn/PPlug>
> - 基准：LaMP（Salemi et al., 2024b），论文评测了 LaMP-1/2/3/4/5/7 六个任务

## 1. 先看全貌

「同一句话，怎样让同一个 LLM 按不同用户的习惯来改写？」

PPlug（Persona-Plug）的答案分两半：主模型 Flan-T5-XXL（11B）一个参数都不动；为同一任务的所有用户训练一套共享插件。每次请求进来，先用当前输入把该用户的全部历史加权成一个**个人向量**（Personal Embedding），再把它塞进 T5 输入层里一个新增的位置。换用户不用换模型，换他的历史就行。

![Figure 1：三类个性化 LLM 的对比]({{ site.baseurl }}/img/in-post/pplug/fig1-comparison.png)
*原论文 Figure 1：(a) Tuned Methods 为每个用户调一个 LLM；(b) Retrieval-based Methods 从历史里检索相关行为塞进 prompt；(c) PPlug 用一个 User Embedder 把全部历史压成一个个人嵌入，插进同一个冻结的 LLM。*

![Figure 2：PPlug 框架总览]({{ site.baseurl }}/img/in-post/pplug/fig2-framework.png)
*原论文 Figure 2：左半是 User Embedder 的内部结构（User Behavior Encoder + Input Encoder + Input-aware Personal Aggregator）；右半是推理时的位置——个人嵌入插在 LLM 的输入嵌入前面；❄ 表示冻结、🔥 表示可训练。*

整篇论文可以记三个数字：

- **2 个位置**：不管历史有 10 条还是 200 条，进入 T5 编码器的新位置永远只有 2 个：一个放任务共享的指令向量 $\mathbf I$，一个放按输入现算的个人向量 $\mathbf P^u$。
- **1 个向量**：每个用户、每个输入合成 1 个 4096 维向量，替换输入层里一个占位符的嵌入；历史本身永远不进上下文。
- **1.4%–35.8%**：论文报告的相对最强基线（RSPG-Post）的提升区间。第 5 节会拿原表把它复算一遍：区间两端对得上哪两个数、对不上哪两个数。

## 2. 问题在哪：三条老路

只给当前输入 $x^u$，模型知道「要表达什么」，但不知道「用户平时怎么说」。让 LLM 用上用户历史，已有的路线和它们卡住的地方：

| 路线 | 做法 | 代表 | 卡在哪 |
| --- | --- | --- | --- |
| 逐用户微调（FTP） | 为每个用户单独调一套 LLM 或 PEFT 参数 | OPPU 的 LoRA（Tan et al., 2024b）等 | 每个用户只有自己的一小份历史；成本随用户数线性涨：FTP 要约 10,000 A100 小时与 18 TB checkpoint，PPlug 约 100 小时、150 GB |
| 检索式个性化（RBP） | 从历史里按相关性挑几条行为，当 in-context demonstrations | 朴素版 BM25 / Recency / Contriever；优化版 ROPG-RL / ROPG-KD / RSPG-Pre / RSPG-Post | 只把「最相关」的少数几条塞进 prompt；与当前输入无关的全局习惯（跨话题的表达方式）容易被筛掉 |
| 全历史进上下文 | 把历史直接拼进 prompt，或先让 LLM 生成一份文本画像 | Richardson et al., 2023；Christakopoulou et al., 2023 等 | 历史一长就撞上下文上限；每次都要把原文重读一遍 |

PPlug 的位置在两条老路之间：

- 相对 FTP：不按用户拆模型，而是**所有用户的数据合起来训一套**共享插件；推理时一个 LLM 服务所有人，个人向量即插即用。
- 相对 RBP：不做「硬选」——权重给**全部**历史打分再 softmax 加权，而不是只留最相关的几条。

> **核心问题**
>
> 不改冻结 LLM 的结构和参数，能不能只用每个用户的全部历史，给每个（用户，输入）算出一个定长的「个人表示」，插进 LLM 的输入里，让它按这个用户的习惯生成？

论文还顺带提了一个隐私设想：服务方只需发布 user embedder，用户在自己本地算好个人向量再上传，不必交出原始历史（这一点在读代码时会发现还没有对应的入口，见第 8 节）。

## 3. 方法：四个阶段

PPlug 的流水线与仓库里的文件能一一对上：

| 阶段 | 做什么 | 谁可训练 |
| --- | --- | --- |
| ① 历史编码 | 每条历史单独过 BGE，离线存成向量表 | 冻结 |
| ② 输入感知聚合 | 问题编码后给每条历史打分，softmax 加权求和 | 问题编码器 + 投影 MLP |
| ③ 注入 | 用两个向量替换输入层里两个占位符的嵌入 | 指令向量 + 它的 MLP |
| ④ 训练 | 只在答案 token 上算交叉熵，梯度穿过冻结 T5 回传 | 只更新②③里的可训练件 |

先把论文的六个公式抄下来（编号与原文一致）。对用户 $u$ 的第 $i$ 条历史 $h_i^u$ 和当前输入 $x^u$：

$\mathbf h_i^u=\mathrm{Enc}^{\mathrm{his}}(h_i^u)$

$\mathbf x^u=\mathrm{Enc}^{\mathrm{input}}(x^u)$

$w_i=\frac{\exp\left(\mathbf x^u\cdot\mathbf h_i^u\right)}{\sum_k\exp\left(\mathbf x^u\cdot\mathbf h_k^u\right)}$

$\mathbf P^u=\sum_i w_i\cdot\mathrm{Proj}(\mathbf h_i^u)$

$\mathbf X_i^u=\left[\mathbf I;\mathbf P^u;E_{\mathrm{LLM}}(x^u);E_{\mathrm{LLM}}(y_{\lt i}^u)\right]$

$\mathcal L=-\sum_u\sum_i\log p_{\mathrm{LLM}}\left(y_i^u\mid \mathbf X_i^u\right)$

其中 $\mathrm{Proj}$ 是 2 层 MLP，$E_{\mathrm{LLM}}(\cdot)$ 是冻结 LLM 的嵌入层，$\mathbf I$ 是可训练的指令向量。下面按四个阶段逐个看。

### 3.1 历史编码：离线一次，冻结查表

- 历史端用 BGE-base-en-v1.5，**冻结**；每条历史单独过编码器，取第 12 个 Transformer Block 输出的第一个位置 [CLS]，768 维，L2 归一化。
- 所有训练 / 验证历史离线跑一遍（`batch_size = 1024`），存成 `bge_emb/task_{idx}_train_bge.emb`（验证集是 `..._dev_bge.emb`）；训练时按 `his_id` 从 `nn.Embedding` 里查表，权重 `requires_grad=False`。
- 为什么取 [CLS]：BGE 是双向 encoder，第一个位置能看到整条历史的所有有效 token（Memorilla 的因果 decoder 则取最后一个有效 token，见第 7 节）。
- 问题端是同一个 BGE 的另一份拷贝，**解冻微调**；输入带检索指令前缀 `Represent this sentence for searching relevant passages:`，输出同样取 [CLS] 并归一化得到 $\mathbf x^u$。

`embedding.py` 里负责离线编码与写表的部分（精简）：

```python
# embedding.py（精简）：离线编码 [CLS] 向量并存成 .emb
@torch.no_grad()
def get_embedding(sentences):
    batch_size = 1024
    model.cuda(0)
    embeddings_list = []
    for i in tqdm(range(0, len(sentences), batch_size)):
        inputs = tokenizer(sentences[i:i + batch_size], padding=True,
                           truncation=True, return_tensors='pt')
        for key in inputs:
            inputs[key] = inputs[key].cuda(0)
        outputs = model(**inputs)
        embeddings_list.append(torch.nn.functional.normalize(
            outputs[0][:, 0], p=2, dim=1).detach().cpu())
    return torch.cat(embeddings_list, 0)

for idx in range(1, 8):
    if (idx == 6):
        continue
    dir_name = "LaMP_time_" + str(idx)
    dataset = json.load(open(os.path.join(dir_name, "train_questions.json")))
    all_txt_list = []
    for entry in dataset:
        new_entry = process(idx, entry)
        all_txt_list.extend(new_entry["profile_txt"]
                            + [new_entry["question"]])
    emb = get_embedding(all_txt_list)
    torch.save(emb, "./bge_emb/task_" + str(idx) + "_train_bge.emb")
```

注意写表顺序是 `profile_txt + [question]`：每条样本的历史后面紧跟这条样本的问题向量——这个顺序就是第 4 节 `his_id` 编号的由来。

### 3.2 输入感知聚合：两路，768 进、4096 出

- **打分一路**：用未投影的 768 维 $\mathbf h_i^u$ 与 $\mathbf x^u$ 做点积（两者都做过 L2 归一化，点积即余弦）；softmax 只在有效历史上算，padding 位置先填 $-\infty$。
- **求和一路**：每条历史先过 2 层 MLP `align_mlp`（768 → 4096 → GELU → 4096）变成 T5 的嵌入维度，再按权重加权求和，得到 1 个 4096 维向量 $\mathbf P^u$。
- 权重对全部有效历史计算，不做 top-k 截断；单条样本最多保留末尾 512 条历史。

![自绘：输入感知聚合的四步]({{ site.baseurl }}/img/in-post/pplug/fig-aggregate.svg)
*自绘：① 历史逐条离线编码（冻结 BGE，[CLS]，768 维，L2 归一化）；② 当前输入用可训练 BGE 编码成 q；③ 点积打分 + softmax 得到权重（图中权重为示意值）；④ 每条历史投影到 4096 维后按权重求和，得到 P。两条路用的不是同一个表示：打分用 768 维 h，求和用投影后的 4096 维。*

`ModelForPer.py` 里对应的方法（精简）：

```python
# code/ModelForPer.py（精简）：问题向量 + 输入感知聚合
def obtain_task_emb(self, emb_input_ids, emb_attention_mask,
                    emb_token_type_ids):
    task_inputs = {'input_ids': emb_input_ids,
                   'attention_mask': emb_attention_mask,
                   'token_type_ids': emb_token_type_ids}
    task_outputs = self.emb_model(**task_inputs)
    task_embeddings = torch.nn.functional.normalize(
        task_outputs[0][:, 0], p=2, dim=1)
    return task_embeddings

def obtain_profile_emb(self, his_id, task_embs):
    his_mask = torch.eq(his_id, 0)               # padding 位置
    ...
    his_embs = self.his_train_emb_table(his_id)  # [b, 512, 768]
    his_embs_align = self.align_mlp(his_embs).view(
        bsz * self.mult_k, -1, self.llm_emb_size)
    his_weight = torch.bmm(his_embs, task_embs.unsqueeze(-1)) #/ 0.5
    his_weight = his_weight.masked_fill(
        his_mask.unsqueeze(-1), -torch.inf)
    his_weight = torch.nn.functional.softmax(his_weight, dim=1)
    profile_embs = torch.bmm(torch.transpose(his_embs_align, 1, 2),
                             his_weight).squeeze(-1)
    return profile_embs
```

几个读代码才看得到的点：

- softmax 没有温度：论文式 (3) 就是裸点积，代码里 `#/ 0.5` 的除号被注释掉了。
- 打分用 768 维的 h、求和用 4096 维的 `align_mlp(h)`：投影只参与求和，不参与打分。
- `his_id == 0` 是 padding：`masked_fill(-torch.inf)` 之后再 softmax，权重为 0；不足 512 条的样本补 0，超长截到末尾 512 条（保留离现在最近的）。

### 3.3 注入：两个特殊 token，两个位置

- tokenizer 新增两个 special token：`[INST_PER_TOKEN]`、`[SPC_PER_TOKEN]`，然后 `resize_token_embeddings` 把 T5 词表扩大 2。
- 输入串变成 `[INST_PER_TOKEN][SPC_PER_TOKEN]` + 原问题。
- `forward` 里先照常查词嵌入表，再把两个位置的整行嵌入**覆盖**：`vocab_size-1`（`[SPC_PER_TOKEN]`）填个人向量乘 539.9738；`vocab_size-2`（`[INST_PER_TOKEN]`）填指令向量除以 7.0 再乘 539.9738。
- 两个缩放常数 539.9738 与 ÷7.0 论文正文没写、代码里写死——多半是把两路向量对齐到 T5 词嵌入的量级。

![自绘：注入的两个位置]({{ site.baseurl }}/img/in-post/pplug/fig-injection.svg)
*自绘：输入串头部的两个占位符查表后，嵌入被整行替换为 I 和 P；其余 token 的嵌入原样保留。不管历史多长，进入 T5 编码器的新位置永远只有 2 个。*

词表侧（`main_profile.py`，精简）：

```python
# code/main_profile.py（精简）：加两个 special token 并扩词表
llm_tokenizer.add_special_tokens(
    {"additional_special_tokens": ["[INST_PER_TOKEN]", "[SPC_PER_TOKEN]"]})
...
llm_model = T5ForConditionalGeneration.from_pretrained(
    model_args.model_path)
llm_model.resize_token_embeddings(len(llm_tokenizer))
emb_model = AutoModel.from_pretrained(model_args.emb_model_path)
```

前向侧（`ModelForPer.py`，精简）：

```python
# code/ModelForPer.py（精简）：把 I 与 P 写进 T5 的输入嵌入
def forward(self, llm_input_ids, llm_attention_mask, labels,
            emb_input_ids, emb_attention_mask, emb_token_type_ids, his_id):
    task_embs = self.obtain_task_emb(
        emb_input_ids, emb_attention_mask, emb_token_type_ids)
    profile_embs = self.obtain_profile_emb(his_id, task_embs) * 539.9738
    inst_embs = self.align_mlp_inst(self.inst_token) / 7.0 * 539.9738

    input_embs = self.llm_model.get_input_embeddings()(llm_input_ids)
    input_embs[llm_input_ids == self.llm_model.vocab_size-1] = \
        profile_embs.view(-1, self.llm_emb_size)  # [SPC_PER_TOKEN] ← P
    input_embs[llm_input_ids == self.llm_model.vocab_size-2] = \
        inst_embs                                 # [INST_PER_TOKEN] ← I
    ...
    if self.training:
        out = self.llm_model(inputs_embeds=input_embs,
                             attention_mask=llm_attention_mask.long(),
                             labels=labels.long(),
                             use_cache=False, return_dict=True)
        return SequenceClassifierOutput(loss=out.loss)
    else:
        out = self.llm_model.generate(inputs_embeds=input_embs,
                                      max_new_tokens=self.max_new_len,
                                      num_beams=4, num_return_sequences=1)
        return [torch.FloatTensor([0.0]).to(llm_input_ids.device),
                out['sequences']]
```

指令向量 $\mathbf I$ 在所有用户、所有输入之间共享，学的是「这个任务该怎么改写」；$\mathbf P^u$ 每个（用户，输入）各一个，学的是「这个用户这次该往哪边改」。

### 3.4 训练：只动三个可训练件

- **冻结**：Flan-T5-XXL 的全部参数；历史向量表（`his_train_emb_table` / `his_dev_emb_table`）。
- **可训练**：问题编码器（一份 BGE-base）、`align_mlp`（历史投影）、`align_mlp_inst` + `inst_token`（指令向量）。论文的说法是「只有 $\mathbf I$、输入编码器 $\mathrm{Enc}^{\mathrm{input}}$ 和投影层 $\mathrm{Proj}$ 被调」；代码里 `inst_token` 本身也是 `nn.Parameter`。
- **损失**：式 (6)，只对答案 $y$ 的有效 token 算交叉熵（targets 里的 pad 换成 -100）；梯度穿过冻结的 T5 回到输入嵌入的覆盖位置，再回传到两个 MLP 和问题编码器。

训练脚本 `run_all_t5.sh`（精简）：

```bash
# code/run_all_t5.sh（精简）
# task 3 用 epoch=1、len=10；其余任务用 epoch=2、len=128
for task_id in 1 2 3 4 5 7
do
    deepspeed --master_port=29501 main_profile.py \
        --model_path ../FlanT5-XXL/ \
        --emb_model_path ../bge-base-en-v1.5/ \
        --train_file ../LaMP_time_${task_id}_id/train_aug_input.json \
        --dev_file ../LaMP_time_${task_id}_id/dev_profile.json \
        --max_input_len 256 --max_his_len 512 --max_new_len ${len} \
        --learning_rate 1e-4 --weight_decay 1e-4 --warmup_ratio 0.05 \
        --num_train_epochs ${epoch} --per_device_train_batch_size 2 \
        --gradient_accumulation_steps 8 --eval_steps 0.1 \
        --save_only_model True --deepspeed dp.json --bf16 True \
        --output_dir output_${task_id} > output.log 2>&1
done
```

对齐几个数字：

- `--per_device_train_batch_size 2` × `--gradient_accumulation_steps 8` = 每卡每步 16 条；4 卡（ZeRO-1，`dp.json`）= 64，与论文的 batch size 64 对上。
- 2 epochs（LaMP-3 为 1）；lr 1e-4、weight decay 1e-4、warmup 0.05、bf16；生成用 beam search，`num_beams=4`，生成上限 128 token（LaMP-3 只输出 1–5 分，设为 10）。
- 论文写 encoder 最大长度 512 tokens；代码里编码器侧实际截到 `max_input_len + 20 = 276`（`--max_input_len 256`），而 `--max_his_len 512` 是历史**条数**不是 token 数（第 8 节细说）。

可训练参数粗算：BGE-base 约 1.09 亿 + `align_mlp` 与 `align_mlp_inst` 各约 1,993 万（768→4096 与 4096→4096 两个线性层）+ `inst_token` 768，合计约 **1.49 亿**，约为 Flan-T5-XXL（11B）的 1.3%。论文的说法是「encoder 约 220M 参数，只占 7B LLM 的 3.1%」——第 8 节再对这笔账。

## 4. 数据流水线：his_id、.emb 表与「删历史」增强

数据预处理有三块：`aggr_id.py` 给历史编号并做增强，`embedding.py` 离线编码，`PersonalDataset_profile.py` 在训练时拼 batch。最容易看懵的是 `his_id`。

![自绘：his_id 编号、训练表与删历史增强]({{ site.baseurl }}/img/in-post/pplug/fig-data-ids.svg)
*自绘：① `aggr_id.py` 用全局一维行号给每条样本的历史分配 `his_id`，每条样本后空 1 格（该样本的问题向量，`his_id` 从不引用）；② 训练时历史表前拼一行 0，`his_id` 整体 +1，补 0 即 padding；③ 历史多于 2 条时，训练集每题再生成 10 份「随机删掉一小半历史」的增强样本，x 与 y 不变。*

1. **编号**：把所有样本排成一条全局行号。对每条样本：`his_id = range(start, start + his_len)`，然后 `start += his_len + 1`。多出来的那 1 格，就是 `embedding.py` 写入 `profile_txt + [question]` 时的那行问题向量；`his_id` 永远跳过它。
2. **离线表**：`.emb` 是一个「总行数 × 768」的矩阵，每行是一条历史（或问题）的 [CLS] 向量。
3. **训练时查表**：`pad_his` 把 `his_id` 整体 +1（表的最前面拼了一行 `torch.zeros(1, 768)` 当 padding 行），截到末尾 512 条、不足补 0；`his_id == 0` 在 softmax 前被屏蔽。
4. **增强**：训练样本历史多于 2 条时，额外写 10 份增强样本：每条随机删掉 `del_n = int(n · U(0, 0.5)) + 1` 条历史（n = 10 时是 1–5 条），保留其余；`random.sample` 不保序，顺带把历史顺序也打乱了。x、y 都不变；增强样本先写、原始样本最后写。验证集不增强，1 题 1 条。

`aggr_id.py` 的编号与增强（精简）：

```python
# aggr_id.py（精简）：his_id 编号，每条样本后面空 1 格
start = 0
for entry in dataset:
    new_entry = process(idx, entry)
    his_len = len(new_entry["profile_id"])
    his_id = list(range(start, start + his_len))
    start = start + his_len + 1
    ...
...
# 增强：先写 10 份随机的缩历史版本，最后写原始样本
for data in datas:
    if (len(data["his_id"]) > 2):
        for times in range(10):
            del_n = int(len(data["his_id"]) * random.uniform(0, 0.5)) + 1
            new_his = random.sample(data["his_id"],
                                    len(data["his_id"]) - del_n)
            new_data = copy.deepcopy(data)
            new_data["his_id"] = new_his
            f_out.write(json.dumps(new_data, ensure_ascii=False) + "\n")
    f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
```

Dataset 侧（`PersonalDataset_profile.py`，精简）：

```python
# code/PersonalDataset_profile.py（精简）
def pad_his(self, his_id):
    his_id = [x + 1 for x in his_id[-self.max_his_len:]] \
        + [0] * (self.max_his_len - len(his_id))
    return his_id

# __getitem__：同一个样本，分别喂给 T5 和 BGE 的两种分词
inputs = self.llm_tokenizer(
    "[INST_PER_TOKEN][SPC_PER_TOKEN]" + query,
    max_length=self.max_input_len + 10, padding='max_length',
    truncation=True)
targets = self.llm_tokenizer(output_str, max_length=self.max_new_len,
                             padding='max_length', truncation=True)
labels = [x if x != self.llm_tokenizer.pad_token_id else -100
          for x in targets["input_ids"]]
emb_inputs = self.emb_tokenizer(
    "Represent this sentence for searching relevant passages:"
    + self.process_qry(query), max_length=self.max_input_len + 20,
    padding='max_length', truncation=True)
```

一个真实的训练样本（LaMP-7，训练集样本 1301）：

- 历史 H：该用户过去发的 10 条推文（条数因样本而异）。
- 输入 x（gpt-3.5 写的「标准英语」版）：`Homework makes me unhappy and I think it's stupid.`
- 答案 y（用户原推）：`ufft homework puts me in an unhappy mood, it's retarded`

任务是把标准句改写成该用户自己的口吻。增强之后这道题变成 11 条训练样本（1 条原始 + 10 条删了 1–5 条历史的增强），x 和 y 完全相同——模型只能靠剩下的历史去学这个人的风格。LaMP-7 的历史本来就短（平均约 16 条），如果删完只剩 2 条左右，样本就不再增强。

## 5. 实验：LaMP 六个任务

基准 LaMP（Salemi et al., 2024b）有 7 个任务，其中 LaMP-6 没有公开，论文评了其余 6 个。数据统计（原论文 Table 6）：

| 任务 | 类型 | 训练 / 验证 / 测试 | 历史长度（均值 ± 标准差） | 指标 |
| --- | --- | --- | --- | --- |
| LaMP-1 引文识别 | 二分类 | 6,542 / 1,500 / 1,500 | 84.15 ± 47.54 | Accuracy |
| LaMP-2 电影标签 | 15 类分类 | 5,073 / 1,410 / 1,557 | 86.76 ± 189.52 | Accuracy、F1 |
| LaMP-3 商品评分 | 1–5 有序分类 | 20,000 / 2,500 / 2,500 | 185.40 ± 129.30 | MAE、RMSE |
| LaMP-4 新闻标题 | 生成 | 12,500 / 1,500 / 1,800 | 204.59 ± 250.75 | ROUGE-1、ROUGE-L |
| LaMP-5 论文标题 | 生成 | 14,682 / 1,500 / 1,500 | 87.88 ± 53.63 | ROUGE-1、ROUGE-L |
| LaMP-7 推文改写 | 生成 | 13,437 / 1,498 / 1,500 | 15.71 ± 14.85 | ROUGE-1、ROUGE-L |

*据原论文 Table 6。LaMP 的 time-based 切分按时间先后划分每个用户的训练 / 验证 / 测试；LaMP-7 历史最短（≈16 条），LaMP-4 最长也最散。*

主要结果（原论文 Table 1 的 Test 行，每任务取第一指标；粗体为 PPlug 列）：

| 任务（Test） | Ad-hoc | FTP | BM25 | Recency | Contriever | ROPG-RL | ROPG-KD | RSPG-Pre | RSPG-Post | PPlug |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LaMP-1 Acc ↑ | 0.502 | 0.506 | 0.626 | 0.622 | 0.636 | 0.655 | 0.668 | 0.663 | 0.672 | **0.700** |
| LaMP-2 Acc ↑ | 0.359 | 0.360 | 0.387 | 0.377 | 0.396 | 0.391 | 0.396 | 0.405 | 0.430 | **0.559** |
| LaMP-3 MAE ↓ | 0.308 | 0.301 | 0.298 | 0.296 | 0.299 | 0.286 | 0.290 | 0.282 | 0.264 | **0.242** |
| LaMP-4 R-1 ↑ | 0.176 | 0.178 | 0.186 | 0.189 | 0.183 | 0.191 | 0.187 | 0.190 | 0.203 | **0.211** |
| LaMP-5 R-1 ↑ | 0.478 | 0.478 | 0.477 | 0.475 | 0.483 | 0.475 | 0.477 | 0.483 | 0.480 | **0.487** |
| LaMP-7 R-1 ↑ | 0.449 | 0.449 | 0.446 | 0.444 | 0.440 | 0.448 | 0.441 | 0.450 | 0.461 | **0.537** |

*据原论文 Table 1（只取 Test 的主指标；R-1 = ROUGE-1）。Ad-hoc = 只用当前输入问 FlanT5-XXL；FTP = 逐用户微调；Naive RBP = BM25 / Recency / Contriever 检索 top-4 历史当 demonstrations；Optimized RBP = ROPG-RL、ROPG-KD、RSPG-Pre、RSPG-Post（训练过的检索或选择策略）。*

- **Test 全胜**：11 个指标格子里 PPlug 全部最优。
- **Valid 10/11**：唯一输的一格是 LaMP-1 Valid Accuracy——ROPG-RL 0.682 vs PPlug 0.680。
- **FTP 很弱**：FTP 只比 Ad-hoc 好一点点（LaMP-3 MAE 0.301 vs 0.308，其余几格持平或只差千分位）。论文归因于多数用户的历史太少，逐用户微调喂不饱；而且 FTP 只有 Test 一列——是从 Salemi & Zamani (2024) 直接抄来的逐用户 LoRA 结果（同评测设置，没有验证集数字）。

PPlug 相对最强基线 RSPG-Post 的变化（Test 全部 11 格）：

| 任务 | 指标 | RSPG-Post | PPlug | 相对变化 |
| --- | --- | ---: | ---: | ---: |
| LaMP-1 | Accuracy | 0.672 | 0.700 | +4.2% |
| LaMP-2 | Accuracy | 0.430 | 0.559 | +30.0% |
| LaMP-2 | F1 | 0.339 | 0.495 | +46.0% |
| LaMP-3 | MAE | 0.264 | 0.242 | −8.3% |
| LaMP-3 | RMSE | 0.568 | 0.557 | −1.9% |
| LaMP-4 | ROUGE-1 | 0.203 | 0.211 | +3.9% |
| LaMP-4 | ROUGE-L | 0.186 | 0.193 | +3.8% |
| LaMP-5 | ROUGE-1 | 0.480 | 0.487 | +1.5% |
| LaMP-5 | ROUGE-L | 0.429 | 0.439 | +2.3% |
| LaMP-7 | ROUGE-1 | 0.461 | 0.537 | +16.5% |
| LaMP-7 | ROUGE-L | 0.409 | 0.484 | +18.3% |

*据原论文 Table 1 复算：MAE / RMSE 越低越好，相对变化取「下降百分比」；其余为相对提升。*

关于论文摘要里「1.4%–35.8%」这个区间，拿原表对一下：

- 下界 **1.4%** 对得上 Valid 的 LaMP-5 ROUGE-L（0.435 vs 0.429）；上界 **35.8%** 对得上 Valid 的 LaMP-2 Accuracy（0.565 vs 0.416）。
- 但同一张表里 LaMP-2 Valid F1 是 **+48.7%**（0.501 vs 0.337），LaMP-3 Valid RMSE 只有 **+0.9%**——所以这个区间更像是挑了几个代表数字，而不是全表的最小–最大。
- 换成 Test 口径，区间是 **+1.5%**（LaMP-5 R-1）到 **+46.0%**（LaMP-2 F1）。

方向是清楚的：多数格子提升，LaMP-2 与 LaMP-7 提升最大；只是引用这个区间时最好知道它是怎么来的。

## 6. 消融与进一步分析

### 6.1 去掉输入感知 / 去掉指令向量

![Figure 3：消融实验（验证集，LaMP-2 与 LaMP-4）]({{ site.baseurl }}/img/in-post/pplug/fig3-ablation.png)
*原论文 Figure 3：验证集上 PPlug、w/o IA、w/o IE 的对比。左轴是 LaMP-2 F1（青），右轴是 LaMP-4 ROUGE-L（橙）；PPlug 0.5014 / 0.1972，w/o IA 0.4924 / 0.1961，w/o IE 0.4834 / 0.1960。*

两个变体：**w/o IA** 把「按输入打分的加权求和」换成「对每条历史表示直接取平均」；**w/o IE** 把式 (5) 里的指令向量 $\mathbf I$ 去掉。完整结果在附录 Table 8（验证集，节选六列）：

| 模型 | LaMP-1 Acc | LaMP-2 F1 | LaMP-3 MAE | LaMP-4 R-L | LaMP-5 R-L | LaMP-7 R-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPlug | **0.6800** | **0.5014** | 0.2312 | **0.1972** | 0.4359 | 0.4836 |
| w/o IE | 0.6786 | 0.4834 | **0.2304** | 0.1960 | 0.4350 | 0.4781 |
| w/o IA | 0.6786 | 0.4924 | 0.2320 | 0.1961 | **0.4363** | **0.5351** |

*据原论文 Table 8（验证集）节选：粗体为列内最优。原表最后一列 #Best（11 格中取优的格数）：PPlug 7、w/o IE 2、w/o IA 2。*

- 大头在两个生成 / 分类任务上很清楚：LaMP-2 F1 0.5014 → 0.4834（去 I）/ 0.4924（去输入感知）。
- 小格子有反转：w/o IE 在 LaMP-3 上两项都略好（MAE 0.2304 vs 0.2312，RMSE 0.5238 vs 0.5337）；w/o IA 在 LaMP-5 R-L（0.4363 vs 0.4359）与 LaMP-7 R-1（0.5351 vs 0.5338）略高——都是千分位级。
- 论文对 w/o IE 的解读：去掉 I 之后模型依然强于基线，说明主要增益来自个人嵌入；但整体下降说明 I 的作用是把「任务通用的写法」从「用户个人模式」里拆出来。

### 6.2 和检索叠加（Table 3）

PPlug 并不排斥检索：用 BGE-base-en-v1.5 从历史里检索 1 条与当前输入最相关的行为，拼在 P 前面当 demonstration，输入变成

$\mathbf X_i^u=\left[E_{\mathrm{LLM}}(h_k^u);\mathbf I;\mathbf P^u;E_{\mathrm{LLM}}(x^u)\right]$

验证集上 11 格里 9 格提升，**只有 LaMP-2 两项下降**（Acc 0.565 → 0.545，F1 0.501 → 0.485）；提升最大的是 LaMP-3（MAE 0.231 → 0.215，RMSE 0.534 → 0.506）与 LaMP-5（R-1 0.487 → 0.498，R-L 0.436 → 0.448）。作者的解释：P 是粗粒度的用户风格，检索来的那一条是细粒度的任务参考，两者互补；由此留下一个问题——什么时候该用个人向量、什么时候该用检索到的 in-context 参考。

### 6.3 只留 top-4 历史（Table 4）与 top-K（Figure 4）

「PPlug with Selection」只用权重最高的 4 条历史重建 P：验证集 11 格里 10 格下降或持平，LaMP-2 跌得最狠（Acc 0.565 → 0.492，F1 0.501 → 0.441），LaMP-5 R-L 0.436 → 0.436 持平。这个对照很关键：**RBP 式「只选最相关的几条」在 PPlug 里反而有害**——它要的是全量加权，不是硬选。

![Figure 4：只用 top-K 条历史重建 P（验证集）]({{ site.baseurl }}/img/in-post/pplug/fig4-topk-radar.png)
*原论文 Figure 4：六个轴分别是 LaMP-1/2 Accuracy、LaMP-3 MAE、LaMP-4/5/7 ROUGE-1，按式 (7) 归一化（K=2 基准为 0.1）；绿线为用全部历史的 PPlug，其余四线为 K=2/4/6/8。*

附录 B.2 把 K 从 2 扫到 8，归一化方式是

$R_{\mathrm{norm}}=\frac{R-R_{K=2}+\epsilon}{R_{\mathrm{all}}-R_{K=2}}$

（$\epsilon=0.1$，$R_{\mathrm{all}}$ 是用全部历史的结果）。结论：K 越大越好，但始终低于全量；唯一例外是 LaMP-7——历史本来就短，删掉一部分反而像去噪，其中 K=8 已贴近 PPlug。

### 6.4 历史长度（Table 5）

按历史长度 1:1:1 分 short / medium / long 三组：LaMP-3 RMSE 0.548 → 0.531 → 0.522，LaMP-5 ROUGE-1 0.474 → 0.482 → 0.499（Overall 0.534 / 0.487）。历史越长越好；三组差距不算大，说明历史很少的用户也能用。

### 6.5 换 LLM、换编码器（Table 2）

| LLM | 编码器 | LaMP-1 Acc | LaMP-2 Acc | LaMP-3 MAE | LaMP-4 R-1 | LaMP-5 R-1 | LaMP-7 R-1 | #Best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FlanT5-XL（3B） | BGE | 0.636 | 0.463 | 0.242 | 0.193 | 0.478 | 0.509 | 0 |
| FlanT5-XXL（11B） | BGE | 0.680 | 0.565 | **0.231** | **0.216** | **0.487** | **0.536** | 7 |
| FlanT5-XXL（11B） | Contriever | **0.687** | 0.553 | 0.236 | **0.216** | 0.485 | 0.535 | 5 |
| Llama 2 7B | BGE | 0.663 | 0.585 | 0.259 | 0.212 | 0.467 | 0.503 | 0 |
| Llama 2 7B | Contriever | 0.611 | **0.589** | 0.261 | **0.216** | 0.466 | 0.504 | 3 |

*据原论文 Table 2（验证集，节选主指标列）：LLM × 编码器的组合。粗体为列内最优；#Best 为原表最后一列（11 格中取优的格数，含并列）。*

- BGE 固定时，性能随主模型变大：LaMP-1 Acc 0.636（FlanT5-XL 3B）→ 0.663（Llama 2 7B）→ 0.680（FlanT5-XXL 11B），论文说这与 scaling law 一致。
- 换成 Contriever 也成立：FlanT5-XXL + Contriever 的 LaMP-1 甚至略高（0.687），方法不绑死某个编码器。
- Llama 2 7B + Contriever 在 LaMP-2 上最高（0.589 / 0.547）——换模型家族照样能用。

## 7. 和 Memorilla 放在一起看

两篇的思路有点像：都冻结主模型，都把外部历史压成少量输入位置。区别在「怎么读历史、读出什么」：

| 维度 | PPlug（ACL 2025） | Memorilla（arXiv 2026） |
| --- | --- | --- |
| 冻结的主模型 | Flan-T5-XXL（11B） | Qwen3-8B |
| 历史编码 | BGE-base-en-v1.5，冻结；每条历史取 [CLS]，768 维 | Qwen3-Embedding-4B，冻结；每个 chunk 取池化向量，2560 维 |
| 池化位置 | 第 12 个 block 输出的第 1 个位置 [CLS] | 最后一个完整 Transformer Block 的最后一个有效 token |
| 问题编码 | 同一个 BGE 的另一份拷贝，解冻微调 | 冻结的 query 编码器；问题只进可训练 slot |
| 读出方式 | 对全部有效历史打分（点积 → softmax），按权重求和 | 16 个可训练 slot 先吸收问题，再对全库做两层 cross-attention |
| 空间与输出 | 768 维打分，投影到 4096 维；输出 1 个个人向量 P（外加 1 个共享 I） | 2560 维空间里读，投影到 4096 维；输出 16 个记忆向量 |
| 注入方式 | 替换 T5 输入层里两个新增占位符的嵌入 | 作为前缀拼进 decoder 的输入嵌入 |
| 额外位置 | 2 | 16 |
| 是否选文档 | 不选，softmax 软加权全部历史 | 不选，attention 软加权全库 |
| 可训练部分 | 问题 BGE + 两个 MLP + inst_token ≈ 1.49 亿 | slot + cross-attention + 投影 ≈ 1.94 亿 |

- **CLS 还是最后一个 token**：PPlug 取第一个 [CLS]，因为 BGE 是双向 encoder，[CLS] 能看到后面所有有效 token；Memorilla 编码 document 用最后一个有效 token 在最后一个完整 block 输出的隐藏状态——它的 Qwen3-Embedding 是因果 decoder，只能看前面。
- **微调谁**：PPlug 微调问题端的 BGE，把每条历史先投影到 4096 维，再用一组权重合成 1 个个人向量；Memorilla 冻结问题编码器，在 2560 维空间里用多个 slot 反复读取，最后投影成 16 个记忆向量。
- **只有一条历史时，换问题会怎样？** 两者的文档权重都只能是 1。PPlug 的 logits 里只剩一个非 padding 项，softmax 恒为 1，个人向量 P 就是 Proj(h1)，与问题无关；Memorilla 的 slot 保留了问题信息，即使只有一篇文档，输出仍可能随问题变。仅凭向量变化，推不出模型读了不同的文档。

[Memorilla 那篇]({{ site.baseurl }}/2026/12/28/memorilla-illustrated/) 有完整的图解。

## 8. 局限，与读代码时容易忽略的细节

**作者承认的局限：**

- 历史只在 behavior 级表示：每条历史一个向量。用户常用的具体词与短语（term / phrase 级）没有用上，作者留作未来工作（augment the personal embedding with fine-grained term-level information）。
- 与检索结合之后留下一个新问题：什么时候用粗粒度的个人向量、什么时候用细粒度的 in-context 参考，没有定论。
- 伦理部分是一个正面设想：服务方只发布 user embedder，用户本地生成并上传个人向量，不必上传历史原文。

**读代码时容易忽略的细节（据公开仓库）：**

- **可训练参数约 1.49 亿，不是 220M**：BGE-base 约 1.09 亿 + `align_mlp` 与 `align_mlp_inst` 各约 1,993 万 + `inst_token` 768，约为 Flan-T5-XXL（11B）的 1.3%。论文的「约 220M、7B 的 3.1%」大约等于两份 BGE-base（历史端 + 输入端），但历史端是冻结的，论文没有解释这个数怎么数出来的。
- **softmax 没有温度**：论文式 (3) 是裸点积；代码 `his_weight = torch.bmm(his_embs, task_embs.unsqueeze(-1)) #/ 0.5`，除号只是注释。
- **两条路、两种维度**：打分用未投影的 768 维 h，求和用投影后的 4096 维 `align_mlp(h)`。
- **`--max_his_len 512` 是历史条数**（张量宽度），不是 token 数；编码器侧每条文本实际截到 `max_input_len + 20 = 276` 个 token，与论文「encoder 最大 512 tokens」对不上。
- **两个缩放常数** `539.9738` 与 `/ 7.0`：论文正文没提，代码里写死（`inst_embs` 除 7.0，两者都乘 539.9738）。
- **池化是 [CLS]，不是 mean pooling**：`embedding.py` 和 `ModelForPer.py` 里都定义了 `mean_pooling`，但从没被调用。
- **历史表带一行补零**：`his_train_emb_table` / `his_dev_emb_table` 是前拼 `torch.zeros(1, 768)` 的冻结 `nn.Embedding`；`his_id` 整体 +1，补 0 即 padding，softmax 前被填 −inf；只保留末尾 512 条。
- **离线 `.emb` 里的「问题向量」槽位从不被引用**：`embedding.py` 把 `profile_txt + [question]` 都编码进表，但 `his_id` 生成时每条样本空 1 格跳过它；问题向量由可训练 BGE 在线重算，且带检索指令前缀。
- **任务类型靠字符串猜**：`PersonalDataset.process_qry` 用 `if ("1" in self.path)` 之类判断任务；`PersonalLLM` 的 `task_id` 取自 `int(output_dir[-1])`；LaMP-2 的 15 个标签硬编码在 `main_profile.py`。
- **评测细节**：LaMP-3 的预测解析失败时回退成 1.0；ROUGE 用 `use_stemmer=False` + bootstrap 的 `mid.fmeasure`；`dp.json` 是 ZeRO stage 1；`eval_steps 0.1`、`save_total_limit 1`、`report_to none`；`set_seed(0)`。
- **隐私设想在代码里没有入口**：历史向量表是离线整表（`bge_emb/*.emb`），随数据一起准备；「用户本地生成向量再上传」目前只是论文里的设想。

## 9. 小结

PPlug 的想法可以压成三句话：

1. **冻结 LLM，只训一套任务共享的小插件**——所有用户的数据合起来训，换用户不换模型。
2. **每次提问，用可训练的问题编码器给每条历史打分，softmax 加权求和成一个 4096 维的个人向量 P**——是对全部历史软加权，不是检索 top-k，也不是平均池化。
3. **P 和共享指令 I 替换 T5 输入层里两个占位符的嵌入**——不管历史多长，只多 2 个位置；历史文本永远不进上下文。

| 项目 | 设置 |
| --- | --- |
| 主模型 | Flan-T5-XXL（11B），冻结 |
| 历史编码器 | BGE-base-en-v1.5，冻结；[CLS]，768 维，L2 归一化；离线整表 |
| 问题编码器 | BGE-base-en-v1.5 微调；输入带检索指令前缀；[CLS]，768 维 |
| 聚合 | 点积（无温度）softmax → 2 层 MLP 768→4096→4096（GELU）→ 加权求和 → 1 个 4096 维向量 |
| 注入 | `[INST_PER_TOKEN][SPC_PER_TOKEN]` + query；输入层替换两行：I 来自 768 维可训练参数经独立 MLP 再 ÷7.0×539.9738，P 直接 ×539.9738 |
| 可训练 | 问题 BGE + `align_mlp` + `align_mlp_inst` + `inst_token`，约 1.49 亿 |
| 数据 | LaMP-1/2/3/4/5/7；历史多于 2 条时每题再加 10 份随机删历史的增强样本 |
| 训练 | 2 epochs（LaMP-3 为 1）；lr 1e-4、wd 1e-4、warmup 0.05、bf16；ZeRO-1；每卡 2×8 累积 × 4 卡 = 64 |
| 解码 | beam search，num_beams=4；max_new_tokens 128（LaMP-3 为 10） |

如果只记一张图，就记注入那一步：不管历史多少，冻结的 T5 每次只多看两个位置——一个位置放「这个任务该怎么改写」（所有用户共享的 $\mathbf I$），另一个位置放「这个用户这次该往哪边改」（按当前输入现算的 $\mathbf P^u$）。

**参考**

- Liu, J., Zhu, Y., Wang, S., Wei, X., Min, E., Lu, Y., Wang, S., Yin, D., & Dou, Z. *LLMs + Persona-Plug = Personalized LLMs*. ACL 2025 (Long Papers), pp. 9373–9385. <https://aclanthology.org/2025.acl-long.461/>
- 代码：<https://github.com/rucliujn/PPlug>
- Salemi, A., et al. (2024). *LaMP: When Large Language Models Meet Personalization*. ACL 2024（LaMP 基准，Salemi et al., 2024b）。
- Salemi, A., & Zamani, H. (2024)（FTP 一列逐用户 LoRA 结果的出处，Salemi and Zamani, 2024）。
- Tan, Z., et al. (2024b)（OPPU：为每个用户学 LoRA）；Chung, H. W., et al. (2022)（Flan-T5）；Xiao, S., et al. (2023)（BGE / C-Pack）；Izacard, G., et al. (2021)（Contriever）。
- 图源：Figure 1–4 来自原论文；其余三张为自绘 SVG。
