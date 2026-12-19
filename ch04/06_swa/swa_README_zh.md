# 滑动窗口注意力（Sliding Window Attention，SWA）

本补充材料展示了与传统多头注意力（Multi-Head Attention，MHA）相比，使用滑动窗口注意力（Sliding Window Attention，SWA）所带来的显存节省效果。

&nbsp;

## 简介

什么是滑动窗口注意力（Sliding Window Attention，SWA）？

如果我们将传统自注意力（Self-Attention）看作一种**全局注意力机制（Global Attention）**，因为序列中的每个元素都可以访问其他所有元素，那么我们可以将 SWA 看作一种**局部注意力机制（Local Attention）**。

这是因为 SWA 限制了当前查询位置（Query Position）周围可以访问的上下文范围。

如下图所示：

![滑动窗口注意力示意图](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/1.webp?2)

从上图可以看出，与关注所有历史 Token 不同，SWA 中的每个 Token 只能关注其当前位置附近一个固定大小的局部窗口。

这种局部注意力机制可以显著降低 KV Cache 的大小。

在接下来的介绍中，我们将结合 Gemma 3 讨论 SWA。

Gemma 3 的从零实现可以在以下目录中找到：

`../../ch05/12_gemma3`

滑动窗口注意力最早在 2020 年的 LongFormer 论文中被提出。

不过，这里重点介绍 Google 的 Gemma 模型，因为它们是性能优秀的开放权重模型，也证明了滑动窗口注意力在现代高性能模型中是一种可行的方案。

### Gemma 2 中的 SWA

Gemma 2 采用了一种混合注意力机制（Hybrid Attention），将局部注意力（Sliding Window Attention）和全局注意力（Global Attention）按照 **1:1 的比例**组合使用。

每个 Token 可以关注一个包含 4096 个 Token 的上下文窗口。

采用这种 1:1 混合结构的原因是：

**在计算效率与全局上下文建模能力之间取得平衡。**

因为如果一个大语言模型只使用局部注意力，那么模型能够访问的上下文范围可能会受到过多限制。

### Gemma 3 中的 SWA

Gemma 3 进一步优化了这种设计，以提高计算效率。

它将滑动窗口注意力层与完整注意力层的比例调整为：

**5:1**

这意味着：

每 5 个局部注意力层，就有 1 个全局注意力层。

此外，滑动窗口大小也发生了变化：

- Gemma 2：4096 Tokens
- Gemma 3：1024 Tokens

有趣的是，Gemma 3 技术报告中的消融实验表明，这些变化对模型整体质量的影响很小。

换句话说：

**滑动窗口注意力能够显著减少显存占用和计算开销，同时只带来很小的模型性能损失。**

&nbsp;

## 滑动窗口注意力（SWA）的显存节省

SWA 带来的显存节省主要体现在 KV Cache 的存储上。

我们可以使用以下公式计算 KV Cache 的存储大小：

bytes ≈ batch_size × seqlen × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

其中：

- `batch_size`：批次大小。
- `seqlen`：序列长度。
- `embed_dim`：模型的嵌入维度。
- `n_heads`：查询注意力头数量。
- `n_layers`：Transformer 层数。
- `2 (K,V)`：表示同时存储 Key 和 Value。
- `bytes_per_elem`：每个元素占用的字节数。
- `n_kv_heads`：KV 注意力头数量。

当使用 SWA 时，我们将上述公式中的序列长度 `seqlen` 替换为：

`min(seqlen, W)`

其中：

`W` 表示滑动窗口大小（Window Size）。

因此，SWA 的 KV Cache 显存计算公式为：

bytes ≈ batch_size × min(seqlen, W) × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

对于长度超过 W 的序列，SWA 的 KV Cache 大小相当于完整注意力 KV Cache 的以下比例：

W / seqlen

需要注意的是，为了简化计算，这里假设所有 Transformer 层都使用滑动窗口注意力。

### 显存计算示例

你可以使用本文件夹中的 `memory_estimator_swa.py` 脚本，针对不同模型配置计算显存占用，从而了解使用 SWA 替代 MHA 能够节省多少显存。

运行以下命令：

```bash
uv run memory_estimator_swa.py \
  --emb_dim 4096 --n_heads 32 --n_layers 32 \
  --context_length 32768 --n_kv_groups 4 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 1024 --swa_ratio "5:1"
```

输出结果：

```text
==== 模型配置 ====
上下文长度：32768
滑动窗口大小：1024
嵌入维度：4096
注意力头数量：32
Transformer 层数：32
KV 分组数量：4
批次大小：1
数据类型：bf16（每个元素占用 2 字节）
每个注意力头的维度：128
GQA 的 KV 头数量：4
有效 SWA 窗口大小 W：1024
注意力层比例（SWA:Full）：5:1 → 27 个 SWA 层，5 个完整注意力层

==== 所有层的 KV Cache 总显存占用 ====
MHA KV Cache 总显存：17.18 GB
GQA KV Cache 总显存：2.15 GB
MHA + SWA（比例 5:1）：3.14 GB
GQA + SWA（比例 5:1）：0.39 GB
```

需要注意的是：

**Gemma 3 将 SWA 与 GQA 结合使用。**

下图进一步展示了不同上下文长度下，SWA 相比 MHA 的显存节省效果。

&nbsp;

![SWA 在不同上下文长度下的显存占用对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/4.webp?2)

&nbsp;

你可以通过以下命令重新生成该图：

```bash
uv run plot_memory_estimates_swa.py \
  --emb_dim 4096 --n_heads 48 --n_layers 36 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 2048 --swa_ratio "5:1"
```

&nbsp;

## SWA 代码示例

本文件夹中的以下两个脚本提供了实际代码示例，用于比较 GPT 模型中 MHA 和 SWA 的显存使用情况：

- `gpt_with_kv_mha.py`
- `gpt_with_kv_swa.py`

需要注意的是，SWA 也可以与 MLA 和 GQA 结合使用。

不过，为了简化实现，这里没有将它们组合起来。

此外，这里的模型没有经过训练，因此生成的文本没有实际意义。

不过，你可以将这里的实现作为第 5～7 章中标准 GPT 模型的直接替代版本，并对其进行训练。

最后，这里的实现还使用了另一补充章节中介绍的 KV Cache，因此显存节省效果会更加明显。

### 1. 使用 MHA 的 GPT 模型

运行以下命令：

```bash
uv run gpt_with_kv_mha.py \
  --max_new_tokens 32768 \
  --n_heads 24 \
  --n_layers 12 \
  --emb_dim 768
```

运行结果：

```text
...

运行时间：453.81 秒
生成速度：72 tokens/秒
最大显存分配量：1.54 GB
```

### 2. 使用 SWA 的 GPT 模型

运行以下命令：

```bash
uv run gpt_with_kv_swa.py \
  --max_new_tokens 32768 \
  --n_heads 24 \
  --n_layers 12 \
  --emb_dim 768 \
  --sliding_window_size 1024 \
  --sliding_window_stride 5
```

其中：

`--sliding_window_stride 5`

表示采用类似 Gemma 3 的滑动窗口注意力层配置。

运行结果：

```text
...

运行时间：514.38 秒
生成速度：63 tokens/秒
最大显存分配量：0.63 GB
```

### 3. 实验结果分析

从实验结果可以看出：

使用 MHA 时：

- 运行时间为 453.81 秒。
- 生成速度为 72 tokens/秒。
- 最大显存分配量为 1.54 GB。

使用 SWA 时：

- 运行时间为 514.38 秒。
- 生成速度为 63 tokens/秒。
- 最大显存分配量为 0.63 GB。

因此，SWA 显著降低了显存占用，但在该实验中，生成速度略低于 MHA。

为什么这里观察到的显存节省效果没有前面图表中那么明显？

主要有两个原因：

1. **使用了较小的模型配置。**

   为了让模型能够在合理的时间内完成文本生成，这里采用了较小规模的模型配置。

2. **这里测量的是整个模型的显存占用，而不仅仅是注意力机制。**

   更重要的是，这里的显存统计包含整个模型，而不仅仅是注意力机制。

   模型中的全连接层（Fully Connected Layers）占用了大部分显存。

   因此，即使 SWA 显著减少了 KV Cache 的显存占用，整个模型的显存节省比例也不会达到相同的程度。

   不过，这个问题值得单独进行分析，因此将在其他内容中进一步讨论。