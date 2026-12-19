# 多头潜在注意力（Multi-Head Latent Attention，MLA）

本补充材料展示了与传统多头注意力（Multi-Head Attention，MHA）相比，使用多头潜在注意力（Multi-Head Latent Attention，MLA）所带来的显存节省效果。

&nbsp;

## 简介

在前面的 `../04_gqa` 章节中，我们讨论了分组查询注意力（Grouped-Query Attention，GQA），它是一种用于提高多头注意力（MHA）计算效率的替代方案。

消融实验（例如原始 GQA 论文中的实验）以及 Llama 2 论文中的实验表明，GQA 在大语言模型的建模性能方面可以达到与标准 MHA 相近的表现。

现在，我们来介绍多头潜在注意力（Multi-Head Latent Attention，MLA）。

MLA 被应用于 DeepSeek V2、V3 和 R1 模型中，它采用了另一种不同的显存节省策略，而且这种策略特别适合与 KV Cache（键值缓存）结合使用。

与 GQA 通过共享键头（Key Heads）和值头（Value Heads）来减少显存占用不同，**MLA 会在将键（Key）和值（Value）张量存储到 KV Cache 之前，先将它们压缩到一个更低维度的空间中。**

在推理阶段，这些压缩后的张量会被重新投影回原始维度，然后再用于注意力计算，如下图所示。

这种方法虽然增加了一次额外的矩阵乘法，但能够减少显存使用量。

&nbsp;

> **补充说明：**
>
> 查询（Query）张量同样会经过压缩，但这一操作只发生在训练阶段，而不是推理阶段。

顺便提一下，正如前面所说，MLA 并不是 DeepSeek V3 中首次出现的技术。

实际上，它的前身 DeepSeek V2 就已经使用了 MLA，并且正是 DeepSeek V2 首次引入了这种机制。

此外，DeepSeek V2 论文还包含了一些有趣的消融实验，这些实验可能解释了为什么 DeepSeek 团队选择 MLA 而不是 GQA。

具体结果如下图所示。

&nbsp;

![MLA 与 GQA 的性能对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/2.webp)

&nbsp;

从上图可以看出：

- GQA 的建模性能似乎低于 MHA。
- MLA 的建模性能则优于 MHA。

这可能就是 DeepSeek 团队选择 MLA 而不是 GQA 的原因。

当然，如果能够同时看到 MLA 和 GQA 在 **每个 Token 的 KV Cache 显存节省量（KV Cache per Token）** 方面的对比，那将会更加有趣。

在进入下一个架构组件之前，我们可以对本节内容进行总结：

**MLA 是一种巧妙的技术，它不仅能够减少 KV Cache 的显存使用量，而且在建模性能方面甚至可以略微优于传统 MHA。**

&nbsp;

## MLA 的显存节省

MLA 带来的显存节省主要体现在 KV Cache 的存储上。

我们可以使用以下公式计算 MLA 的 KV Cache 存储大小：

bytes ≈ batch_size × seqlen × n_layers × latent_dim × bytes_per_elem

相比之下，传统 MHA 的 KV Cache 显存计算公式如下：

bytes ≈ batch_size × seqlen × n_layers × embed_dim × 2 (K,V) × bytes_per_elem

这意味着，在 MLA 中，我们将原本需要存储的 embed_dim × 2 (K,V) 减少为 latent_dim。

这是因为 MLA 只存储压缩后的潜在表示（Latent Representation），而不是完整的键（Key）和值（Value）向量，正如前面的示意图所展示的那样。
其中：

- `batch_size`：批次大小。
- `seqlen`：序列长度。
- `n_layers`：Transformer 层数。
- `latent_dim`：MLA 压缩后的潜在表示维度。
- `embed_dim`：模型的嵌入维度。
- `bytes_per_elem`：每个元素占用的字节数。
- `2`：表示需要同时存储键（K）和值（V）。

### 显存计算示例

你可以使用本文件夹中的 `memory_estimator_mla.py` 脚本，针对不同的模型配置计算显存占用，从而了解使用 MLA 替代 MHA 能够节省多少显存。

运行以下命令：

```bash
uv run memory_estimator_mla.py \
  --context_length 8192 \
  --emb_dim 2048 \
  --n_heads 24 \
  --n_layers 48 \
  --n_kv_groups 4 \
  --batch_size 1 \
  --dtype bf16 \
  --latent_dim 1024
```

输出结果：

```text
==== 模型配置 ====
上下文长度：8192
嵌入维度：2048
注意力头数量：24
Transformer 层数：48
KV 分组数量：4
潜在表示维度：1024
批次大小：1
数据类型：bf16（每个元素占用 2 字节）
每个注意力头的维度：86
GQA 的 KV 头数量：4

==== 所有层的 KV Cache 总显存占用 ====
MHA 的 KV Cache 总显存：3.25 GB
GQA 的 KV Cache 总显存：0.54 GB
MLA 的 KV Cache 总显存：0.81 GB

显存占用比例（MHA / GQA）：6.00 倍
GQA 相比 MHA 的显存节省比例：83.33%

显存占用比例（MHA / MLA）：4.03 倍
MLA 相比 MHA 的显存节省比例：75.19%
```

在这个例子中：

- MLA 将 KV Cache 的显存占用减少了约 **75%**。
- 使用 4 个 KV 头的 GQA 将 KV Cache 的显存占用减少了约 **83%**。

需要注意的是，潜在表示维度 `latent_dim` 是一个需要谨慎选择的超参数。

如果将 `latent_dim` 设置得过小，可能会降低模型的建模性能。

类似地，在 GQA 中，减少 KV 头的数量虽然能够节省显存，但也可能影响模型质量。

下图进一步展示了在不同 `latent_dim` 设置下，MLA 相比 MHA 的显存节省效果，以及显存占用如何随上下文长度变化。

&nbsp;

![MLA 在不同潜在维度下的显存占用对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/3.webp?2)

&nbsp;

你可以通过以下命令重新生成该图：

```bash
uv run plot_memory_estimates_mla.py
```

&nbsp;

## MLA 代码示例

本文件夹中的以下两个脚本提供了实际代码示例，用于比较 GPT 模型中 MHA 和 MLA 的显存使用情况：

- `gpt_with_kv_mha.py`
- `gpt_with_kv_mla.py`

这里的 MLA 代码参考了以下实现：

[DeepSeek MLA 的 Hugging Face 实现](https://huggingface.co/bird-of-paradise/deepseek-mla)

需要注意的是，MLA 也可以与 GQA 结合使用。

不过，为了简化实现，这里并没有将两者结合起来。

此外，作者目前也没有发现有哪个知名的大语言模型采用了这种组合方式。

还需要注意的是：

**这里的模型没有经过训练，因此生成的文本没有实际意义。**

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

### 2. 使用 MLA 的 GPT 模型

运行以下命令：

```bash
uv run gpt_with_kv_mla.py \
  --max_new_tokens 32768 \
  --n_heads 24 \
  --n_layers 12 \
  --emb_dim 768 \
  --latent_dim 192
```

这里的压缩比例为：

$$
\frac{768 \times 2}{192}=8
$$

即：

**MLA 将原始 K、V 表示压缩了 8 倍。**

运行结果：

```text
...

运行时间：487.21 秒
生成速度：67 tokens/秒
最大显存分配量：0.68 GB
```

### 3. 实验结果分析

从实验结果可以看出：

使用 MHA 时：

- 运行时间为 453.81 秒。
- 生成速度为 72 tokens/秒。
- 最大显存分配量为 1.54 GB。

使用 MLA 时：

- 运行时间为 487.21 秒。
- 生成速度为 67 tokens/秒。
- 最大显存分配量为 0.68 GB。

因此，MLA 显著降低了显存占用，但在该实验中，生成速度略低于 MHA。

为什么这里观察到的显存节省效果没有前面图表中那么明显？

主要有两个原因：

1. **使用了较小的模型配置。**

   为了让模型能够在合理的时间内完成文本生成，这里采用了较小规模的模型配置。

2. **这里测量的是整个模型的显存占用，而不仅仅是注意力机制。**

   更重要的是，这里的显存统计包含整个模型，而不仅仅是注意力机制。

   模型中的全连接层（Fully Connected Layers）占用了大部分显存。

   因此，即使 MLA 显著减少了 KV Cache 的显存占用，整个模型的显存节省比例也不会达到相同的程度。

   不过，这个问题值得单独进行分析，因此将在其他内容中进一步讨论。