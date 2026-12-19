# 混合专家模型（Mixture of Experts，MoE）

本补充材料展示了在 Transformer 中使用混合专家（Mixture of Experts，MoE）层替代传统前馈神经网络（Feed-Forward Network，FFN）层时，每个 Token 所带来的显存节省效果。

&nbsp;

## 简介

MoE 的核心思想是：

**将 Transformer Block 中的每个前馈网络模块替换为多个专家网络（Expert Layers），其中每个专家本身也是一个前馈神经网络。**

这意味着，我们将原本单个前馈网络模块替换为多个前馈网络模块，如下图所示。

&nbsp;

![MoE 与传统 FFN 结构对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/1.webp)

&nbsp;

Transformer Block 内部的前馈网络模块（上图中深灰色的部分）通常包含模型总参数量中的很大一部分。

需要注意的是，在大语言模型中，Transformer Block 以及其中的前馈网络模块会重复很多次。

例如，在 DeepSeek-V3 中，这种结构重复了 61 次。

因此，如果将一个前馈网络模块替换为多个前馈网络模块（即采用 MoE 结构），模型的总参数量通常会显著增加。

不过，MoE 的关键技巧在于：

**我们不会针对每个 Token 激活所有专家，而是通过一个路由器（Router），只选择少量专家参与计算。**

由于每次只有少量专家被激活，因此 MoE 模块通常被称为**稀疏模块（Sparse Modules）**。

相比之下，传统前馈网络属于**稠密模块（Dense Modules）**，因为它们每次都会使用完整的参数集合。

不过，MoE 通过引入大量专家增加了模型的总参数量，从而提高了大语言模型的容量。

这意味着模型可以在训练过程中学习和存储更多知识。

与此同时，由于推理时不会同时使用所有参数，稀疏激活机制仍然能够保持较高的推理效率。

### DeepSeek-V3 中的 MoE

例如，DeepSeek-V3 的每个 MoE 模块包含 256 个专家，模型总参数量达到 6710 亿。

但是，在推理过程中，每次只激活 9 个专家：

- 1 个共享专家（Shared Expert）
- 8 个由路由器选择的专家（Routed Experts）

因此，每个 Token 的推理步骤只需要使用约 370 亿个激活参数，而不是全部 6710 亿个参数。

### 共享专家（Shared Expert）

DeepSeek-V3 的 MoE 设计中，一个值得注意的特点是使用了共享专家。

**共享专家是指对每个 Token 都始终处于激活状态的专家。**

这一思想并不是新提出的。

它早在以下论文中就已经出现：

- 2022 年的 DeepSpeed-MoE 论文
- 2024 年的 DeepSeekMoE 论文

&nbsp;

![MoE 共享专家结构](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/3.webp?1)

&nbsp;

上图是论文《DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models》中的一张带有注释的示意图。

共享专家的优势最早在 DeepSpeed-MoE 论文中得到了说明。

研究人员发现，与不使用共享专家的模型相比，引入共享专家能够提升模型的整体建模性能。

一个可能的原因是：

**常见或重复出现的模式不再需要由多个独立专家分别学习。**

这样，其他专家就能够将更多模型容量用于学习更加专业化的模式。

&nbsp;

## 混合专家模型（MoE）的显存节省

MoE 模型的显存节省主要来自：

1. 减少激活值的存储需求。
2. 减少每个 Token 所需的计算量。

在传统的稠密前馈网络（Dense FFN）中，每个 Token 都会激活完整的中间隐藏维度。

相比之下，MoE 层会将每个 Token 路由到少量专家中。

例如：

从 `num_experts` 个专家中选择 `top_k` 个专家参与计算。

使用 MoE 层时，每个 Token 只激活 `top_k` 个专家。

因此，如果与具有相同总容量的稠密 FFN 相比，有效的激活参数量和计算量大致按照以下比例缩放：

top_k / num_experts

需要注意的是，这只是用于理解稀疏激活收益的近似比例，并不意味着整个模型的显存占用都会按这个比例减少。

### 显存计算示例

你可以使用本文件夹中的 `memory_estimator_moe.py` 脚本，针对不同的模型配置计算 MoE 相比传统 FFN 的显存节省情况。

需要注意：

**这里的计算结果只针对单个 Transformer Block。**

如果希望估算整个模型的相关参数量，需要进一步考虑 Transformer Block 的数量。

运行以下命令：

```bash
uv run memory_estimator_moe.py \
  --emb_dim 7168 \
  --hidden_dim 14336 \
  --ffn_type swiglu \
  --num_experts 8 \
  --top_k 2 \
  --match_dense
```

输出结果：

```text
==== 模型配置 ====
嵌入维度：7168
隐藏层维度：14336
FFN 类型：SwiGLU
专家数量：8
每个 Token 激活的专家数量：2
数据类型：bf16（每个元素占用 2 字节）
是否匹配稠密模型参数量：True

==== 模型权重（参数量） ====
稠密 FFN 参数量：308,281,344（0.62 GB）
每个专家的参数量：38,535,168（0.08 GB）
路由器参数量：57,344（0.00 GB）
MoE 总参数量：308,338,688（0.62 GB）
MoE 每个 Token 的激活参数量：77,127,680（0.15 GB）
MoE 专家隐藏层维度：1792
```

根据上述结果可以看出：

如果我们使用一个传统 FFN，其输入和输出维度（`emb_dim`）为 7168，中间隐藏层维度（`hidden_dim`）为 14336，那么该层大约包含 3.08 亿个参数。

在前向传播过程中，这些参数都会被激活。

现在，如果我们使用一个总参数量大致相同的 MoE 层，同样约为 3.08 亿个参数，并设置：

- 专家总数：8
- 每个 Token 激活专家数：2

那么，每次前向传播只需要激活约 7700 万个参数。

也就是说：

**在总参数量基本不变的情况下，MoE 可以显著减少每个 Token 实际参与计算的参数量。**

此外，如果保持模型总参数量大致不变，并且每个 Token 激活的专家数量也保持不变，那么增加专家总数就可以减少每次实际激活的参数量。

下图展示了这一关系。

该图设置每个 Token 激活 8 个专家，因此专家总数从 8 开始。

&nbsp;

![稠密 FFN 与 MoE 的参数量对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/2.webp?1)

&nbsp;

你可以通过以下命令重新生成该图：

```bash
uv run plot_memory_estimates_moe.py \
  --emb_dim 7168 \
  --hidden_dim 28672 \
  --ffn_type swiglu \
  --top_k 8 \
  --save ffn_vs_moe.png
```

&nbsp;

## MoE 代码示例

本文件夹中的以下两个脚本提供了实际代码示例，用于比较 GPT 模型中传统 FFN 和 MoE 的显存使用情况：

- `gpt_with_kv_ffn.py`
- `gpt_with_kv_moe.py`

需要注意的是，这两个脚本都使用了 SwiGLU 前馈网络模块，如本页面第一张图所示。

传统 GPT-2 使用的是 GELU 激活函数。

> **注意：**
>
> 这里的模型没有经过训练，因此生成的文本没有实际意义。
>
> 如果你希望查看一个已经训练好的 MoE 模型，可以参考补充材料中的以下文件：
>
> `../../ch05/11_qwen3/standalone-qwen3-moe-plus-kvcache.ipynb`

### 1. 使用传统 FFN 的 GPT 模型

首先，我们运行使用传统 FFN 的模型。

```bash
uv run gpt_with_kv_ffn.py \
  --max_new_tokens 1024 \
  --n_heads 16 \
  --n_layers 12 \
  --emb_dim 4096 \
  --hidden_dim 32768
```

运行结果：

```text
...

平均每次 FFN 调用时间：0.759 ms
平均每次 FFN 调用的显存增量：0.19 MB
最大显存增量：0.75 MB

...

总运行时间：25.13 秒
生成速度：40 tokens/秒
最大显存分配量：11.47 GB
```

### 2. 使用 MoE 的 GPT 模型

为了与 MoE 进行公平比较，我们需要缩小每个专家的规模。

例如：

如果使用 32 个专家，那么需要将 `hidden_dim` 设置为：

32768 / 32 = 1024

因此，运行以下命令：

```bash
uv run gpt_with_kv_moe.py \
  --max_new_tokens 1024 \
  --n_heads 16 \
  --n_layers 12 \
  --emb_dim 4096 \
  --hidden_dim 1024 \
  --num_experts 32 \
  --num_experts_per_tok 2
```

运行结果：

```text
...

平均每次 MoE FFN 调用时间：1.555 ms
平均每次 MoE FFN 调用的显存增量：0.04 MB
最大显存增量：0.11 MB

...

总运行时间：35.11 秒
生成速度：29 tokens/秒
最大显存分配量：11.48 GB
```

### 3. 实验结果分析

从实验结果可以看出：

传统稠密 FFN 处理一个 Token 大约需要：

- 计算时间：0.76 ms
- 平均激活显存增量：0.19 MB
- 峰值激活显存增量：约 0.75 MB

相比之下，稀疏 MoE 层的表现为：

- 计算时间：约 1.56 ms
- 平均激活显存增量：0.04 MB
- 峰值激活显存增量：0.11 MB

因此：

**MoE 显著降低了 FFN 的激活显存需求，但在这个实验中，计算时间大约增加了一倍。**

这主要是因为：

1. MoE 增加了额外的路由计算开销。
2. 作者的 MoE 实现可能还不是最高效的实现方式。

### 4. 为什么整个模型的显存占用几乎没有变化？

虽然 MoE 降低了 FFN 的激活显存需求，但两个模型的整体显存峰值几乎相同：

- 传统 FFN：11.47 GB
- MoE：11.48 GB

原因是：

**两个模型加载了大致相同数量的权重参数，并且具有相同大小的 KV Cache。**

在这个实验中，模型权重和 KV Cache 占据了主要的显存空间。

因此，FFN 激活显存的减少并没有明显改变整个模型的显存峰值。

总体而言，这个实验展示了 MoE 的一个重要权衡：

**MoE 可以将 FFN 的激活显存减少约 4～5 倍，但在当前实现中，前馈网络的计算时间大约增加了一倍。**

需要注意的是：

如果一次处理更多 Token，例如使用大于 1 的 Batch Size，那么 MoE 的显存节省效果可能会更加明显。

不过，为了简化代码，这里的实验没有使用批处理。