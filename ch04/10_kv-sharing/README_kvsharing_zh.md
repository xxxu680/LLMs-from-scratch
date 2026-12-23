# 跨层 KV 共享（Cross-Layer KV Sharing）

本补充材料展示了将跨层 KV 共享与 KV 缓存（KV Cache）结合使用时所带来的显存节省。

&nbsp;

## 引言

在 [../04_gqa](../04_gqa) 中，我们讨论了分组查询注意力（Grouped-Query Attention，GQA），其中多个查询头（Query Heads）共享相同的键头（Key Heads）和值头（Value Heads）。跨层 KV 共享将类似的思想应用于不同的 Transformer 层之间。

与每一层都重新计算 Key 和 Value 投影不同，后续层可以复用前面某一层生成的 K/V 张量。不过，这些层仍然会计算各自的 Query，因此每一层仍然可以形成自己的注意力模式。主要的显存节省来自 KV 缓存中需要存储的 K/V 张量数量减少。

这一思想也被称为跨层注意力（Cross-Layer Attention）。Brandon 等人在论文 [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981) 中介绍了这一方法。Gemma 4 E2B 和 E4B 也采用了相关的共享 KV 缓存方案，因此，跨层 KV 共享可以作为本章 GQA、MLA 和 SWA 示例的一个有益补充。

&nbsp;

<img src="gemma4-kv-sharing.webp" alt="跨层 KV 共享" width="800px" />

&nbsp;

在 [Gemma 4](../../ch05/17_gemma4) 中，KV 共享与 GQA 或 MQA 以及滑动窗口注意力（Sliding Window Attention，SWA）结合使用。对于本目录中的简化版 GPT 示例，我们只实现跨层 KV 共享部分，以便让代码专注于这一机制的核心原理。

这里使用的简化规则如下：

1. 前面的层计算并缓存自己的 K/V 张量。
2. 后续层复用之前最近一个生成 K/V 的层所产生的 K/V 张量。
3. 所有层仍然独立计算自己的 Query 投影。

这种方法减少了需要随着上下文长度增长而扩展的 K/V 缓存数量。其代价是模型容量有所降低，因为部分层不再拥有独立的 K/V 投影。

&nbsp;

## KV 共享带来的显存节省

通常情况下，KV 缓存的显存占用计算公式如下：

bytes = batch_size x seqlen x head_dim x n_kv_heads x n_layers x 2 (K,V) x bytes_per_elem

使用跨层 KV 共享后，我们将 `n_layers` 替换为实际生成 K/V 的层数：

bytes = batch_size x seqlen x head_dim x n_kv_heads x n_kv_producing_layers x 2 (K,V) x bytes_per_elem

你可以使用本目录中的 [memory_estimator_kv_sharing.py](memory_estimator_kv_sharing.py) 脚本，将这些公式应用于不同的模型配置：

```bash
# 类似 Gemma 4 E2B 的配置
uv run memory_estimator_kv_sharing.py \
  --context_length 131072 \
  --emb_dim 2048 \
  --n_heads 8 \
  --n_layers 35 \
  --n_kv_groups 1 \
  --n_kv_producing_layers 15 \
  --batch_size 1 \
  --dtype bf16

# 类似 Gemma 4 E4B 的配置
# uv run memory_estimatorim 2560 \
#   --n_heads 8 \
#   --n_layers 42 \
#   --n_kv_groups 2 \
#   --n_kv_producing_layers 24 \
#   --batch_size 1 \
#   --dtype bf16

==== 配置 ====
context_length         : 131072
emb_dim                : 2048
n_heads                : 8
n_layers               : 35
n_kv_groups            : 1
n_kv_producing_layers  : 15
batch_size             : 1
dtype                  : bf16 (2 Bytes/elem)
head_dim               : 256
GQA n_kv_heads         : 1

==== 所有层的 KV 缓存总显存占用 ====
MHA 总 KV 缓存             : 37.58 GB
GQA 总 KV 缓存             : 4.70 GB
MHA + KV 共享             : 16.11 GB
GQA + KV 共享             : 2.01 GB
比值 (MHA / GQA+共享)     : 18.67x
相对于 MHA 的显存节省      : 94.64%
```

这里，`n_kv_groups` 表示 KV 头的数量。类似 E2B 的配置使用一个 KV 头，而类似 E4B 的配置使用两个 KV 头，这与下面绘图所使用的预设配置一致。

这是一个类似 Gemma 4 E2B 的配置。35 个 Transformer 层中有 15 个层负责生成 K/V，其余层复用之前生成的 K/V 张量。对于类似 E4B 的配置，对应的总层数为 42 层，其中 24 层负责生成 K/V。

下面展示了类似 E2B 和 E4B 配置的显存节省情况。为简单起见，这些图表没有包含滑动窗口注意力带来的额外显存节省。

&nbsp;

<img src="kv_memory_mha_gqa_kvsharing_gemma4_e2b.webp" alt="类似 Gemma 4 E2B 配置的 KV 共享显存节省" width="800px" />

&nbsp;

<img src="kv_memory_mha_gqa_kvsharing_gemma4_e4b.webp" alt="类似 Gemma 4 E4B 配置的 KV 共享显存节省" width="800px" />

&nbsp;

你可以通过以下命令生成类似的图表：

```bash
uv run plot_memory_estimates_kv_sharing.py --preset gemma4_e2b
uv run plot_memory_estimates_kv_sharing.py --preset gemma4_e4b
```

&nbsp;

## KV 共享代码示例

本目录中的 gpt_with_kv_mha.py 和 gpt_with_kv_sharing.py 脚本提供了实践示例，用于比较普通 MHA 与跨层 KV 共享变体之间的差异。

查看实现细节最简单的方法，是比较 gpt_with_kv_mha.py 和 gpt_with_kv_sharing.py 之间的文件差异（diff）。两个文件中的注释被有意保持得比较相似，以便让文件差异更加突出 KV 共享相关的代码修改。

需要注意的是，该模型尚未经过训练，因此生成的文本没有实际意义。不过，你可以将其作为第 5 至第 7 章中标准 GPT 模型的直接替代版本，并对其进行训练。

此外，该实现使用了../03_kv-cache中介绍的 KV 缓存，因此显存节省效果更加明显。

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768
```

```bash
uv run gpt_with_kv_sharing.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--n_kv_producing_layers 6
```

在这个小型 GPT 配置中，整个模型仍然包含相同的前馈网络层和输出头。显存占用的主要区别在于，有多少个注意力层需要在 KV 缓存中存储 K/V 张量。