# DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DSA）

本补充材料实现了 DeepSeek Sparse Attention（DSA）机制。该机制在 DeepSeek-V3.2 中引入，并首次发表于实验性版本 DeepSeek-V3.2-Exp。

以下概述参考了《From DeepSeek V3 to V3.2: Architecture, Sparse Attention, and RL Updates》中关于 DSA 的讨论。

&nbsp;

## 引言

标准因果自注意力（Causal Self-Attention）使每个 Query 都能够关注其之前的所有 Token，因此其计算复杂度为 O(L²)，KV Cache 的大小随序列长度 L 以 O(L) 增长。

滑动窗口注意力（Sliding Window Attention，SWA）已经表明，将注意力限制在固定的局部窗口内，可以显著降低计算成本。在 SWA 中，每个 Query Token 只能关注附近一定范围内的历史 Token。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/09.png" alt="滑动窗口注意力" width="800px" />

*图 1. 滑动窗口注意力将每个 Query Token 的注意力范围限制在固定的局部上下文窗口内。*

&nbsp;

DSA 采用了类似的总体思想，即只关注历史 Token 的一个子集。不过，它使用学习得到的选择机制替代了固定窗口。对于每个 Query Token，模型会对候选历史 Token 进行评分，并只保留相关性最高的 Token。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/10.png" alt="DeepSeek 稀疏注意力选择的 Token 模式" width="800px" />

*图 2. DeepSeek Sparse Attention 为每个 Query Token 选择一个通过学习得到的历史 Token 子集。*

&nbsp;

### 架构概述

DSA 在标准注意力机制的基础上增加了两个组件。

**1. Lightning Indexer（闪电索引器）**

对于每个 Query Token $t$ 和每个候选历史 Token $s$，索引器都会计算一个标量相关性分数。本实现显式展示了参考代码中的缩放因子：

$$
I_{t,s} = \sum_{j=1}^{H_I} \frac{w_{t,j}}{\sqrt{H_I}} \cdot \text{ReLU}\left(\frac{q_{t,j} \cdot k_s}{\sqrt{d_I}}\right)
$$

其中：

- $H_I$ 是轻量级索引头的数量。
- $q_{t,j}$ 是 Token $t$ 在第 $j$ 个索引头上的 Query 向量。
- $k_s$ 是历史 Token $s$ 的共享索引 Key 向量。
- $w_{t,j}$ 是经过 $1 / \sqrt{H_I}$ 缩放的、每个索引头对应的可学习门控。

ReLU 会将负的点积贡献置为零，而带门控的求和操作会将各个索引头的结果聚合为每个历史 Token 对应的单个相关性分数。

在完整的 DeepSeek 模型中，索引器使用来自多头潜在注意力（Multi-Head Latent Attention，MLA）的压缩 Token 表示。本目录中的 GPT 实现更加简单，直接从常规隐藏状态计算索引器的 Query 和 Key。

**2. Token Selector（Token 选择器）**

计算完所有索引器分数后，只保留分数最高的 Top-K 个位置。其他所有位置都会在标准 Softmax 之前被掩码设置为 −∞，因此模型实际上只关注 $k \ll L$ 个 Token。

索引器中的 ReLU 并不是最终稀疏性的来源。由于分数会在多个索引头之间求和，大多数最终分数仍然可能是非零的。Token Selector 通过只保留 Top-K 位置来创建稀疏注意力模式。

在融合的生产级实现中，这可以将注意力计算复杂度从 O(L²) 降低到 O(L·k)。这里的实现仍然保留标准的稠密注意力分数矩阵，并在 Softmax 之前应用 DSA 选出的 Top-K 掩码。这使得选择逻辑更容易检查，但无法获得融合内核带来的计算性能提升。

下图总结了整个流程。Lightning Indexer 对候选 Token 进行评分，Token Selector 保留 Top-K Token，生成的掩码随后限制常规注意力 Softmax 的计算范围。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/11.png" alt="DeepSeek 稀疏注意力流程图" width="700px" />

*图 3. DSA 首先对候选 Token 进行评分，然后保留 Top-K Token，用于生成最终的注意力掩码。*

&nbsp;

## 实现

`gpt_with_kv_dsa.py` 提供以下内容：

| 类 | 描述 |
|---|---|
| `LightningIndexer` | 用于计算历史 Token 相关性的轻量级多头评分器。 |
| `MultiHeadAttentionWithDSA` | 带有 DSA 稀疏掩码和可选 KV Cache 的标准多头注意力。 |
| `GPTModel` | 将注意力模块替换为 `MultiHeadAttentionWithDSA` 的 GPT 风格模型。 |

该实现遵循本仓库其他补充材料的代码风格，可以作为独立脚本运行。它旨在让 DSA 机制能够在一个小型 GPT 风格模型中被直观地检查和理解。

该实现不包含 DeepSeek 完整的 MLA 架构、融合稀疏内核或部署相关的优化。

&nbsp;

## 使用方法

```bash
uv run gpt_with_kv_dsa.py \
  --emb_dim 768 \
  --n_heads 12 \
  --n_layers 12 \
  --max_new_tokens 200 \
  --index_n_heads 4 \
  --index_head_dim 64 \
  --topk 64
```

关键参数：

| 参数 | 默认值 | 描述 |
|---|---|---|
| `--index_n_heads` | 4 | 轻量级索引头的数量（H_I）。 |
| `--index_head_dim` | 64 | 每个索引头的维度。 |
| `--topk` | 64 | 每个 Query 关注的 Token 数量（k）。对于较短序列，该值的上限为序列长度。 |

&nbsp;

## 与 DeepSeek V3.2 的关系

完整规模的 DeepSeek-V3.2 模型将多头潜在注意力（Multi-Head Latent Attention，MLA，参见 `../05_mla`）与 DSA 结合使用。索引器的 Query 来自共享的压缩潜在表示，而不是原始输入。

DeepSeek-V3.2 与 DeepSeek-V3.2-Exp 使用相同的架构，DSA 最初就是在 DeepSeek-V3.2-Exp 中引入并测试的。

这里复现了其核心的 Token 选择思想：使用一个计算成本较低的、通过学习得到的点积评分器，在执行注意力 Softmax 之前，将每个 Query 的注意力范围限制在相关性最高的 Token 上。

下面报告的推理成本对比，有助于理解 DSA 为什么对长上下文部署具有重要意义。

实际节省的成本取决于生产环境中的计算内核和服务基础设施，因此不应将该图视为本目录中教学实现的性能基准测试。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/19.png" alt="DeepSeek 稀疏注意力推理成本对比" width="800px" />

*图 4. DeepSeek-V3.2 技术报告中给出的 DSA 在长上下文服务场景下的推理成本节省情况。*

&nbsp;

## 参考资料

- DeepSeek V3.2 技术报告：https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf
- DeepSeek V3.2-Exp 模型卡与参考代码：https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp
- Sebastian Raschka 的《From DeepSeek V3 to V3.2: Architecture, Sparse Attention, and RL Updates》：https://magazine.sebastianraschka.com/p/technical-deepseek