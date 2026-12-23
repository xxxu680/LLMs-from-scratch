# Gated DeltaNet：用于线性注意力的门控 Delta 网络

最近，Qwen3-Next 和 Kimi Linear 提出了混合 Transformer 架构。这些架构使用注意力机制的替代方案，使计算复杂度随上下文长度线性增长，而不是像传统注意力机制那样呈平方增长。

Qwen3-Next 和 Kimi Linear 都采用 **3:1 的比例**，即每三个使用线性 Gated DeltaNet 变体的 Transformer Block，就有一个使用完整注意力机制的 Block，如下图所示。

![Qwen3-Next 与 Kimi Linear 架构对比](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/01.webp)

## 1. 引言与概述

Gated DeltaNet 是一种线性注意力机制，其设计受到循环神经网络（RNN）的启发，并引入了论文《Gated Delta Networks: Improving Mamba2 with Delta Rule》中的门控机制。

从某种意义上说，Gated DeltaNet 就是在 DeltaNet 的基础上增加了 Mamba 风格的门控机制，而 DeltaNet 本身是一种线性注意力机制。

Kimi Linear 通过 Kimi Delta Attention（KDA）机制对 Qwen3-Next 的线性注意力进行了修改。KDA 本质上是 Gated DeltaNet 的改进版本。

Qwen3-Next 使用标量门控（Scalar Gate），即每个注意力头使用一个数值来控制记忆衰减速度。

Kimi Linear 则将其替换为通道级门控（Channel-wise Gating），即每个特征维度都有独立的门控值。

根据作者的描述，这种设计可以更加精细地控制记忆，从而改善长上下文推理能力。

此外，在完整注意力层中，Kimi Linear 将 Qwen3-Next 的 Gated Attention 替换为 Multi-Head Latent Attention（MLA）。

Qwen3-Next 的 Gated Attention 本质上是在标准多头注意力机制的输出上增加门控。

MLA 则通过压缩 Key 和 Value 的表示空间来减少 KV Cache 的大小。

Kimi Linear 中的 MLA 没有使用额外的门控机制。这是作者有意做出的选择，以便能够更直接地与标准 MLA 架构进行比较。不过，作者表示未来计划加入门控。

由于 MLA 已经在其他章节中实现过，因此本文重点讨论 Gated DeltaNet。

## 2. Gated Attention：门控注意力

在介绍 Gated DeltaNet 之前，首先简单了解门控机制。

从前面的 Qwen3-Next 架构图可以看到，Qwen3-Next 使用了 Gated Attention。

它本质上是在普通完整注意力机制的基础上增加一个 Sigmoid 门控。

下面的代码基于标准 Multi-Head Attention，并增加了一个门控分支。
![img.png](img.png)
```python
import torch
from torch import nn

class GatedMultiHeadAttention(nn.Module):
    def __init__(
        self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 新增：门控线性层
        self.W_gate = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # 注册因果注意力掩码，防止当前 Token 访问未来 Token
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
            persistent=False,
        )

    def forward(self, x):
        # x: (batch, num_tokens, d_in)
        b, num_tokens, _ = x.shape

        # 计算 Query
        queries = self.W_query(x)

        # 新增：计算门控信号
        gate = self.W_gate(x)

        # 计算 Key 和 Value
        keys = self.W_key(x)
        values = self.W_value(x)

        # 拆分多个注意力头
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # (batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # 计算注意力分数 QKᵀ
        attn_scores = queries @ keys.transpose(2, 3)

        # 应用因果掩码
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(
            mask_bool, torch.finfo(attn_scores.dtype).min
        )

        # 缩放并进行 Softmax
        attn_weights = torch.softmax(
            attn_scores / (self.head_dim ** 0.5), dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        # 根据注意力权重聚合 Value
        context = (attn_weights @ values).transpose(1, 2)
        context = context.reshape(b, num_tokens, self.d_out)

        # 新增：通过 Sigmoid 门控调节注意力输出
        context = context * torch.sigmoid(gate)

        # 输出线性投影
        out = self.out_proj(context)
        return out
```

可以看到，在正常计算 Attention 后，模型使用同一个输入生成额外的门控信号。

然后通过 Sigmoid 将门控值限制在 0 到 1 之间，再与注意力输出逐元素相乘。

这样，模型就能够动态控制不同特征的输出强度。

Qwen3-Next 的开发者指出，这种注意力输出门控有助于解决 Attention Sink 和 Massive Activation 等问题，从而提高模型的数值稳定性。

需要注意的是，Gated Attention 仍然属于传统完整注意力机制，其计算复杂度仍然随上下文长度呈平方增长。

## 3. Gated DeltaNet

### 3.1 什么是 Gated DeltaNet？

Gated DeltaNet 是 Qwen3-Next 使用的一种线性注意力层，用来替代部分标准 Softmax Attention。

它最初来自论文《Gated Delta Networks: Improving Mamba2 with Delta Rule》。

Gated DeltaNet 最初被提出作为 Mamba2 的改进版本，将 Mamba2 的门控衰减机制与 Delta Rule 结合起来。

Mamba 是一种状态空间模型（State Space Model，SSM），可以作为 Transformer 的替代架构。

Delta Rule 指的是通过计算新输入值与记忆预测值之间的差异（Delta），来更新隐藏状态。

这个隐藏状态可以理解为模型的记忆。

从经典机器学习的角度来看，这种更新方式与 Hebbian Learning（赫布学习）具有一定联系。

Hebbian Learning 的经典思想是：

> Cells that fire together wire together.

即共同激活的神经元之间的连接会得到加强。

它也是早期感知机更新规则和梯度下降相关思想的前身之一，不过 Hebbian Learning 本身不依赖监督信号。

### 3.2 Gated DeltaNet 的门控结构

Gated DeltaNet 也具有与前面 Gated Attention 类似的输出门控。

不同之处在于，Gated DeltaNet 的输出门控使用 SiLU 激活函数，而不是 Logistic Sigmoid。

使用 SiLU 可能有助于改善梯度传播和训练稳定性。

Gated DeltaNet 的整体结构如下：

![Gated DeltaNet 结构](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/02.webp)

不过，Gated DeltaNet 中的“Gated”并不只指最终输出门控。

它还包含两个用于控制记忆更新的重要门控：

- `α`（Decay Gate）：控制历史记忆随时间衰减或重置的速度。
- `β`（Update Gate）：控制当前输入对记忆状态的更新强度。

因此，Gated DeltaNet 中主要包含三种门控：

1. Alpha 衰减门控。
2. Beta 更新门控。
3. SiLU 输出门控。

### 3.3 Alpha 衰减门控

Alpha 用于控制旧记忆的保留程度。

当：

```text
alpha ≈ 1
```

表示保留较多历史记忆。

当：

```text
alpha ≈ 0
```

表示历史记忆被大幅衰减。

### 3.4 Beta 更新门控

Beta 用于控制当前 Token 对记忆状态的修改程度。

当：

```text
beta ≈ 0
```

表示当前 Token 对记忆的更新较弱。

当：

```text
beta ≈ 1
```

表示当前 Token 对记忆的更新较强。

### 3.5 输出门控

最终输出门控使用 SiLU：

```python
context = context * F.silu(gate)
```

它与 Alpha、Beta 的作用不同：

- Alpha 控制旧记忆的衰减。
- Beta 控制新信息的写入。
- SiLU Gate 控制最终输出特征。

## 4. Gated DeltaNet 的 PyTorch 实现

下面给出一个简化版 Gated DeltaNet。

该实现参考了 Qwen3 团队的官方实现。

为了便于理解，省略了 Qwen3-Next 和 Kimi Linear 中使用的卷积混合模块，重点展示递归状态更新过程。

需要注意，某些实现将衰减门控称为 `gk`。

其中：

```text
exp(gk) = alpha_t
```

为了明确区分对数空间中的门控值与实际衰减系数，下面使用：

- `alpha_log`：对数空间中的衰减门控。
- `alpha`：经过指数变换后的实际衰减系数。

### 4.1 完整代码
![img_1.png](img_1.png)
```python
import torch
from torch import nn
import torch.nn.functional as F

def l2norm(x, dim=-1, eps=1e-6):
    # L2 归一化，eps 用于避免除零
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

class GatedDeltaNet(nn.Module):
    def __init__(
        self, d_in, d_out, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Query、Key、Value 线性投影
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 新增：Delta Rule 门控和输出门控
        self.W_gate = nn.Linear(d_in, d_out, bias=False)
        self.W_beta = nn.Linear(d_in, d_out, bias=False)

        # Alpha 衰减门控对应：
        # A_log + W_alpha(x) + dt_bias
        self.W_alpha = nn.Linear(d_in, num_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(num_heads))

        # 初始化 Alpha 相关参数
        A_init = torch.empty(num_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A_init))

        # 也可以使用带偏置的线性层实现：
        # W_alpha = nn.Linear(d_in, num_heads, bias=True)
        # 这里将偏置单独定义，便于理解并接近官方实现

        # 每个注意力头独立执行 RMSNorm
        self.norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, num_tokens, d_in)
        b, num_tokens, _ = x.shape

        # ==================== 1. 计算 Q、K、V ====================
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # ==================== 2. 计算 Delta Rule 门控 ====================
        # Beta 更新门控，控制新信息修改记忆的强度
        beta = torch.sigmoid(self.W_beta(x))

        # Alpha 衰减门控，控制旧记忆的保留程度
        alpha_log = -self.A_log.exp().view(1, 1, -1) * F.softplus(
            self.W_alpha(x) + self.dt_bias
        )

        # 将对数空间的衰减值转换为实际衰减系数
        alpha = alpha_log.exp()

        # 输出门控
        gate = self.W_gate(x)

        # ==================== 3. 拆分注意力头 ====================
        # (batch, num_tokens, d_out)
        # -> (batch, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        beta = beta.view(b, num_tokens, self.num_heads, self.head_dim)
        gate = gate.view(b, num_tokens, self.num_heads, self.head_dim)

        # 调整维度顺序
        # (batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        beta = beta.transpose(1, 2)

        # ==================== 4. Q、K 归一化 ====================
        # 类似 QKNorm 的归一化操作
        queries = l2norm(queries, dim=-1) / (self.head_dim ** 0.5)
        keys = l2norm(keys, dim=-1)

        # ==================== 5. 初始化记忆状态 ====================
        # S: (batch, num_heads, head_dim, head_dim)
        S = x.new_zeros(
            b, self.num_heads, self.head_dim, self.head_dim
        )

        # 保存所有时间步的输出
        outs = []

        # ==================== 6. Gated Delta Rule 更新 ====================
        for t in range(num_tokens):
            # 提取当前 Token 的 Key、Query、Value
            k_t = keys[:, :, t]
            q_t = queries[:, :, t]
            v_t = values[:, :, t]

            # 当前 Token 的 Beta 更新门控
            b_t = beta[:, :, t]

            # 当前 Token 的 Alpha 衰减门控
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

            # 第一步：衰减历史记忆
            S = S * a_t

            # 第二步：根据当前 Key 从记忆中预测 Value
            kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)

            # 第三步：计算真实 Value 与预测 Value 的差异
            # Beta 控制当前 Token 的更新强度
            delta = (v_t - kv_mem) * b_t

            # 第四步：根据 Delta Rule 更新记忆
            S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

            # 第五步：使用 Query 从更新后的记忆中读取输出
            y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)

            # 保存当前时间步的输出
            outs.append(y_t)

        # ==================== 7. 合并所有时间步 ====================
        context = torch.stack(outs, dim=2).transpose(1, 2).contiguous()
        context = context.view(
            b, num_tokens, self.num_heads, self.head_dim
        )

        # ==================== 8. RMSNorm 和 SiLU 输出门控 ====================
        context = self.norm(context)
        context = context * F.silu(gate)

        # ==================== 9. 合并注意力头 ====================
        context = context.view(b, num_tokens, self.d_out)
        context = self.dropout(context)

        # 最终输出投影
        out = self.out_proj(context)
        return out
```



需要说明的是，上述代码为了突出递归更新过程，省略了卷积混合模块，因此不是 Qwen3-Next 或 Kimi Linear 的完整生产级实现。

## 5. Gated DeltaNet 与传统 Attention 的区别

从前面的代码可以看出，Gated DeltaNet 与标准 Attention 存在明显区别。

### 5.1 传统 Gated Attention

在 Gated Attention 中，模型首先计算普通注意力。

每个 Token 都可以与其他 Token 计算注意力分数。

随后使用 Sigmoid 门控决定保留多少注意力输出。

因此，虽然增加了门控，但它仍然使用传统的 Scaled Dot-Product Attention。

标准注意力计算：

```text
softmax(QKᵀ)V
```

其中：

```text
Q: N × D
K: N × D
V: N × D
```

因此：

```text
QKᵀ: N × N
```

然后：

```text
(N × N) @ (N × D) -> (N × D)
```

这里：

- `N`：输入 Token 数量。
- `D`：注意力头维度。

由于需要计算大小为 `N × N` 的注意力矩阵，因此计算复杂度随序列长度呈平方增长。

对应代码：

```python
# 计算注意力分数
attn_scores = queries @ keys.transpose(2, 3)

# 应用因果掩码
mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
attn_scores.masked_fill_(
    mask_bool, torch.finfo(attn_scores.dtype).min
)

# Softmax 归一化
attn_weights = torch.softmax(
    attn_scores / (self.head_dim ** 0.5), dim=-1
)

# 根据注意力权重聚合 Value
context = (attn_weights @ values).transpose(1, 2)
context = context.reshape(b, num_tokens, self.d_out)
```

传统平方复杂度注意力结构如下：

![传统 Attention](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/03.webp)

### 5.2 Gated DeltaNet

Gated DeltaNet 不需要构建 `N × N` 的注意力矩阵。

相反，它按照时间顺序逐个处理 Token，并维护一个不断更新的记忆状态。

这个记忆状态由矩阵 `S` 表示。

对应代码：

```python
S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
outs = []

for t in range(num_tokens):
    k_t = keys[:, :, t]
    q_t = queries[:, :, t]
    v_t = values[:, :, t]
    b_t = beta[:, :, t]
    a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

    # Alpha 控制历史记忆衰减
    S = S * a_t

    # 根据 Key 从记忆中预测 Value
    kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)

    # Beta 控制当前 Token 的记忆更新强度
    delta = (v_t - kv_mem) * b_t

    # 根据 Delta Rule 更新记忆
    S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

    # 使用 Query 从记忆中读取输出
    y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)

    outs.append(y_t)
```

这里的门控作用分别是：

- `alpha`：控制旧记忆遗忘多少。
- `beta`：控制当前 Token 对记忆更新多少。
- 最终输出门控：控制注意力输出保留多少。

因此，Gated DeltaNet 的状态更新过程与 RNN 有一定相似性。

每个 Token 都基于上一时刻的记忆状态进行更新。

与传统注意力不同，Gated DeltaNet 不需要保存所有 Token 之间的注意力分数。

在固定注意力头维度的情况下，其计算复杂度随上下文长度线性增长。

### 5.3 Gated DeltaNet 的局限

Gated DeltaNet 的一个局限是，它无法像传统 Full Attention 那样直接访问所有历史 Token。

传统注意力可以直接计算当前 Token 与历史 Token 之间的关系。

而 Gated DeltaNet 需要通过固定大小的记忆状态 `S` 来表示历史上下文。

因此，历史信息必须经过这个固定容量的记忆瓶颈。

这也是 Qwen3-Next 和 Kimi Linear 没有完全使用 DeltaNet 替代所有 Attention 层的原因。

它们采用 3:1 的混合结构：

- 3 个线性注意力 Block。
- 1 个完整注意力 Block。

这种设计在计算效率和全局上下文建模能力之间进行权衡。

## 6. DeltaNet 的显存优势

前面介绍了 Gated DeltaNet 在计算复杂度方面的优势。

除了计算复杂度随序列长度线性增长之外，DeltaNet 的另一个重要优势是节省推理时的缓存显存。

传统 Attention 需要保存历史 Token 的 Key 和 Value。

而 DeltaNet 不需要持续增长的 KV Cache。

它只需要维护一个固定大小的递归状态矩阵。

### 6.1 传统 MHA 的 KV Cache

对于普通 Multi-Head Attention（MHA），KV Cache 大小可以近似计算为：

```text
KV_cache_MHA ≈ batch_size × n_tokens × n_heads × d_head × 2 × bytes
```

其中：

- `batch_size`：Batch 大小。
- `n_tokens`：历史 Token 数量。
- `n_heads`：注意力头数量。
- `d_head`：每个注意力头的维度。
- `bytes`：每个元素占用的字节数。
- `2`：需要同时保存 Key 和 Value。

可以看到，传统 MHA 的 KV Cache 大小与 `n_tokens` 成正比。

因此，上下文越长，需要保存的 Key 和 Value 就越多。

### 6.2 DeltaNet 的状态缓存

对于前面实现的简化版 DeltaNet：

```text
KV_cache_DeltaNet = batch_size × n_heads × d_head × d_head × bytes
```

这里的 `KV_cache_DeltaNet` 实际上指递归状态缓存，而不是传统意义上的 Key/Value 缓存。

与传统 MHA 不同，这个公式不包含 `n_tokens`。

因此，DeltaNet 的状态缓存大小不随上下文长度增长。

这是因为它只需要保存状态矩阵 `S`，而不是保存所有历史 Key 和 Value。

对应代码：

```python
S = x.new_zeros(
    b,
    self.num_heads,
    self.head_dim,
    self.head_dim
)
```

这里出现了：

```text
d_head × d_head
```

因为状态 `S` 是一个矩阵，而不是向量。

不过，在实际模型中，每个注意力头的维度通常相对较小。

例如，在 Qwen3-Next 中，注意力头维度为 128。

### 6.3 完整版本的缓存

需要注意，前面给出的缓存公式针对的是简化版 DeltaNet。

完整版本还包含卷积混合等操作，因此实际缓存结构会更加复杂。

例如，卷积状态的缓存大小还与卷积核大小等参数有关。

不过，上述公式已经能够说明 DeltaNet 与传统 MHA 在缓存增长趋势上的主要区别。

## 7. 不同上下文长度下的显存对比

可以使用以下命令生成 Gated DeltaNet 与传统 Attention 的显存估算图：

```bash
uv run plot_memory_estimates_gated_deltanet.py \
  --emb_dim 2048 \
  --n_heads 16 \
  --n_layers 48 \
  --dtype "bf16"
```

这里：

```text
emb_dim = 2048
n_heads = 16
```

因此：

```text
head_dim = emb_dim / n_heads
         = 2048 / 16
         = 128
```

对应的显存对比图如下：

![Gated DeltaNet 显存增长趋势](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/plot.webp)

从图中可以看到：

- 传统 MHA 的 KV Cache 随上下文长度增加而增长。
- DeltaNet