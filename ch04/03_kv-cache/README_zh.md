# 附加材料：KV Cache（键值缓存）

**本文件夹实现了在 GPT 模型中添加 KV 缓存的功能。**

---

## 概述

简而言之，KV 缓存会存储中间计算得到的键（K）和值（V），以便在推理过程中复用，从而在生成响应时带来显著的加速效果。其缺点是：增加了代码的复杂度、提高了内存占用，并且无法在训练期间使用。不过，在部署 LLM 时，推理速度的提升通常足以弥补代码复杂度和内存方面的代价。

---

## 工作原理

想象一下 LLM 正在生成一些文本。具体来说，假设给 LLM 的提示词是："Time flies"（时光飞逝）。

下图展示了底层注意力分数计算的片段（改编自第 3 章的图示），其中键向量和值向量被高亮显示：

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-1.png?3" width=800>

现在，正如我们在第 2 章和第 4 章中学到的，LLM 每次生成一个词（或 token）。假设 LLM 生成了单词 "fast"，那么下一轮的提示词就变成了 "Time flies fast"。下图展示了这一过程：

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-2.png?3" width=800>

正如我们通过对比前两张图所看到的，前两个 token 的键向量和值向量完全相同，在每一轮下一个 token 的文本生成中重新计算它们是浪费的。

因此，KV 缓存的核心思想就是实现一种缓存机制，存储之前生成的键向量和值向量以供复用，从而帮助我们避免不必要的重复计算。

---

## KV 缓存实现

实现 KV 缓存的方法有很多，核心思想是：在每一个生成步骤中，我们只为新生成的 token 计算键张量和值张量。

我选择了一种简单、强调代码可读性的实现方式。我认为最容易的方式就是直接浏览代码改动，看看它是如何实现的。

本文件夹中有两个文件：

1. [`gpt_ch04.py`](gpt_ch04.py)：取自第 3 章和第 4 章的自包含代码，实现了 LLM 并运行简单的文本生成函数
2. [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py)：与上面相同，但做了必要的修改以实现 KV 缓存

你可以选择：

a. 打开 [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py) 文件，查找标记新改动的 `# NEW` 部分：

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/new-sections.png?3" width=800>

b. 使用你喜欢的文件对比工具查看两个代码文件的差异：

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/file-diff.png?3" width=800>

下面简要总结实现细节，做一个简短的走查。

---

### 1. 注册缓存缓冲区

在 `MultiHeadAttention` 构造函数中，我们添加两个缓冲区 `cache_k` 和 `cache_v`，用于保存跨步骤拼接起来的键和值：

```python
self.register_buffer("cache_k", None)
self.register_buffer("cache_v", None)
```

> **注释**：`register_buffer` 是 PyTorch 的机制，用于注册不属于模型参数、但需要随模型一起移动（例如 `.to(device)`）的张量。这里初始化为 `None`，表示缓存尚未初始化。

---

### 2. 带 `use_cache` 标志的前向传播

接下来，我们扩展 `MultiHeadAttention` 类的 `forward` 方法，使其接受 `use_cache` 参数。在将新的 token 块投影为 `keys_new`、`values_new` 和 `queries` 之后，我们要么初始化 KV 缓存，要么将其追加到缓存中：

```python
def forward(self, x, use_cache=False):
    b, num_tokens, d_in = x.shape

    keys_new = self.W_key(x)  # 形状：(b, num_tokens, d_out)
    values_new = self.W_value(x)
    queries = self.W_query(x)
    #...

    if use_cache:
        if self.cache_k is None:
            self.cache_k, self.cache_v = keys_new, values_new
        else:
            self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
            self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
        keys, values = self.cache_k, self.cache_v
    else:
        keys, values = keys_new, values_new
        
    # ...
    
    num_tokens_Q = queries.shape[-2]
    num_tokens_K = keys.shape[-2]
    if use_cache:
        mask_bool = self.mask.bool()[
            self.ptr_current_pos:self.ptr_current_pos + num_tokens_Q, :num_tokens_K
        ]
        self.ptr_current_pos += num_tokens_Q
    else:
        mask_bool = self.mask.bool()[:num_tokens_Q, :num_tokens_K]
```

> **注释**：这里的关键点是因果掩码（causal mask）的切片。使用缓存时，查询（Q）只对应新 token，而键（K）对应全部历史 token，因此需要从 `ptr_current_pos` 开始截取掩码的相应行，并只取前 `num_tokens_K` 列。`ptr_current_pos` 记录当前已处理的 token 位置。

---

### 3. 清空缓存

在生成文本时，对于相互独立的序列（例如两次文本生成调用之间），我们必须重置两个缓冲区，因此我们在 `MultiHeadAttention` 类中添加了一个缓存重置方法：

```python
def reset_cache(self):
    self.cache_k, self.cache_v = None, None
    self.ptr_current_pos = 0
```

---

### 4. 在完整模型中传播 `use_cache`

在完成对 `MultiHeadAttention` 类的修改后，我们现在修改 `GPTModel` 类。首先，在构造函数中添加 token 索引的位置追踪：

```python
self.current_pos = 0
```

然后，我们将原来的一行式块调用替换为显式循环，将 `use_cache` 传递给每个 transformer 块：

```python
def forward(self, in_idx, use_cache=False):
    # ...
 
    if use_cache:
        pos_ids = torch.arange(
            self.current_pos, self.current_pos + seq_len,            
            device=in_idx.device, dtype=torch.long
        )
        self.current_pos += seq_len
    else:
        pos_ids = torch.arange(
            0, seq_len, device=in_idx.device, dtype=torch.long
        )
    
    pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
    x = tok_embeds + pos_embeds
    # ...
    for blk in self.trf_blocks:
        x = blk(x, use_cache=use_cache)
```

> **注释**：位置嵌入（positional embedding）在缓存模式下也必须从 `current_pos` 开始，而不是每次从 0 开始。否则新 token 会错误地获得起始位置的位置嵌入。

上述改动还需要对 `TransformerBlock` 类做一个小修改，使其接受 `use_cache` 参数：

```python
    def forward(self, x, use_cache=False):
        # ...
        self.att(x, use_cache=use_cache)
```

最后，我们在 `GPTModel` 中添加一个模型级别的重置方法，方便一次性清除所有块的缓存：

```python
def reset_kv_cache(self):
    for blk in self.trf_blocks:
        blk.att.reset_cache()
    self.current_pos = 0
```

---

### 5. 在生成中使用缓存

在完成对 `GPTModel`、`TransformerBlock` 和 `MultiHeadAttention` 的修改后，下面是在一个简单的文本生成函数中使用 KV 缓存的方式：

```python
def generate_text_simple_cached(model, idx, max_new_tokens, 
                                context_size=None, use_cache=True):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    with torch.no_grad():
        if use_cache:
            # 用完整提示词初始化缓存
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for _ in range(max_new_tokens):
                # a) 选择对数概率最高的 token（贪心采样）
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                # b) 将其追加到当前序列中
                idx = torch.cat([idx, next_idx], dim=1)
                # c) 只把新 token 喂给模型
                logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx
```

注意，在 c) 中我们只把新 token 喂给模型，即 `logits = model(next_idx, use_cache=True)`。不使用缓存时，我们把整个输入喂给模型，即 `logits = model(idx[:, -ctx_len:], use_cache=False)`，因为它没有已存储的键和值可供复用。

> **注释**：缓存模式下，第一个前向传播处理完整提示词并填充缓存；此后每一步只处理一个 token，注意力计算会同时使用新 token 的 Q 和缓存中全部历史 K/V。

---

## 简单的性能对比

在概念层面介绍完 KV 缓存之后，最大的问题是它在实践中到底表现如何。为了试用这个实现，我们可以将上述两个代码文件作为 Python 脚本运行，它们会运行一个小型的 124M 参数 LLM，生成 200 个新 token（以 4 个 token 的提示词 "Hello, I am" 开头）：

```bash
pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt

python gpt_ch04.py

python gpt_with_kv_cache.py
```

在一台搭载 M4 芯片的 Mac Mini（CPU）上，结果如下：

|                        | Tokens/sec（token/秒） |
| ---------------------- | ---------- |
| `gpt_ch04.py`          | 27         |
| `gpt_with_kv_cache.py` | 144        |

所以，正如我们所见，即使对于一个小型 124M 参数模型和仅 200 token 的序列长度，我们也已经获得了约 5 倍的加速。（注意：此实现侧重于代码可读性，并未针对 CUDA 或 MPS 运行时速度进行优化；若要优化，需要预分配张量，而不是反复重建和拼接。）

**注意**：两种情况下模型生成的文本都是"乱码"，即看起来像这样的文本：

> 输出文本：Hello, I am Featureiman Byeswickattribute argue logger Normandy Compton analogous bore ITVEGIN ministriesysics Kle functional recountrictionchangingVirgin embarrassedgl ...

这是因为我们还没有训练模型。下一章会训练模型，你可以在训练好的模型上使用 KV 缓存（不过，KV 缓存只应在推理时使用）来生成连贯的文本。这里我们使用未训练的模型是为了让代码保持简单。

更重要的是，`gpt_ch04.py` 和 `gpt_with_kv_cache.py` 两个实现产生的文本完全相同。这说明 KV 缓存实现正确——索引很容易出错，从而导致结果不一致。

---

## KV 缓存的优点和缺点

随着序列长度的增加，KV 缓存的优点和缺点会以如下方式变得更加明显：

- [优点] **计算效率提高**：不使用缓存时，第 *t* 步的注意力必须将新的查询与 *t* 个之前的键进行比较，因此累积工作量按二次方增长，O(n²)。使用缓存后，每个键和值只计算一次然后复用，将总的每步复杂度降低到线性，O(n)。

- [缺点] **内存使用线性增长**：每个新 token 都会追加到 KV 缓存中。对于长序列和更大的 LLM，累积的 KV 缓存会变得更大，可能消耗大量甚至难以承受的（GPU）内存。作为一种变通方法，我们可以截断 KV 缓存，但这会增加更多复杂度（不过，在部署 LLM 时，这很可能仍然是值得的）。

---

## 优化 KV 缓存实现

虽然上面概念性的 KV 缓存实现有助于清晰理解，主要面向代码可读性和教育目的，但在真实场景中部署它（尤其是面对更大的模型和更长的序列长度）需要更细致的优化。

### 扩展缓存时的常见陷阱

- **内存碎片化和重复分配**：如前面所示，通过 `torch.cat` 不断拼接张量，会因频繁的内存分配和重新分配而导致性能瓶颈。

- **内存使用线性增长**：如果没有适当的处理，KV 缓存大小对于非常长的序列会变得不切实际。

#### 技巧 1：预分配内存

与其反复拼接张量，我们可以根据预期的最大序列长度预先分配一个足够大的张量。这能确保内存使用一致并减少开销。伪代码如下：

```python
# 键和值的预分配示例
max_seq_len = 1024  # 预期最大序列长度
cache_k = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
cache_v = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
```

在推理期间，我们只需写入这些预分配张量的切片即可。

> **注释**：预分配避免了 `torch.cat` 每次创建新张量并复制全部历史数据的开销，是生产级实现（如 Hugging Face `transformers`、vLLM）的标准做法。

#### 技巧 2：通过滑动窗口截断缓存

为避免耗尽 GPU 内存，我们可以实现带动态截断的滑动窗口方法。通过滑动窗口，我们只保留缓存中最近的 `window_size` 个 token：

```python
# 滑动窗口缓存实现
window_size = 512
cache_k = cache_k[:, :, -window_size:, :]
cache_v = cache_v[:, :, -window_size:, :]
```

#### 实践中的优化

你可以在 [`gpt_with_kv_cache_optimized.py`](gpt_with_kv_cache_optimized.py) 文件中找到这些优化。

在一台搭载 M4 芯片的 Mac Mini（CPU）上，生成 200 个 token 且窗口大小等于上下文长度（以保证结果相同）时，代码运行时间对比如下：

|                                  | Tokens/sec |
| -------------------------------- | ---------- |
| `gpt_ch04.py`                    | 27         |
| `gpt_with_kv_cache.py`           | 144        |
| `gpt_with_kv_cache_optimized.py` | 166        |

遗憾的是，在 CUDA 设备上速度优势会消失，因为这是一个很小的模型，对于这么小的模型，设备传输和通信的开销超过了 KV 缓存带来的收益。

> **注释**：这提示我们，KV 缓存的收益与模型规模、序列长度强相关。模型越大、序列越长，缓存带来的加速越显著；在极小模型或极短序列下，额外的内存管理开销可能抵消收益。

---

## 附加资源

1. [从零实现 Qwen3 的 KV 缓存基准测试](../../ch05/11_qwen3#pro-tip-2-speed-up-inference-with-compilation)
2. [从零实现 Llama 3 的 KV 缓存基准测试](../../ch05/07_gpt_to_llama/README.md#pro-tip-3-speed-up-inference-with-compilation)
3. [从零理解并编写 LLM 中的 KV 缓存](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) —— 本文 README 的更详细版本

---

## 核心要点总结

| 方面 | 说明 |
|------|------|
| **本质** | 缓存历史 token 的 K、V 张量，避免每步重复计算 |
| **加速原理** | 每步注意力从 O(n²) 累计降为 O(n)，只计算新 token 的 Q/K/V |
| **主要代价** | 显存随序列长度线性增长；代码复杂度上升；不能用于训练 |
| **关键实现点** | 缓存缓冲区注册、`use_cache` 标志传递、因果掩码按位置切片、位置嵌入偏移、序列间重置缓存 |
| **优化方向** | 预分配张量（避免 `torch.cat`）、滑动窗口截断 |
| **正确性验证** | 缓存与非缓存实现输出必须完全一致 |