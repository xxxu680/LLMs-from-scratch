# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# This file collects all the relevant code that we covered thus far
# throughout Chapters 3-4.
# This file can be run as a standalone script.

import argparse
import time
import tiktoken
import torch
import torch.nn as nn

MOE_FF_TIME_MS = []
MOE_FF_MEM_BYTES = []


#####################################
# Chapter 3
#####################################
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)

        ####################################################
        # KV cache-related code
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def forward(self, x, use_cache=False):
        b, num_tokens, d_in = x.shape

        keys_new = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        values_new = self.W_value(x)
        queries = self.W_query(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        # KV cache-related
        if use_cache:
            if self.cache_k is None:
                self.cache_k, self.cache_v = keys_new, values_new
            else:
                self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
                self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
            keys, values = self.cache_k, self.cache_v
        else:
            keys, values = keys_new, values_new
        ####################################################

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        ####################################################
        # causal mask
        num_tokens_Q = queries.shape[-2]
        num_tokens_K = keys.shape[-2]
        device = queries.device
        if use_cache:
            q_positions = torch.arange(
                self.ptr_current_pos,
                self.ptr_current_pos + num_tokens_Q,
                device=device,
                dtype=torch.long,
            )
            self.ptr_current_pos += num_tokens_Q
        else:
            q_positions = torch.arange(num_tokens_Q, device=device, dtype=torch.long)
            self.ptr_current_pos = 0
        k_positions = torch.arange(num_tokens_K, device=device, dtype=torch.long)
        mask_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0


#####################################
# Chapter 4
#####################################
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], cfg["hidden_dim"]),
            GELU(),
            nn.Linear(cfg["hidden_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class MoEFeedForward(nn.Module):
    """
    MoE（Mixture of Experts）前馈神经网络。
    核心思想：
    1. 使用 Gate（门控网络）为每个 Token 选择 Top-K 个专家。
    2. 每个专家独立处理分配给自己的 Token。
    3. 根据 Gate 计算的权重，对多个专家的输出进行加权求和。
    输入形状：
        (batch_size, seq_len, emb_dim)
    输出形状：
        (batch_size, seq_len, emb_dim)
    """

    def __init__(self, cfg):
        super().__init__()
        # 每个 Token 需要激活的专家数量（Top-K）
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        # MoE 中专家的总数量
        self.num_experts = cfg["num_experts"]
        # Token 的嵌入维度
        self.emb_dim = cfg["emb_dim"]
        # ==================== 门控网络 ====================
        # Gate：计算每个 Token 对所有专家的打分
        # 输入：
        #   (batch, seq_len, emb_dim)
        # 输出：
        #   (batch, seq_len, num_experts)
        # 每个 Token 都会得到 num_experts 个专家分数
        self.gate = nn.Linear(
            cfg["emb_dim"],
            cfg["num_experts"],
            bias=False
        )
        # ==================== 专家网络 ====================
        # 每个专家使用 SwiGLU 结构：
        # hidden = SiLU(fc1(x)) * fc2(x)
        # output = fc3(hidden)
        # fc1：将输入从 emb_dim 映射到 hidden_dim
        # 用于 SwiGLU 的激活分支
        self.fc1 = nn.ModuleList(
            [
                nn.Linear(
                    cfg["emb_dim"],
                    cfg["hidden_dim"],
                    bias=False
                )
                for _ in range(self.num_experts)
            ]
        )
        # fc2：将输入从 emb_dim 映射到 hidden_dim
        # 用于 SwiGLU 的门控分支
        self.fc2 = nn.ModuleList(
            [
                nn.Linear(
                    cfg["emb_dim"],
                    cfg["hidden_dim"],
                    bias=False
                )
                for _ in range(self.num_experts)
            ]
        )
        # fc3：将隐藏状态从 hidden_dim 映射回 emb_dim
        self.fc3 = nn.ModuleList(
            [
                nn.Linear(
                    cfg["hidden_dim"],
                    cfg["emb_dim"],
                    bias=False
                )
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        # ==================== 1. 计算专家分数 ====================
        # 使用 Gate 为每个 Token 计算所有专家的分数
        # scores:
        # (batch, seq_len, num_experts)
        scores = self.gate(x)
        # ==================== 2. 选择 Top-K 专家 ====================
        # 对每个 Token，选择分数最高的 K 个专家
        # topk_scores:
        # (batch, seq_len, K)
        # topk_indices:
        # (batch, seq_len, K)
        # topk_indices 保存选中的专家编号
        topk_scores, topk_indices = torch.topk(
            scores,
            self.num_experts_per_tok,
            dim=-1
        )
        # 对选中的 K 个专家分数进行 Softmax
        # 使每个 Token 对应的 K 个专家权重之和为 1
        # topk_probs:
        # (batch, seq_len, K)
        topk_probs = torch.softmax(
            topk_scores,
            dim=-1
        )
        # ==================== 3. 展平 Token ====================
        # 获取 batch_size 和 seq_len
        batch, seq_len, _ = x.shape
        # 将 batch 和 seq_len 两个维度合并
        # 原始：
        # (batch, seq_len, emb_dim)
        # 展平：
        # (batch * seq_len, emb_dim)
        # 这样可以将所有 Token 统一处理
        x_flat = x.reshape(
            batch * seq_len,
            -1
        )
        # 创建输出张量，初始化为 0
        # out_flat:
        # (batch * seq_len, emb_dim)
        # 后续通过 index_add_ 累加不同专家的输出
        out_flat = torch.zeros(
            batch * seq_len,
            self.emb_dim,
            device=x.device,
            dtype=x.dtype
        )
        # 展平专家索引
        # (batch, seq_len, K)
        # ->
        # (batch * seq_len, K)
        topk_indices_flat = topk_indices.reshape(
            -1,
            self.num_experts_per_tok
        )
        # 展平专家权重
        # (batch, seq_len, K)
        # ->
        # (batch * seq_len, K)
        topk_probs_flat = topk_probs.reshape(
            -1,
            self.num_experts_per_tok
        )
        # ==================== 4. 找到被激活的专家 ====================
        # 获取当前 Batch 中实际被选中的专家编号
        # 例如：
        # topk_indices_flat =
        # [
        #     [1, 3],
        #     [0, 1],
        #     [3, 2]
        # ]
        # unique_experts = [0, 1, 2, 3]
        # 没有被选中的专家不参与计算

        # 找出当前 Batch 中所有 Token 选择过的专家编号，去除重复值，并按升序排列。
        unique_experts = torch.unique(
            topk_indices_flat
        )
        # ==================== 5. 按专家处理 Token ====================
        # 遍历当前 Batch 中所有被激活的专家
        for expert_id_tensor in unique_experts:
            # 将 Tensor 类型的专家编号转换成 Python int
            expert_id = int(expert_id_tensor.item())
            # 找出哪些 Token 选择了当前专家
            # mask:
            # (batch * seq_len, K)
            # True 表示对应位置选择了当前专家
            mask = topk_indices_flat == expert_id  # 逐元素判断是否有等于expert_id的
            # 如果没有 Token 选择该专家，则跳过
            if not mask.any():
                continue
            # 判断每个 Token 是否选择了当前专家
            # mask.any(dim=-1):
            # (batch * seq_len,)
            # 只要某个 Token 的 K 个专家中包含当前专家，
            # 对应位置就是 True

            # 判断每个 Token 是否选择了当前专家。只要该 Token 的 Top-K 专家中有一个匹配，就返回 True。
            token_mask = mask.any(dim=-1)
            # 获取选择当前专家的 Token 索引
            # selected_idx:
            # (num_selected_tokens,)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)  # 非0——一次性选择出所有选择了此专家的所有token
            # 如果没有 Token，则跳过
            if selected_idx.numel() == 0:
                continue
            # ==================== 6. 提取专家输入 ====================
            # 根据 Token 索引，从 x_flat 中提取输入
            # expert_input:
            # (num_selected_tokens, emb_dim)
            expert_input = x_flat.index_select(0, selected_idx)
            # ==================== 7. SwiGLU 前馈计算 ====================
            # 当前专家的第一个线性变换
            # (num_selected_tokens, emb_dim)
            # ->
            # (num_selected_tokens, hidden_dim)
            # fc1总共有num expert个线形层，所以可以用索引选择对应的专家层
            gate_output = self.fc1[expert_id](expert_input)
            # 对第一个分支使用 SiLU 激活函数
            gate_output = torch.nn.functional.silu(
                gate_output
            )
            # 当前专家的第二个线性变换
            # (num_selected_tokens, emb_dim)
            # ->
            # (num_selected_tokens, hidden_dim)
            up_output = self.fc2[expert_id](expert_input)
            # SwiGLU：两个分支逐元素相乘
            # hidden:
            # (num_selected_tokens, hidden_dim)
            hidden = gate_output * up_output
            # 通过第三个线性层映射回 emb_dim
            # expert_out:
            # (num_selected_tokens, emb_dim)
            expert_out = self.fc3[expert_id](hidden)
            # ==================== 8. 获取当前专家权重 ====================
            # 取出当前专家对应 Token 的 Top-K 匹配情况
            # mask_selected:
            # (num_selected_tokens, K)
            mask_selected = mask[selected_idx]
            # 找到当前专家在 Top-K 中的位置
            # 例如：
            # mask_selected =
            # [
            #     [False, True],
            #     [True, False]
            # ]
            # slot_indices =
            # [
            #     [1],
            #     [0]
            # ]
            # slot_indices:
            # (num_selected_tokens, 1)
            slot_indices = mask_selected.int().argmax(
                dim=-1,
                keepdim=True
            )
            # 从 Top-K 权重中提取当前专家对应的权重
            # selected_probs:
            # (num_selected_tokens,)
            selected_probs = torch.gather(
                topk_probs_flat.index_select(
                    0,
                    selected_idx
                ),
                dim=-1,
                index=slot_indices
            ).squeeze(-1)
            # ==================== 9. 加权累加专家输出 ====================
            # 将当前专家输出乘以对应的路由权重
            # selected_probs.unsqueeze(-1):
            # expert_out:
            # (num_selected_tokens, emb_dim)
            # weighted_output:
            # (num_selected_tokens, emb_dim)
            weighted_output = (
                    expert_out * selected_probs.unsqueeze(-1)
            )
            # 将加权后的专家输出累加到对应 Token
            # 如果某个 Token 选择了多个专家，
            # 那么这些专家的输出会被加权求和
            out_flat.index_add_(
                0,
                selected_idx,
                weighted_output
            )
        # ==================== 10. 恢复输出形状 ====================
        # 将展平的 Token 恢复成原始 Batch 结构
        # (batch * seq_len, emb_dim)
        # ->
        # (batch, seq_len, emb_dim)
        return out_flat.reshape(
            batch,
            seq_len,
            self.emb_dim
        )


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = MoEFeedForward(cfg) if cfg["num_experts"] > 0 else FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)

        # x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        ####################################################
        #  KV cache-related
        x = self.att(x, use_cache=use_cache)
        ####################################################

        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
        start = time.perf_counter()
        x = self.ff(x)
        if use_cuda:
            torch.cuda.synchronize()
            peak_mem = torch.cuda.max_memory_allocated()
            MOE_FF_MEM_BYTES.append(peak_mem - base_mem)
        MOE_FF_TIME_MS.append((time.perf_counter() - start) * 1000.0)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # self.trf_blocks = nn.Sequential(
        #    *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        ####################################################
        #  KV cache-related
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.current_pos = 0
        ####################################################

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        # pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        ####################################################
        #  KV cache-related
        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device, dtype=torch.long)
            self.current_pos += seq_len
        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device, dtype=torch.long)
        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        ####################################################

        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)

        # x = self.trf_blocks(x)
        ####################################################
        # KV cache-related
        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)
        ####################################################

        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

    ####################################################
    # KV cache-related
    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.att.reset_cache()
        self.current_pos = 0
    ####################################################


def generate_text_simple_cached(model, idx, max_new_tokens,
                                context_size=None, use_cache=True):
    model.eval()
    model_limit = model.pos_emb.num_embeddings
    ctx_len = min(context_size or model_limit, model_limit)
    batch_size, base_len = idx.shape
    if use_cache:
        # Each generated token is fed back into the model to predict the next one,
        # except the last token, where generation stops. This means only
        # max_new_tokens - 1 generated tokens need space in the KV cache.
        prompt_len = min(base_len, ctx_len)
        assert prompt_len + max(0, max_new_tokens - 1) <= ctx_len, (
            "Prompt tokens plus cached generated tokens exceed context length; "
            "the KV cache path cannot slide the window."
        )

    total_len = base_len + max_new_tokens
    generated = torch.empty(
        batch_size, total_len, dtype=idx.dtype, device=idx.device
    )
    generated[:, :base_len] = idx
    cur_len = base_len
    use_cuda = torch.cuda.is_available()
    MOE_FF_TIME_MS.clear()
    MOE_FF_MEM_BYTES.clear()

    with torch.no_grad():
        if use_cache:
            # Init cache with full prompt
            model.reset_kv_cache()
            prompt_start = max(0, cur_len - ctx_len)
            logits = model(generated[:, prompt_start:cur_len], use_cache=True)

            if use_cuda:
                torch.cuda.synchronize()

            for step in range(max_new_tokens):
                # a) pick the token with the highest log-probability (greedy sampling)
                next_idx = logits[:, -1].argmax(dim=-1)
                # b) append it to the running sequence (in-place)
                generated[:, cur_len] = next_idx
                cur_len += 1
                # c) feed model only the new token
                if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
                    logits = model(generated[:, cur_len - 1: cur_len], use_cache=True)

                if use_cuda:
                    torch.cuda.synchronize()
        else:
            if use_cuda:
                torch.cuda.synchronize()

            for _ in range(max_new_tokens):
                start_ctx = max(0, cur_len - ctx_len)
                logits = model(generated[:, start_ctx:cur_len], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1)
                generated[:, cur_len] = next_idx
                cur_len += 1

                if use_cuda:
                    torch.cuda.synchronize()

    if MOE_FF_TIME_MS:
        avg_ffn_time = sum(MOE_FF_TIME_MS) / len(MOE_FF_TIME_MS)
        print(f"Avg MoE FF time/call: {avg_ffn_time:.3f} ms")
    if MOE_FF_MEM_BYTES:
        avg_ffn_mem = sum(MOE_FF_MEM_BYTES) / len(MOE_FF_MEM_BYTES)
        max_ffn_mem = max(MOE_FF_MEM_BYTES)

        def to_mb(bytes_val):
            return bytes_val / (1024 ** 2)

        print(f"Avg MoE FF mem delta/call: {to_mb(avg_ffn_mem):.2f} MB (max {to_mb(max_ffn_mem):.2f} MB)")

    return generated[:, :cur_len]


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--emb_dim", type=int, default=768, help="Model embedding dimension.")
    parser.add_argument("--hidden_dim", type=int, default=768 * 4, help="Intermediate FFN or MoE size.")
    parser.add_argument("--n_heads", type=int, default=12, help="Number of attention heads.")
    parser.add_argument("--n_layers", type=int, default=12, help="Number of transformer blocks.")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate.")
    parser.add_argument(
        "--no_kv_cache",
        action="store_true",
        help="Disable KV caching during generation.",
    )

    parser.add_argument(
        "--num_experts",
        type=int,
        default=0,
        help="Number of experts. If 0, use dense FFN. If >0, use MoE.",
    )
    parser.add_argument(
        "--num_experts_per_tok",
        type=int,
        default=2,
        help="Top-k experts per token when using MoE (ignored if num_experts=0).",
    )

    args = parser.parse_args()

    start_context = "Hello, I am"
    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(start_context)

    GPT_CONFIG_124M = {
        "vocab_size": 50257,  # Vocabulary size
        "context_length": args.max_new_tokens + len(encoded),
        "emb_dim": args.emb_dim,  # Embedding dimension
        "hidden_dim": args.hidden_dim,  # Intermediate size
        "n_heads": args.n_heads,  # Number of attention heads
        "n_layers": args.n_layers,  # Number of layers
        "drop_rate": 0.0,  # Dropout rate
        "qkv_bias": False,  # Query-Key-Value bias
        "num_experts": args.num_experts,
        "num_experts_per_tok": args.num_experts_per_tok if args.num_experts > 0 else 0,
    }
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device, dtype=torch.bfloat16)
    model.eval()  # disable dropout

    encoded_tensor = torch.tensor(encoded, device=device).unsqueeze(0)
    print(f"\n{50 * '='}\n{22 * ' '}IN\n{50 * '='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()

    token_ids = generate_text_simple_cached(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=args.max_new_tokens,
        use_cache=not args.no_kv_cache,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    print(f"\n\n{50 * '='}\n{22 * ' '}OUT\n{50 * '='}")
    print("\nOutput:", token_ids)
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)

    print(f"\nTime: {total_time:.2f} sec")
    new_tokens = token_ids.shape[1] - encoded_tensor.shape[1]
    print(f"{int(new_tokens / total_time)} tokens/sec")
    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")


if __name__ == "__main__":
    main()
