# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# This file collects all the relevant code that we covered thus far
# throughout Chapters 3-4, adapted to use DeepSeek Sparse Attention (DSA).
# This file can be run as a standalone script.

# DSA is introduced in DeepSeek-V3.2:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2
# Technical report:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf

import argparse
import time
import tiktoken
import torch
import torch.nn as nn


#####################################
# DeepSeek Sparse Attention (DSA)
#####################################
# DSA combines two components:
#   1. A Lightning Indexer that scores all past tokens for each query
#      using a lightweight gated sum of ReLU(q · k) dot products.
#   2. A Token Selector that picks the top-K highest-scoring past tokens
#      and masks out the rest.
#
# This teaching implementation applies a dense mask to standard attention.
# It reproduces the DSA selection logic but does not include a fused sparse
# attention kernel that would reduce attention compute from O(L^2) to O(L*k).
#
# Reference implementation inspired by:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py


class LightningIndexer(nn.Module):
    """
    DSA 闪电索引器：计算每个 Query 对所有候选 Token 的重要性评分，选择 Top-K。

    评分公式：
        I[t,s] = Σ_j (w[t,j] / √H_I) * ReLU(q[t,j] · k[s] / √D_I)

    特点：
        1. 多个 Index Query Head，共享一组 Index Key。
        2. 每个 Query 学习不同的 Head 权重。
        3. 使用 ReLU 而非 Softmax 处理各 Head 的点积分数。
        4. 根据聚合分数选择 Top-K Token，不直接计算 Attention 输出。
    """

    def __init__(self, d_model: int, index_n_heads: int, index_head_dim: int):
        super().__init__()
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim

        # Query 投影：(D_model) -> (H_I * D_I)，每个 Token 生成 H_I 个 Query
        self.W_q_index = nn.Linear(d_model, index_n_heads * index_head_dim, bias=False)
        # Key 投影：(D_model) -> (D_I)，所有 Index Head 共享 Key
        self.W_k_index = nn.Linear(d_model, index_head_dim, bias=False)
        # Head 权重：(D_model) -> (H_I)，为每个 Query 生成 H_I 个门控权重
        self.W_weights = nn.Linear(d_model, index_n_heads, bias=False)

        self.scale = index_head_dim ** -0.5  # 1 / √D_I

    def forward(
        self,
        x: torch.Tensor,          # (B, T, D_model)：当前 Query Token
        x_ctx: torch.Tensor,      # (B, S, D_model)：所有候选 Token
        topk: int,
        causal_mask: torch.Tensor | None = None,  # (T, S)：未来位置为 -inf
    ) -> torch.Tensor:
        b, T, _ = x.shape
        _, S, _ = x_ctx.shape

        # 1. 生成 Index Query 和共享 Index Key
        q = self.W_q_index(x).view(b, T, self.index_n_heads, self.index_head_dim)
        # q: (B, T, H_I, D_I)，每个 Query 对应 H_I 个索引头

        k = self.W_k_index(x_ctx)
        # k: (B, S, D_I)，所有索引头共享同一组 Key

        # 2. 计算各 Index Head 的 Query-Key 相似度
        raw = torch.einsum("bthd,bsd->bths", q, k) * self.scale
        # (B,T,H_I,D_I) × (B,S,D_I) -> (B,T,H_I,S)
        # raw[b,t,j,s] = q[b,t,j] · k[b,s] / √D_I

        raw = torch.relu(raw)  # (B,T,H_I,S)，负相似度截断为 0

        # 3. 计算每个 Query 的 Head 门控权重
        w = self.W_weights(x) * (self.index_n_heads ** -0.5)
        # w: (B,T,H_I)，每个 Query 对不同 Index Head 有不同权重
        # 不使用 Softmax，权重可以为负数

        # 4. 聚合所有 Index Head 的分数
        index_scores = torch.einsum("bth,bths->bts", w, raw)
        # (B,T,H_I) × (B,T,H_I,S) -> (B,T,S)
        # index_scores[b,t,s] = Σ_j w[b,t,j] * raw[b,t,j,s]
        # 每个 Query 对全部 S 个候选 Token 得到一个重要性评分

        # 5. 因果掩码：禁止选择未来 Token
        if causal_mask is not None:
            index_scores = index_scores + causal_mask  # (B,T,S)

        # 6. Top-K：为每个 Query 选择得分最高的 K 个 Token
        k_val = min(topk, S)
        topk_indices = index_scores.topk(k_val, dim=-1).indices
        # (B,T,S) -> (B,T,K)，返回被选中 Token 的位置索引

        return topk_indices



class MultiHeadAttentionWithDSA(nn.Module):
    """
    DSA 多头因果自注意力。

    流程：
        1. 标准 Q/K/V 投影
        2. Lightning Indexer 计算 Token 重要性
        3. Token Selector 选择 Top-K
        4. 构造 Sparse Mask
        5. 仅在选中位置执行 Attention Softmax

    注意：这里仍计算完整 Attention 矩阵，是 DSA 的教学实现，
    没有使用真正的稀疏 Attention Kernel。
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
        index_n_heads: int = 4,
        index_head_dim: int = 64,
        topk: int = 64,
    ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.topk = topk

        # 标准 Attention 的 Q/K/V 投影
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # DSA 独立索引器：负责预测应该关注哪些 Token
        self.indexer = LightningIndexer(d_in, index_n_heads, index_head_dim)

        # KV Cache：缓存历史 Key、Value 和 Indexer 输入
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.register_buffer("cache_x", None, persistent=False)
        self.ptr_current_pos = 0

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None
        self.cache_x = None
        self.ptr_current_pos = 0

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # x: (B,T,D_in)
        b, num_tokens, d_in = x.shape

        # 1. 标准 Q/K/V 投影
        queries = self.W_query(x)  # (B,T,D_out)
        keys_new = self.W_key(x)   # (B,T,D_out)
        values_new = self.W_value(x)  # (B,T,D_out)

        # 拆分 Attention Head：(B,T,D_out) -> (B,T,H,D)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim)

        # 2. KV Cache：拼接历史 Token
        if use_cache:
            if self.cache_k is None:
                keys, values, x_ctx = keys_new, values_new, x
            else:
                keys = torch.cat([self.cache_k, keys_new], dim=1)
                values = torch.cat([self.cache_v, values_new], dim=1)
                x_ctx = torch.cat([self.cache_x, x], dim=1)

            self.cache_k = keys
            self.cache_v = values
            self.cache_x = x_ctx
            q_start = self.ptr_current_pos
            k_start = 0
            self.ptr_current_pos += num_tokens
        else:
            keys, values, x_ctx = keys_new, values_new, x
            q_start = 0
            k_start = 0

        # keys/values: (B,S,H,D)，x_ctx: (B,S,D_in)
        # S=T（无 Cache）；S>=T（使用 Cache）

        # 3. 调整维度以执行多头 Attention
        queries_t = queries.transpose(1, 2)  # (B,H,T,D)
        keys_t = keys.transpose(1, 2)        # (B,H,S,D)
        values_t = values.transpose(1, 2)    # (B,H,S,D)

        # 4. 计算标准 Attention Scores（尚未缩放）
        attn_scores = queries_t @ keys_t.transpose(2, 3)
        # (B,H,T,D) @ (B,H,D,S) -> (B,H,T,S)

        num_tokens_Q = queries_t.shape[-2]  # T
        num_tokens_K = keys_t.shape[-2]     # S
        device = x.device

        # 5. 构造 Causal Mask：禁止 Query 访问未来 Token
        q_positions = torch.arange(q_start, q_start + num_tokens_Q, device=device)
        k_positions = torch.arange(k_start, k_start + num_tokens_K, device=device)

        causal_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)
        # (T,1) 与 (1,S) 广播 -> (T,S)，未来位置为 True

        causal_float = torch.zeros(
            num_tokens_Q, num_tokens_K, device=device, dtype=attn_scores.dtype
        )
        causal_float.masked_fill_(causal_bool, float("-inf"))
        # (T,S)：合法位置为 0，未来位置为 -inf

        # ==========================================================
        # DSA Step 1：Lightning Indexer 预测重要 Token
        # ==========================================================
        topk_indices = self.indexer(
            x, x_ctx, self.topk, causal_mask=causal_float
        )
        # x: (B,T,D_in)，x_ctx: (B,S,D_in)
        # Indexer 内部：
        #   Index Query: (B,T,H_I,D_I)
        #   Index Key:   (B,S,D_I)
        #   Head Scores: (B,T,H_I,S)
        #   Index Scores:(B,T,S)
        #   Top-K:       (B,T,K)
        # 输出每个 Query 最重要的 K 个 Token 索引

        # ==========================================================
        # DSA Step 2：Token Selector 构造稀疏 Mask
        # ==========================================================
        sparse_mask = torch.full(
            (b, num_tokens_Q, num_tokens_K),
            float("-inf"),
            device=device,
            dtype=attn_scores.dtype
        )
        # sparse_mask: (B,T,S)，默认屏蔽所有 Token

        sparse_mask.scatter_(-1, topk_indices, 0.0)
        # (B,T,S)：Top-K 对应位置设为 0，其余位置保持 -inf
        # 例如 Top-K=[1,3]：
        # [-inf, 0, -inf, 0, -inf]
        # 只有被选中的 Token 可以参与 Attention

        # ==========================================================
        # DSA Step 3：合并因果 Mask 和稀疏 Mask
        # ==========================================================
        combined_mask = causal_float.unsqueeze(0) + sparse_mask
        # (1,T,S) + (B,T,S) -> (B,T,S)
        # 同时满足：不能访问未来 Token + 只能访问 Top-K Token

        attn_scores = attn_scores + combined_mask.unsqueeze(1)
        # (B,H,T,S) + (B,1,T,S) -> (B,H,T,S)
        # 所有标准 Attention Head 共享同一套 Top-K 选择结果

        # ==========================================================
        # DSA Step 4：仅在选中的 Token 上计算 Attention 权重
        # ==========================================================
        attn_weights = torch.softmax(
            attn_scores / self.head_dim ** 0.5, dim=-1
        )
        # (B,H,T,S)
        # 未选中位置：-inf -> Softmax 权重为 0
        # 选中位置：正常参与 Softmax，权重归一化

        attn_weights = self.dropout(attn_weights)

        # 6. Attention 加权 Value
        context_vec = attn_weights @ values_t
        # (B,H,T,S) @ (B,H,S,D) -> (B,H,T,D)

        context_vec = context_vec.transpose(1, 2).contiguous()
        # (B,H,T,D) -> (B,T,H,D)

        context_vec = context_vec.view(b, num_tokens, self.d_out)
        # (B,T,H,D) -> (B,T,D_out)

        context_vec = self.out_proj(context_vec)
        # (B,T,D_out) -> (B,T,D_out)

        return context_vec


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
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttentionWithDSA(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
            index_n_heads=cfg["index_n_heads"],
            index_head_dim=cfg["index_head_dim"],
            topk=cfg["topk"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)

        ####################################################
        # KV cache-related
        x = self.att(x, use_cache=use_cache)
        ####################################################

        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        ####################################################
        # KV cache-related
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.current_pos = 0
        ####################################################

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        ####################################################
        # KV cache-related
        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device, dtype=torch.long)
            self.current_pos += seq_len
        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device, dtype=torch.long)
        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        ####################################################

        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)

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

    with torch.no_grad():
        if use_cache:
            # Each generated token is fed back into the model to predict the next one,
            # except the last token, where generation stops. This means only
            # max_new_tokens - 1 generated tokens need space in the KV cache.
            prompt_len = min(idx.shape[1], ctx_len)
            assert prompt_len + max(0, max_new_tokens - 1) <= ctx_len, (
                "Prompt tokens plus cached generated tokens exceed context length; "
                "the KV cache path cannot slide the window."
            )
            # Init cache with full prompt
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for step in range(max_new_tokens):
                # a) pick the token with the highest log-probability (greedy sampling)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                # b) append it to the running sequence
                idx = torch.cat([idx, next_idx], dim=1)
                # c) feed model only the new token
                if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
                    logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run GPT with DeepSeek Sparse Attention (DSA)."
    )
    parser.add_argument("--emb_dim", type=int, default=768, help="Model embedding dimension.")
    parser.add_argument("--n_heads", type=int, default=12, help="Number of attention heads.")
    parser.add_argument("--n_layers", type=int, default=12, help="Number of transformer blocks.")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate.")
    parser.add_argument("--index_n_heads", type=int, default=4,
                        help="Number of lightweight indexer heads (H_I in the DSA paper).")
    parser.add_argument("--index_head_dim", type=int, default=64,
                        help="Dimension of each indexer head.")
    parser.add_argument("--topk", type=int, default=64,
                        help="Number of tokens each query attends to (k). "
                             "For short sequences this is capped at sequence length.")

    args = parser.parse_args()

    start_context = "Hello, I am"
    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(start_context)

    GPT_CONFIG_124M = {
        "vocab_size": 50257,        # Vocabulary size
        "context_length": args.max_new_tokens + len(encoded),
        "emb_dim": args.emb_dim,    # Embedding dimension
        "n_heads": args.n_heads,    # Number of attention heads
        "n_layers": args.n_layers,  # Number of layers
        "drop_rate": 0.0,           # Dropout rate
        "qkv_bias": False,          # Query-Key-Value bias
        "index_n_heads": args.index_n_heads,
        "index_head_dim": args.index_head_dim,
        "topk": args.topk,
    }

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device, dtype=torch.bfloat16)
    model.eval()  # disable dropout

    encoded_tensor = torch.tensor(encoded, device=device).unsqueeze(0)
    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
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
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", token_ids)
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)

    print(f"\nTime: {total_time:.2f} sec")
    new_tokens = token_ids.shape[1] - encoded_tensor.shape[1]
    print(f"{int(new_tokens/total_time)} tokens/sec")
    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")


if __name__ == "__main__":
    main()
