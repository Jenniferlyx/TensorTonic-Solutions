import torch

def multi_query_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_query_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns an attention tensor with the same shape as hidden_states.
    """
    B, S, D = hidden_states.shape
    head_dim = D // num_query_heads

    q = hidden_states @ w_q # (B, S, D)
    k = hidden_states @ w_k # (B, S, head_dim)
    v = hidden_states @ w_v # (B, S, head_dim)

    q = q.reshape(B, S, num_query_heads, head_dim).transpose(1, 2) # (B, H, S, head_dim)
    k = k.unsqueeze(1) # (B, 1, S, head_dim)
    v = v.unsqueeze(1) # (B, 1, S, head_dim)

    scores = (q @ k.transpose(-2, -1)) * head_dim ** -0.5 # (B, H, S, S)
    if causal:
        mask = torch.ones(
            S, S, dtype=torch.bool
        ).triu(diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    # 前两个维度进行 broadcasting：(B, H) 和 (B, 1) → (B, H)
    # 后两个维度进行矩阵乘法：(S, S) @ (S, Dh) → (S, Dh)
    output = weights @ v
    output = output.transpose(1, 2).reshape(B, S, D)
    return output @ w_o

