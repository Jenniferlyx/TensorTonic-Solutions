import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    q.shape  # (batch_size, num_query_heads, seq_len, head_dim)
    k.shape  # (batch_size, num_kv_heads,    seq_len, head_dim)
    v.shape  # (batch_size, num_kv_heads,    seq_len, head_dim)
    """
    batch_size, num_query_head, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_query_head // num_kv_heads
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool).tril()

    output = torch.empty_like(q)
    for query_head in range(num_query_head):
        kv_head = query_head // group_size
        
        q_head = q[:, query_head] # (batch_size, seq_len, head_dim)
        k_head = k[:, kv_head]
        v_head = v[:, kv_head]
        scores = (q_head @ k_head.transpose(1, 2)) * head_dim ** -0.5
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        output[:, query_head] = (weights @ v_head)
    return output
