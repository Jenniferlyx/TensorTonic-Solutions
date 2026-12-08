import torch

def cached_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple:
    """
    Returns (outputs, key_cache, value_cache), float32 tensors in sequence order.
    """
    batch_size, seq_len, d_k = query.shape
    outputs = []
    key_cache, value_cache = None, None
    for t in range(seq_len):
        new_k = key[:, t:t+1, :]
        new_v = value[:, t:t+1, :]
        if key_cache is None:
            key_cache = new_k
            value_cache = new_v
        else:
            key_cache = torch.cat([key_cache, new_k], dim=1)
            value_cache = torch.cat([value_cache, new_v], dim=1)

        q_t = query[:, t:t+1, :]
        scores = q_t @ key_cache.transpose(-2, -1) * d_k ** -0.5
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, value_cache)
        outputs.append(out)
    outputs = torch.cat(outputs, dim=1)
    return outputs, key_cache, value_cache
