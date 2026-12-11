import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    batch_size, _, head_dim = query.shape
    group_size = num_query_heads // num_kv_heads

    # Append the current token along the sequence dimension.
    # [B, Hkv, S, D] + [B, Hkv, 1, D] -> [B, Hkv, S+1, D]
    new_key_cache = torch.cat((key_cache, new_key.unsqueeze(2)), dim=2)
    new_value_cache = torch.cat((value_cache, new_value.unsqueeze(2)), dim=2)

    # Each KV head serves G consecutive query heads.
    # [B, Hq, D] -> [B, Hkv, G, D]
    grouped_query = query.reshape(batch_size, num_kv_heads, group_size, head_dim).float()

    # [B, Hkv, G, D] @ [B, Hkv, D, S+1] -> [B, Hkv, G, S+1]
    scores = grouped_query @ new_key_cache.float().transpose(-2, -1) * head_dim ** -0.5
    weights = torch.softmax(scores, dim=-1)
    out = weights @ new_value_cache.float()
    out = out.reshape(batch_size, num_query_heads, head_dim)
    return {
        "output": out.to(dtype=query.dtype),
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache,
    }
    
