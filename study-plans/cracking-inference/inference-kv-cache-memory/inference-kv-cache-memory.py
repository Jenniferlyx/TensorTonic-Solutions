import torch

def kv_cache_memory_bytes(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_query_heads: int,
    gqa_kv_heads: int,
    head_dim: int,
    mla_latent_dim: int,
    mla_rotary_key_dim: int,
    bytes_per_element: int,
) -> torch.Tensor:
    """
    Returns an int64 tensor of byte counts ordered [MHA, MQA, GQA, MLA].
    """
    def kv_head_cache_bytes(num_kv_heads):
        return 2 * batch_size * seq_len * num_layers * num_kv_heads * head_dim * bytes_per_element

    mla_bytes = batch_size * seq_len * num_layers * (mla_latent_dim + mla_rotary_key_dim) * bytes_per_element
    mha_bytes = kv_head_cache_bytes(num_query_heads)
    mqa_bytes = kv_head_cache_bytes(1)
    gqa_bytes = kv_head_cache_bytes(gqa_kv_heads)
    return torch.tensor([mha_bytes, mqa_bytes, gqa_bytes, mla_bytes], dtype=torch.int64)