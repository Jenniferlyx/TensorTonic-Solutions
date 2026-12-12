import torch

def flash_attention_online_softmax(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_block_size: int,
    key_block_size: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns an attention tensor shaped (batch, query length, value width).
    query: (batch_size, query_seq_len, key_dim
    key: (batch_size, key_seq_len, key_dim)
    value: (batch_size, key_seq_len, value_dim)
    """
    batch_size, sq, dk = query.shape
    sk = key.shape[1]
    dv = value.shape[-1]
    output = query.new_empty((batch_size, sq, dv))

    for q_start in range(0, sq, query_block_size):
        q_end = min(q_start + query_block_size, sq)
        q_block = query[:, q_start:q_end] # (B, Q, dk)
        q_len = q_end - q_start
        # 对于每一个query，记录 m, l, a
        m = query.new_full((batch_size, q_len, 1), float("-inf"))
        ell = query.new_zeros((batch_size, q_len, 1))
        a = query.new_zeros((batch_size, q_len, dv))
 
        for k_start in range(0, sk, key_block_size):
            k_end = min(k_start + key_block_size, sk)
            k_block = key[:, k_start:k_end] # (B, K, dk)
            v_block = value[:, k_start:k_end] # (B, K, dv)

            scores = (q_block @ k_block.transpose(-2, -1)) * dk ** -0.5 # (B, Q, K)
            if causal:
                k_len = k_end - k_start
                # understand this better
                mask = torch.ones(
                    (q_len, k_len), dtype=torch.bool
                ).tril(diagonal=q_start - k_start)
                scores = scores.masked_fill(~mask, float("-inf"))
                
            block_max = scores.amax(dim=-1, keepdim=True) # (B, Q, 1)
            new_m = torch.maximum(m, block_max)

            old_scale = torch.exp(m - new_m)
            weights = torch.exp(scores - new_m) # (B, Q, K)

            ell = ell * old_scale + weights.sum(dim=-1, keepdim=True)
            a = a * old_scale + weights @ v_block
            m = new_m
        output[:, q_start:q_end] = a / ell
    return output
            
