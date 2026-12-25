import torch

def multi_head_latent_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_down: torch.Tensor,
    w_up_k: torch.Tensor,
    w_up_v: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    causal: bool = False,
) -> tuple:
    """
    Returns (output, latent), tensors shaped (batch, seq, model width) and (batch, seq, latent width).
    """
    batch_size, seq_len, d_model = hidden_states.shape
    head_dim = d_model // num_heads

    q = hidden_states @ w_q
    latent = hidden_states @ w_down

    k = latent @ w_up_k
    v = latent @ w_up_v

    # (batch_size, num_heads, seq_len, head_dim)
    q = q.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    # (batch_size, num_heads, seq_len, seq_len)
    weights = q @ k.transpose(2, 3) * head_dim ** -0.5
    if causal:
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(diagonal=1)
        weights = weights.masked_fill(mask, float("-inf"))
    weights = torch.softmax(weights, dim=-1)
    # (batch_size, num_heads, seq_len, head_dim)
    output = weights @ v
    output = output.transpose(1, 2).reshape(batch_size, seq_len, d_model)
    return output @ w_o, latent
    
    
    