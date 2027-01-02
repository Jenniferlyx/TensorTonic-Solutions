import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 attention tensor of shape (batch, seq_q, d_v).
    """
    score = Q @ K.transpose(1, 2) * K.shape[-1] ** -0.5
    score = torch.softmax(score, dim=-1)
    return score @ V
