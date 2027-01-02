import torch

def causal_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 tensor of shape (batch, seq_q, d_v).
    Q: (batch, seq_q, d_k)
    K: (batch, seq_k, d_k)
    V: (batch, seq_k, d_v)
    """
    _, seq_q, d_k = Q.shape
    _, seq_k, d_v = V.shape
    # (batch, seq_q, seq_k)
    scores = Q @ K.transpose(-2, -1) * d_k ** -0.5
    mask = torch.ones(seq_q, seq_k, dtype=torch.bool).triu(diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    scores = torch.softmax(scores, dim=-1)
    return scores @ V
