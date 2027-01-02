import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, seq_len, d_model).
        """
        B, T, C = Q.shape
        def split_head(x):
            # (B, num_heads, seq_len, head_dim)
            return x.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_head(Q @ self.W_q)
        k = split_head(K @ self.W_k)
        v = split_head(V @ self.W_v)

        scores = q @ k.transpose(-2, -1) * self.head_dim ** -0.5
        scores  = torch.softmax(scores, dim=-1)
        scores = scores @ v
        scores = scores.transpose(1, 2).contiguous().reshape(B, T, C)
        return scores @ self.W_o


