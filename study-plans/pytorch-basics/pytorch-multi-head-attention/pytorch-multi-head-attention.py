import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, seq_len, d_model).
        """
        B, T, C = Q.shape
        def split_head(x):
            # B, self.num_heads, T, self.head_dim
            return x.reshape(
                B, T, self.num_heads, self.head_dim
            ).transpose(1, 2)

        Q = Q @ self.W_q
        K = K @ self.W_k
        V = V @ self.W_v
        Q = split_head(Q)
        K = split_head(K)
        V = split_head(V)

        # (B, self.num_heads, T, self.head_dim) @ (B, self.num_heads, self.head_dim, T) -> (B, self.num_heads, T, T)
        scores = Q @ K.transpose(-2, -1) * self.head_dim ** -0.5
        scores = torch.softmax(scores, dim=-1)
        # (B, self.num_heads, T, T) @ (B, self.num_heads, T, self.head_dim) -> (B, self.num_heads, T, self.head_dim)
        output = scores @ V
        output = output.transpose(1, 2).contiguous().reshape(B, T, C)
        return output @ self.W_o
