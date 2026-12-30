import torch

def rotary_embed(
    q: torch.Tensor, k: torch.Tensor,
    positions: torch.Tensor, inv_freq: torch.Tensor,
) -> dict:
    """
    Returns q_rotated and k_rotated tensors in a dictionary.

    q.shape         # (B, H, S, D)
    k.shape         # (B, H, S, D)
    positions.shape # (S,) or (B, S)
    inv_freq.shape  # (D//2,)
    """
    angles = positions[..., None] * inv_freq
    # (S, 1)    * (D//2,) -> (S, D//2)
    # (B, S, 1) * (D//2,) -> (B, S, D//2)
    cos = torch.cos(angles).unsqueeze(-3)
    sin = torch.sin(angles).unsqueeze(-3)
    # (S, D//2)    -> (1, S, D//2)
    # (B, S, D//2) -> (B, 1, S, D//2)
    def rotate(x):
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        output = torch.zeros_like(x)
        output[..., 0::2] = x_even * cos - x_odd * sin
        output[..., 1::2] = x_even * sin + x_odd * cos
        return output
    return {
        "q_rotated": rotate(q),
        "k_rotated": rotate(k),
    }
