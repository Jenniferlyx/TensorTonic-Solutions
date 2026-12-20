import torch

def apply_rotary_position_embeddings(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    base: float = 10000.0,
) -> tuple:
    """
    Returns (rotated_query, rotated_key), float32 tensors with the input shapes.
    """
    B, H, S, D = query.shape # H: number of heads, S: sequence length
    
    # Step 1: compute inverse frequencies
    indices = torch.arange(
        0, D, 2, dtype=torch.float64
    ) # (D // 2,) -> 每两个 feature 组成一个二维向量进行旋转，所以 D 个 features 只需要 D // 2 个旋转频率
    inv_freq = base ** (-indices / D) # (D // 2,)

    # Step 2: compute rotation angles
    # 每一个 position 都需要和每一个 frequency 组合 -> 用外积
    angles = torch.outer(positions, inv_freq) # (S, D // 2)

    # Step 3: compute cos and sin
    cos = torch.cos(angles) # (S, D // 2)
    sin = torch.sin(angles) # (S, D // 2)

    # Step 4: rotate adjacent feature pairs
    def rotate(x):
        x_even = x[..., 0::2] # (B, H, S, D//2)
        x_odd = x[..., 1::2] # (B, H, S, D//2)

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        # (B, H, S, D//2) -> (B, H, S, D)
        return torch.stack(
            [rotated_even, rotated_odd], dim=-1
        ).flatten(-2).float()
    return rotate(query), rotate(key)
        
