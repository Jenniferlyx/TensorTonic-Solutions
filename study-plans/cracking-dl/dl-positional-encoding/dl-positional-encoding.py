import numpy as np

def rope(x: list, mode: str = 'forward', d_output: list | None = None) -> dict:
    """
    Returns forward results and optional backward gradients as a dictionary of lists.
    """
    x = np.asarray(x, dtype=np.float64)
    T, D = x.shape

    indices = np.arange(0, D, 2, dtype=np.float64)
    inv_freq = 1.0 / (10000 ** (indices / D))

    positions = np.arange(T, dtype=np.float64)
    angles = positions[:, None] * inv_freq[None, :] # (T, 1) * (1, D // 2) -> (T, D // 2)

    cos = np.cos(angles)
    sin = np.sin(angles)

    def rotate(z, cos, sin):
        z_even = z[:, 0::2]
        z_odd = z[:, 1::2]
        out = np.empty_like(z)
        out[:, 0::2] = z_even * cos - z_odd * sin
        out[:, 1::2] = z_even * sin + z_odd * cos
        return out
    rotated = rotate(x, cos, sin)
    
    result = {
        "rotated": rotated.tolist(),
        "cos_pe": cos.tolist(),
        "sin_pe": sin.tolist(),
    }

    if mode == "backward":
        d_output = np.asarray(d_output, dtype=np.float64)
        dx = rotate(d_output, cos, -sin)
        result["dx"] = dx.tolist()
    return result