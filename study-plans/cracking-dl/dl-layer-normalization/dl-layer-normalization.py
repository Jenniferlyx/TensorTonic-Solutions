import numpy as np

def layer_normalization(x: list, gamma: list, beta: list, eps: float = 1e-05, mode: str = 'forward', d_output: list | None = None) -> dict:
    """
    Returns forward results and optional backward gradients as a dictionary of lists.

    d_output: 最终的 Loss 对当前 LayerNorm 输出的梯度
    """
    x = np.asarray(x, dtype=np.float64) # (N, D)
    gamma = np.asarray(gamma, dtype=np.float64) # (D,)
    beta = np.asarray(beta, dtype=np.float64) # (D,)
    
    N, D = x.shape

    # Step 1: compute row-wise mean and variance
    mean = np.mean(x, axis=1, keepdims=True) # (N, 1)
    var = np.var(x, axis=1, keepdims=True) # (N, 1)

    # Step 2: Normalize
    std = np.sqrt(var + eps)
    x_hat = (x - mean) / std # (N, D)

    # Step 3: scale and shift
    output = gamma * x_hat + beta
    result = {
        "output": output.tolist(),
        "x_hat": x_hat.tolist(),
        "mean": mean.squeeze(1).tolist(),
        "var": var.squeeze(1).tolist(),
    }

    # Step 4: backward pass
    if mode == "backward":
        d_output = np.asarray(d_output, dtype=np.float64)

        dbeta = np.sum(d_output, axis=0)
        dgamma = np.sum(d_output * x_hat, axis=0)
        dx_hat = d_output * gamma
        dx = (
            dx_hat - np.mean(dx_hat, axis=1, keepdims=True)
            - x_hat * np.mean(dx_hat * x_hat, axis=1, keepdims=True)
        ) / std # (N, D)

        result["dx"] = dx.tolist() # 把梯度传递给前面的网络层 (dx)
        result["dgamma"] = dgamma.tolist() # 更新当前层的可学习参数 (dgamma、dbeta)
        result["dbeta"] = dbeta.tolist()
    return result