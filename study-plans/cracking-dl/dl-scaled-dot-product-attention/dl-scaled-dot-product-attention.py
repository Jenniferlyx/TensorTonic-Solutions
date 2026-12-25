import numpy as np

def scaled_dot_product_attention(Q: list, K: list, V: list, mask: list | None = None, mode: str = 'forward', d_output: list | None = None) -> dict:
    """
    Returns forward results and optional backward gradients as a dictionary of lists.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    d_model = Q.shape[-1]
    scores = Q @ K.transpose(1, 0) * d_model ** -0.5
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        scores = np.where(mask, scores, -np.inf)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    output = weights @ V
    result = {
        "output": output.tolist(),
        "attention_weights": weights.tolist(),
    }

    if mode == "backward":
        d_output = np.asarray(d_output, dtype=np.float64)
        # Step 1: Backward through output = weights @ V
        dV = weights.T @ d_output
        d_weights = d_output @ V.T

        # Step 2: Backward through softmax
        # a_j * g_j
        weighted_grad = weights * d_weights
        # sum_j(a_j * g_j)
        sum_grad = np.sum(weighted_grad, axis=-1, keepdims=True)
        # a_i * (g_i - sum_(a_j * g_j))
        d_scores = weights * (d_weights - sum_grad)

        # Step 3: Backward through mask
        if mask is not None:
            d_scores = np.where(mask, d_scores, 0.0)

        # Step 4: Backward through scores = Q @ K.T * scale
        dQ = (d_scores @ K) * d_model ** -0.5
        dK = (d_scores.T @ Q) * d_model ** -0.5
        result.update({
            "dQ": dQ.tolist(),
            "dK": dK.tolist(),
            "dV": dV.tolist(),
        })
    return result