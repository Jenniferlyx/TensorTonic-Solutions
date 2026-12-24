import numpy as np

def multi_head_attention(Q: list, K: list, V: list, W_q: list, W_k: list, W_v: list, W_o: list, num_heads: int, mask: list | None = None) -> dict:
    """
    Returns a dictionary of lists: output, attention_weights.
    """
    Q = np.array(Q, dtype=np.float64)
    K = np.array(K, dtype=np.float64)
    V = np.array(V, dtype=np.float64)
    W_q = np.array(W_q, dtype=np.float64)
    W_k = np.array(W_k, dtype=np.float64)
    W_v = np.array(W_v, dtype=np.float64)
    W_o = np.array(W_o, dtype=np.float64)

    seq_len, d_model = Q.shape
    head_dim = d_model // num_heads

    q = Q @ W_q.T
    k = K @ W_k.T
    v = V @ W_v.T

    # Split head
    q = q.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2) # (num_heads, seq_len, head_dim)
    k = k.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2) # (num_heads, seq_len, head_dim)
    v = v.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2) # (num_heads, seq_len, head_dim)

    scores = (q @ k.transpose(0, 2, 1)) * head_dim ** -0.5
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        scores = np.where(mask, scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

    output = weights @ v # (num_heads, seq_len, head_dim)
    output = output.transpose(1, 0, 2).reshape(seq_len, d_model)
    output = output @ W_o.T
    return {
        "output": output.tolist(),
        "attention_weights": weights.tolist(),
    }
