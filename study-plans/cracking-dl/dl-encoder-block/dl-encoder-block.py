import numpy as np

def encoder_block(x: list, W_q: list, W_k: list, W_v: list, W_o: list, num_heads: int, W1: list, b1: list, W2: list, b2: list, gamma1: list, beta1: list, gamma2: list, beta2: list) -> dict:
    """
    Returns a dictionary of lists: attention_output, norm1, ffn_output, output.
    """
    # Convert inputs to float64
    x = np.asarray(x, dtype=np.float64)

    W_q = np.asarray(W_q, dtype=np.float64)
    W_k = np.asarray(W_k, dtype=np.float64)
    W_v = np.asarray(W_v, dtype=np.float64)
    W_o = np.asarray(W_o, dtype=np.float64)

    W1 = np.asarray(W1, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)

    gamma1 = np.asarray(gamma1, dtype=np.float64)
    gamma2 = np.asarray(gamma2, dtype=np.float64)
    beta1 = np.asarray(beta1, dtype=np.float64)
    beta2 = np.asarray(beta2, dtype=np.float64)

    T, D = x.shape
    head_dim = D // num_heads

    def split_heads(z):
        # (T, D) -> (T, H, Dh) -> (H, T, Dh)
        return z.reshape(T, num_heads, head_dim).transpose(1, 0, 2)

    def softmax(z):
        z = z - np.max(z, axis=-1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    def layer_norm(z, gamma, beta):
        mean = np.mean(z, axis=-1, keepdims=True)
        var = np.var(z, axis=-1, keepdims=True)
        return gamma * (z - mean) / np.sqrt(var + 1e-5) + beta

    Q = split_heads(x @ W_q.T)
    K = split_heads(x @ W_k.T)
    V = split_heads(x @ W_v.T)

    scores = (Q @ K.transpose(0, 2, 1)) / np.sqrt(head_dim)
    weights = softmax(scores)
    attn = weights @ V

    # (H, T, Dh) -> (T, H, Dh) -> (T, D)
    attn = attn.transpose(1, 0, 2).reshape(T, D)
    attention_output = attn @ W_o.T

    norm1 = layer_norm(x + attention_output, gamma1, beta1)

    hidden = np.maximum(0, norm1 @ W1.T + b1) # relu
    ffn_output = hidden @ W2.T + b2

    output = layer_norm(norm1 + ffn_output, gamma2, beta2)
    return {
        "attention_output": attention_output.tolist(),
        "norm1": norm1.tolist(),
        "ffn_output": ffn_output.tolist(),
        "output": output.tolist()
    }
    