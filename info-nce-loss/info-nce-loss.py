import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    Z1 = np.asarray(Z1)
    Z2 = np.asarray(Z2)

    # (N, D) @ (D, N) -> (N, N)
    logits = Z1 @ Z2.T / temperature

    # Numerical stability
    logits = logits - np.max(logits, axis=1, keepdims=True)

    # Positive logits: S_ii, (N, N) -> (N,)
    positives = np.diag(logits)
    log_denominator = np.log(np.sum(np.exp(logits), axis=-1)) # (N, N) -> (N,)

    return np.mean(log_denominator - positives)
            