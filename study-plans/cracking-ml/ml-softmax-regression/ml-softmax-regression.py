import numpy as np

def softmax_regression(X: list, y: list, num_classes: int, lr: float, n_iters: int) -> tuple:
    """
    Returns the fitted weight matrix and bias vector.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    n, d = X.shape
    weights = np.zeros((d, num_classes), dtype=np.float64)
    bias = np.zeros(num_classes, dtype=np.float64)

    # one-hot encoding
    y_onehot = np.eye(num_classes)[y]
    for _ in range(n_iters):
        logits = X @ weights + bias
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        error = probs - y_onehot
        dw = X.T @ error / n
        db = np.mean(error, axis=0)

        weights -= lr * dw
        bias -= lr * db

    return weights.tolist(), bias.tolist()