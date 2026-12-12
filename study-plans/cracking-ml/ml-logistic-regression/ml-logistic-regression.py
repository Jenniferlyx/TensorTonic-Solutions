import numpy as np

def logistic_regression(X: list, y: list, lr: float, n_iters: int) -> tuple:
    """
    Returns the fitted weight list and bias.
    X.shape     # (4, 3)
    X.shape[0]  # 4，样本数量 (num_samples)
    X.shape[1]  # 3，特征数量 (num_features)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.zeros(X.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(n_iters):
        logits = np.clip(X @ weights + bias, -500.0, 500.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        error = probabilities - y
        weights -= lr * (X.T @ error / len(y))
        bias -= lr * float(np.mean(error))
    return [round(float(value), 4) for value in weights], round(float(bias), 4)
    