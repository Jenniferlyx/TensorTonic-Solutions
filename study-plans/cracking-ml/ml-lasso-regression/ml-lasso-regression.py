import numpy as np

def lasso_regression(X: list, y: list, alpha: float, lr: float, epochs: int) -> tuple:
    """
    Returns the fitted weight list and bias.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    weights = np.zeros(d, dtype=np.float64)
    bias = 0.0

    for _ in range(epochs):
        pred = X @ weights + bias
        error = pred - y

        # Compute gradient
        dw = 2 / n * (X.T @ error) + alpha * np.sign(weights)
        db = 2 * np.mean(error)

        weights -= lr * dw
        bias -= lr * db
    return weights.tolist(), float(bias)
