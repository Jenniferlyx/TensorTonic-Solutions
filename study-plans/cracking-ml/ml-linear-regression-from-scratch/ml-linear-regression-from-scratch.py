import numpy as np

def linear_regression_from_scratch(X: list, y: list, lr: float, epochs: int) -> tuple:
    """
    Returns the fitted weight list and bias.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.zeros(X.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        pred = X @ weights + bias
        error = pred - y
        dw = 2 * X.T @ error / len(y)
        db = 2 * error.mean()
        weights = weights - lr * dw
        bias = bias - lr * db
    return [round(w, 4) for w in weights], round(bias, 4)
