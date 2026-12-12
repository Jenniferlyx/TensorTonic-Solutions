import numpy as np

def ridge_regression(X: list, y: list, alpha: float, lr: float, epochs: int) -> tuple:
    """
    Returns the fitted weight list and bias.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.zeros(X.shape[1], dtype=np.float64)
    bias = 0
    for _ in range(epochs):
        error = X @ weights + bias - y
        dw = (2 / len(y)) * (X.T @ error) + 2.0 * alpha * weights
        db = 2 * np.mean(error)
        weights -= lr * dw
        bias -= lr * db
    return [round(float(value), 4) for value in weights], round(float(bias), 4)
        
