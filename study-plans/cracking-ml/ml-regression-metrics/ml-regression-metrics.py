import numpy as np

def regression_metrics(y_true: list, y_pred: list) -> dict:
    """
    Returns MSE, MAE, and R-squared in a dictionary.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    error = y_true - y_pred
    mse = np.mean(error ** 2)
    mae = np.mean(np.abs(error))
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 0.0 if denominator == 0.0 else 1 - np.sum(error ** 2) / denominator
    return {"mse":round(mse,4),"mae":round(mae,4),"r2":round(r2,4)}