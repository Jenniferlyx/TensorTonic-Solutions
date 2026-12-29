import numpy as np

def activation_functions(x: float, activation: str) -> list:
    """
    Returns the activation value and analytical derivative.
    """
    if activation == "relu":
        y = max(0, x)
        dy = 1.0 if x > 0 else 0.0
    elif activation == "leaky_relu":
        alpha = 0.01
        y = x if x > 0 else alpha * x
        dy = 1.0 if x > 0 else alpha
    elif activation == "sigmoid":
        y = 1 / (1 + np.exp(-x))
        dy = y * (1 - y)
    elif activation == "tanh":
        y = np.tanh(x)
        dy = 1 - y ** 2
    elif activation == "swish":
        s = 1 / (1 + np.exp(-x))
        y = x * s
        dy = s + x * s * (1 - s)
    elif activation == "gelu":
        c = np.sqrt(2 / np.pi)
        u = c * (x + 0.044715 * x ** 3)
        t = np.tanh(u)
        du = c * (1 + 3 * 0.044715 * x ** 2)
        y = 0.5 * x * (1 + t)
        dy = 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * du
    else:
        raise ValueError("Unknown activation")
    return [float(y), float(dy)]
