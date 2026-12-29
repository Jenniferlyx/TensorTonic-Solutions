def backprop_graph(w1: float, w2: float, x: float) -> dict:
    """
    Returns the forward intermediates and leaf gradients.
    """
    x_sq = x ** 2
    prod1 = w1 * x
    prod2 = w2 * x_sq
    sum_val = prod1 + prod2
    output = max(0.0, sum_val)

    d_output = 1.0
    d_sum = d_output * (1.0 if sum_val > 0 else 0.0)
    d_prod1 = d_sum
    d_prod2 = d_sum

    d_w1 = d_prod1 * x
    d_x = d_prod1 * w1
    d_w2 = d_prod2 * x_sq
    d_x_sq = d_prod2 * w2

    d_x += d_x_sq * 2 * x

    return {
        "forward": {
            "x_sq": x_sq,
            "prod1": prod1,
            "prod2": prod2,
            "sum_val": sum_val,
            "output": output,
        },
        "gradients": {
            "d_w1": d_w1,
            "d_w2": d_w2,
            "d_x": d_x,
        }
    }
