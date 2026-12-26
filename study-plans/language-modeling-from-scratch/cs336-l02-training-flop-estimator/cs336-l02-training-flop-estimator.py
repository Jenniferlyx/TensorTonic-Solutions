def flop_estimator(matmuls: list[list[int]], attention_flops: int = 0) -> dict:
    """
    Returns integer forward_flops, backward_flops, and total_flops in a dictionary.
    """
    flops = 0
    for matmul in matmuls:
        mul = 1
        for x in matmul:
            mul *= x
        flops += 2 * mul
    forward_flops = flops + attention_flops
    return {
        "backward_flops": 2 * forward_flops,
        "forward_flops": forward_flops,
        "total_flops": 3 * forward_flops
    }
