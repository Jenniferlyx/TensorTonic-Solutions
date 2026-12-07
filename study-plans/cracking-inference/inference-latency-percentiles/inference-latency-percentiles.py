import torch

def latency_percentiles(latencies: torch.Tensor) -> torch.Tensor:
    """
    Returns a floating tensor of shape (3,), ordered P50, P95, P99.
    """
    values = sorted(latencies)
    results = []
    for p in [0.5, 0.95, 0.99]:
        rank = p * (len(latencies) - 1)
        left = math.floor(rank)
        right = math.ceil(rank)
        weight = rank - left
        value = values[left] + weight * (values[right] - values[left])
        results.append(value)
    return torch.tensor(results)
