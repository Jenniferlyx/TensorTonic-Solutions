import torch

def tensor_parallel_allreduce_cost(
    message_element_count: int,
    bytes_per_element: int,
    tensor_parallel_world_size: int,
    link_bandwidth: float,
    per_hop_latency: float,
    collective_count: int,
) -> torch.Tensor:
    """
    Returns a float64 (2,) tensor: per-rank bytes and seconds across all collectives.
    """
    p = tensor_parallel_world_size
    steps_per_collective = 2 * (p - 1)
    total_steps = collective_count * steps_per_collective
    
    # V=C * sNb / p
    message_bytes = message_element_count * bytes_per_element
    total_bytes = total_steps * message_bytes / p
    total_seconds = total_steps * per_hop_latency + total_bytes / link_bandwidth
    return torch.tensor([total_bytes, total_seconds], dtype=torch.float64)



