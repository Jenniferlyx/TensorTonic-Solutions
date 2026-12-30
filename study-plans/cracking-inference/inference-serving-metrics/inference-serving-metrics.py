import torch

def compute_serving_metrics(
    arrival_times: torch.Tensor,
    first_token_times: torch.Tensor,
    token_timestamps: torch.Tensor,
    output_token_counts: torch.Tensor,
) -> tuple:
    """
    Returns (ttft, tpot, mean_itl, throughput): three floating (N,) tensors and one floating scalar tensor.
    """
    N, _ = token_timestamps.shape
    # 1. TTFT
    ttft = first_token_times - arrival_times # (N,)

    # 2. TPOT
    # Get last valid token timestamp
    batch_indices = torch.arange(N)
    last_token_times = token_timestamps[batch_indices, output_token_counts - 1] # (N,)
    num_intervals = (output_token_counts - 1).clamp(min=1)
    tpot = (last_token_times - first_token_times) / num_intervals

    # 3. ITL
    first_token_times = token_timestamps[:, 0]
    itl = (last_token_times - first_token_times) / num_intervals

    # 4. Throughput
    total_tokens = output_token_counts.sum()
    total_time = last_token_times.max() - arrival_times.min()
    throughput = total_tokens / total_time
    return ttft, tpot, itl, throughput
    
