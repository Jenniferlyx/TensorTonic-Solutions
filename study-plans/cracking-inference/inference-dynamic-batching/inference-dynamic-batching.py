import torch

def schedule_dynamic_batches(
    arrival_times: torch.Tensor,
    max_batch_size: int,
    max_queue_delay: float,
) -> tuple:
    """
    Returns (batch_assignment, batch_start_time): integer IDs and floating dispatch times, each shape (N,).
    """
    times = arrival_times.tolist()
    n = len(times)
    order = sorted(range(n), key=lambda i: (times[i], i))
    start = 0
    batch_id = 0
    batch_assignment = torch.empty_like(arrival_times, dtype=torch.int64)
    batch_start_time = torch.empty_like(arrival_times)
    while start < n:
        deadline = times[order[start]] + max_queue_delay
        # 看下一个请求能不能加入当前批。能加入，就把批扩大一个位置，再检查下一个
        end = start + 1
        while end < n and end - start < max_batch_size:
            # 新请求要加入当前批，它的到达时间必须严格早于 deadline
            if times[order[end]] >= deadline:
                break
            end += 1
        if end - start == max_batch_size:
            dispatch_time = times[order[end - 1]]
        else:
            dispatch_time = deadline
        request_ids = order[start:end]
        batch_assignment[request_ids] = batch_id
        batch_start_time[request_ids] = dispatch_time
        start = end
        batch_id += 1
    return batch_assignment, batch_start_time