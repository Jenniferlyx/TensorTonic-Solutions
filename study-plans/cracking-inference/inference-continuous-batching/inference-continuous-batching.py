import torch
from collections import deque

def simulate_continuous_batching(
    arrival_steps: torch.Tensor,
    required_tokens: torch.Tensor,
    max_active_sequences: int,
) -> tuple:
    """
    Returns (active_schedule, completion_step): a bool (S, N) tensor and an integer (N,) tensor.
    """
    arrivals = arrival_steps.tolist()
    remaining = required_tokens.tolist()
    num_requests = len(arrivals)

    waiting = deque(sorted(range(num_requests), key=lambda i: (arrivals[i], i)))
    active = []
    history = []
    completion = [-1] * num_requests
    step = 0


    while waiting or active:
        while waiting and len(active) < max_active_sequences and arrivals[waiting[0]] <= step:
            active.append(waiting.popleft())

        # 每个活跃请求生成一个 token，记录在它原本的列里。
        row = [False] * num_requests
        for i in active:
            row[i] = True
            remaining[i] -= 1
            if remaining[i] == 0:
                completion[i] = step
        history.append(row)

        # 未完成的请求留到下一步，完成的请求释放空位 -> continuous batching
        active = [i for i in active if remaining[i] > 0]
        step += 1
    return torch.tensor(history), torch.tensor(completion)
    

