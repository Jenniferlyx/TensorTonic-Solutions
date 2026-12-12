import torch

def wsd_learning_rate(
    total_steps: int, warmup_steps: int, stable_steps: int,
    peak_learning_rate: int | float, final_ratio: int | float,
) -> torch.Tensor:
    """
    Returns a CPU float64 tensor of shape (total_steps,).
    """
    if warmup_steps > 0:
        warmup = torch.arange(1, warmup_steps + 1, dtype=torch.float64)
        warmup = peak_learning_rate * (warmup / warmup_steps)
    else:
        warmup = torch.empty(0, dtype=torch.float64)

    # Stable 阶段的学习率始终保持在 peak_learning_rate，所以只需要创建一个所有元素都相同的 tensor
    stable = torch.full(
        (stable_steps,),
        peak_learning_rate,
        dtype=torch.float64,
    )

    decay_steps = total_steps - warmup_steps - stable_steps
    if decay_steps == 1:
        progress = torch.ones(1, dtype=torch.float64)
    else:
        progress = torch.linspace(0, 1, decay_steps, dtype=torch.float64)

    decay = peak_learning_rate * (
        final_ratio
        + (1 - final_ratio) * (1 + torch.cos(torch.pi * progress)) / 2
    )
    return torch.cat([warmup, stable, decay])

    
