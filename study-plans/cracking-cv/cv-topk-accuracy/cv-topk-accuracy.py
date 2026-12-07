import torch

def topk_accuracy(logits: list, targets: list, k: int) -> float:
    """
    Returns the top-k accuracy as a float. Rounding to 4 decimals is optional.
    """
    logits_t = torch.tensor(logits, dtype=torch.float64)
    targets_t = torch.tensor(targets, dtype=torch.long)
    order = torch.argsort(logits_t, dim=1, descending=True, stable=True)
    topk_idx = order[:, :k]
    correct = (topk_idx == targets_t.unsqueeze(1)).any(dim=1)
    acc = correct.to(torch.float64).mean().item()
    return round(float(acc), 4)
    