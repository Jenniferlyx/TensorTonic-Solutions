import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    shifted_z = logits - torch.max(logits, dim=-1, keepdim=True).values
    exp_z = torch.exp(shifted_z)
    return exp_z / torch.sum(exp_z, dim=-1, keepdim=True)
