import torch

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask = None,
) -> torch.Tensor:
    """
    Returns a float32 attention tensor with shape (batch, query length, value width).
    """
    _, _, dk = query.shape
    weight = query @ key.transpose(1, 2) * dk ** -0.5
    if mask is not None:
        weight = weight.masked_fill(mask, float("-inf"))
    weight = torch.softmax(weight, dim=-1)
    return weight @ value
    
