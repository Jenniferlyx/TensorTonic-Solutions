import torch

def route_tokens_to_experts(
    router_logits: torch.Tensor,
    top_k: int,
) -> tuple:
    """
    Returns (expert_indices, routing_weights), tensors shaped (num_tokens, top_k).
    """
    sorted_vals, sorted_idx = torch.sort(router_logits, dim=-1, descending=True, stable=True)
    expert_indices = sorted_idx[:, :top_k]
    top_vals = sorted_vals[:, :top_k]
    routing_weights = torch.softmax(top_vals, dim=-1)
    return expert_indices, routing_weights




