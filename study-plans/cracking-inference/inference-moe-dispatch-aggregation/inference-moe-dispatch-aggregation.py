import torch

def sparse_moe_forward(
    token_states: torch.Tensor,
    router_logits: torch.Tensor,
    w_in: torch.Tensor,
    w_out: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """
    Returns an output tensor with the same shape as token_states.

    token_states (T, D): 每个 Token 的 hidden state
    router_logits (T, E): 每个 Token 对各个 Expert 的原始分数
    w_in: (E, D, F)
    w_out: (E, F, D)
    top_k
    output: (T, D)
    T: number of tokens
    D: model hidden states
    E: number of experts
    F: expert intermediate dimension
    """
    T, D = token_states.shape
    E = router_logits.shape[1]

    # Select the top-k experts for each token
    # (T, E) -> (T, K)
    expert_indices = torch.argsort(
        router_logits,
        dim=-1,
        descending=True
    )[:, :top_k]

    # Compute routing weights
    # (T, K)
    top_logits = torch.gather(
        router_logits, dim=-1, index=expert_indices
    )
    routing_weights = torch.softmax(top_logits, dim=-1)

    selected_in = w_in[expert_indices] # (T, K, D, F)
    selected_out = w_out[expert_indices] # (T, K, F, D)

    # Expert computation
    x = token_states[:, None, None, :] # (T, 1, 1, D)
    hidden = torch.relu(x @ selected_in) # (T, K, 1, F)

    expert_output = hidden @ selected_out # (T, K, 1, D)
    expert_output = expert_output.squeeze(-2) # (T, K, D)

    # Weight aggregation
    # (T, K, D) * (T, K. 1) -> (T, D)
    output = (expert_output * routing_weights.unsqueeze(-1)).sum(dim=1)
    return output