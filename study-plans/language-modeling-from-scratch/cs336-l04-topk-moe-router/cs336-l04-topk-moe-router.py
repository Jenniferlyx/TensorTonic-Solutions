import torch

def topk_moe_router(x: torch.Tensor, w_router: torch.Tensor, expert_outputs: torch.Tensor, shared_output: torch.Tensor, k: int) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    # (num_tokens, num_experts)
    # 1. 给每个 token 对所有专家打分：(T, D) @ (D, E) -> (T, E)
    scores = x.float() @ w_router.float()
    num_tokens, num_experts = scores.shape

    # 2. 每行按分数降序排列。stable=True 让同分专家保留原来的编号顺序。
    # (T, k)
    selected_experts = torch.argsort(
        scores, dim=-1, descending=True, stable=True
    )[:, :k]
    token_ids = torch.arange(num_tokens, device=x.device)[:, None]

    # 3. 取出选中的分数，只在这 k 个专家之间分配权重。
    # (T, k)
    selected_scores = scores[token_ids, selected_experts]
    # (T, k)
    selected_weights = torch.softmax(selected_scores, dim=1)

    # 4. 取出每个选中专家的整个输出向量，按权重混合，再加上共享输出。
    # (T, k, Dout)
    selected_outputs = expert_outputs[token_ids, selected_experts]
    # (T, k, Dout) * (T, k, 1) -> (T, k, Dout)
    weighted_outputs = selected_outputs * selected_weights.unsqueeze(-1)
    # (T, Dout)
    output = shared_output + weighted_outputs.sum(dim=1)

    selection_mask = torch.zeros_like(scores, dtype=torch.bool)
    selection_mask[token_ids, selected_experts] = True

    # 5. 统计每个专家被多少比例的 token 选中。
    token_fraction = selection_mask.float().mean(dim=0)
    
    # 6. 统计每个专家在全部 E 个专家中获得的平均概率。
    probability_mass = torch.softmax(scores, dim=1).mean(dim=0)
    return {
        "output": output.to(x.dtype),
        "selected_experts": selected_experts,
        "selected_weights": selected_weights.to(x.dtype),
        "token_fraction": token_fraction.to(x.dtype),
        "probability_mass": probability_mass.to(x.dtype),
    }