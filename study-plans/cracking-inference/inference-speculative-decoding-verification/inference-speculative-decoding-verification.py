import torch

def verify_speculative_tokens(
    draft_token_ids: torch.Tensor,
    draft_distributions: torch.Tensor,
    target_distributions: torch.Tensor,
    uniform_draws: torch.Tensor,
) -> tuple:
    """
    Returns (accepted_prefix, accepted_count, next_token), 1D, scalar and scalar integer tensors.
    """
    accepted_count = 0
    # 如果全部接受，就从大模型的最后一行采 bonus token
    next_probs = target_distributions[-1]
    for i, token_id in enumerate(draft_token_ids):
        # 第 i 行表示位置，第 token_id 列表示小模型猜的词
        q = draft_distributions[i, token_id]
        p = target_distributions[i, token_id]

        if q == 0:
            accept_prob = 0.0
        else:
            accept_prob = torch.clamp(p / q, max=1.0)

        if uniform_draws[i] < accept_prob:
            accepted_count += 1
        else:
            # 第 i 个位置的小模型提议被拒绝了，现在应该按什么概率选一个替换 token？
            # 取出第 i 个位置的整行概率
            residual = (target_distributions[i] - draft_distributions[i]).clamp(min=0)
            # 转成采样概率
            next_probs = residual / residual.sum()
            break

    cumulative = next_probs.cumsum(dim=0)
    cumulative[-1] = 1.0
    next_token = torch.searchsorted(cumulative, uniform_draws[-1], right=True)
        
    return (
        draft_token_ids[:accepted_count],
        torch.tensor(accepted_count),
        next_token,
    )
        
