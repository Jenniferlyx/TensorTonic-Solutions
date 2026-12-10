import torch

def grpo_group_advantages(
    rewards: torch.Tensor, group_ids: torch.Tensor, epsilon: int | float = 1e-8,
) -> dict:
    """
    Returns a dict: advantages (reward dtype), active_group_mask (Boolean tensor), active_group_count (int).
    """
    advantages = torch.zeros_like(rewards)
    groups = torch.unique(group_ids, sorted=True)
    active_group_mask = torch.zeros_like(groups, dtype=torch.bool)
    
    for g in groups:
        mask = group_ids == g
        group_rewards = rewards[mask]

        # 全组同分时，保留初始值：advantage 为 0，active 为 False。
        if torch.all(group_rewards == group_rewards[0]):
            continue

        mean = group_rewards.mean()
        std = group_rewards.std(correction=0)
        advantages[mask] = (group_rewards - mean) / (std + epsilon)
        active_group_mask[g] = True

    return {
        "advantages": advantages,
        "active_group_mask": active_group_mask,
        "active_group_count": int(active_group_mask.sum().item()),
    }