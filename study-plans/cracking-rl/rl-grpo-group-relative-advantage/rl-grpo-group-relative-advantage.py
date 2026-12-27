import math
from collections import defaultdict

def grpo_advantages(rewards: list, group_indices: list, eps: float = 1e-8) -> list:
    """
    Returns the group-normalized advantage list. Rounding to four decimals is optional.
    """
    n = len(rewards)
    advantages = [0.0] * n
    groups = defaultdict(list)
    for i, group_id in enumerate(group_indices):
        groups[group_id].append(i)

    for indices in groups.values():
        group_rewards = [rewards[i] for i in indices]
        if min(group_rewards) == max(group_rewards):
            continue

        mean = sum(group_rewards) / len(group_rewards)
        var = sum((r - mean) ** 2 for r in group_rewards) / len(group_rewards)
        std = math.sqrt(var)
        for i in indices:
            advantages[i] = (rewards[i] - mean) / (std + eps)
    return advantages