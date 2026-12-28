import math

def ppo_clipped_loss(log_probs_new: list, log_probs_old: list, advantages: list, clip_eps: float) -> float:
    """
    Returns the PPO clipped loss as a float. Rounding to four decimals is optional.
    """
    T = len(log_probs_new)
    loss = 0
    for t in range(T):
        r = math.exp(log_probs_new[t] - log_probs_old[t])
        clip = min(max(r, 1 - clip_eps), 1 + clip_eps)
        loss -= 1 / T * min(r * advantages[t], clip * advantages[t])
    return loss