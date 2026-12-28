def policy_gradient_loss(log_probs: list, rewards: list, gamma: float) -> float:
    """
    Returns the REINFORCE loss with a mean-return baseline.
    """
    # Write code here
    T = len(rewards)
    G = [0.0] * T
    G[-1] = rewards[-1]
    for t in range(T - 2, -1, -1):
        G[t] = rewards[t] + gamma * G[t + 1]

    mean = sum(G) / T
    advantage = [g - mean for g in G]
    loss = 0
    for i in range(T):
        loss -= 1 / T * log_probs[i] * advantage[i]
    return loss
    