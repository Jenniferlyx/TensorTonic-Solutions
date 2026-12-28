import numpy as np
def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    # Write code here
    values = np.asarray(values, dtype=np.float64)
    transitions = np.asarray(transitions, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    # transitions @ values: (S, A, S) @ (S, 1) -> (S, A, 1) 自动移除临时添加的维度 -> (S, A)
    Q = rewards + gamma * transitions @ values
    return np.max(Q, axis=-1).tolist()