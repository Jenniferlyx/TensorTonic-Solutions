def value_iteration(P: list, R: list, gamma: float, tol: float = 1e-6, max_iters: int = 1000) -> tuple:
    """
    Returns (values, policy): float values and integer actions, one per state. Rounding the values is optional.
    P: (S, A, S) -> P[s, a, s_next]
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    S, A, _ = P.shape

    V = np.zeros(S, dtype=np.float64)
    def compute_q(V):
        # (S, A, S) -> (S, A)
        return (P * (R + gamma * V)).sum(axis=-1)

    for _ in range(max_iters):
        Q = compute_q(V)
        new_V = Q.max(axis=1) # (S,)

        delta = np.max(np.abs(new_V - V))
        V = new_V
        if delta < tol:
            break

    # 根据最终的 Value Function V，提取每个 State 对应的最优 Action
    Q = compute_q(V)
    policy = []
    for row in Q:
        best = 0
        for a in range(1, A):
            if row[a] > row[best] + 1e-12:
                best = a
        policy.append(best)
    return V.tolist(), policy