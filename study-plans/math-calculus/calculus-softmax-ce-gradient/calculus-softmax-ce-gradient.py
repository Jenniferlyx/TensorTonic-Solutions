import numpy as np

def softmax_cross_entropy_gradient(logits: list, labels: list) -> dict:
    """
    Returns probabilities, loss, two gradients, and their comparison.
    """
    z = np.asarray(logits)
    y = np.asarray(labels)

    shifted = z - np.max(z, axis=-1)
    exp_z = np.exp(shifted)
    sum_z = np.sum(exp_z, axis=-1)

    p = exp_z / sum_z
    target = np.argmax(y)
    loss = np.log(sum_z) - shifted[target]

    gradient = p - y

    dL_dlogp = -y
    dlogp_dz = np.eye(len(p)) - p
    grad_chain = dlogp_dz.T @ dL_dlogp
    
    match = np.allclose(
        grad_chain,
        gradient,
        atol=1e-7,
        rtol=0
    )

    return {
        "softmax": p.tolist(),
        "loss": float(loss),
        "grad_chain_rule": grad_chain.tolist(),
        "grad_direct": gradient.tolist(),
        "match": bool(match)
    }