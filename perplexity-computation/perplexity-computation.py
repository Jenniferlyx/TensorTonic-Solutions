import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    # Write code here
    H = 0
    n = len(actual_tokens)
    for i, token_id in enumerate(actual_tokens):
        H -= math.log(prob_distributions[i][token_id])
    H /= n
    return math.exp(H)