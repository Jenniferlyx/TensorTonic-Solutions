import torch

def grpo_length_normalization_audit(
    token_log_probs: torch.Tensor, advantages: torch.Tensor, token_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: sequence_summed and token_averaged (tensors), magnitude_ratio (scalar tensor).
    """
    # Mask out invalid tokens
    masked_log_probs = token_log_probs * token_mask # (B, T)

    # Count valid tokens for each sequence
    num_tokens = token_mask.sum(dim=1) # (B,)

    # Compute sequence-summed contributions
    sequence_summed = advantages * masked_log_probs.sum(dim=1)

    # Compute token-averaged contributions
    token_averaged = sequence_summed / num_tokens.clamp(min=1)

    # Compute magnitude ratio
    numerator = sequence_summed.abs().sum()
    denominator = token_averaged.abs().sum()

    magnitude_ratio = numerator / denominator.masked_fill(denominator == 0, 1.0)
    return {
        "sequence_summed": sequence_summed,
        "token_averaged": token_averaged,
        "magnitude_ratio": magnitude_ratio,
    }

    
