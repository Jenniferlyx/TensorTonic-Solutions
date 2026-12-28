import torch

def clipped_grpo_surrogate(
    new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
    advantages: torch.Tensor, token_mask: torch.Tensor,
    clip_epsilon: int | float = 0.2,
) -> dict:
    """
    Returns a dict: loss and clipped_fraction (scalars), per_sequence_surrogate (tensor).
    """
    dtype = new_log_probs.dtype
    log_ratio = new_log_probs.double() - old_log_probs.double()
    ratio = torch.exp(log_ratio.clamp(-60, 60)) # (B, T)

    clipped_ratio = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    adv = advantages.unsqueeze(-1) # (B, 1)
    surrogate = torch.minimum(ratio * adv, clipped_ratio * adv)
    surrogate = surrogate.masked_fill(~token_mask, 0.0)
    
    # Per-sequence surrogate
    seq_counts = token_mask.sum(dim=-1).clamp(min=1) # (B,) -> how many tokens each sequence has
    per_seq_surrogate = surrogate.sum(dim=-1) / seq_counts # (B,)

    # Globel token-level loss
    total_count = token_mask.sum().clamp(min=1)
    loss = -surrogate.sum() / total_count

    clipped = ratio != clipped_ratio
    clipped_fraction = (clipped & token_mask).double().sum() / total_count
    return {
        "loss": loss.to(dtype),
        "per_sequence_surrogate": per_seq_surrogate.to(dtype),
        "clipped_fraction": clipped_fraction.to(dtype),
    }