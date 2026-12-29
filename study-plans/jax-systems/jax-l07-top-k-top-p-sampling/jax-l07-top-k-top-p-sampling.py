import jax
import jax.numpy as jnp
from jax import lax

def sample_top_k_top_p(logits: jax.Array, uniform: jax.Array, temperature: float, top_k: int, top_p: float) -> jax.Array:
    """
    Returns an int32 array of shape (B,) holding one sampled token index per row.
    """
    logits = jnp.asarray(logits, dtype=jnp.float32) # (B, V)
    uniform = jnp.asarray(uniform, dtype=jnp.float32) # (B,)

    B, V = logits.shape
    scaled_logits = logits / temperature

    # Top-k
    top_logits, top_indices = jax.lax.top_k(
        scaled_logits, top_k
    ) # (B, K)
    probs = jax.nn.softmax(top_logits, axis=-1)

    # Top-p
    cumulative_probs = jnp.cumsum(probs, axis=-1)
    cumulative_probs = cumulative_probs - probs
    # 保留第一个使累计概率达到或超过 top_p 的 Token
    keep_mask = cumulative_probs < top_p
    # renormalize probabilities
    probs = jnp.where(keep_mask, probs, 0.0)
    probs = probs / probs.sum(axis=-1, keepdims=True)

    # Restore original vocabulary order
    final_probs = jnp.zeros_like(logits)
    batch_indices = jnp.arange(B)[:, None] # (B, 1)
    final_probs = final_probs.at[batch_indices, top_indices].set(probs)

    cdf = jnp.cumsum(final_probs, axis=-1)
    sampled_tokens = jnp.argmax(
        cdf > uniform[:, None],
        axis=-1,
    )
    return sampled_tokens.astype(jnp.int32)
    
    