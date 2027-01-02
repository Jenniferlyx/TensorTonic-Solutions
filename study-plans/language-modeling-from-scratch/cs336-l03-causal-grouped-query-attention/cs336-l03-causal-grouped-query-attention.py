import torch

def causal_gqa(q, k, v):
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv

    # (B, H_kv, G*T, D)
    q_grouped = q.float().reshape(B, H_kv, G * T, D)

    # (B, H_kv, G*T, T)
    scores = q_grouped @ k.float().transpose(-2, -1)
    scores = scores * D ** -0.5

    # (B, H_kv, G, T, T)
    scores = scores.reshape(B, H_kv, G, T, T)

    mask = torch.ones(
        T, T, dtype=torch.bool, device=q.device
    ).triu(diagonal=1)

    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)

    # (B, H_kv, G*T, T)
    attn = attn.reshape(B, H_kv, G * T, T)

    # (B, H_kv, G*T, D)
    out = attn @ v.float()

    return out.reshape(B, H_q, T, D).to(q.dtype)