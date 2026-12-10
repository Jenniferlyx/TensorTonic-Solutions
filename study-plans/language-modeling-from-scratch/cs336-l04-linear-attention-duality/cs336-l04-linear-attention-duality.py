import torch

def linear_attention_duality(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: parallel_output, recurrent_output, final_state.
    """
    # (B, S, Dk, 1) * (B, S, 1, Dv) -> (B, S, Dk, Dv)
    writes = k.unsqueeze(-1) * v.unsqueeze(-2) # outer product for kv
    parallel_states = torch.cumsum(writes, dim=1)
    # (B, S, 1, Dk) @ (B, S, Dk, Dv) -> (B, S, 1, Dv) -> (B, S, Dv)
    parallel_output = (q.unsqueeze(-2) @ parallel_states).squeeze(-2)

    # (B, Dk, Dv)
    state = q.new_zeros(q.shape[0], q.shape[2], v.shape[2])
    recurrent_steps = []
    for position in range(q.shape[1]): # (S)
        state = state + writes[:, position]
        query = q[:, position] # (B, Dk)
        # (B, 1, Dk) @ (B, Dk, Dv) -> (B, Dv)
        output = (query.unsqueeze(-2) @ state).squeeze(-2)
        recurrent_steps.append(output)

    # 新增维度放在batch维后面
    recurrent_output = torch.stack(recurrent_steps, dim=1) 
    
    return {
        "parallel_output": parallel_output.to(q.dtype),
        "recurrent_output": recurrent_output.to(q.dtype),
        "final_state": state.to(q.dtype),
    }