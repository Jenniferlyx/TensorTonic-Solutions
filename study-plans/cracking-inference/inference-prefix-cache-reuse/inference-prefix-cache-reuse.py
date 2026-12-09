import torch

def match_prefix_cache(
    request_token_ids: list,
    cached_token_blocks: list,
    cached_physical_block_ids: list,
    block_size: int,
) -> tuple:
    """
    Returns (matched_token_count, reusable_physical_block_ids), scalar and 1D integer tensors.
    """
    num_complete_blocks = len(request_token_ids) // block_size
    request_blocks = [
        request_token_ids[i*block_size:(i+1)*block_size]
        for i in range(num_complete_blocks)
    ]

    best_len = 0
    best_candidate = -1

    for candidate_idx, blocks in enumerate(cached_token_blocks):
        match_len = 0
        max_possible = min(num_complete_blocks, len(blocks))
        for b in range(max_possible):
            if blocks[b] == request_blocks[b]:
                match_len += 1
            else:
                break
        if match_len > best_len:
            best_len = match_len
            best_candidate = candidate_idx

    if best_candidate == -1:
        return torch.tensor(0, dtype=torch.int64), torch.tensor([], dtype=torch.int64)

    matched_token_count = best_len * block_size
    reusable = cached_physical_block_ids[best_candidate][:best_len]
    return torch.tensor(matched_token_count, dtype=torch.int64), torch.tensor(reusable, dtype=torch.int64)
    
