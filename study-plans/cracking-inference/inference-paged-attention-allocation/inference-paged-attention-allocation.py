import torch

def allocate_kv_blocks(
    seq_lengths: list,
    block_size: int,
    free_block_ids: list,
) -> tuple:
    """
    seq_lengths = [8, 3, 5] # 三条序列分别有多少个 token
    block_size = 4 # 一块能存 4 个 token 的 KV
    free_block_ids = [10, 4, 19, 7, 2, 8] # 空闲物理块，按这个顺序分配

    Returns (block_table, blocks_used, remaining_free_blocks), integer tensors.
    """
    # 1. 每条序列需要多少块，向上取整
    counts = [(length + block_size - 1) // block_size for length in seq_lengths]
    if sum(counts) > len(free_block_ids):
        raise RuntimeError("Not enough free KV-cache blocks")

    # 2. 每条序列占一行，列数取最大的块数，未使用的位置填 -1
    block_table = torch.full((len(counts), max(counts)), -1, dtype=torch.int64)
    free_ids = torch.tensor(free_block_ids, dtype=torch.int64)

    cursor = 0
    for seq_idx, count in enumerate(counts):
        end = cursor + count
        block_table[seq_idx, :count] = free_ids[cursor:end]
        cursor = end

    blocks_used = torch.tensor(counts, dtype=torch.int64)
    remaining_free_blocks = free_ids[cursor:]
    return block_table, blocks_used, remaining_free_blocks
