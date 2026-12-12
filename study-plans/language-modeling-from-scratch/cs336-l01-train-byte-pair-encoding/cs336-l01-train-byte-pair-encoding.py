from collections import Counter

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    # 每条文本单独转成 UTF-8 字节序列，例如 "hug" -> [104, 117, 103]
    sequences = [list(text.encode("utf-8")) for text in corpus]
    # 建立从 token ID 到字节串的查找表
    token_bytes = [bytes([i]) for i in range(256)]
    vocab = []
    merges = []

    # 从256开始：前255已经分配给了单字节
    for new_id in range(256, vocab_size):
        pair_counts = Counter()
        # 1. 统计相邻 token 对的出现次数，允许重叠
        for tokens in sequences:
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_counts[pair] += 1
        if not pair_counts:
            break

        # 2. 先比频次；频次相同时，依次比较左右 token 的字节串
        left, right = max(
            pair_counts,
            key=lambda pair: (
                pair_counts[pair],
                token_bytes[pair[0]],
                token_bytes[pair[1]],
            ),
        )

        merged_bytes = token_bytes[left] + token_bytes[right]
        token_bytes.append(merged_bytes)
        vocab.append([new_id, list(merged_bytes)])
        merges.append([left, right, new_id])
        for seq_idx, tokens in enumerate(sequences):
            updated = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == (left, right):
                    updated.append(new_id)
                    i += 2
                else:
                    updated.append(tokens[i])
                    i += 1
            sequences[seq_idx] = updated
    
    return {"vocab": vocab, "merges": merges}