import numpy as np

def vit_patch_embed(image: list, patch_size: int, W_proj: list, b_proj: list, W_cls: list, W_pos: list) -> dict:
    """
    Returns a dictionary of lists: patches, patch_embeddings, tokens, output.

    image: (C, H, W)
    """
    image = np.asarray(image, dtype=np.float64)
    W_proj = np.asarray(W_proj, dtype=np.float64)
    b_proj = np.asarray(b_proj, dtype=np.float64)
    W_cls = np.asarray(W_cls, dtype=np.float64)
    W_pos = np.asarray(W_pos, dtype=np.float64)

    C, H, W = image.shape
    P = patch_size

    num_h = H // P
    num_w = W // P

    # Step 1: extract and flatten patches
    # patches = []
    # for i in range(num_h):
    #     for j in range(num_w):
    #         # (C, P, P)
    #         patch = image[:, i * P : (i + 1) * P, j * P : (j + 1) * P]
    #         patches.append(patch.flatten()) # (C * P * P, )
    # patches = np.array(patches) # (N, C * P * P)

    # Step 1: remove incomplete patches
    N = num_h * num_w
    image = image[:, :num_h * P, :num_w * P]

    # Step 2: split spatial dimensions into patches
    # (C, H, W) -> (C, num_h, P, num_w, P)
    patches = image.reshape(C, num_h, P, num_w, P)
    patches = patches.transpose(1, 3, 0, 2, 4) # (num_h, num_w, C, P, P)
    patches = patches.reshape(N, C * P * P)

    # Step 2: linear projection
    # (N, C*P*P) @ (C*P*P, D) -> (N, D)
    patch_embeddings = patches @ W_proj.T + b_proj

    # Step 3: Prepend CLS token, (1, D) + (N, D) -> (N + 1, D)
    # W_cls: a learnable 
    tokens = np.concatenate(
        [W_cls, patch_embeddings],
        axis=0
    )

    # Step 4: Add positional embeddings
    # (N + 1, D)
    output = tokens + W_pos
    return {
        "patches": patches.tolist(),
        "patch_embeddings": patch_embeddings.tolist(),
        "tokens": tokens.tolist(),
        "output": output.tolist()
    }
    