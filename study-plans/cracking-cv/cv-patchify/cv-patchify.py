import torch

def patchify(images: list, patch_size: int) -> list:
    """
    Returns a float list of shape (B, num_patches, patch_size * patch_size * C).
    """
    images = torch.tensor(images, dtype=torch.float64)
    B, C, H, W = images.shape
    num_h = H // patch_size
    num_w = W // patch_size
    images = images[:, :, :num_h * patch_size, :num_w * patch_size]
    patches = images.reshape(B, C, num_h, patch_size, num_w, patch_size)
    N = num_h * num_w
    # (B, num_h, num_w, C, patch_size, patch_size)
    patches = patches.permute(0, 2, 4, 3, 5, 1)
    patches = patches.reshape(B, N, patch_size * patch_size * C)
    return patches.tolist()