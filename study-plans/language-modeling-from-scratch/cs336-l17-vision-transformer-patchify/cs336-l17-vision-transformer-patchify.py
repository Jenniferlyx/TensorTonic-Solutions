import torch

def vision_transformer_patchify(
    images: torch.Tensor, patch_height: int, patch_width: int,
) -> dict:
    """
    Returns a dict: tokens (image dtype), coordinates (int64 tensor).

    images: (batch, channels, height, width)
    """
    batch_size, channels, height, width = images.shape
    num_height = height // patch_height
    num_width = width // patch_width

    patches = images.reshape(batch_size, channels, num_height, patch_height, num_width, patch_width)
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    tokens = patches.reshape(batch_size, num_height * num_width, channels * patch_height * patch_width)
    
    # Generate coordinates
    rows, cols = torch.meshgrid(
        torch.arange(num_height, device=images.device),
        torch.arange(num_width, device=images.device),
        indexing="ij"
    )
    coordinates = torch.stack([rows, cols], dim=-1).reshape(-1, 2)
    return {"tokens": tokens, "coordinates": coordinates}