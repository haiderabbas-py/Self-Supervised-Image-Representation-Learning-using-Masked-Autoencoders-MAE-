
import torch

def patchify(images, patch_size):
    B, C, H, W = images.shape
    patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.contiguous().view(B, C, -1, patch_size, patch_size)
    return patches

def random_mask(patches, mask_ratio=0.75):
    B, C, N, P1, P2 = patches.shape
    num_mask = int(N * mask_ratio)

    mask = torch.rand(B, N).argsort(dim=1)
    masked_idx = mask[:, :num_mask]

    return masked_idx
