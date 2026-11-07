import torch
import torch.nn.functional as F


def reference_attention(query, keys, values, pages, positions, page_size):
    length = pages.shape[1] * page_size
    logical = torch.arange(length, device=query.device)
    slots = pages[:, logical // page_size] * page_size + logical % page_size
    mask = logical[None, None, None, :] <= positions[:, None, None, None]
    result = F.scaled_dot_product_attention(
        query.unsqueeze(2), keys[slots].transpose(1, 2), values[slots].transpose(1, 2),
        attn_mask=mask, enable_gqa=query.shape[1] != keys.shape[1],
    )
    return result.squeeze(2)
