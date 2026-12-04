from __future__ import annotations

import torch


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def topk_mask(values: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.zeros(values.numel(), dtype=torch.bool, device=values.device)
    if values.numel() == 0:
        return mask
    finite_mask = torch.isfinite(values)
    valid_idx = torch.where(finite_mask)[0]
    if valid_idx.numel() == 0:
        return mask
    k = int(max(0, min(k, valid_idx.numel())))
    if k == 0:
        return mask
    top_local_idx = torch.topk(values[valid_idx], k=k, largest=True).indices
    mask[valid_idx[top_local_idx]] = True
    return mask


def target_tokens(total_tokens: int, keep_ratio: float) -> int:
    return max(1, min(int(total_tokens), int(round(int(total_tokens) * float(keep_ratio)))))


def mask_from_indices(n_tokens: int, indices: torch.Tensor, device: torch.device) -> torch.BoolTensor:
    mask = torch.zeros(n_tokens, dtype=torch.bool, device=device)
    if indices.numel() > 0:
        mask[indices.long()] = True
    if n_tokens > 0 and not bool(mask.any()):
        mask[0] = True
    return mask


def pairwise_cosine(features: torch.Tensor) -> torch.Tensor:
    x = l2_normalize(features.float())
    return x @ x.T


def pairwise_distance(features: torch.Tensor) -> torch.Tensor:
    sim = pairwise_cosine(features).clamp(min=-1.0, max=1.0)
    return (1.0 - sim).clamp(min=0.0)


def normalize_scores(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values
    finite = torch.isfinite(values)
    if not bool(finite.any()):
        return torch.zeros_like(values)
    out = values.clone()
    valid = values[finite]
    min_value = valid.min()
    max_value = valid.max()
    if float(max_value - min_value) < 1e-8:
        out[finite] = 1.0
    else:
        out[finite] = (valid - min_value) / (max_value - min_value)
    out[~finite] = 0.0
    return out


def topk_indices(values: torch.Tensor, k: int) -> torch.Tensor:
    if values.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    finite = torch.isfinite(values)
    valid_idx = torch.where(finite)[0]
    if valid_idx.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    k = max(0, min(int(k), int(valid_idx.numel())))
    if k == 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    local = torch.topk(values[valid_idx], k=k, largest=True).indices
    return valid_idx[local]


def slice_ids_from_coords(token_coords: torch.Tensor, n_tokens: int, device: torch.device) -> torch.Tensor:
    if token_coords.numel() == 0:
        return torch.zeros(n_tokens, dtype=torch.long, device=device)
    return token_coords[:, 0].long()


def make_meta(
    *,
    method: str,
    family: str,
    selected_mask: torch.BoolTensor,
    token_coords: torch.Tensor,
    grid_thw: torch.Tensor,
    target_keep_ratio: float,
    compression_stage: str,
    attention_source: str,
    paper_fidelity: str,
    merge_tokens: bool,
    extra: dict | None = None,
) -> dict:
    total_tokens = int(selected_mask.numel())
    if token_coords.numel() and bool(selected_mask.any()):
        kept_slices = torch.unique(token_coords[selected_mask][:, 0]).tolist()
    else:
        kept_slices = []
    total_slices = int(grid_thw[0].item()) if grid_thw.numel() else 0
    meta = {
        "method_family": family,
        "implementation_level": "strict_hulu_med_mapping",
        "compression_stage": compression_stage,
        "attention_source": attention_source,
        "paper_fidelity": paper_fidelity,
        "merge_tokens": bool(merge_tokens),
        "selected_slices": len(kept_slices),
        "selected_slice_indices": [int(x) for x in kept_slices],
        "slice_keep_ratio": float(len(kept_slices) / max(total_slices, 1)),
        "token_keep_ratio": float(selected_mask.sum().item() / max(total_tokens, 1)),
        "final_keep_ratio": float(selected_mask.sum().item() / max(total_tokens, 1)),
        "target_keep_ratio": float(target_keep_ratio),
        "actual_keep_ratio": float(selected_mask.sum().item() / max(total_tokens, 1)),
        "selector_method": method,
    }
    if extra:
        meta.update(extra)
    return meta
