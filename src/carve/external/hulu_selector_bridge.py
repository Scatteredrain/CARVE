from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from carve.methods import SelectorContext, SelectorOutput
from carve.methods.carve import CARVEConfig, select_carve
from carve.methods.carve_fast import select_carve_fast

EXTERNAL_HULU_SELECTOR_METHODS = {
    "carve",
    "carve_fast",
}

SLICE_WISE_TRANSFER_METHODS: set[str] = set()

SCOPE_OFFICIAL_LAYER_INDEX = -2
SCOPE_OFFICIAL_MERGE_REDUCE = "mean"


@dataclass(frozen=True)
class ExternalHuluSelectorConfig:
    method: str
    keep_ratio: float = 0.2
    transfer_mode: str = "3d_global"
    # carve knobs
    carve_rho: float = 0.25
    carve_tau: float = 1.0
    carve_L_min: int = 2
    carve_L_max: int = 8
    carve_delta: int = 1
    carve_b1: float = 1.0
    carve_b2: float = 1.0
    carve_b3: float = 0.5
    carve_beta_temp: float = 4.0
    carve_K_min: int = 1
    carve_drop_size_term: bool = False
    carve_drop_transition_pin: bool = False
    carve_force_uniform_windows: bool = False
    carve_disable_merge: bool = False
    carve_merge_ignore_window: bool = False
    carve_force_grid_ctx: bool = False
    carve_detail_att_w: float = 0.0
    carve_target_tokens_per_slice: int = 32
    carve_theta_merge: float = 0.1
    carve_gamma_q: float = 0.9
    carve_eta: float = 0.6
    carve_boundary_down: float = 0.3
    carve_nms_r: int = 2
    carve_kappa: int = 2
    carve_weighted_merge: bool = True
    carve_merge_tau: float = 0.1
    carve_merge_basis: str = "feature"
    carve_zeta: float = 0.0
    carve_use_attention: bool = True
    carve_att_w: float = 1.0
    carve_use_query_guidance: bool = False
    carve_q_pool: str = "topk_mean"
    carve_q_topk: int = 8
    carve_w_qrel: float = 1.0
    carve_w_change: float = 1.0
    carve_window_agg: str = "q90"
    carve_slice_coverage: float = 0.5
    carve_min_skip_ratio: float = 0.0
    carve_use_soft_alloc: bool = False
    carve_soft_rho_min: float = 0.25
    carve_soft_w_change: float = 1.0
    carve_soft_w_res: float = 0.5
    carve_soft_temp: float = 1.0
    carve_soft_coverage: float = 0.5
    carve_soft_res_edge_debias: bool = True
    # baseline selector knobs (accepted for wrapper compatibility)
    fopru_strategy: str = "rank"
    scope_alpha: float = 1.0
    scope_combine_mode: str = "multi"
    scope_saliency_axis: str = "column"
    fastvid_dyseg_c: int = 8
    fastvid_dyseg_tau: float = 0.84
    fastvid_dyseg_ignore: float = 0.95
    fastvid_stprune_d: float = 0.4
    fastvid_dtm_p: int = 4
    fastvid_dtm_beta: float = 0.6
    flashvid_alpha: float = 0.7
    flashvid_token_selection_method: str = "attn_div"
    flashvid_temporal_threshold: float = 0.8
    flashvid_do_segment: bool = True
    flashvid_segment_threshold: float = 0.9
    flashvid_min_segment_num: int = 8
    flashvid_complementary_segment: bool = True
    flashvid_expansion: float = 1.0
    flashvid_cluster_max_k: int = 7
    visionzip_dominant_ratio: float = 0.65
    visionzip_contextual_ratio: float = 0.05
    react_delta_sup: float = 0.85
    react_eta: float = 2.0
    react_rho_detail: float = 0.10
    react_pf_w1: float = 1.0
    react_pf_w2: float = 0.3
    react_pf_w3: float = 0.5
    react_pf_w4: float = 0.2
    react_v3_ctx_w1: float = 1.0
    react_v3_ctx_w2: float = 0.5
    react_v3_ctx_w3: float = 0.2
    react_v3_ctx_w4: float = 0.3
    react_v3_merge_enabled: bool = True
    react_v6_ctx_w1: float = 0.0
    react_v6_window_use_saliency: bool = True
    react_v6_alloc_base_plus_bonus: bool = True
    react_v6_merge_enabled: bool = True
    react_v6_merge_soft: bool = True
    react_v7_adaptive_windows: bool = True
    react_v7_redundancy_tau: float = 1.0
    react_v7_merge_enabled: bool = True
    react_v7_merge_soft: bool = True
    react_v7_alloc_base_plus_bonus: bool = True
    carve_simplified_tau: float = 1.0
    carve_simplified_L_min: int = 2
    carve_simplified_key_slices_per_window: int = 1
    carve_simplified_merge_threshold: float = 0.8
    carve_simplified_residual_quantile: float = 0.9
    carve_simplified_lambda_attention: float = 1.0
    carve_simplified_lambda_residual: float = 1.0
    carve_simplified_merge_temperature: float = 0.1
    carve_simplified_disable_transition: bool = False
    carve_dominant_window_tau: float = 1.0
    carve_dominant_L_min: int = 2
    carve_dominant_detail_ratio: float = 0.25
    carve_dominant_merge_threshold: float = 0.8
    carve_dominant_residual_quantile: float = 0.9
    carve_dominant_merge_temperature: float = 0.1
    carve_dominant_disable_transition: bool = True
    carve_dominant_window_signal: str = "feature"
    carve_dominant_merge_metric: str = "feature"


def _resolve_device(*tensors: torch.Tensor | None) -> torch.device:
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            return tensor.device
    return torch.device("cpu")


def _normalize_transfer_mode(value: str | None) -> str:
    mode = str(value or "3d_global").strip().lower()
    if mode in {"slice", "slice_wise", "slice-wise", "2d", "2d_slice", "2d-slice"}:
        return "2d_slice"
    return "3d_global"


def _merge_patch_scores(values: torch.Tensor, merge_size: int, reduce: str = "mean") -> torch.Tensor:
    reduce_mode = str(reduce).strip().lower()
    merge = max(int(merge_size), 1)
    if merge <= 1 or values.numel() == 0:
        return values.reshape(-1)
    group = merge * merge
    usable = int(values.numel() // group) * group
    if usable <= 0:
        return values.reshape(-1)
    merged = values[:usable].reshape(usable // group, group)
    if reduce_mode == "amax":
        merged = merged.amax(dim=-1)
    else:
        merged = merged.mean(dim=-1)
    if usable == int(values.numel()):
        return merged
    return torch.cat([merged, values[usable:].reshape(-1)], dim=0)


def _merge_patch_keys(keys: torch.Tensor, merge_size: int) -> torch.Tensor:
    merge = max(int(merge_size), 1)
    if merge <= 1 or keys.numel() == 0:
        return keys
    group = merge * merge
    seq_len = int(keys.shape[-2])
    usable = int(seq_len // group) * group
    if usable <= 0:
        return keys
    prefix = keys[..., :usable, :].reshape(*keys.shape[:-2], usable // group, group, keys.shape[-1]).mean(dim=-2)
    if usable == seq_len:
        return prefix
    tail = keys[..., usable:, :]
    return torch.cat([prefix, tail], dim=-2)


def _iter_frame_tensors(values: Sequence[torch.Tensor] | torch.Tensor | None) -> list[torch.Tensor]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        if values.ndim == 0:
            return [values]
        return [frame for frame in values]
    return [frame for frame in values if isinstance(frame, torch.Tensor)]


def build_hulu_attention_summary_from_logits(
    *,
    attn_logits: Sequence[torch.Tensor] | torch.Tensor | None,
    frame_merge_sizes: Sequence[int] | torch.Tensor | None,
    mm_features: torch.Tensor,
    attn_key: Sequence[torch.Tensor] | torch.Tensor | None = None,
    layer_index: int = -1,
    merge_reduce: str = "mean",
) -> dict:
    device = _resolve_device(mm_features)
    frame_logits_list = _iter_frame_tensors(attn_logits)
    frame_keys_list = _iter_frame_tensors(attn_key)
    if isinstance(frame_merge_sizes, torch.Tensor):
        merge_sizes = [int(x.item()) for x in frame_merge_sizes.reshape(-1)]
    elif frame_merge_sizes is None:
        merge_sizes = [1 for _ in frame_logits_list]
    else:
        merge_sizes = [int(x) for x in frame_merge_sizes]
    if len(merge_sizes) < len(frame_logits_list):
        merge_sizes.extend([1] * (len(frame_logits_list) - len(merge_sizes)))

    column_scores: list[torch.Tensor] = []
    row_scores: list[torch.Tensor] = []
    row_entropies: list[torch.Tensor] = []
    merged_keys: list[torch.Tensor] = []

    for frame_idx, frame_logits in enumerate(frame_logits_list):
        frame = frame_logits.to(device=device, dtype=torch.float32)
        if frame.ndim >= 3:
            mean_weights = frame.mean(dim=0)
        elif frame.ndim == 2:
            mean_weights = frame
        elif frame.ndim == 1:
            mean_weights = None
        else:
            continue
        merge_size = merge_sizes[frame_idx]
        if mean_weights is None:
            column_scores.append(_merge_patch_scores(frame.reshape(-1), merge_size, reduce=merge_reduce))
            row_scores.append(_merge_patch_scores(frame.reshape(-1), merge_size, reduce=merge_reduce))
            row_entropies.append(torch.zeros_like(column_scores[-1]))
        else:
            column_scores.append(_merge_patch_scores(mean_weights.mean(dim=0), merge_size, reduce=merge_reduce))
            row_scores.append(_merge_patch_scores(mean_weights.amax(dim=1), merge_size, reduce=merge_reduce))
            entropy = -(mean_weights.clamp_min(1e-12) * torch.log(mean_weights.clamp_min(1e-12))).sum(dim=1)
            row_entropies.append(_merge_patch_scores(entropy, merge_size, reduce="mean"))
        if frame_idx < len(frame_keys_list):
            merged_key = _merge_patch_keys(frame_keys_list[frame_idx].to(device=device), merge_size)
            if merged_key.ndim >= 3:
                merged_key = merged_key.mean(dim=0)
            merged_keys.append(merged_key.reshape(-1, merged_key.shape[-1]))

    n_tokens = int(mm_features.shape[0])
    if column_scores:
        column_score = torch.cat(column_scores, dim=0)[:n_tokens]
        row_score = torch.cat(row_scores, dim=0)[:n_tokens]
        row_entropy = torch.cat(row_entropies, dim=0)[:n_tokens]
    else:
        fallback = mm_features.float().norm(dim=-1)
        column_score = fallback
        row_score = fallback
        row_entropy = torch.zeros_like(fallback)

    column_score = column_score.to(device=device, dtype=torch.float32)
    row_score = row_score.to(device=device, dtype=torch.float32)
    row_entropy = row_entropy.to(device=device, dtype=torch.float32)
    artifact = {
        "column_score": column_score,
        "row_score": row_score,
        "row_entropy": row_entropy,
        "column_variance": float(torch.var(column_score, unbiased=False).item()) if column_score.numel() > 0 else 0.0,
        "row_variance": float(torch.var(row_score, unbiased=False).item()) if row_score.numel() > 0 else 0.0,
        "entropy_raw": float(row_entropy.mean().item()) if row_entropy.numel() > 0 else 0.0,
        "token_features": mm_features,
        "num_tokens": n_tokens,
        "layer_index": int(layer_index),
        "merge_reduce": str(merge_reduce).strip().lower(),
    }
    if merged_keys:
        artifact["attn_key"] = torch.cat(merged_keys, dim=0)[:n_tokens]
        artifact["attn_key_reduce"] = "mean"
    return artifact


def _dispatch_selector_on_context(
    *,
    method: str,
    ctx: SelectorContext,
    config: ExternalHuluSelectorConfig,
) -> SelectorOutput:
    if method in ("carve", "carve_fast"):
        _carve_cfg = CARVEConfig(
            rho=config.carve_rho,
            tau=config.carve_tau,
            L_min=config.carve_L_min,
            L_max=config.carve_L_max,
            delta=config.carve_delta,
            b1=config.carve_b1,
            b2=config.carve_b2,
            b3=config.carve_b3,
            beta_temp=config.carve_beta_temp,
            K_min=config.carve_K_min,
            drop_size_term=config.carve_drop_size_term,
            drop_transition_pin=config.carve_drop_transition_pin,
            force_uniform_windows=config.carve_force_uniform_windows,
            disable_merge=config.carve_disable_merge,
            merge_ignore_window=config.carve_merge_ignore_window,
            force_grid_ctx=config.carve_force_grid_ctx,
            detail_att_w=config.carve_detail_att_w,
            target_tokens_per_slice=config.carve_target_tokens_per_slice,
            theta_merge=config.carve_theta_merge,
            gamma_q=config.carve_gamma_q,
            eta=config.carve_eta,
            boundary_down=config.carve_boundary_down,
            nms_r=config.carve_nms_r,
            kappa=config.carve_kappa,
            weighted_merge=config.carve_weighted_merge,
            merge_tau=config.carve_merge_tau,
            merge_basis=config.carve_merge_basis,
            zeta=config.carve_zeta,
            use_attention=config.carve_use_attention,
            att_w=config.carve_att_w,
            use_query_guidance=config.carve_use_query_guidance,
            q_pool=config.carve_q_pool,
            q_topk=config.carve_q_topk,
            w_qrel=config.carve_w_qrel,
            w_change=config.carve_w_change,
            window_agg=config.carve_window_agg,
            slice_coverage=config.carve_slice_coverage,
            min_skip_ratio=config.carve_min_skip_ratio,
            use_soft_alloc=config.carve_use_soft_alloc,
            soft_rho_min=config.carve_soft_rho_min,
            soft_w_change=config.carve_soft_w_change,
            soft_w_res=config.carve_soft_w_res,
            soft_temp=config.carve_soft_temp,
            soft_coverage=config.carve_soft_coverage,
            soft_res_edge_debias=config.carve_soft_res_edge_debias,
        )
        if method == "carve_fast":
            return select_carve_fast(ctx, _carve_cfg)
        return select_carve(ctx, _carve_cfg)
    raise ValueError(f"Unsupported external Hulu selector method: {method}")


def dispatch_hulu_selector(
    *,
    config: ExternalHuluSelectorConfig,
    raw_features: torch.Tensor,
    mm_features: torch.Tensor,
    token_coords: torch.Tensor,
    grid_thw: torch.Tensor,
    text_embeddings: torch.Tensor | None = None,
    attention_summary: dict | None = None,
    question_text: str | None = None,
    phrase_embeddings: torch.Tensor | None = None,
    phrase_types: list[str] | None = None,
    pixel_inter_slice_change: torch.Tensor | None = None,
) -> SelectorOutput:
    method = str(config.method).strip().lower()
    if method not in EXTERNAL_HULU_SELECTOR_METHODS:
        raise ValueError(f"Unsupported external Hulu selector method: {method}")
    raw_features = raw_features if raw_features is not None else mm_features
    base_ctx = SelectorContext(
        raw_features=raw_features,
        mm_features=mm_features,
        token_coords=token_coords,
        grid_thw=grid_thw,
        target_keep_ratio=float(config.keep_ratio),
        attention_summary=attention_summary,
        text_condition_embedding=None,
        question_text=question_text,
        phrase_embeddings=phrase_embeddings,
        phrase_types=phrase_types,
        pixel_inter_slice_change=pixel_inter_slice_change,
    )
    output = _dispatch_selector_on_context(method=method, ctx=base_ctx, config=config)
    meta = dict(output.meta or {})
    meta.setdefault("transfer_mode", "3d_global")
    meta.setdefault("transfer_family", "3d_global_adaptation")
    meta.setdefault("transfer_granularity", "global_token_pool")
    meta.setdefault("slice_budget_policy", "none_global_topk")
    return SelectorOutput(
        selected_mask=output.selected_mask,
        meta=meta,
        compressed_raw_features=output.compressed_raw_features,
    )


__all__ = [
    "EXTERNAL_HULU_SELECTOR_METHODS",
    "ExternalHuluSelectorConfig",
    "SCOPE_OFFICIAL_LAYER_INDEX",
    "SCOPE_OFFICIAL_MERGE_REDUCE",
    "SLICE_WISE_TRANSFER_METHODS",
    "build_hulu_attention_summary_from_logits",
    "dispatch_hulu_selector",
]
