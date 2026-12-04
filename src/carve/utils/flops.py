from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class HuluFlopsSpec:
    vision_hidden_size: int
    vision_intermediate_size: int
    vision_num_hidden_layers: int
    vision_patch_size: int
    vision_num_channels: int
    llm_hidden_size: int
    llm_intermediate_size: int
    llm_num_hidden_layers: int
    llm_num_attention_heads: int
    llm_num_key_value_heads: int
    projector_type: str
    projector_depth: int


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _projector_depth(projector_type: str) -> int:
    text = str(projector_type or "").strip().lower()
    if text == "linear":
        return 1
    match = re.match(r"^mlp(\d+)x_gelu$", text)
    if match is not None:
        return max(int(match.group(1)), 1)
    return 0


def build_hulu_flops_spec(model) -> HuluFlopsSpec:
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Unable to build FLOPs spec: model.config is missing.")
    text_config = getattr(config, "text_config", None)
    vision_config = getattr(config, "vision_encoder_config", None)
    if vision_config is None:
        vision_config = getattr(config, "vision_config", None)
    if vision_config is None:
        raise ValueError("Unable to build FLOPs spec: vision encoder config is missing.")

    projector_type = str(getattr(config, "mm_projector_type", "linear") or "linear")
    if not projector_type or projector_type == "none":
        vision_out_hidden_size = _safe_int(getattr(vision_config, "out_hidden_size", 0))
        vision_hidden_size = _safe_int(getattr(vision_config, "hidden_size", 0))
        if vision_out_hidden_size > 0 and vision_out_hidden_size != vision_hidden_size:
            projector_type = "linear"
        else:
            projector_type = ""
    llm_hidden_size = _safe_int(getattr(config, "hidden_size", 0))
    if llm_hidden_size <= 0 and text_config is not None:
        llm_hidden_size = _safe_int(getattr(text_config, "hidden_size", 0))
    llm_intermediate_size = _safe_int(getattr(config, "intermediate_size", 0))
    if llm_intermediate_size <= 0 and text_config is not None:
        llm_intermediate_size = _safe_int(getattr(text_config, "intermediate_size", 0))
    llm_num_hidden_layers = _safe_int(getattr(config, "num_hidden_layers", 0))
    if llm_num_hidden_layers <= 0 and text_config is not None:
        llm_num_hidden_layers = _safe_int(getattr(text_config, "num_hidden_layers", 0))
    llm_num_attention_heads = _safe_int(getattr(config, "num_attention_heads", 0))
    if llm_num_attention_heads <= 0 and text_config is not None:
        llm_num_attention_heads = _safe_int(getattr(text_config, "num_attention_heads", 0))
    llm_num_key_value_heads = _safe_int(
        getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 0))
    )
    if llm_num_key_value_heads <= 0 and text_config is not None:
        llm_num_key_value_heads = _safe_int(
            getattr(text_config, "num_key_value_heads", getattr(text_config, "num_attention_heads", 0))
        )
    return HuluFlopsSpec(
        vision_hidden_size=_safe_int(getattr(vision_config, "hidden_size", 0)),
        vision_intermediate_size=_safe_int(getattr(vision_config, "intermediate_size", 0)),
        vision_num_hidden_layers=_safe_int(
            getattr(vision_config, "num_hidden_layers", getattr(vision_config, "depth", 0))
        ),
        vision_patch_size=_safe_int(getattr(vision_config, "patch_size", 14), 14),
        vision_num_channels=_safe_int(
            getattr(vision_config, "num_channels", getattr(vision_config, "in_channels", 3)),
            3,
        ),
        llm_hidden_size=llm_hidden_size,
        llm_intermediate_size=llm_intermediate_size,
        llm_num_hidden_layers=llm_num_hidden_layers,
        llm_num_attention_heads=llm_num_attention_heads,
        llm_num_key_value_heads=llm_num_key_value_heads,
        projector_type=projector_type,
        projector_depth=_projector_depth(projector_type),
    )


def _linear_flops(tokens: int, in_dim: int, out_dim: int) -> float:
    t = max(int(tokens), 0)
    if t <= 0 or in_dim <= 0 or out_dim <= 0:
        return 0.0
    return float(2.0 * t * in_dim * out_dim)


def _vision_encoder_flops(
    spec: HuluFlopsSpec,
    pre_merge_visual_tokens: int,
    pre_merge_visual_tokens_sq_sum: int = 0,
) -> float:
    n = max(int(pre_merge_visual_tokens), 0)
    if n <= 0:
        return 0.0
    d = int(spec.vision_hidden_size)
    i = int(spec.vision_intermediate_size)
    patch_dim = int(spec.vision_patch_size) * int(spec.vision_patch_size) * int(spec.vision_num_channels)
    patch_embed = _linear_flops(n, patch_dim, d)
    # Vision encoder attention is block-diagonal per frame/image (cu_seqlens), so
    # attention FLOPs scale as sum_i n_i^2, not (sum_i n_i)^2.
    n_sq_sum = max(int(pre_merge_visual_tokens_sq_sum), 0)
    if n_sq_sum <= 0:
        n_sq_sum = n * n
    per_layer = (
        4.0 * _linear_flops(n, d, d)
        + float(4.0 * n_sq_sum * d)
        + _linear_flops(n, d, i)
        + _linear_flops(n, i, d)
    )
    return float(patch_embed + int(spec.vision_num_hidden_layers) * per_layer)


def _projector_flops(spec: HuluFlopsSpec, tokens: int) -> float:
    n = max(int(tokens), 0)
    if n <= 0:
        return 0.0
    depth = max(int(spec.projector_depth), 0)
    if depth <= 0:
        return 0.0
    vision_d = int(spec.vision_hidden_size)
    llm_d = int(spec.llm_hidden_size)
    total = _linear_flops(n, vision_d, llm_d)
    for _ in range(1, depth):
        total += _linear_flops(n, llm_d, llm_d)
    return float(total)


def _llm_qwen2_prefill_flops(spec: HuluFlopsSpec, prompt_tokens: int) -> float:
    s = max(int(prompt_tokens), 0)
    if s <= 0:
        return 0.0
    d = int(spec.llm_hidden_size)
    i = int(spec.llm_intermediate_size)
    kv_heads = max(int(spec.llm_num_key_value_heads), 1)
    attn_heads = max(int(spec.llm_num_attention_heads), 1)
    kv_dim = int(d * kv_heads / attn_heads)
    per_layer = (
        _linear_flops(s, d, d)
        + _linear_flops(s, d, kv_dim)
        + _linear_flops(s, d, kv_dim)
        + _linear_flops(s, d, d)
        + float(4.0 * s * s * d)
        + _linear_flops(s, d, i)
        + _linear_flops(s, d, i)
        + _linear_flops(s, i, d)
    )
    return float(int(spec.llm_num_hidden_layers) * per_layer)


def _llm_qwen2_decode_flops(spec: HuluFlopsSpec, prompt_tokens: int, generated_tokens: int) -> float:
    p = max(int(prompt_tokens), 0)
    g = max(int(generated_tokens), 0)
    if g <= 0:
        return 0.0
    d = int(spec.llm_hidden_size)
    i = int(spec.llm_intermediate_size)
    kv_heads = max(int(spec.llm_num_key_value_heads), 1)
    attn_heads = max(int(spec.llm_num_attention_heads), 1)
    kv_dim = int(d * kv_heads / attn_heads)
    per_step_static = (
        _linear_flops(1, d, d)
        + _linear_flops(1, d, kv_dim)
        + _linear_flops(1, d, kv_dim)
        + _linear_flops(1, d, d)
        + _linear_flops(1, d, i)
        + _linear_flops(1, d, i)
        + _linear_flops(1, i, d)
    )
    # Step j attends to prompt + j previous generated tokens.
    context_sum = float(g * p + (g * (g - 1)) / 2.0)
    per_layer_total = float(g * per_step_static + 4.0 * d * context_sum)
    return float(int(spec.llm_num_hidden_layers) * per_layer_total)


def estimate_hulu_flops(
    spec: HuluFlopsSpec,
    *,
    pre_merge_visual_tokens: int,
    pre_merge_visual_tokens_sq_sum: int = 0,
    post_merge_visual_tokens: int,
    selected_tokens: int,
    llm_prompt_tokens_after_compression: int,
    generated_tokens: int,
    projector_reencode_tokens: int = 0,
) -> dict[str, float | bool | str]:
    vision_encoder_flops = _vision_encoder_flops(
        spec, pre_merge_visual_tokens, pre_merge_visual_tokens_sq_sum
    )
    mm_projector_flops = _projector_flops(spec, post_merge_visual_tokens)
    projector_reencode_flops = _projector_flops(spec, projector_reencode_tokens)
    llm_prefill_flops = _llm_qwen2_prefill_flops(spec, llm_prompt_tokens_after_compression)
    llm_decode_flops = _llm_qwen2_decode_flops(spec, llm_prompt_tokens_after_compression, generated_tokens)
    total_flops = float(
        vision_encoder_flops
        + mm_projector_flops
        + projector_reencode_flops
        + llm_prefill_flops
        + llm_decode_flops
    )

    def _tflops(value: float) -> float:
        return float(value / 1.0e12)

    return {
        "estimated_flops_available": True,
        "estimated_flops_formula": (
            "backbone_forward_only_excludes_selector_python_and_lm_head;"
            " includes vision_encoder + mm_projector + optional_projector_reencode + llm_prefill + llm_decode"
        ),
        "estimated_primary_flops_formula": (
            "llm_prefill_only_for_cross_paper_comparison;"
            " aligned to token-pruning papers that report transformer-prefill FLOPs as the primary metric"
        ),
        "estimated_vision_encoder_flops": float(vision_encoder_flops),
        "estimated_mm_projector_flops": float(mm_projector_flops),
        "estimated_projector_reencode_flops": float(projector_reencode_flops),
        "estimated_llm_prefill_flops": float(llm_prefill_flops),
        "estimated_llm_decode_flops": float(llm_decode_flops),
        "estimated_total_flops": float(total_flops),
        "estimated_backbone_proxy_flops": float(total_flops),
        "estimated_vision_encoder_tflops": _tflops(vision_encoder_flops),
        "estimated_mm_projector_tflops": _tflops(mm_projector_flops),
        "estimated_projector_reencode_tflops": _tflops(projector_reencode_flops),
        "estimated_llm_prefill_tflops": _tflops(llm_prefill_flops),
        "estimated_llm_decode_tflops": _tflops(llm_decode_flops),
        "estimated_primary_tflops": _tflops(llm_prefill_flops),
        "estimated_total_tflops": _tflops(total_flops),
        "estimated_backbone_proxy_tflops": _tflops(total_flops),
        "estimated_visual_total_tflops": _tflops(vision_encoder_flops + mm_projector_flops + projector_reencode_flops),
        "estimated_llm_total_tflops": _tflops(llm_prefill_flops + llm_decode_flops),
        "estimated_selected_tokens_for_flops": int(max(int(selected_tokens), 0)),
        "estimated_prompt_tokens_for_flops": int(max(int(llm_prompt_tokens_after_compression), 0)),
        "estimated_generated_tokens_for_flops": int(max(int(generated_tokens), 0)),
    }
