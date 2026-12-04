from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import torch

from .registry import (
    ALL_RUNTIME_METHODS,
    BENCHMARK_SPECS,
    MODEL_SPECS,
    RUNTIME_MODEL_NOTES,
    RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL,
    RUNTIME_SUPPORTED_METHODS_BY_MODEL,
)
from .reporting import build_task_specific_summary, summarize_rows, write_report_md, write_results_jsonl
from .tasks import PreparedRunSample, build_messages, prepare_samples


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/methods/runtime.json"

DEFAULT_AMOSMM_REPORT_MANIFEST = os.environ.get(
    "CARVE_AMOSMM_REPORT_MANIFEST",
    "",
)
DEFAULT_AMOSMM_IMAGE_ROOT = os.environ.get(
    "CARVE_AMOSMM_IMAGE_ROOT",
    "",
)


METHOD_CHOICES = list(ALL_RUNTIME_METHODS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified benchmark runner for 3D medical MLLM evaluation and token compression.")
    parser.add_argument("--benchmark-key", type=str, required=True, choices=sorted(BENCHMARK_SPECS))
    parser.add_argument("--model-key", type=str, default="hulumed-7b", choices=sorted(MODEL_SPECS))
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--method", type=str, required=True, choices=METHOD_CHOICES)
    parser.add_argument("--manifest-json", type=str, default="")
    parser.add_argument("--image-root", type=str, default="")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--warmup-samples", type=int, default=3)
    parser.add_argument("--max-image-num", type=int, default=32)
    parser.add_argument("--processor-max-tokens", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--max-resolution", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=-1)
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument("--measure-flops", action="store_true")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--save-analysis-artifacts", action="store_true")
    parser.add_argument("--visualization-max-slices", type=int, default=8)
    parser.add_argument("--visualization-sample-limit", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--transfer-mode", type=str, default="auto", choices=["auto", "3d_global"])
    return parser.parse_args()


def _apply_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not args.manifest_json:
        args.manifest_json = DEFAULT_AMOSMM_REPORT_MANIFEST
    if not args.image_root:
        args.image_root = DEFAULT_AMOSMM_IMAGE_ROOT
    if args.max_new_tokens < 0:
        args.max_new_tokens = 1024
    if float(args.repetition_penalty) == 1.0:
        args.repetition_penalty = 1.05
    args.report_metric_mode = "unified"
    return args


def _validate_specs(args: argparse.Namespace) -> None:
    benchmark_spec = BENCHMARK_SPECS[args.benchmark_key]
    if not benchmark_spec.implemented:
        raise NotImplementedError(
            f"Benchmark '{args.benchmark_key}' is registered as a placeholder and is not implemented yet."
        )
    model_spec = MODEL_SPECS[args.model_key]
    if not model_spec.implemented:
        raise NotImplementedError(
            f"Model '{args.model_key}' is registered as a placeholder and is not implemented yet."
        )
    if not args.model_name:
        args.model_name = model_spec.model_name
    supported_benchmarks = RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL.get(args.model_key, ())
    if args.benchmark_key not in supported_benchmarks:
        note = RUNTIME_MODEL_NOTES.get(args.model_key, "").strip()
        extra = f" {note}" if note else ""
        raise NotImplementedError(
            f"Unified benchmark runtime does not support benchmark '{args.benchmark_key}' with model "
            f"'{args.model_key}' yet.{extra}"
        )
    supported_methods = RUNTIME_SUPPORTED_METHODS_BY_MODEL.get(args.model_key, ())
    if args.method not in supported_methods:
        note = RUNTIME_MODEL_NOTES.get(args.model_key, "").strip()
        extra = f" {note}" if note else ""
        raise NotImplementedError(
            f"Unified benchmark runtime does not support method '{args.method}' with model "
            f"'{args.model_key}' yet.{extra}"
        )
    if not str(args.model_path or "").strip():
        raise ValueError(
            "Missing --model-path. Set it explicitly or provide the matching "
            "CARVE_*_MODEL_PATH environment variable through the launcher."
        )
    if bool(getattr(args, "save_analysis_artifacts", False)) and int(args.batch_size) != 1:
        raise ValueError("--save-analysis-artifacts currently requires --batch-size 1 to preserve per-sample artifacts.")
    if not str(args.manifest_json or "").strip():
        raise ValueError(
            "AMOS-MM report requires --manifest-json or "
            "CARVE_AMOSMM_REPORT_MANIFEST."
        )
    if not str(args.image_root or "").strip():
        raise ValueError(
            "AMOS-MM report requires --image-root or CARVE_AMOSMM_IMAGE_ROOT."
        )


def load_runtime_model(args: argparse.Namespace):
    from carve.backbones import load_model

    return load_model(args)


def _frame_to_pil(frame: Any) -> Image.Image:
    import numpy as np
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    array = np.asarray(frame)
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _load_visualization_frames(model, sample: PreparedRunSample) -> list[Image.Image]:
    from PIL import Image

    image_source = sample.input_images
    if isinstance(image_source, list) and image_source and isinstance(image_source[0], Image.Image):
        return [image.convert("RGB") for image in image_source]
    if isinstance(image_source, list) and image_source and isinstance(image_source[0], str):
        frames: list[Image.Image] = []
        for path in image_source:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return frames
    if isinstance(image_source, str):
        processor = getattr(model, "processor", None)
        if processor is not None and hasattr(processor, "load_video"):
            try:
                frames, _ = processor.load_video(image_source)
                return [_frame_to_pil(frame) for frame in frames]
            except Exception:
                pass
        try:
            from carve.io import load_video

            max_frames = int(getattr(model, "max_frames", 0) or 0)
            frames, _ = load_video(image_source, fps=1, max_frames=max_frames if max_frames > 0 else None)
            if len(frames) > 0:
                return [_frame_to_pil(frame) for frame in frames]
        except Exception:
            pass
        path = Path(image_source)
        if path.is_dir():
            frames = []
            for child in sorted(path.iterdir()):
                if child.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                with Image.open(child) as image:
                    frames.append(image.convert("RGB"))
            return frames
        if path.is_file():
            with Image.open(path) as image:
                return [image.convert("RGB")]
    return []


def _normalize_outputs(raw_outputs: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(raw_outputs, tuple):
        predictions, compose_rates = raw_outputs
    else:
        predictions, compose_rates = raw_outputs, None
    predictions = list(predictions or [])
    if compose_rates is None:
        return predictions, [{} for _ in predictions]
    compose_list = list(compose_rates)
    if len(compose_list) != len(predictions):
        return predictions, [{} for _ in predictions]
    normalized: list[dict[str, Any]] = []
    for item in compose_list:
        normalized.append(item if isinstance(item, dict) else {})
    return predictions, normalized


def _resolve_visual_token_keep_ratio(compose: dict[str, Any]) -> float:
    data = compose or {}
    candidate = data.get("candidate_visual_tokens", data.get("post_merge_visual_tokens"))
    selected = data.get("selected_visual_tokens", candidate)
    try:
        candidate_value = int(candidate) if candidate is not None else None
    except Exception:
        candidate_value = None
    try:
        selected_value = int(selected) if selected is not None else None
    except Exception:
        selected_value = None
    if candidate_value is not None and selected_value is not None and candidate_value > 0:
        return float(selected_value) / float(candidate_value)
    if "visual_token_keep_ratio" in data:
        try:
            return float(data.get("visual_token_keep_ratio", 1.0))
        except Exception:
            pass
    if "select_rate" in data:
        try:
            return float(data.get("select_rate", 1.0))
        except Exception:
            pass
    return 0.0 if candidate_value == 0 else 1.0


def _build_row(args: argparse.Namespace, sample: PreparedRunSample, raw_text: str, compose: dict[str, Any]) -> dict[str, Any]:
    from carve.metrics import evaluate_prediction

    metrics = evaluate_prediction(sample.source_row, raw_text, report_metric_mode=args.report_metric_mode)
    compose = compose or {}
    transfer_mode = str(compose.get("transfer_mode", getattr(args, "transfer_mode", "3d_global")) or "3d_global")
    row = {
        "benchmark_key": args.benchmark_key,
        "task_key": sample.task_key,
        "sample_id": sample.sample_id,
        "volume_stem": sample.volume_stem,
        "question": sample.question,
        "answer": sample.answer,
        "answer_choice": sample.answer_choice,
        "choices": sample.choices,
        "question_type": sample.question_type,
        "raw_output": raw_text,
        "compression_rate": float(compose.get("compression_rate", 1.0)),
        "dyn_token_rate": float(compose.get("dyn_token_rate", 1.0)),
        "select_rate": float(compose.get("select_rate", 1.0)),
        "visual_token_keep_ratio": float(_resolve_visual_token_keep_ratio(compose)),
        "transfer_mode": transfer_mode,
        "transfer_family": compose.get("transfer_family", "slice_wise_2d_transfer" if transfer_mode == "2d_slice" else "3d_global_adaptation"),
        "transfer_granularity": compose.get("transfer_granularity", "per_slice_then_merge" if transfer_mode == "2d_slice" else "global_token_pool"),
        "slice_budget_policy": compose.get("slice_budget_policy", "proportional_largest_remainder" if transfer_mode == "2d_slice" else "none_global_topk"),
        "effective_inference_batch_size": 1,
    }
    row.update(metrics)
    optional_numeric_keys = (
        "latency_ms",
        "generate_total_ms",
        "model_generate_ms",
        "input_preparation_ms",
        "multimodal_other_ms",
        "llm_generate_ms",
        "end_to_end_latency_ms",
        "latency_stage_sum_ms",
        "latency_stage_1_input_preparation_ms",
        "latency_stage_2_vision_encode_ms",
        "latency_stage_3_selector_ms",
        "latency_stage_4_compress_tokens_ms",
        "latency_stage_5_embed_fuse_ms",
        "latency_stage_6_multimodal_other_ms",
        "latency_stage_7_llm_generate_ms",
        "generated_tokens",
        "memory_allocated_before_mb",
        "memory_allocated_after_mb",
        "peak_memory_allocated_mb",
        "sum_memory_allocated_before_mb",
        "sum_memory_allocated_after_mb",
        "sum_peak_memory_allocated_mb",
        "max_device_memory_allocated_before_mb",
        "max_device_memory_allocated_after_mb",
        "max_device_peak_memory_allocated_mb",
        "preferred_peak_memory_allocated_mb",
        "memory_allocated_delta_mb",
        "sum_memory_allocated_delta_mb",
        "peak_memory_allocated_delta_mb",
        "max_device_memory_allocated_delta_mb",
        "max_device_peak_memory_allocated_delta_mb",
        "estimated_primary_tflops",
        "estimated_total_tflops",
        "estimated_backbone_proxy_tflops",
        "vision_encode_ms",
        "selector_ms",
        "compress_tokens_ms",
        "embed_fuse_ms",
        "prepare_multimodal_ms",
        "frame_load_ms",
        "processor_ms",
        "move_inputs_ms",
        "flashvid_segment_ms",
        "flashvid_score_ms",
        "flashvid_temporal_merge_ms",
        "flashvid_cluster_ms",
        "flashvid_final_budget_align_ms",
        "carve_simplified_selected_key_tokens",
        "carve_simplified_focal_protected_tokens",
        "carve_simplified_merge_candidate_tokens",
        "carve_simplified_merged_tokens",
        "carve_simplified_unmerged_tokens",
        "carve_simplified_keep_target",
        "carve_simplified_keep_actual",
        "carve_simplified_keep_error",
        "carve_simplified_residual_threshold",
        "carve_simplified_mean_key_slice_score",
        "carve_simplified_mean_window_merge_coverage",
        "carve_simplified_stage_window_ms",
        "carve_simplified_stage_select_ms",
        "carve_simplified_stage_merge_ms",
        "carve_simplified_stage_assembly_ms",
        "carve_simplified_selection_ms",
    )
    for key in optional_numeric_keys:
        if key in compose:
            row[key] = float(compose.get(key, 0.0))
    if "estimated_flops_available" in compose:
        row["estimated_flops_available"] = bool(compose.get("estimated_flops_available", False))
    for key in ("estimated_selector_flops_included", "estimated_lm_head_flops_included"):
        if key in compose:
            row[key] = bool(compose.get(key, False))
    lightweight_keys = (
        "pre_merge_visual_tokens",
        "post_merge_visual_tokens",
        "candidate_visual_tokens",
        "selected_visual_tokens",
        "projector_reencode_tokens",
        "scope_saliency_axis",
        "fopru_significance_axis",
        "grid_t",
        "grid_h",
        "grid_w",
        "estimated_vision_encoder_tflops",
        "estimated_mm_projector_tflops",
        "estimated_projector_reencode_tflops",
        "estimated_visual_total_tflops",
        "estimated_llm_prefill_tflops",
        "estimated_llm_decode_tflops",
        "estimated_llm_total_tflops",
        "estimated_primary_tflops",
        "estimated_backbone_proxy_tflops",
        "estimated_selected_tokens_for_flops",
        "estimated_prompt_tokens_for_flops",
        "estimated_generated_tokens_for_flops",
        "llm_prompt_tokens_after_compression",
        "stop_reason",
        "estimated_flops_formula",
        "estimated_primary_flops_formula",
        "estimated_vision_attention_scope",
        "memory_measurement_scope",
        "attention_artifact_mode",
        "attention_layer_index_used",
        "transfer_mode",
        "transfer_family",
        "transfer_granularity",
        "slice_budget_policy",
        "num_active_slices",
        "num_zero_budget_slices",
        "slice_budget_allocations",
        "react_v6_n_windows",
        "react_v6_window_size",
        "react_v6_k_total",
        "react_v6_k_context",
        "react_v6_k_detail",
        "react_v6_context_selected",
        "react_v6_detail_selected",
        "react_v6_selected_z_distribution",
        "react_v6_alloc_base_plus_bonus",
        "react_v6_merge_enabled",
        "react_v6_merge_soft",
        "react_v7_n_windows",
        "react_v7_adaptive_windows",
        "react_v7_redundancy_tau",
        "react_v7_window_size",
        "react_v7_k_total",
        "react_v7_k_context",
        "react_v7_k_detail",
        "react_v7_context_selected",
        "react_v7_detail_selected",
        "react_v7_selected_z_distribution",
        "react_v7_alloc_base_plus_bonus",
        "react_v7_merge_enabled",
        "react_v7_merge_soft",
        "carve_n_windows",
        "carve_window_types",
        "carve_window_budgets",
        "carve_window_bounds",
        "carve_window_slices",
        "carve_window_tokens",
        "carve_representative_slices_per_window",
        "carve_context_slice_indices",
        "carve_context_slice_fraction",
        "carve_context_per_window",
        "carve_detail_per_window",
        "carve_context_z_distribution",
        "carve_detail_z_distribution",
        "carve_inter_slice_change",
        "carve_residual_by_slice",
        "carve_attention_by_slice",
        "carve_g_mean",
        "carve_g_std",
        "carve_g_max",
        "carve_g_threshold",
        "carve_residual_mean",
        "carve_grid_thw",
        "carve_selected_z_distribution",
        "carve_k_total",
        "carve_k_context",
        "carve_k_detail",
        "carve_context_selected",
        "carve_detail_selected",
        "carve_context_budget_fill",
        "carve_detail_budget_fill",
        "carve_transition_window_fraction",
        "carve_use_attention",
        "carve_query_guided",
        "carve_qrel_mean",
        "carve_qrel_max",
        "carve_m_per_window",
        "carve_slices_selected_per_window",
        "carve_soft_alloc",
        "carve_rho_profile",
        "carve_soft_m_per_window",
        "carve_drop_size_term",
        "carve_drop_transition_pin",
        "carve_weighted_merge",
        "carve_merge_tau",
        "carve_anchor_owned_mean",
        "carve_anchor_owned_max",
        "carve_merge_weight_entropy_mean",
        "carve_merge_effective_tokens_mean",
        "carve_merge_preowned_tokens",
        "carve_merge_assigned_tokens",
        "carve_merge_newly_assigned_tokens",
        "carve_merge_covered_tokens",
        "carve_merge_uncovered_tokens",
        "carve_merge_coverage_ratio",
        "carve_merge_assignment_distance_mean",
        "carve_merge_assignment_distance_p95",
        "carve_merge_assignment_distance_max",
        "carve_stage_1_profile_window_ms",
        "carve_stage_2_allocate_ms",
        "carve_stage_3_context_ms",
        "carve_stage_4_detail_ms",
        "carve_stage_5_merge_assign_ms",
        "carve_stage_6_assembly_ms",
        "carve_selection_ms",
        "flashvid_alpha",
        "flashvid_token_selection_method",
        "flashvid_temporal_threshold",
        "flashvid_do_segment",
        "flashvid_segment_threshold",
        "flashvid_min_segment_num",
        "flashvid_complementary_segment",
        "flashvid_expansion",
        "flashvid_cluster_max_k",
        "flashvid_num_segments",
        "flashvid_segment_lengths",
        "flashvid_token_budget",
        "flashvid_num_attn_div_tokens",
        "flashvid_num_sttm_tokens",
        "flashvid_segment_ranges",
        "flashvid_segment_ms",
        "flashvid_score_ms",
        "flashvid_temporal_merge_ms",
        "flashvid_cluster_ms",
        "flashvid_final_budget_align_ms",
        "carve_simplified_n_windows",
        "carve_simplified_window_bounds",
        "carve_simplified_window_types",
        "carve_simplified_window_slice_scores",
        "carve_simplified_key_slices_per_window",
        "carve_simplified_key_slice_indices",
        "carve_simplified_key_slice_scores",
        "carve_simplified_slice_attention_mean",
        "carve_simplified_slice_residual_mean",
        "carve_simplified_slice_boundary_score",
        "carve_simplified_slice_window_score",
        "carve_simplified_slice_selected_as_key",
        "carve_simplified_selected_key_tokens",
        "carve_simplified_focal_protected_tokens",
        "carve_simplified_window_selected_key_tokens",
        "carve_simplified_window_key_token_score_mean",
        "carve_simplified_window_key_token_score_std",
        "carve_simplified_merge_candidate_tokens",
        "carve_simplified_merged_tokens",
        "carve_simplified_unmerged_tokens",
        "carve_simplified_window_merge_candidate_counts",
        "carve_simplified_window_merged_counts",
        "carve_simplified_window_merge_coverage",
        "carve_simplified_keep_target",
        "carve_simplified_keep_actual",
        "carve_simplified_keep_error",
        "carve_simplified_residual_threshold",
        "carve_simplified_mean_key_slice_score",
        "carve_simplified_mean_window_merge_coverage",
        "carve_simplified_stage_window_ms",
        "carve_simplified_stage_select_ms",
        "carve_simplified_stage_merge_ms",
        "carve_simplified_stage_assembly_ms",
        "carve_simplified_selection_ms",
    )
    heavy_selection_keys = (
        "selected_slice_indices",
        "selected_token_indices",
        "selected_token_coords",
        "selected_token_scores",
        "ct_prune_v5_selected_order",
        "scope_selected_token_scores",
        "fopru_selected_token_scores",
    )
    for key in lightweight_keys:
        if key in compose:
            value = compose.get(key)
            if key in {"transfer_mode", "transfer_family", "transfer_granularity", "slice_budget_policy"} and value is None:
                continue
            row[key] = value
    if args.save_visualizations:
        for key in heavy_selection_keys:
            if key in compose:
                row[key] = compose.get(key)
    if sample.metadata:
        for meta_key in ("type", "sub_type", "source", "report_target", "qa_type"):
            if meta_key in sample.metadata:
                row[meta_key] = sample.metadata.get(meta_key)
    if "official_sample" in sample.metadata:
        row["official_sample"] = sample.metadata["official_sample"]
    return row


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from tqdm import tqdm

    args = _apply_defaults(args)
    _validate_specs(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = prepare_samples(args)
    model = load_runtime_model(args)
    resolved_method_kwargs = dict(getattr(model, "resolved_method_kwargs", {}) or {})
    launch_summary = {
        "benchmark_key": args.benchmark_key,
        "model_key": args.model_key,
        "method": args.method,
        "split": args.split,
        "limit": int(args.limit),
        "seed": int(args.seed),
        "warmup_samples": int(args.warmup_samples),
        "processor_max_tokens": int(args.processor_max_tokens),
        "max_frames": int(args.max_frames),
        "max_resolution": int(args.max_resolution),
        "max_new_tokens": int(args.max_new_tokens),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "repetition_penalty": float(args.repetition_penalty),
        "save_analysis_artifacts": bool(getattr(args, "save_analysis_artifacts", False)),
        "transfer_mode": str(getattr(args, "transfer_mode", "3d_global")),
        "report_metric_mode": str(getattr(args, "report_metric_mode", "unified")),
        "config_path": str(getattr(args, "config", "")),
        "resolved_method_kwargs": resolved_method_kwargs,
    }
    print("[launch-config]")
    print(json.dumps(launch_summary, ensure_ascii=False, indent=2))

    warmup_count = min(max(int(args.warmup_samples), 0), len(samples))
    if warmup_count > 0:
        warmup_messages = [build_messages(sample) for sample in samples[:warmup_count]]
        print(f"[warmup] running {warmup_count} unmeasured samples")
        try:
            model.generate_outputs(warmup_messages, show_progress=False)
        except TypeError:
            model.generate_outputs(warmup_messages)

    visualizations_dir = out_dir / "visualizations"
    analysis_artifacts_dir = out_dir / "analysis_artifacts"
    visualization_sample_ids: set[str] | None = None
    if args.save_visualizations:
        if args.limit <= 0 and args.visualization_sample_limit > 0 and len(samples) > args.visualization_sample_limit:
            rng = random.Random(int(args.seed))
            visualization_sample_ids = set(
                rng.sample([sample.sample_id for sample in samples], int(args.visualization_sample_limit))
            )
        else:
            visualization_sample_ids = {sample.sample_id for sample in samples}
    if args.save_analysis_artifacts:
        analysis_artifacts_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    batch_messages: list[dict[str, Any]] = []
    batch_samples: list[PreparedRunSample] = []
    progress_desc = f"Shard {int(args.chunk_idx) + 1}/{int(args.num_chunks)}"
    progress = tqdm(total=len(samples), desc=progress_desc, unit="sample")

    def flush_batch() -> None:
        nonlocal batch_messages, batch_samples, rows
        if not batch_messages:
            return
        try:
            raw_outputs = model.generate_outputs(batch_messages, show_progress=False)
        except TypeError:
            raw_outputs = model.generate_outputs(batch_messages)
        predictions, compose_rates = _normalize_outputs(raw_outputs)
        if len(predictions) != len(batch_samples):
            raise RuntimeError(
                f"Model returned {len(predictions)} predictions for a batch of {len(batch_samples)} samples."
            )
        for sample, raw_text, compose in zip(batch_samples, predictions, compose_rates):
            row = _build_row(args, sample, raw_text, compose)
            if args.save_analysis_artifacts and hasattr(model, "pop_last_analysis_artifact"):
                artifact = model.pop_last_analysis_artifact()
                if artifact:
                    artifact_path = analysis_artifacts_dir / f"{sample.sample_id.replace('/', '_').replace(':', '__')}.pt"
                    torch.save(
                        {
                            "sample_id": sample.sample_id,
                            "benchmark_key": sample.dataset_key,
                            "task_key": sample.task_key,
                            "question_type": sample.question_type,
                            "question": sample.question,
                            "answer": sample.answer,
                            "answer_choice": sample.answer_choice,
                            "choices": list(sample.choices),
                            "volume_stem": sample.volume_stem,
                            "metadata": dict(sample.metadata or {}),
                            "artifact": artifact,
                        },
                        artifact_path,
                    )
                    row["analysis_artifact_path"] = str(artifact_path)
            visualization_path = ""
            if (
                args.save_visualizations
                and float(row.get("select_rate", 1.0) or 1.0) < 0.999999
                and (visualization_sample_ids is None or sample.sample_id in visualization_sample_ids)
            ):
                try:
                    from carve.metrics import save_selection_visualization

                    frames = _load_visualization_frames(model, sample)
                    if frames:
                        visualization_path_obj = (
                            visualizations_dir
                            / args.method
                            / f"{sample.sample_id.replace('/', '_').replace(':', '__')}.png"
                        )
                        save_selection_visualization(
                            output_path=visualization_path_obj,
                            frames=frames,
                            sample_id=sample.sample_id,
                            method=args.method,
                            requested_keep_ratio=float(row.get("visual_token_keep_ratio", row.get("select_rate", 1.0))),
                            selection_meta=compose,
                            max_slices=max(int(args.visualization_max_slices), 1),
                        )
                        visualization_path = str(visualization_path_obj)
                except Exception as exc:
                    visualization_path = f"ERROR: {exc}"
            row["visualization_path"] = visualization_path
            rows.append(row)
        progress.update(len(batch_samples))
        batch_messages = []
        batch_samples = []

    for sample in samples:
        batch_messages.append(build_messages(sample))
        batch_samples.append(sample)
        if len(batch_messages) >= int(args.batch_size):
            flush_batch()
    flush_batch()
    progress.close()
    print(f"[done] shard {int(args.chunk_idx) + 1}/{int(args.num_chunks)} processed {len(samples)} samples")

    summary = summarize_rows(rows)
    summary.update(
        {
            "benchmark_key": args.benchmark_key,
            "model_key": args.model_key,
            "model_name": args.model_name,
            "model_path": args.model_path,
            "method": args.method,
            "split": args.split,
            "limit": args.limit,
            "seed": args.seed,
            "warmup_samples": int(args.warmup_samples),
            "num_chunks": args.num_chunks,
            "chunk_idx": args.chunk_idx,
            "manifest_json": args.manifest_json,
            "image_root": args.image_root,
            "max_image_num": args.max_image_num,
            "processor_max_tokens": args.processor_max_tokens,
            "max_frames": args.max_frames,
            "max_resolution": args.max_resolution,
            "max_new_tokens": args.max_new_tokens,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "repetition_penalty": float(args.repetition_penalty),
            "config_path": str(getattr(args, "config", "")),
            "resolved_method_kwargs": resolved_method_kwargs,
            "measure_latency": bool(args.measure_latency),
            "measure_memory": bool(args.measure_memory),
            "measure_flops": bool(args.measure_flops),
            "save_visualizations": bool(args.save_visualizations),
            "decode_mode": "greedy_deterministic" if str(args.model_name) == "Hulumed_qwen2" else "model_default",
            "transfer_mode": getattr(args, "transfer_mode", "3d_global"),
        }
    )
    summary.update(build_task_specific_summary(args.benchmark_key, rows, out_dir))
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_results_jsonl(out_dir, rows)
    write_report_md(args, summary, rows, out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
