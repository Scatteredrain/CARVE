from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


MEAN_FIELDS = [
    "compression_rate",
    "dyn_token_rate",
    "select_rate",
    "visual_token_keep_ratio",
    "pre_merge_visual_tokens",
    "post_merge_visual_tokens",
    "candidate_visual_tokens",
    "selected_visual_tokens",
    "projector_reencode_tokens",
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
    "estimated_vision_encoder_tflops",
    "estimated_mm_projector_tflops",
    "estimated_projector_reencode_tflops",
    "estimated_visual_total_tflops",
    "estimated_llm_prefill_tflops",
    "estimated_llm_decode_tflops",
    "estimated_llm_total_tflops",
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
    "carve_k_total",
    "carve_k_context",
    "carve_k_detail",
    "carve_context_selected",
    "carve_detail_selected",
    "carve_context_budget_fill",
    "carve_detail_budget_fill",
    "carve_transition_window_fraction",
    "carve_context_slice_fraction",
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
    "flashvid_num_segments",
    "flashvid_token_budget",
    "flashvid_num_attn_div_tokens",
    "flashvid_num_sttm_tokens",
    "carve_simplified_n_windows",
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
]

EFFICIENCY_MEAN_FIELDS = [
    "visual_token_keep_ratio",
    "selected_visual_tokens",
    "generated_tokens",
    "end_to_end_latency_ms",
    "model_generate_ms",
    "latency_stage_2_vision_encode_ms",
    "latency_stage_3_selector_ms",
    "latency_stage_7_llm_generate_ms",
    "max_device_peak_memory_allocated_mb",
    "max_device_peak_memory_allocated_delta_mb",
    "estimated_llm_prefill_tflops",
    "estimated_llm_decode_tflops",
    "estimated_backbone_proxy_tflops",
]

CLOSE_ONLY_MEAN_FIELDS = [
    "accuracy",
    "acc_close",
    "bleu_1_close",
    "bleu_4_close",
    "rouge_1_close",
    "rouge_l_close",
    "meteor_close",
]

OPEN_ONLY_MEAN_FIELDS = [
    "bleu_1_open",
    "bleu_2_open",
    "bleu_3_open",
    "bleu_4_open",
    "rouge_1_open",
    "rouge_2_open",
    "rouge_l_open",
    "meteor_open",
]

THREERAD_TYPE_MAPPING = {
    "Medical_Computation": "Medical Computation",
    "Spatial_Relationship": "Spatial Relationship",
    "Abnormality_Detection": "Abnormality Detection",
    "Organ_Identification": "Organ Identification",
    "Image_Quality": "Image Quality",
}

M3D_TYPE_MAPPING = {
    1: "Plane",
    2: "Phase",
    3: "Organ",
    4: "Abnormality",
    5: "Location",
}

warnings.simplefilter("ignore")


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        if key not in row or row.get(key) is None:
            continue
        try:
            values.append(float(row.get(key)))
        except Exception:
            continue
    return values


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = _numeric_values(rows, key)
    return float(sum(values) / len(values)) if values else 0.0


def _mean_optional(rows: list[dict[str, Any]], key: str):
    values = _numeric_values(rows, key)
    if not values:
        return None
    return float(sum(values) / len(values))


def _normalize_question_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("close"):
        return "close"
    if text.startswith("open"):
        return "open"
    return text


def _quantile_optional(rows: list[dict[str, Any]], key: str, q: float):
    values = sorted(_numeric_values(rows, key))
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    q = min(max(float(q), 0.0), 1.0)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return float(values[lo] * (1.0 - frac) + values[hi] * frac)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    question_type_counter = Counter(_normalize_question_type(row.get("question_type", "")) for row in rows)
    task_counter = Counter(str(row.get("task_key", "") or "") for row in rows)
    metric_by_question_type: dict[str, dict[str, Any]] = {}
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_normalize_question_type(row.get("question_type", ""))].append(row)
    for key, group in sorted(grouped.items()):
        group_metrics: dict[str, Any] = {"n": len(group)}
        if key == "close":
            for metric_key in CLOSE_ONLY_MEAN_FIELDS:
                value = _mean_optional(group, metric_key)
                if value is not None:
                    group_metrics[metric_key] = value
        elif key == "open":
            for metric_key in OPEN_ONLY_MEAN_FIELDS:
                value = _mean_optional(group, metric_key)
                if value is not None:
                    group_metrics[metric_key] = value
        efficiency_metrics: dict[str, float] = {}
        for metric_key in EFFICIENCY_MEAN_FIELDS:
            value = _mean_optional(group, metric_key)
            if value is not None:
                efficiency_metrics[metric_key] = value
        if efficiency_metrics:
            group_metrics["efficiency"] = efficiency_metrics
        metric_by_question_type[key] = group_metrics

    close_rows = grouped.get("close", [])
    open_rows = grouped.get("open", [])

    summary: dict[str, Any] = {
        "n_samples": len(rows),
        "question_type_counts": dict(sorted(question_type_counter.items())),
        "task_counts": dict(sorted(task_counter.items())),
        "question_type_metrics": metric_by_question_type,
        "estimated_flops_available": bool(any(bool(row.get("estimated_flops_available", False)) for row in rows)),
        "effective_inference_batch_size": 1,
    }
    for field in MEAN_FIELDS:
        value = _mean_optional(rows, field)
        if value is not None:
            summary[field] = value
    for field in CLOSE_ONLY_MEAN_FIELDS:
        value = _mean_optional(close_rows, field)
        if value is not None:
            summary[field] = value
    for field in OPEN_ONLY_MEAN_FIELDS:
        value = _mean_optional(open_rows, field)
        if value is not None:
            summary[field] = value
    if "estimated_llm_prefill_tflops" in summary and "estimated_primary_tflops" not in summary:
        summary["estimated_primary_tflops"] = float(summary["estimated_llm_prefill_tflops"])
    if "estimated_total_tflops" in summary and "estimated_backbone_proxy_tflops" not in summary:
        summary["estimated_backbone_proxy_tflops"] = float(summary["estimated_total_tflops"])
    latency_median = _quantile_optional(rows, "latency_ms", 0.5)
    if latency_median is not None:
        summary["latency_median_ms"] = latency_median
        summary["model_generate_median_ms"] = latency_median
    latency_p95 = _quantile_optional(rows, "latency_ms", 0.95)
    if latency_p95 is not None:
        summary["latency_p95_ms"] = latency_p95
        summary["model_generate_p95_ms"] = latency_p95
    end_to_end_latency_median = _quantile_optional(rows, "end_to_end_latency_ms", 0.5)
    if end_to_end_latency_median is not None:
        summary["end_to_end_latency_median_ms"] = end_to_end_latency_median
    end_to_end_latency_p95 = _quantile_optional(rows, "end_to_end_latency_ms", 0.95)
    if end_to_end_latency_p95 is not None:
        summary["end_to_end_latency_p95_ms"] = end_to_end_latency_p95
    generated_tokens_mean = _mean_optional(rows, "generated_tokens")
    if generated_tokens_mean is not None:
        summary["generated_tokens"] = generated_tokens_mean
    return summary


def _extract_choice_letter(text: str) -> str:
    text = str(text).lower().strip()
    match = re.match(r"^([a-d])[.\):]?\s*", text)
    if match:
        return match.group(1)
    if text in {"a", "b", "c", "d"}:
        return text
    return text


def _normalize_word(token: str) -> str:
    token = str(token or "").lower()
    token = re.sub(r"[^a-z0-9\s]", " ", token)
    token = re.sub(r"\s+", " ", token).strip()
    return token


def _split_sentence(sentence: str, n: int) -> dict[str, int]:
    words: defaultdict[str, int] = defaultdict(int)
    parts = _normalize_word(sentence).split()
    for i in range(len(parts) - n + 1):
        words[" ".join(parts[i : i + n])] += 1
    return words


def _calculate_exactmatch(candidate: str, reference: str) -> float:
    candidate_words = _split_sentence(candidate, 1)
    reference_words = _split_sentence(reference, 1)
    count = 0
    total = 0
    for word in reference_words:
        if word in candidate_words:
            count += 1
    for word in candidate_words:
        total += candidate_words[word]
    if total == 0:
        return 0.0
    return count / total


def _calculate_f1score(candidate: str, reference: str) -> tuple[float, float, float]:
    candidate_words = _split_sentence(candidate, 1)
    reference_words = _split_sentence(reference, 1)
    vocab = set(candidate_words) | set(reference_words)
    tp = 0
    fp = 0
    fn = 0
    for word in vocab:
        if word in candidate_words and word in reference_words:
            tp += candidate_words[word]
        elif word in candidate_words:
            fp += candidate_words[word]
        elif word in reference_words:
            fn += reference_words[word]
    if len(candidate_words) == 0 or len(reference_words) == 0 or tp == 0:
        return 0.0, 0.0, 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall), precision, recall


def _evaluate_3drad_local(out_samples: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge import Rouge

    rouge = Rouge()
    smooth = SmoothingFunction()
    scores_by_type: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    closed_questions_count_by_type: defaultdict[str, int] = defaultdict(int)
    closed_questions_correct_by_type: defaultdict[str, int] = defaultdict(int)
    wrong_answers_by_type: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    total_open_count_by_type: defaultdict[str, int] = defaultdict(int)

    for pred_item in out_samples:
        gt_value = pred_item["conversations"][1]["value"]
        question = pred_item["conversations"][0]["value"]
        pred_value = pred_item.get("response", "")
        category = pred_item.get("type")
        openclose_type = str(pred_item.get("Question_Type", "OPEN")).upper()

        if openclose_type == "OPEN":
            total_open_count_by_type[category] += 1
            gt_lower = str(gt_value).strip().lower()
            pred_lower = str(pred_value).strip().lower()
            f1, precision, recall = _calculate_f1score(pred_lower, gt_lower)
            try:
                rouge_scores = rouge.get_scores(pred_lower, gt_lower)[0] if pred_lower else {
                    "rouge-1": {"f": 0},
                    "rouge-2": {"f": 0},
                    "rouge-l": {"f": 0},
                }
                rouge_1 = rouge_scores["rouge-1"]["f"]
                rouge_2 = rouge_scores["rouge-2"]["f"]
                rouge_l = rouge_scores["rouge-l"]["f"]
            except Exception:
                rouge_1 = 0.0
                rouge_2 = 0.0
                rouge_l = 0.0
            try:
                reference = [gt_lower.split()]
                candidate = pred_lower.split()
                bleu_1 = sentence_bleu(reference, candidate, weights=(1, 0, 0, 0), smoothing_function=smooth.method1)
                bleu_2 = sentence_bleu(reference, candidate, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth.method1)
                bleu_3 = sentence_bleu(reference, candidate, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth.method1)
                bleu_4 = sentence_bleu(reference, candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth.method1)
            except Exception:
                bleu_1 = 0.0
                bleu_2 = 0.0
                bleu_3 = 0.0
                bleu_4 = 0.0
            try:
                meteor = meteor_score([gt_lower.split()], pred_lower.split()) if pred_lower else 0.0
            except Exception:
                meteor = 0.0
            values = {
                "exact_match": _calculate_exactmatch(pred_lower, gt_lower),
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "rouge_1": rouge_1,
                "rouge_2": rouge_2,
                "rouge_l": rouge_l,
                "bleu_1": bleu_1,
                "bleu_2": bleu_2,
                "bleu_3": bleu_3,
                "bleu_4": bleu_4,
                "meteor": meteor,
            }
            for key, value in values.items():
                scores_by_type[category][key].append(value)
        else:
            closed_questions_count_by_type[category] += 1
            answer_letter = _extract_choice_letter(gt_value)
            response_letter = _extract_choice_letter(pred_value)
            is_correct = answer_letter == response_letter
            if is_correct:
                closed_questions_correct_by_type[category] += 1
            else:
                wrong_answers_by_type[category].append(
                    {
                        "question": question,
                        "correct_answer": gt_value,
                        "predicted_answer": pred_value,
                        "sub_type": pred_item.get("sub-type", ""),
                    }
                )

    metrics_result: dict[str, Any] = {"by_category": {}}
    all_categories = sorted(list(set(scores_by_type.keys()) | set(closed_questions_count_by_type.keys())))
    for cat_key in all_categories:
        category_name = THREERAD_TYPE_MAPPING.get(cat_key, cat_key)
        open_scores = scores_by_type.get(cat_key, {})
        open_metrics = {
            key: ((sum(values) / len(values)) * 100 if values else 0.0)
            for key, values in open_scores.items()
        }
        closed_total = closed_questions_count_by_type.get(cat_key, 0)
        closed_correct = closed_questions_correct_by_type.get(cat_key, 0)
        closed_accuracy = (closed_correct / closed_total) * 100 if closed_total > 0 else 0.0
        metrics_result["by_category"][category_name] = {
            "open": open_metrics,
            "closed": {
                "accuracy": closed_accuracy,
                "total": closed_total,
                "correct": closed_correct,
            },
            "open_count": total_open_count_by_type.get(cat_key, 0),
            "closed_count": closed_total,
            "total_samples": total_open_count_by_type.get(cat_key, 0) + closed_total,
        }
    return metrics_result, dict(wrong_answers_by_type)


def _evaluate_m3d_local(out_samples: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge import Rouge

    rouge = Rouge()
    smooth = SmoothingFunction()
    scores_by_type: defaultdict[int, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    closed_questions_count_by_type: defaultdict[int, int] = defaultdict(int)
    closed_questions_correct_by_type: defaultdict[int, int] = defaultdict(int)
    wrong_answers_by_type: defaultdict[int, list[dict[str, str]]] = defaultdict(list)
    total_open_count_by_type: defaultdict[int, int] = defaultdict(int)

    for pred_item in out_samples:
        gt_value = pred_item["conversations"][1]["value"]
        question = pred_item["conversations"][0]["value"]
        pred_value = pred_item.get("response", "")
        category = int(pred_item.get("type", 0) or 0)
        openclose_type = str(pred_item.get("Question_Type", "OPEN")).upper()

        if openclose_type == "OPEN":
            total_open_count_by_type[category] += 1
            gt_lower = str(gt_value).strip().lower()
            pred_lower = str(pred_value).strip().lower()
            f1, precision, recall = _calculate_f1score(pred_lower, gt_lower)
            try:
                rouge_scores = rouge.get_scores(pred_lower, gt_lower)[0] if pred_lower else {
                    "rouge-1": {"f": 0},
                    "rouge-2": {"f": 0},
                    "rouge-l": {"f": 0},
                }
                rouge_1 = rouge_scores["rouge-1"]["f"]
                rouge_2 = rouge_scores["rouge-2"]["f"]
                rouge_l = rouge_scores["rouge-l"]["f"]
            except Exception:
                rouge_1 = 0.0
                rouge_2 = 0.0
                rouge_l = 0.0
            try:
                reference = [gt_lower.split()]
                candidate = pred_lower.split()
                bleu_1 = sentence_bleu(reference, candidate, weights=(1, 0, 0, 0), smoothing_function=smooth.method1)
                bleu_2 = sentence_bleu(reference, candidate, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth.method1)
                bleu_3 = sentence_bleu(reference, candidate, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth.method1)
                bleu_4 = sentence_bleu(reference, candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth.method1)
            except Exception:
                bleu_1 = 0.0
                bleu_2 = 0.0
                bleu_3 = 0.0
                bleu_4 = 0.0
            try:
                meteor = meteor_score([gt_lower.split()], pred_lower.split()) if pred_lower else 0.0
            except Exception:
                meteor = 0.0
            values = {
                "exact_match": _calculate_exactmatch(pred_lower, gt_lower),
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "rouge_1": rouge_1,
                "rouge_2": rouge_2,
                "rouge_l": rouge_l,
                "bleu_1": bleu_1,
                "bleu_2": bleu_2,
                "bleu_3": bleu_3,
                "bleu_4": bleu_4,
                "meteor": meteor,
            }
            for key, value in values.items():
                scores_by_type[category][key].append(value)
        else:
            closed_questions_count_by_type[category] += 1
            answer_letter = _extract_choice_letter(gt_value)
            response_letter = _extract_choice_letter(pred_value)
            is_correct = answer_letter == response_letter
            if is_correct:
                closed_questions_correct_by_type[category] += 1
            else:
                wrong_answers_by_type[category].append(
                    {
                        "question": question,
                        "correct_answer": gt_value,
                        "predicted_answer": pred_value,
                    }
                )

    metrics_result: dict[str, Any] = {"by_category": {}}
    category_open_metrics: dict[int, dict[str, float]] = {}
    category_closed_accs: list[float] = []
    all_categories = sorted(list(set(scores_by_type.keys()) | set(closed_questions_count_by_type.keys())))
    for cat_key in all_categories:
        category_name = M3D_TYPE_MAPPING.get(cat_key, f"Type {cat_key}")
        open_scores = scores_by_type.get(cat_key, {})
        open_metrics = {
            key: ((sum(values) / len(values)) * 100 if values else 0.0)
            for key, values in open_scores.items()
        }
        category_open_metrics[cat_key] = open_metrics
        closed_total = closed_questions_count_by_type.get(cat_key, 0)
        closed_correct = closed_questions_correct_by_type.get(cat_key, 0)
        closed_accuracy = (closed_correct / closed_total) * 100 if closed_total > 0 else 0.0
        if closed_total > 0:
            category_closed_accs.append(closed_accuracy)
        metrics_result["by_category"][category_name] = {
            "open": open_metrics,
            "closed": {
                "accuracy": closed_accuracy,
                "total": closed_total,
                "correct": closed_correct,
            },
            "open_count": total_open_count_by_type.get(cat_key, 0),
            "closed_count": closed_total,
            "total_samples": total_open_count_by_type.get(cat_key, 0) + closed_total,
        }

    if all_categories:
        overall_open_metrics: dict[str, float] = {}
        open_keys = sorted({k for metrics in category_open_metrics.values() for k in metrics})
        for key in open_keys:
            values = [metrics.get(key, 0.0) for metrics in category_open_metrics.values()]
            overall_open_metrics[key] = sum(values) / len(values) if values else 0.0
        overall_closed_acc_avg = sum(category_closed_accs) / len(category_closed_accs) if category_closed_accs else 0.0
        total_open_samples = sum(total_open_count_by_type.values())
        total_closed_samples = sum(closed_questions_count_by_type.values())
        total_closed_correct = sum(closed_questions_correct_by_type.values())
        metrics_result["overall"] = {
            "open": overall_open_metrics,
            "closed": {
                "accuracy_category_avg": overall_closed_acc_avg,
                "total": total_closed_samples,
                "correct": total_closed_correct,
            },
            "total_samples": total_open_samples + total_closed_samples,
            "num_categories": len(all_categories),
        }
    return metrics_result, dict(wrong_answers_by_type)


def build_task_specific_summary(benchmark_key: str, rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    if benchmark_key == "3drad_vqa":
        official_rows: list[dict[str, Any]] = []
        for row in rows:
            sample = dict(row.get("official_sample") or {})
            sample["response"] = row.get("raw_output", "")
            official_rows.append(sample)
        metrics, wrong_answers = _evaluate_3drad_local(official_rows)
        (out_dir / "local_3drad_results.txt").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "local_3drad_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "local_3drad_wrong_answers.json").write_text(
            json.dumps(wrong_answers, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {"local_3drad_eval": metrics}
    if benchmark_key == "m3d_vqa":
        official_rows: list[dict[str, Any]] = []
        for row in rows:
            sample = dict(row.get("official_sample") or {})
            sample["response"] = row.get("raw_output", "")
            official_rows.append(sample)
        metrics, wrong_answers = _evaluate_m3d_local(official_rows)
        (out_dir / "local_m3d_results.txt").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "local_m3d_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "local_m3d_wrong_answers.json").write_text(
            json.dumps(wrong_answers, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {"local_m3d_eval": metrics}
    return {}


def write_results_jsonl(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _format_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_report_md(args, summary: dict[str, Any], rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        f"# Benchmark Report: {args.benchmark_key}",
        "",
        "## Setting",
        "",
        f"- benchmark_key: `{args.benchmark_key}`",
        f"- model_key: `{args.model_key}`",
        f"- model_name: `{args.model_name}`",
        f"- model_path: `{args.model_path}`",
        f"- method: `{args.method}`",
        f"- split: `{args.split}`",
        f"- limit: `{args.limit}`",
        f"- seed: `{args.seed}`",
        f"- num_chunks: `{args.num_chunks}`",
        f"- chunk_idx: `{args.chunk_idx}`",
        f"- manifest_json: `{args.manifest_json}`",
        f"- image_root: `{args.image_root}`",
        f"- max_image_num: `{args.max_image_num}`",
        f"- processor_max_tokens: `{args.processor_max_tokens}`",
        f"- max_frames: `{args.max_frames}`",
        f"- max_resolution: `{args.max_resolution}`",
        f"- max_new_tokens: `{args.max_new_tokens}`",
        f"- warmup_samples_per_shard: `{getattr(args, 'warmup_samples', 0)}`",
        f"- effective_inference_batch_size: `{summary.get('effective_inference_batch_size', 1)}`",
        f"- temperature: `{getattr(args, 'temperature', 0.0)}`",
        f"- top_p: `{getattr(args, 'top_p', 0.95)}`",
        f"- repetition_penalty: `{getattr(args, 'repetition_penalty', 1.0)}`",
        f"- config_path: `{getattr(args, 'config', '')}`",
        f"- measure_latency: `{bool(args.measure_latency)}`",
        f"- measure_memory: `{bool(args.measure_memory)}`",
        f"- measure_flops: `{bool(args.measure_flops)}`",
        f"- save_visualizations: `{bool(args.save_visualizations)}`",
        f"- save_analysis_artifacts: `{bool(getattr(args, 'save_analysis_artifacts', False))}`",
        f"- report_metric_mode: `{getattr(args, 'report_metric_mode', 'unified')}`",
        f"- transfer_mode: `{summary.get('transfer_mode', next((str(row.get('transfer_mode')) for row in rows if row.get('transfer_mode') not in {None, ''}), getattr(args, 'transfer_mode', '3d_global')))}`",
        "",
    ]
    resolved_method_kwargs = summary.get("resolved_method_kwargs")
    if isinstance(resolved_method_kwargs, dict) and resolved_method_kwargs:
        lines.extend([
            "## Resolved Method Config",
            "",
        ])
        for key in sorted(resolved_method_kwargs):
            lines.append(f"- {key}: `{resolved_method_kwargs.get(key)}`")
        lines.extend([
            "",
        ])
    lines.extend([
        "## Summary",
        "",
        f"- n_samples: `{summary.get('n_samples', 0)}`",
    ])
    for key in (
        "acc_close",
        "bleu_1_open",
        "bleu_4_open",
        "rouge_1_open",
        "rouge_2_open",
        "rouge_l_open",
        "meteor_open",
        "visual_token_keep_ratio",
        "selected_visual_tokens",
        "generated_tokens",
        "end_to_end_latency_ms",
        "end_to_end_latency_median_ms",
        "end_to_end_latency_p95_ms",
        "latency_ms",
        "model_generate_ms",
        "model_generate_median_ms",
        "model_generate_p95_ms",
        "max_device_peak_memory_allocated_mb",
        "max_device_peak_memory_allocated_delta_mb",
        "sum_peak_memory_allocated_mb",
    ):
        if key in summary:
            lines.append(f"- {key}: `{_format_float(summary.get(key, 0.0))}`")
    if "estimated_primary_tflops" in summary:
        lines.append(f"- primary_flops_tflops_llm_prefill: `{_format_float(summary.get('estimated_primary_tflops', 0.0))}`")
    elif "estimated_llm_prefill_tflops" in summary:
        lines.append(f"- primary_flops_tflops_llm_prefill: `{_format_float(summary.get('estimated_llm_prefill_tflops', 0.0))}`")
    if "estimated_backbone_proxy_tflops" in summary:
        lines.append(
            f"- backbone_proxy_tflops_total: `{_format_float(summary.get('estimated_backbone_proxy_tflops', 0.0))}`"
        )
    elif "estimated_total_tflops" in summary:
        lines.append(f"- backbone_proxy_tflops_total: `{_format_float(summary.get('estimated_total_tflops', 0.0))}`")
    if summary.get("estimated_flops_available"):
        lines.append("- flops_scope: `analytical backbone proxy; selector and LM-head FLOPs excluded`")
    question_type_metrics = summary.get("question_type_metrics", {})
    efficiency_groups = {
        key: value.get("efficiency", {})
        for key, value in question_type_metrics.items()
        if isinstance(value, dict) and value.get("efficiency")
    }
    if efficiency_groups:
        lines.extend(["", "## Efficiency By Question Type", ""])
        for question_type, metrics in sorted(efficiency_groups.items()):
            lines.append(f"### {question_type}")
            lines.append("")
            for key in EFFICIENCY_MEAN_FIELDS:
                if key in metrics:
                    lines.append(f"- {key}: `{_format_float(metrics[key])}`")
            lines.append("")
    latency_keys_present = any(
        key in summary
        for key in (
            "latency_stage_1_input_preparation_ms",
            "prepare_multimodal_ms",
            "latency_stage_2_vision_encode_ms",
            "latency_stage_3_selector_ms",
            "latency_stage_4_compress_tokens_ms",
            "latency_stage_5_embed_fuse_ms",
            "latency_stage_6_multimodal_other_ms",
            "latency_stage_7_llm_generate_ms",
            "model_generate_ms",
            "end_to_end_latency_ms",
            "latency_stage_sum_ms",
        )
    )
    if latency_keys_present:
        lines.extend([
            "",
            "## Latency Breakdown (Mean ms)",
            "",
        ])
        latency_tree = (
            ("1. input_preparation_ms", "latency_stage_1_input_preparation_ms"),
            ("2. model_generate_ms", "model_generate_ms"),
            ("2.1 prepare_multimodal_ms", "prepare_multimodal_ms"),
            ("2.1.1 vision_encode_ms", "latency_stage_2_vision_encode_ms"),
            ("2.1.2 selector_ms", "latency_stage_3_selector_ms"),
            ("2.1.3 compress_tokens_ms", "latency_stage_4_compress_tokens_ms"),
            ("2.1.4 embed_fuse_ms", "latency_stage_5_embed_fuse_ms"),
            ("2.1.5 multimodal_other_ms", "latency_stage_6_multimodal_other_ms"),
            ("2.2 llm_generate_ms", "latency_stage_7_llm_generate_ms"),
            ("3. end_to_end_latency_ms", "end_to_end_latency_ms"),
            ("4. latency_stage_sum_ms", "latency_stage_sum_ms"),
        )
        for label, key in latency_tree:
            if key in summary:
                lines.append(f"{label}: `{_format_float(summary.get(key, 0.0))}`")
    flashvid_profile_keys = (
        ("segment_ms", "flashvid_segment_ms"),
        ("score_ms", "flashvid_score_ms"),
        ("temporal_merge_ms", "flashvid_temporal_merge_ms"),
        ("cluster_ms", "flashvid_cluster_ms"),
        ("final_budget_align_ms", "flashvid_final_budget_align_ms"),
    )
    if any(key in summary for _, key in flashvid_profile_keys):
        lines.extend([
            "",
            "## FlashVID Selector Profiling (Mean ms)",
            "",
        ])
        for label, key in flashvid_profile_keys:
            if key in summary:
                lines.append(f"- {label}: `{_format_float(summary.get(key, 0.0))}`")
    carve_simplified_profile_keys = (
        ("window_ms", "carve_simplified_stage_window_ms"),
        ("select_ms", "carve_simplified_stage_select_ms"),
        ("merge_ms", "carve_simplified_stage_merge_ms"),
        ("assembly_ms", "carve_simplified_stage_assembly_ms"),
        ("total_ms", "carve_simplified_selection_ms"),
    )
    if any(key in summary for _, key in carve_simplified_profile_keys):
        lines.extend([
            "",
            "## CARVE Simplified Profiling (Mean ms)",
            "",
        ])
        for label, key in carve_simplified_profile_keys:
            if key in summary:
                lines.append(f"- {label}: `{_format_float(summary.get(key, 0.0))}`")
    if "local_3drad_eval" in summary:
        lines.extend(
            [
                "",
                "## Local 3D-RAD Eval Summary",
                "",
                "This is the local benchmark-runtime 3D-RAD evaluation path, not the original `MedUniEval/utils/eval_3d.py` output.",
                "Stored in `local_3drad_metrics.json`, `local_3drad_results.txt`, and `local_3drad_wrong_answers.json`.",
            ]
        )
    if "local_m3d_eval" in summary:
        lines.extend(
            [
                "",
                "## Local M3D Eval Summary",
                "",
                "This is the local benchmark-runtime M3D evaluation path, aligned to the official `MedUniEval/utils/eval_3d.py` M3D category-average route.",
                "Stored in `local_m3d_metrics.json`, `local_m3d_results.txt`, and `local_m3d_wrong_answers.json`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Sample Preview",
            "",
            "| sample_id | question_type | gold | pred | keep_ratio | gen_tok | stop_reason | total_latency_ms |",
            "| --- | --- | --- | --- | ---: | ---: | --- | ---: |",
        ]
    )
    for row in rows[:20]:
        gold = str(row.get("answer_choice") or row.get("answer") or "").replace("\n", " ").strip()
        pred_choice = row.get("pred_choice")
        pred_source = pred_choice if pred_choice not in {None, "", "-"} else (row.get("pred_text") or row.get("raw_output") or "")
        pred = str(pred_source).replace("\n", " ").strip()
        lines.append(
            f"| {row.get('sample_id', '-')} | {row.get('question_type', '-')} | {gold[:80]} | {pred[:80]} | "
            f"{_format_float(row.get('visual_token_keep_ratio', 1.0))} | {_format_float(row.get('generated_tokens', 0.0))} | "
            f"{str(row.get('stop_reason', '-'))[:24]} | {_format_float(row.get('end_to_end_latency_ms', row.get('latency_ms', 0.0)))} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
