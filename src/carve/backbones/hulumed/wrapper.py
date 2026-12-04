from __future__ import annotations

import os
import time
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from carve.io import load_video
from carve.utils import build_hulu_flops_spec, estimate_hulu_flops

from .method_config import SUPPORTED_HULUMED_METHODS, resolve_hulumed_method_kwargs


try:
    _BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    _BICUBIC = Image.BICUBIC


CUSTOM_HULUMED_METHODS = set(SUPPORTED_HULUMED_METHODS)


def _uniform_sample_items(items, max_items: int):
    if max_items <= 0 or len(items) <= max_items:
        return items
    if max_items == 1:
        return [items[len(items) // 2]]
    last = len(items) - 1
    indices = [round(i * last / (max_items - 1)) for i in range(max_items)]
    return [items[idx] for idx in indices]


def _resize_image(image: Image.Image, max_resolution: int) -> Image.Image:
    if max_resolution <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_resolution:
        return image
    scale = float(max_resolution) / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return image.resize((new_width, new_height), _BICUBIC)


def _canonical_visual_token_keep_ratio(meta: dict[str, Any]) -> float:
    candidate = meta.get("candidate_visual_tokens", meta.get("post_merge_visual_tokens"))
    selected = meta.get("selected_visual_tokens", candidate)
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
    if "visual_token_keep_ratio" in meta:
        try:
            return float(meta.get("visual_token_keep_ratio", 1.0))
        except Exception:
            pass
    if "select_rate" in meta:
        try:
            return float(meta.get("select_rate", 1.0))
        except Exception:
            pass
    return 0.0 if candidate_value == 0 else 1.0


def load_images(image_path):
    images = []

    def safe_open(path: str):
        try:
            with Image.open(path).convert("RGB") as image:
                return image
        except Exception:
            return None

    if isinstance(image_path, str) and os.path.isfile(image_path):
        image = safe_open(image_path)
        if image is not None:
            images.append(image)
    elif isinstance(image_path, str) and os.path.isdir(image_path):
        dir_files = sorted(os.listdir(image_path))
        if dir_files and all(name.endswith(".npy") for name in dir_files):
            images, _ = load_video(image_path, fps=1, max_frames=1800)
        else:
            for name in dir_files:
                full_path = os.path.join(image_path, name)
                if os.path.isfile(full_path):
                    image = safe_open(full_path)
                    if image is not None:
                        images.append(image)
    elif isinstance(image_path, list) and image_path and isinstance(image_path[0], str):
        for path in image_path:
            image = safe_open(path)
            if image is not None:
                images.append(image)
    elif isinstance(image_path, list) and image_path and isinstance(image_path[0], Image.Image):
        images = [image.convert("RGB") for image in image_path]
    elif isinstance(image_path, Image.Image):
        images = [image_path.convert("RGB")]
    else:
        raise ValueError(f"Unsupported image path type: {type(image_path)}")
    return images


class HuluMedWrapper:
    def __init__(
        self,
        model_path: str,
        args,
    ) -> None:
        method = str(getattr(args, "method", "") or "").strip().lower()
        # Treat the launcher-default "3d_global" (and explicit "auto") as "use config JSON value".
        _raw_tm = str(getattr(args, "transfer_mode", "") or "").strip().lower()
        if _raw_tm in {"", "auto", "default", "method_default", "3d_global"}:
            transfer_mode = None
        else:
            transfer_mode = _raw_tm
        model_kwargs = resolve_hulumed_method_kwargs(
            method=method,
            config_path=str(getattr(args, "config")),
            transfer_mode=transfer_mode,
        )

        from .upstream import HulumedQwen2ForCausalLM

        self.model = HulumedQwen2ForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            **model_kwargs,
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        self.tokenizer = self.processor.tokenizer
        self.model.eval()

        self.temperature = float(getattr(args, "temperature", 0.0))
        self.top_p = float(getattr(args, "top_p", 0.95))
        self.max_new_tokens = int(getattr(args, "max_new_tokens", 16))
        self.repetition_penalty = float(getattr(args, "repetition_penalty", 1.0))
        self.methed = method
        self.max_frames = int(getattr(args, "max_frames", 0) or 0)
        self.max_resolution = int(getattr(args, "max_resolution", 0) or 0)
        self.measure_latency = bool(getattr(args, "measure_latency", False))
        self.measure_memory = bool(getattr(args, "measure_memory", False))
        self.measure_flops = bool(getattr(args, "measure_flops", False))
        self.model_kwargs = dict(model_kwargs)
        self.resolved_method_kwargs = dict(model_kwargs)
        self.flops_spec = None
        if self.measure_flops:
            try:
                self.flops_spec = build_hulu_flops_spec(self.model)
            except Exception:
                self.flops_spec = None
        if self.max_frames > 0 and hasattr(self.processor, "max_frames"):
            self.processor.max_frames = self.max_frames
        if hasattr(self.processor, "max_resolution"):
            self.processor.max_resolution = self.max_resolution if self.max_resolution > 0 else None
        setattr(self.model, "enable_stage_timing_sync", bool(self.measure_latency))

    def _cuda_devices_used(self):
        devices = {}
        for parameter in self.model.parameters():
            if parameter.is_cuda:
                devices[str(parameter.device)] = parameter.device
        return sorted(devices.values(), key=lambda device: (device.index is None, device.index or -1))

    def _sync_cuda(self):
        for device in self._cuda_devices_used():
            torch.cuda.synchronize(device)

    def _reset_cuda_peak_memory_stats(self):
        for device in self._cuda_devices_used():
            torch.cuda.reset_peak_memory_stats(device)

    def _collect_cuda_memory_stats(self):
        devices = self._cuda_devices_used()
        if not devices:
            return {
                "memory_metrics_available": False,
                "memory_allocated_mb": 0.0,
                "memory_reserved_mb": 0.0,
                "peak_memory_allocated_mb": 0.0,
                "peak_memory_reserved_mb": 0.0,
                "sum_memory_allocated_mb": 0.0,
                "sum_memory_reserved_mb": 0.0,
                "sum_peak_memory_allocated_mb": 0.0,
                "sum_peak_memory_reserved_mb": 0.0,
                "max_device_memory_allocated_mb": 0.0,
                "max_device_memory_reserved_mb": 0.0,
                "max_device_peak_memory_allocated_mb": 0.0,
                "max_device_peak_memory_reserved_mb": 0.0,
                "preferred_peak_memory_allocated_mb": 0.0,
                "preferred_peak_memory_reserved_mb": 0.0,
            }
        allocated = [torch.cuda.memory_allocated(device) for device in devices]
        reserved = [torch.cuda.memory_reserved(device) for device in devices]
        peak_allocated = [torch.cuda.max_memory_allocated(device) for device in devices]
        peak_reserved = [torch.cuda.max_memory_reserved(device) for device in devices]
        return {
            "memory_metrics_available": True,
            "memory_allocated_mb": float(sum(allocated) / (1024.0 * 1024.0)),
            "memory_reserved_mb": float(sum(reserved) / (1024.0 * 1024.0)),
            "peak_memory_allocated_mb": float(sum(peak_allocated) / (1024.0 * 1024.0)),
            "peak_memory_reserved_mb": float(sum(peak_reserved) / (1024.0 * 1024.0)),
            "sum_memory_allocated_mb": float(sum(allocated) / (1024.0 * 1024.0)),
            "sum_memory_reserved_mb": float(sum(reserved) / (1024.0 * 1024.0)),
            "sum_peak_memory_allocated_mb": float(sum(peak_allocated) / (1024.0 * 1024.0)),
            "sum_peak_memory_reserved_mb": float(sum(peak_reserved) / (1024.0 * 1024.0)),
            "max_device_memory_allocated_mb": float(max(allocated) / (1024.0 * 1024.0)),
            "max_device_memory_reserved_mb": float(max(reserved) / (1024.0 * 1024.0)),
            "max_device_peak_memory_allocated_mb": float(max(peak_allocated) / (1024.0 * 1024.0)),
            "max_device_peak_memory_reserved_mb": float(max(peak_reserved) / (1024.0 * 1024.0)),
            "preferred_peak_memory_allocated_mb": float(max(peak_allocated) / (1024.0 * 1024.0)),
            "preferred_peak_memory_reserved_mb": float(max(peak_reserved) / (1024.0 * 1024.0)),
        }

    @staticmethod
    def _input_visual_token_stats(llm_inputs):
        grid_sizes = llm_inputs.get("grid_sizes")
        merge_sizes = llm_inputs.get("merge_sizes")
        input_ids = llm_inputs.get("input_ids")
        if grid_sizes is None or merge_sizes is None or input_ids is None:
            return {}
        per_frame_tokens = grid_sizes[:, 1] * grid_sizes[:, 2]
        pre_merge_visual_tokens = int((grid_sizes[:, 0] * per_frame_tokens).sum().item())
        pre_merge_visual_tokens_sq_sum = int(
            (grid_sizes[:, 0] * per_frame_tokens * per_frame_tokens).sum().item()
        )
        post_merge_visual_tokens = int(grid_sizes.prod(dim=1).div(merge_sizes ** 2).sum().item())
        prompt_tokens_before = int(input_ids.shape[-1])
        prompt_text_tokens = max(prompt_tokens_before - post_merge_visual_tokens, 0)
        return {
            "pre_merge_visual_tokens": int(pre_merge_visual_tokens),
            "pre_merge_visual_tokens_sq_sum": int(pre_merge_visual_tokens_sq_sum),
            "post_merge_visual_tokens": int(post_merge_visual_tokens),
            "prompt_tokens_before_compression": int(prompt_tokens_before),
            "prompt_text_tokens": int(prompt_text_tokens),
        }

    def _estimate_flops_meta(self, llm_inputs, generated_tokens: int):
        if self.flops_spec is None:
            return {"estimated_flops_available": False}
        input_stats = self._input_visual_token_stats(llm_inputs)
        model_stats = dict(
            getattr(self, "last_generation_visual_token_stats", {})
            or getattr(self, "last_visual_token_stats", {})
            or getattr(self.model, "last_generation_visual_token_stats", {})
            or getattr(self.model, "last_visual_token_stats", {})
            or {}
        )
        pre_merge_visual_tokens = int(model_stats.get("pre_merge_visual_tokens", input_stats.get("pre_merge_visual_tokens", 0)))
        pre_merge_visual_tokens_sq_sum = int(
            model_stats.get(
                "pre_merge_visual_tokens_sq_sum",
                input_stats.get("pre_merge_visual_tokens_sq_sum", 0),
            )
        )
        post_merge_visual_tokens = int(model_stats.get("post_merge_visual_tokens", input_stats.get("post_merge_visual_tokens", 0)))
        selected_visual_tokens = int(model_stats.get("selected_visual_tokens", post_merge_visual_tokens))
        projector_reencode_tokens = int(model_stats.get("projector_reencode_tokens", 0))
        prompt_text_tokens = int(input_stats.get("prompt_text_tokens", 0))
        prompt_tokens_after = int(model_stats.get("llm_prompt_tokens_after_compression", prompt_text_tokens + selected_visual_tokens))
        return estimate_hulu_flops(
            self.flops_spec,
            pre_merge_visual_tokens=pre_merge_visual_tokens,
            pre_merge_visual_tokens_sq_sum=pre_merge_visual_tokens_sq_sum,
            post_merge_visual_tokens=post_merge_visual_tokens,
            selected_tokens=selected_visual_tokens,
            llm_prompt_tokens_after_compression=prompt_tokens_after,
            generated_tokens=int(generated_tokens),
            projector_reencode_tokens=projector_reencode_tokens,
        )

    def process_messages(self, messages):
        prompt = messages.get("prompt", "")
        question_ids = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]
        self.model._ct_prune_question_text = prompt
        self.model._ct_prune_question_input_ids = question_ids.detach().cpu()
        self.model._ct_prune_tokenizer = self.tokenizer

        conversation = [{"role": "user", "content": []}]
        loaded_images = None
        image_paths_or_pil = messages.get("images") or ([messages["image"]] if "image" in messages else [])

        if image_paths_or_pil:
            if isinstance(image_paths_or_pil, str):
                if os.path.isdir(image_paths_or_pil):
                    loaded_images = load_images(image_paths_or_pil)
                elif os.path.isfile(image_paths_or_pil):
                    conversation[0]["content"].append({"type": "image", "image": {"image_path": image_paths_or_pil}})
                else:
                    raise FileNotFoundError(f"Input path not found: {image_paths_or_pil}")
            else:
                loaded_images = load_images(image_paths_or_pil)

            if loaded_images is not None:
                loaded_images = _uniform_sample_items(loaded_images, self.max_frames)
                if self.max_resolution > 0:
                    loaded_images = [_resize_image(image, self.max_resolution) for image in loaded_images]
                if len(loaded_images) > 5:
                    conversation[0]["content"].append({"type": "video", "num_frames": len(loaded_images)})
                elif 0 < len(loaded_images) <= 5:
                    for _ in loaded_images:
                        conversation[0]["content"].append({"type": "image"})

        conversation[0]["content"].append({"type": "text", "text": prompt})
        inputs = self.processor(
            images=[loaded_images] if loaded_images is not None else None,
            conversation=conversation,
            add_system_prompt=False,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.model.device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        return inputs

    def generate_output(self, messages):
        if hasattr(self.model, "last_generation_visual_token_stats"):
            self.model.last_generation_visual_token_stats = {}
        input_t0 = time.perf_counter()
        llm_inputs = self.process_messages(messages)
        if self.measure_latency or self.measure_memory:
            self._sync_cuda()
        input_preparation_ms = float((time.perf_counter() - input_t0) * 1000.0)
        memory_before = {}
        if self.measure_memory:
            self._sync_cuda()
            self._reset_cuda_peak_memory_stats()
            memory_before = self._collect_cuda_memory_stats()
        if self.measure_latency and not self.measure_memory:
            self._sync_cuda()
        t0 = time.perf_counter()

        with torch.inference_mode():
            output_ids = self.model.generate(
                **llm_inputs,
                do_sample=False,
                temperature=0,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if self.measure_latency or self.measure_memory:
            self._sync_cuda()
        model_generate_ms = float((time.perf_counter() - t0) * 1000.0)
        end_to_end_latency_ms = float(input_preparation_ms + model_generate_ms)

        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        generated_tokens = int(output_ids.shape[-1] - llm_inputs["input_ids"].shape[-1])
        if generated_tokens <= 0:
            generated_tokens = int(output_ids.shape[-1])
        generated_tokens = max(int(generated_tokens), 0)
        stop_reason = "length" if generated_tokens >= int(self.max_new_tokens) else "eos_or_finished"
        meta: dict[str, Any] = {
            "generated_tokens": int(generated_tokens),
            "stop_reason": str(stop_reason),
        }

        input_stats = self._input_visual_token_stats(llm_inputs)
        if input_stats:
            meta.update(input_stats)
        model_stats = dict(
            getattr(self.model, "last_generation_visual_token_stats", {})
            or getattr(self.model, "last_visual_token_stats", {})
            or {}
        )
        if model_stats:
            meta.update(model_stats)
        elif input_stats:
            post_merge_visual_tokens = int(input_stats.get("post_merge_visual_tokens", 0))
            meta.update(
                {
                    "candidate_visual_tokens": int(post_merge_visual_tokens),
                    "selected_visual_tokens": int(post_merge_visual_tokens),
                    "projector_reencode_tokens": 0,
                    "visual_token_keep_ratio": 1.0 if post_merge_visual_tokens > 0 else 0.0,
                }
            )

        stage_vision_encode_ms = float(model_stats.get("vision_encode_ms", 0.0))
        stage_selector_ms = float(model_stats.get("selector_ms", 0.0))
        stage_compress_tokens_ms = float(model_stats.get("compress_tokens_ms", 0.0))
        stage_embed_fuse_ms = float(model_stats.get("embed_fuse_ms", 0.0))
        prepare_multimodal_ms = float(model_stats.get("prepare_multimodal_ms", 0.0))
        stage_multimodal_other_ms = float(max(
            prepare_multimodal_ms - stage_vision_encode_ms - stage_selector_ms - stage_compress_tokens_ms - stage_embed_fuse_ms,
            0.0,
        ))
        stage_llm_generate_ms = float(max(model_generate_ms - prepare_multimodal_ms, 0.0))
        latency_stage_sum_ms = float(
            input_preparation_ms
            + stage_vision_encode_ms
            + stage_selector_ms
            + stage_compress_tokens_ms
            + stage_embed_fuse_ms
            + stage_multimodal_other_ms
            + stage_llm_generate_ms
        )
        meta["visual_token_keep_ratio"] = float(_canonical_visual_token_keep_ratio(meta))

        if self.measure_latency:
            meta.update(
                {
                    "latency_ms": float(model_generate_ms),
                    "generate_total_ms": float(model_generate_ms),
                    "model_generate_ms": float(model_generate_ms),
                    "input_preparation_ms": float(input_preparation_ms),
                    "multimodal_other_ms": float(stage_multimodal_other_ms),
                    "llm_generate_ms": float(stage_llm_generate_ms),
                    "end_to_end_latency_ms": float(end_to_end_latency_ms),
                    "latency_stage_sum_ms": float(latency_stage_sum_ms),
                    "latency_stage_1_input_preparation_ms": float(input_preparation_ms),
                    "latency_stage_2_vision_encode_ms": float(stage_vision_encode_ms),
                    "latency_stage_3_selector_ms": float(stage_selector_ms),
                    "latency_stage_4_compress_tokens_ms": float(stage_compress_tokens_ms),
                    "latency_stage_5_embed_fuse_ms": float(stage_embed_fuse_ms),
                    "latency_stage_6_multimodal_other_ms": float(stage_multimodal_other_ms),
                    "latency_stage_7_llm_generate_ms": float(stage_llm_generate_ms),
                }
            )
        if self.measure_memory:
            memory_after = self._collect_cuda_memory_stats()
            meta.update(
                {
                    "memory_metrics_available": bool(memory_after.get("memory_metrics_available", False)),
                    "memory_allocated_before_mb": float(memory_before.get("memory_allocated_mb", 0.0)),
                    "memory_allocated_after_mb": float(memory_after.get("memory_allocated_mb", 0.0)),
                    "peak_memory_allocated_mb": float(memory_after.get("peak_memory_allocated_mb", 0.0)),
                    "sum_memory_allocated_before_mb": float(memory_before.get("sum_memory_allocated_mb", 0.0)),
                    "sum_memory_allocated_after_mb": float(memory_after.get("sum_memory_allocated_mb", 0.0)),
                    "sum_peak_memory_allocated_mb": float(memory_after.get("sum_peak_memory_allocated_mb", 0.0)),
                    "max_device_memory_allocated_before_mb": float(memory_before.get("max_device_memory_allocated_mb", 0.0)),
                    "max_device_memory_allocated_after_mb": float(memory_after.get("max_device_memory_allocated_mb", 0.0)),
                    "max_device_peak_memory_allocated_mb": float(memory_after.get("max_device_peak_memory_allocated_mb", 0.0)),
                    "memory_allocated_delta_mb": float(memory_after.get("memory_allocated_mb", 0.0) - memory_before.get("memory_allocated_mb", 0.0)),
                    "sum_memory_allocated_delta_mb": float(memory_after.get("sum_memory_allocated_mb", 0.0) - memory_before.get("sum_memory_allocated_mb", 0.0)),
                    "peak_memory_allocated_delta_mb": float(memory_after.get("peak_memory_allocated_mb", 0.0) - memory_before.get("memory_allocated_mb", 0.0)),
                    "max_device_memory_allocated_delta_mb": float(memory_after.get("max_device_memory_allocated_mb", 0.0) - memory_before.get("max_device_memory_allocated_mb", 0.0)),
                    "max_device_peak_memory_allocated_delta_mb": float(memory_after.get("max_device_peak_memory_allocated_mb", 0.0) - memory_before.get("max_device_memory_allocated_mb", 0.0)),
                }
            )
        if self.measure_flops:
            meta.update(self._estimate_flops_meta(llm_inputs, generated_tokens))
        return outputs, meta

    def generate_outputs(self, messages_list, show_progress: bool = True, desc: str = "Generating Outputs"):
        outputs = []
        compose_rates = []
        iterator = tqdm(messages_list, desc=desc) if show_progress else messages_list
        for messages in iterator:
            result, extra_meta = self.generate_output(messages)
            outputs.append(result)
            if self.methed in CUSTOM_HULUMED_METHODS:
                compose_meta = {
                    "compression_rate": self.model.compression_rate.float().cpu().item(),
                    "dyn_token_rate": self.model.dyn_token_rate.float().cpu().item(),
                    "select_rate": self.model.select_rate.float().cpu().item(),
                    "visual_token_keep_ratio": self.model.select_rate.float().cpu().item(),
                }
                compose_meta.update(extra_meta)
                compose_rates.append(compose_meta)
            else:
                compose_rates.append(extra_meta)
        return outputs, compose_rates
