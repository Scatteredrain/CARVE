# Adopted from https://github.com/haotian-liu/LLaVA. Below is the original copyright:
#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""PyTorch HuluMed model."""

import importlib.util
import os
import os.path as osp
import re
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers import AutoModel
from .modeling_qwen2 import Qwen2ForCausalLM, Qwen2Model
from transformers.generation.utils import GenerateOutput
from transformers.modeling_outputs import CausalLMOutputWithPast
from .utils import get_mask_entropy


def _sync_cuda_if_enabled(module: nn.Module) -> None:
    if not bool(getattr(module, "enable_stage_timing_sync", False)):
        return
    devices: dict[str, torch.device] = {}
    for parameter in module.parameters():
        if parameter.is_cuda:
            devices[str(parameter.device)] = parameter.device
    for device in sorted(devices.values(), key=lambda item: (item.index is None, item.index or -1)):
        torch.cuda.synchronize(device)


def _ensure_carve_importable() -> None:
    env_root = os.environ.get("CARVE_ROOT", "").strip()
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve() / "src")

    cwd = Path.cwd().resolve()
    file_root = Path(__file__).resolve()
    repo_root = file_root.parents[2]
    candidates.append(repo_root)
    candidates.append(repo_root / "src")
    for root in [cwd, *cwd.parents, *file_root.parents]:
        candidates.append(root)
        candidates.append(root / "src")

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "carve" / "__init__.py").is_file():
            if key not in sys.path:
                sys.path.insert(0, key)
            return


try:
    from carve.external import (
        EXTERNAL_HULU_SELECTOR_METHODS,
        ExternalHuluSelectorConfig,
        SCOPE_OFFICIAL_LAYER_INDEX,
        SCOPE_OFFICIAL_MERGE_REDUCE,
        build_hulu_attention_summary_from_logits,
        dispatch_hulu_selector,
    )
    from carve.methods import SelectorContext
except ModuleNotFoundError as exc:
    if exc.name != "carve":
        raise
    _ensure_carve_importable()
    from carve.external import (
        EXTERNAL_HULU_SELECTOR_METHODS,
        ExternalHuluSelectorConfig,
        SCOPE_OFFICIAL_LAYER_INDEX,
        SCOPE_OFFICIAL_MERGE_REDUCE,
        build_hulu_attention_summary_from_logits,
        dispatch_hulu_selector,
    )
    from carve.methods import SelectorContext

try:
    from carve.methods import (
        CTPruneV4Config,
        CTPruneV5Config,
        select_ct_prune_v4,
        select_ct_prune_v5,
    )
except (ImportError, ModuleNotFoundError):
    CTPruneV4Config = None
    CTPruneV5Config = None
    select_ct_prune_v4 = None
    select_ct_prune_v5 = None

CONTROLLER_HEART_BEAT_EXPIRATION = 30
WORKER_HEART_BEAT_INTERVAL = 15

LOGDIR = "."

# Model Constants
IGNORE_INDEX = -100

# Image arguments
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"
IMAGE_PLACEHOLDER = "<image-placeholder>"

# Video arguments
VIDEO_TOKEN_INDEX = -201
DEFAULT_VIDEO_TOKEN = "<video>"
NUM_FRAMES = 128
MAX_FRAMES = 768
NUM_FRAMES_PER_SECOND = 1

# Audio arguments
AUDIO_TOKEN_INDEX = -202
DEFAULT_AUDIO_TOKEN = "<audio>"

# Stream arguments
STREAM_START_TOKEN = "<|stream_start|>"
STREAM_END_TOKEN = "<|stream_end|>"
STREAM_MAX_FRAMES = 400

MODAL_INDEX_MAP = {
    "<image>": -200,
    "<video>": -201,
    "<audio>": -202,
}

subimage_token_num=196
try:
    from .configuration_hulumed_qwen2 import HulumedQwen2Config
except ImportError:
    spec = importlib.util.spec_from_file_location(
        "configuration_hulumed_qwen2",
        osp.join(osp.dirname(__file__), "configuration_hulumed_qwen2.py"),
    )
    configuration_hulumed_qwen2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(configuration_hulumed_qwen2)
    HulumedQwen2Config = getattr(
        configuration_hulumed_qwen2,
        "HulumedQwen2Config",
    )


def build_mlp(depth, hidden_size, output_hidden_size):
    """Build MLP layers for projection."""
    modules = [nn.Linear(hidden_size, output_hidden_size)]
    for _ in range(1, depth):
        modules.append(nn.GELU())
        modules.append(nn.Linear(output_hidden_size, output_hidden_size))
    return nn.Sequential(*modules)


def build_vision_projector(config, delay_load=False, **kwargs):
    """Build vision projector based on config."""
    projector_type = getattr(config, 'mm_projector_type', 'linear')
    
    if projector_type == "linear":
        return nn.Linear(config.vision_encoder_config.hidden_size, config.hidden_size)
    elif projector_type.startswith("mlp"):
        return MlpGeluProjector(config, projector_type)
    else:
        raise ValueError(f'Unknown projector type: {projector_type}')


class MlpGeluProjector(nn.Module):
    """MLP projector with GELU activation."""

    def __init__(self, config, projector_type):
        super().__init__()
        
        mlp_gelu_match = re.match(r"^mlp(\d+)x_gelu$", projector_type)
        if mlp_gelu_match is None:
            raise ValueError(f"Invalid projector type format: {projector_type}")
        mlp_depth = int(mlp_gelu_match.group(1))

        self.readout = build_mlp(
            mlp_depth, 
            config.vision_encoder_config.hidden_size, 
            config.hidden_size
        )

    def forward(self, x):
        return self.readout(x)




def _ct_prune_l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _ct_prune_normalize_scores(values: torch.Tensor) -> torch.Tensor:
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


def _ct_prune_target_tokens(total_tokens: int, keep_ratio: float) -> int:
    return max(1, min(int(total_tokens), int(round(int(total_tokens) * float(keep_ratio)))))


def _visionzip_l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

class HulumedMetaModel:
    """Meta model for HuluMed that handles vision encoder initialization."""

    def __init__(self, config):
        super(HulumedMetaModel, self).__init__(config)
        print('config.vision_encoder',config.vision_encoder)
        if config.vision_encoder is not None:
            # Load from pretrained path
            print('Load from pretrained path')
            self.vision_encoder = AutoModel.from_pretrained(
                config.vision_encoder,
                attn_implementation=self.config._attn_implementation,
                torch_dtype=self.dtype,
            )
            self.config.vision_encoder_config = self.vision_encoder.config
            self.config.vision_encoder = None
        elif config.vision_encoder_config is not None:
            # Build from config
            print('Build from config')
            self.vision_encoder = AutoModel.from_config(
                self.config.vision_encoder_config,
                attn_implementation=self.config._attn_implementation,
                torch_dtype=self.dtype,
            )
        else:
            raise ValueError("Vision encoder is not provided in config")
        
        self.mm_projector = build_vision_projector(config)

    def get_vision_encoder(self):
        return self.vision_encoder

    def get_mm_projector(self):
        return self.mm_projector


class HulumedQwen2Model(HulumedMetaModel, Qwen2Model):
    """HuluMed Qwen2 Model."""
    
    config_class = HulumedQwen2Config

    def __init__(self, config: HulumedQwen2Config):
        super(HulumedQwen2Model, self).__init__(config)


class HulumedMetaForCausalLM(ABC):
    """Meta class for HuluMed Causal LM with multimodal support."""

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_encoder(self):
        return self.get_model().get_vision_encoder()

    def get_mm_projector(self):
        return self.get_model().get_mm_projector()

    def encode_images(
        self,
        pixel_values: torch.FloatTensor,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        attention_layer_index: int | None = None,
        return_attention_key: bool = False,
        return_attention_query: bool = False,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Encode images using vision encoder and projector."""
        raw_features, logits, attn_key, attn_query = self.get_model().get_vision_encoder()(
            pixel_values=pixel_values,
            grid_sizes=grid_sizes,
            merge_sizes=merge_sizes,
            return_logits_layer_index=attention_layer_index,
            return_key=bool(return_attention_key),
            return_query=bool(return_attention_query),
        )
        mm_features = self.get_model().mm_projector(raw_features)

        return raw_features, mm_features, logits, attn_key, attn_query

    def _get_valid_visual_tokens(
        self,
        mm_features: torch.FloatTensor,
        batched_num_patches: torch.LongTensor,
        modals: List[str],
    ):
        """Filter out text-only samples and keep only valid visual tokens."""
        valid_masks = []
        for num_patches, modal in zip(batched_num_patches, modals):
            valid_mask = torch.full(
                (num_patches,), 
                modal != "text", 
                dtype=torch.bool, 
                device=mm_features.device
            )
            valid_masks.append(valid_mask)
        mm_features = mm_features[torch.cat(valid_masks)]
        return mm_features

    def _maybe_truncate_visual_tokens(
        self,
        mm_features: torch.FloatTensor,
        compression_mask: torch.BoolTensor,
        batched_num_patches: torch.LongTensor,
        modals: List[str],
        input_ids: torch.LongTensor,
        position_ids: Optional[torch.LongTensor] = None,
    ):
        """Truncate visual tokens if necessary based on position_ids."""
        if position_ids is None or mm_features.shape[0] == input_ids.eq(self.config.image_token_index).sum():
            return mm_features, compression_mask

        truncation_mask = []
        for num_patches, modal in zip(batched_num_patches, modals):
            if modal == "text":
                truncation_mask.append(torch.ones((0,), dtype=torch.bool, device=input_ids.device))
            else:
                truncation_mask.append(torch.ones((num_patches,), dtype=torch.bool, device=input_ids.device))

        seq_end_indices = torch.nonzero(position_ids == 0)[:, 0]
        seq_end_indices = seq_end_indices[seq_end_indices > 0].tolist() + [len(input_ids)]
        seq_start_indices = [0] + seq_end_indices[:-1]
        num_visual_tokens = [
            input_ids[start:end].eq(self.config.image_token_index).sum()
            for start, end in zip(seq_start_indices, seq_end_indices)
        ]

        for n, mask in zip(num_visual_tokens, truncation_mask):
            if len(mask) > 0:
                mask[n:] = False
        truncation_mask = torch.cat(truncation_mask)

        return mm_features[truncation_mask], compression_mask[truncation_mask]

    def _get_compression_mask(
        self,
        pixel_values: torch.FloatTensor,
        batched_num_patches: torch.LongTensor,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modals: List[str],
        threshold: float = 0.1,
        min_tokens: int = 1,
    ) -> torch.BoolTensor:
        """Get compression mask for video tokens based on frame differences."""
        batched_images = pixel_values.split(grid_sizes.prod(dim=1).tolist(), dim=0)
        compression_masks = []

        for images, num_patches, grid_size, merge_size, modal in zip(
            batched_images, batched_num_patches, grid_sizes, merge_sizes, modals
        ):
            t, h, w = grid_size
            if modal == "image" or (modal == "video" and t == 1):
                compression_masks.append(torch.ones((num_patches,), dtype=torch.bool, device=images.device))

            elif modal == "video":
                # Video token compression based on pixel differences
                images = images.view(t, (h // merge_size) * (w // merge_size), -1)  # (t, P, D)
                if self.slice_compose:
                    # Cumulative reference frame + whole-frame L1 distance
                    mask = []
                    ref_index = 0
                    for i in range(1,t):
                        frame_l1 = torch.abs(images[i] - images[ref_index]).mean()
                        # Keep frame if whole-frame L1 distance > gamma
                        if frame_l1 > self.gamma:
                            ref_index = i
                            img_mask = torch.ones(images.shape[1], dtype=torch.bool, device=images.device)
                        else:
                            img_mask = torch.zeros(images.shape[1], dtype=torch.bool, device=images.device)
                        mask.append(img_mask)

                    stacked_masks = torch.stack(mask, dim=0)
                    
                    # Prepend first image (always kept by default)
                    first_mask = torch.ones(images.shape[1], dtype=torch.bool, device=images.device).unsqueeze(0)
                    mask = torch.cat([first_mask, stacked_masks], dim=0)
                else:
                    pixel_diff = images[1:] - images[:-1]
                    pixel_diff = torch.abs(pixel_diff).mean(dim=-1) * 255
                    pixel_diff = torch.cat([torch.full_like(pixel_diff[0:1], threshold + 1), pixel_diff], dim=0)
                    mask = (pixel_diff / 255.0) > threshold

                # 7) ensure at least min_tokens per frame
                padding_ids = torch.nonzero(mask.sum(dim=1) < min_tokens)[:, 0]
                mask[padding_ids, :min_tokens] = 1
                compression_masks.append(mask.flatten())

            else:
                # Pseudo image case
                compression_masks.append(torch.ones((0,), dtype=torch.bool, device=images.device))

        return torch.cat(compression_masks)

    def _compress_visual_tokens(
        self,
        compression_mask: torch.BoolTensor,
        mm_features: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ):
        """Compress visual tokens based on compression mask."""
        mm_features = mm_features[compression_mask]
        image_selected = (input_ids == self.config.image_token_index)

        text_masks = torch.logical_not(image_selected)
        text_masks[image_selected] = compression_mask
        input_ids = input_ids[text_masks]

        if attention_mask is not None:
            attention_mask = attention_mask[text_masks]
        if labels is not None:
            labels = labels[text_masks]
        if position_ids is not None:
            position_ids = position_ids[text_masks]
            pos_start = [0] + torch.nonzero(position_ids == 0)[:, 0].tolist()
            pos_end = pos_start[1:] + [len(input_ids)]
            position_ids = torch.cat([
                torch.arange(end - start, device=input_ids.device) 
                for start, end in zip(pos_start, pos_end)
            ])

        return mm_features, input_ids, attention_mask, position_ids, labels

    def dyn_token_compose(
        self,
        mm_features: torch.FloatTensor,
        batched_num_patches: torch.LongTensor,
        attn_logits: torch.FloatTensor,
        attn_keys: torch.FloatTensor,
        merge_sizes :torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.BoolTensor]:
        """
        Apply dyn_token token selection based on attention scores.

        Selects dominant tokens (65%) by attention weight and contextual tokens (5%)
        by similarity clustering, then aggregates remaining tokens.

        Args:
            mm_features: Visual features [num_tokens, hidden_dim]
            attn_logits: Attention logits [num_tokens]
            attn_key: Key states [num_heads, num_tokens, head_dim]

        Returns:
            selected_features: Selected visual features with aggregated contextual tokens
            selection_mask: Boolean mask for selected tokens (True = keep)
        """
        batched_images = mm_features.split(batched_num_patches.tolist(), dim=0)

        compression_masks = []
        select_masks = []

        for mm_feature,attn_logit,attn_key,merge_size in zip(batched_images,attn_logits,attn_keys,merge_sizes):
            device = mm_feature.device
            attn_logit = attn_logit.to(device=device)
            attn_key = attn_key.to(device=device)

            with torch.no_grad():
                attn_mean = attn_logit.mean(dim=0)  

                attn_mean = attn_mean.sum(dim=0) 
                attn_mean = attn_mean.view(attn_mean.shape[0] // merge_size**2, -1).mean(dim=-1)

                attn_key = attn_key.view(attn_key.shape[0], attn_key.shape[1] // merge_size**2, merge_size**2, attn_key.shape[-1]).mean(dim=2)
                attn_key = attn_key.mean(dim=0).unsqueeze(0)
        
            num_tokens = attn_mean.size(0)

            # Calculate selection ratios
            attn_probs = torch.nn.functional.softmax(attn_mean, dim=-1)
            contextual_num = max(int(0.05 * num_tokens), 1)
            topk_indices = get_mask_entropy(attn_probs, tau=self.tau)

            select_mask = torch.zeros_like(attn_mean, dtype=torch.bool)
            select_mask[topk_indices] = True

            # Step 2: Process contextual tokens (non-dominant tokens)
            contextual_mask = ~select_mask
            metric_filtered = attn_key[:, contextual_mask]
            available_contextual = int(metric_filtered.shape[1])
            if available_contextual == 0:
                compression_masks.append(mm_feature.clone())
                select_masks.append(select_mask)
                del attn_key, metric_filtered
                continue
            actual_contextual_num = min(contextual_num, available_contextual)
            # Output attention from the last layer
            # self.last_attn_mean = metric_filtered.clone().detach()
            metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            del attn_key, metric_filtered  # Free memory

            # Step 3: Select contextual token targets via uniform sampling
            step = max(1, metric_normalized.shape[1] // actual_contextual_num)
            target_indices = torch.arange(0, metric_normalized.shape[1], step, device=device)[:actual_contextual_num]
            target_tokens = metric_normalized[:, target_indices, :]

            # Step 4: Aggregate non-contextual tokens into targets
            tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1], device=device), target_indices), :]
            
            if int(tokens_to_merge.shape[1]) > 0:
                similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
                assign_one_hot = torch.zeros(
                    tokens_to_merge.shape[0], tokens_to_merge.shape[1], actual_contextual_num,
                    dtype=attn_mean.dtype, device=device
                )
                assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
                counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
            else:
                assign_one_hot = None
                counts = None

            # Step 5: Combine dominant and contextual token masks
            false_pos = (~select_mask).nonzero(as_tuple=True)[0]
            select_mask[false_pos[target_indices]] = True

            # Step 6: Aggregate token features
            # Get indices in the original mm_features space
            contexual_input_idx = false_pos[target_indices]

            # Aggregate non-selected tokens into contextual tokens
            hidden_states_filtered = mm_feature[contextual_mask]  # All non-dominant tokens
            hidden_to_merge = hidden_states_filtered[~torch.isin(
                torch.arange(hidden_states_filtered.shape[0], device=device),
                target_indices
            )]
            target_hidden = hidden_states_filtered[target_indices]  # Contextual target tokens
            if assign_one_hot is not None and int(hidden_to_merge.shape[0]) > 0:
                aggregated_hidden = (
                    torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge.unsqueeze(0)).squeeze(0)
                    / counts.squeeze(0)
                )
                contextual_token = target_hidden + aggregated_hidden
            else:
                aggregated_hidden = None
                contextual_token = target_hidden

            # Step 7: Build output features
            # Only update contextual anchor tokens
            selected_feature = mm_feature.clone()
            selected_feature[contexual_input_idx] = contextual_token
            
            compression_masks.append(selected_feature)
            select_masks.append(select_mask)
            
            del contextual_token, hidden_states_filtered, hidden_to_merge
            if aggregated_hidden is not None:
                del aggregated_hidden
            
        return torch.cat(compression_masks),torch.cat(select_masks)

    def _visionzip_attention_score(
        self,
        attn_logits,
        frame_merge_sizes: torch.LongTensor,
        mm_features: torch.FloatTensor,
    ) -> torch.FloatTensor:
        device = mm_features.device
        scores = []
        try:
            for frame_logits, merge_size in zip(attn_logits, frame_merge_sizes):
                frame = frame_logits.to(device=device, dtype=torch.float32)
                if frame.dim() >= 3:
                    frame_score = frame.mean(dim=0).sum(dim=0)
                elif frame.dim() == 2:
                    frame_score = frame.mean(dim=0)
                elif frame.dim() == 1:
                    frame_score = frame
                else:
                    continue
                merge = max(int(merge_size.item()), 1)
                if merge > 1 and frame_score.numel() % (merge * merge) == 0:
                    frame_score = frame_score.view(frame_score.shape[0] // (merge * merge), merge * merge).mean(dim=-1)
                scores.append(frame_score.reshape(-1))
        except Exception:
            scores = []
        if scores:
            attention_score = torch.cat(scores, dim=0)
            if attention_score.numel() >= mm_features.shape[0]:
                return _ct_prune_normalize_scores(attention_score[: mm_features.shape[0]])
        return _ct_prune_normalize_scores(mm_features.float().norm(dim=-1))

    def _visionzip_token_compose(
        self,
        raw_features: torch.FloatTensor,
        attn_scores: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.BoolTensor]:
        n = int(raw_features.shape[0])
        device = raw_features.device
        target_total = _ct_prune_target_tokens(n, float(self.visionzip_keep_ratio))
        if target_total >= n:
            return raw_features, torch.ones(n, dtype=torch.bool, device=device)

        dominant_num = max(1, min(target_total, int(round(float(self.visionzip_dominant_ratio) * n))))
        contextual_num = max(1, int(round(float(self.visionzip_contextual_ratio) * n)))
        contextual_num = min(contextual_num, max(target_total - dominant_num, 0))
        if dominant_num + contextual_num < target_total:
            dominant_num = target_total - contextual_num

        topk_indices = torch.topk(attn_scores.float(), k=min(dominant_num, n), largest=True).indices
        dominant_mask = torch.zeros(n, dtype=torch.bool, device=device)
        dominant_mask[topk_indices] = True

        selected_feature = raw_features.clone()
        selected_mask = dominant_mask.clone()

        if contextual_num <= 0:
            return selected_feature, selected_mask

        remaining_idx = torch.where(~dominant_mask)[0]
        if remaining_idx.numel() == 0:
            return selected_feature, selected_mask

        contextual_num = min(int(contextual_num), int(remaining_idx.numel()))
        metric = _visionzip_l2_normalize(raw_features[remaining_idx].float())
        step = max(1, metric.shape[0] // contextual_num)
        target_local = torch.arange(0, metric.shape[0], step, device=device)[:contextual_num]
        target_idx = remaining_idx[target_local]
        all_local = torch.arange(metric.shape[0], device=device)
        merge_local_mask = ~torch.isin(all_local, target_local)
        tokens_to_merge = metric[merge_local_mask]
        target_tokens = metric[target_local]

        contextual_tokens = raw_features[target_idx].float()
        if tokens_to_merge.numel() > 0:
            similarity = tokens_to_merge @ target_tokens.T
            assign_one_hot = torch.zeros(
                tokens_to_merge.shape[0],
                contextual_num,
                dtype=torch.float32,
                device=device,
            )
            assign_one_hot.scatter_(1, similarity.argmax(dim=1, keepdim=True), 1.0)
            counts = assign_one_hot.sum(dim=0, keepdim=True).T.clamp(min=1.0)
            hidden_filtered = raw_features[remaining_idx].float()
            hidden_to_merge = hidden_filtered[merge_local_mask]
            aggregated_hidden = assign_one_hot.T @ hidden_to_merge
            contextual_tokens = hidden_filtered[target_local] + (aggregated_hidden / counts)

        selected_feature[target_idx] = contextual_tokens.to(raw_features.dtype)
        selected_mask[target_idx] = True
        return selected_feature, selected_mask

    def _external_selector_text_embeddings(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor | None:
        question_input_ids = getattr(self, "_ct_prune_question_input_ids", None)
        if isinstance(question_input_ids, torch.Tensor) and question_input_ids.numel() > 0:
            return self.get_model().embed_tokens(
                question_input_ids.to(device=input_ids.device, dtype=torch.long)
            ).detach()
        text_mask = input_ids != self.config.image_token_index
        if attention_mask is not None:
            text_mask = text_mask & attention_mask.bool()
        if bool(text_mask.any()):
            return self.get_model().embed_tokens(input_ids[text_mask]).detach()
        return None

    def _maybe_build_analysis_artifact(
        self,
        *,
        raw_features: torch.Tensor,
        mm_features: torch.Tensor,
        token_coords: torch.Tensor,
        grid_thw: torch.Tensor,
        combined_mask: torch.Tensor,
        text_embeddings: torch.Tensor | None,
        attention_summary: dict | None,
        selector_output=None,
    ) -> None:
        if not bool(getattr(self, "enable_analysis_artifacts", False)):
            self.last_analysis_artifact = None
            return

        artifact: dict[str, Any] = {
            "raw_features": raw_features.detach().cpu().to(dtype=torch.float16),
            "mm_features": mm_features.detach().cpu().to(dtype=torch.float16),
            "token_coords": token_coords.detach().cpu().to(dtype=torch.int16),
            "grid_thw": grid_thw.detach().cpu().to(dtype=torch.int16),
            "selected_mask": combined_mask.detach().cpu().to(dtype=torch.bool),
            "question_text": str(getattr(self, "_ct_prune_question_text", "") or ""),
            "attention_layer_index_used": (
                None
                if getattr(self, "last_visual_token_stats", {}).get("attention_layer_index_used") is None
                else int(getattr(self, "last_visual_token_stats", {}).get("attention_layer_index_used"))
            ),
        }
        if text_embeddings is not None and int(text_embeddings.numel()) > 0:
            artifact["text_condition_embedding"] = text_embeddings.detach().cpu().to(dtype=torch.float16)
        if isinstance(attention_summary, dict):
            for key in ("column_score", "z_support", "z_isolation"):
                value = attention_summary.get(key)
                if isinstance(value, torch.Tensor):
                    artifact[key] = value.detach().cpu().to(dtype=torch.float16)
        if selector_output is not None and isinstance(selector_output.meta, dict):
            for key in (
                "ct_prune_v4_token_scores",
                "ct_prune_v4_alignment_scores",
                "ct_prune_v4_attention_scores",
                "ct_prune_v4_continuity_scores",
                "ct_prune_v4_anomaly_scores",
                "ct_prune_v4_selected_order",
                "ct_prune_v5_token_scores",
                "ct_prune_v5_alignment_scores",
                "ct_prune_v5_attention_scores",
                "ct_prune_v5_support_scores",
                "ct_prune_v5_isolation_scores",
                "ct_prune_v5_selected_order",
            ):
                value = selector_output.meta.get(key)
                if value is None:
                    continue
                if isinstance(value, torch.Tensor):
                    artifact[key] = value.detach().cpu()
                elif isinstance(value, (list, tuple)):
                    if value and isinstance(value[0], (int, bool)):
                        artifact[key] = torch.tensor(value, dtype=torch.int32)
                    elif value and isinstance(value[0], float):
                        artifact[key] = torch.tensor(value, dtype=torch.float16)
                    else:
                        artifact[key] = list(value)
                else:
                    artifact[key] = value
        self.last_analysis_artifact = artifact
    
    @staticmethod
    def cal_compose_rate(mask):
        return mask.sum()/(mask.shape[0])

    def _external_selector_config(self) -> ExternalHuluSelectorConfig | None:
        method = str(getattr(self, "external_selector_method", "") or "").strip().lower()
        if method not in EXTERNAL_HULU_SELECTOR_METHODS:
            return None
        return ExternalHuluSelectorConfig(
            method=method,
            keep_ratio=float(self.external_selector_keep_ratio),
            transfer_mode=str(getattr(self, "external_selector_transfer_mode", "3d_global")),
            fopru_strategy=str(self.fopru_strategy),
            scope_alpha=float(self.scope_alpha),
            scope_combine_mode=str(self.scope_combine_mode),
            scope_saliency_axis=str(self.scope_saliency_axis),
            fastvid_dyseg_c=int(self.fastvid_dyseg_c),
            fastvid_dyseg_tau=float(self.fastvid_dyseg_tau),
            fastvid_dyseg_ignore=float(self.fastvid_dyseg_ignore),
            fastvid_stprune_d=float(self.fastvid_stprune_d),
            fastvid_dtm_p=int(self.fastvid_dtm_p),
            fastvid_dtm_beta=float(self.fastvid_dtm_beta),
            flashvid_alpha=float(getattr(self, "flashvid_alpha", 0.7)),
            flashvid_token_selection_method=str(getattr(self, "flashvid_token_selection_method", "attn_div")),
            flashvid_temporal_threshold=float(getattr(self, "flashvid_temporal_threshold", 0.8)),
            flashvid_do_segment=bool(getattr(self, "flashvid_do_segment", True)),
            flashvid_segment_threshold=float(getattr(self, "flashvid_segment_threshold", 0.9)),
            flashvid_min_segment_num=int(getattr(self, "flashvid_min_segment_num", 8)),
            flashvid_complementary_segment=bool(getattr(self, "flashvid_complementary_segment", True)),
            flashvid_expansion=float(getattr(self, "flashvid_expansion", 1.0)),
            flashvid_cluster_max_k=int(getattr(self, "flashvid_cluster_max_k", 7)),
            visionzip_dominant_ratio=float(self.visionzip_dominant_ratio),
            visionzip_contextual_ratio=float(self.visionzip_contextual_ratio),
            react_delta_sup=float(getattr(self, "react_delta_sup", 0.85)),
            react_eta=float(getattr(self, "react_eta", 2.0)),
            react_rho_detail=float(getattr(self, "react_rho_detail", 0.10)),
            react_pf_w1=float(getattr(self, "react_pf_w1", 1.0)),
            react_pf_w2=float(getattr(self, "react_pf_w2", 0.3)),
            react_pf_w3=float(getattr(self, "react_pf_w3", 0.5)),
            react_pf_w4=float(getattr(self, "react_pf_w4", 0.2)),
            react_v3_ctx_w1=float(getattr(self, "react_v3_ctx_w1", 1.0)),
            react_v3_ctx_w2=float(getattr(self, "react_v3_ctx_w2", 0.5)),
            react_v3_ctx_w3=float(getattr(self, "react_v3_ctx_w3", 0.2)),
            react_v3_ctx_w4=float(getattr(self, "react_v3_ctx_w4", 0.3)),
            react_v3_merge_enabled=bool(getattr(self, "react_v3_merge_enabled", True)),
            react_v6_ctx_w1=float(getattr(self, "react_v6_ctx_w1", 0.6)),
            react_v6_window_use_saliency=bool(getattr(self, "react_v6_window_use_saliency", False)),
            react_v6_alloc_base_plus_bonus=bool(getattr(self, "react_v6_alloc_base_plus_bonus", True)),
            react_v6_merge_enabled=bool(getattr(self, "react_v6_merge_enabled", True)),
            react_v6_merge_soft=bool(getattr(self, "react_v6_merge_soft", True)),
            react_v7_adaptive_windows=bool(getattr(self, "react_v7_adaptive_windows", True)),
            react_v7_redundancy_tau=float(getattr(self, "react_v7_redundancy_tau", 1.0)),
            react_v7_merge_enabled=bool(getattr(self, "react_v7_merge_enabled", True)),
            react_v7_merge_soft=bool(getattr(self, "react_v7_merge_soft", True)),
            react_v7_alloc_base_plus_bonus=bool(getattr(self, "react_v7_alloc_base_plus_bonus", True)),
            carve_rho=float(getattr(self, "carve_rho", 0.25)),
            carve_tau=float(getattr(self, "carve_tau", 1.0)),
            carve_L_min=int(getattr(self, "carve_L_min", 2)),
            carve_L_max=int(getattr(self, "carve_L_max", 8)),
            carve_delta=int(getattr(self, "carve_delta", 1)),
            carve_b1=float(getattr(self, "carve_b1", 1.0)),
            carve_b2=float(getattr(self, "carve_b2", 1.0)),
            carve_b3=float(getattr(self, "carve_b3", 0.5)),
            carve_beta_temp=float(getattr(self, "carve_beta_temp", 4.0)),
            carve_K_min=int(getattr(self, "carve_K_min", 1)),
            carve_drop_size_term=bool(getattr(self, "carve_drop_size_term", False)),
            carve_drop_transition_pin=bool(getattr(self, "carve_drop_transition_pin", False)),
            carve_force_uniform_windows=bool(getattr(self, "carve_force_uniform_windows", False)),
            carve_disable_merge=bool(getattr(self, "carve_disable_merge", False)),
            carve_merge_ignore_window=bool(getattr(self, "carve_merge_ignore_window", False)),
            carve_force_grid_ctx=bool(getattr(self, "carve_force_grid_ctx", False)),
            carve_detail_att_w=float(getattr(self, "carve_detail_att_w", 0.0)),
            carve_target_tokens_per_slice=int(getattr(self, "carve_target_tokens_per_slice", 32)),
            carve_theta_merge=float(getattr(self, "carve_theta_merge", 0.1)),
            carve_gamma_q=float(getattr(self, "carve_gamma_q", 0.9)),
            carve_eta=float(getattr(self, "carve_eta", 0.6)),
            carve_boundary_down=float(getattr(self, "carve_boundary_down", 0.3)),
            carve_nms_r=int(getattr(self, "carve_nms_r", 2)),
            carve_kappa=int(getattr(self, "carve_kappa", 2)),
            carve_weighted_merge=bool(getattr(self, "carve_weighted_merge", True)),
            carve_merge_tau=float(getattr(self, "carve_merge_tau", 0.1)),
            carve_merge_basis=str(getattr(self, "carve_merge_basis", "feature")),
            carve_zeta=float(getattr(self, "carve_zeta", 0.0)),
            carve_use_attention=bool(getattr(self, "carve_use_attention", True)),
            carve_att_w=float(getattr(self, "carve_att_w", 1.0)),
            carve_use_query_guidance=bool(getattr(self, "carve_use_query_guidance", False)),
            carve_q_pool=str(getattr(self, "carve_q_pool", "topk_mean")),
            carve_q_topk=int(getattr(self, "carve_q_topk", 8)),
            carve_w_qrel=float(getattr(self, "carve_w_qrel", 1.0)),
            carve_w_change=float(getattr(self, "carve_w_change", 1.0)),
            carve_window_agg=str(getattr(self, "carve_window_agg", "q90")),
            carve_slice_coverage=float(getattr(self, "carve_slice_coverage", 0.5)),
            carve_min_skip_ratio=float(getattr(self, "carve_min_skip_ratio", 0.0)),
            carve_use_soft_alloc=bool(getattr(self, "carve_use_soft_alloc", False)),
            carve_soft_rho_min=float(getattr(self, "carve_soft_rho_min", 0.25)),
            carve_soft_w_change=float(getattr(self, "carve_soft_w_change", 1.0)),
            carve_soft_w_res=float(getattr(self, "carve_soft_w_res", 0.5)),
            carve_soft_temp=float(getattr(self, "carve_soft_temp", 1.0)),
            carve_soft_coverage=float(getattr(self, "carve_soft_coverage", 0.5)),
            carve_soft_res_edge_debias=bool(getattr(self, "carve_soft_res_edge_debias", True)),
            carve_simplified_tau=float(getattr(self, "carve_simplified_tau", 1.0)),
            carve_simplified_L_min=int(getattr(self, "carve_simplified_L_min", 2)),
            carve_simplified_key_slices_per_window=int(getattr(self, "carve_simplified_key_slices_per_window", 1)),
            carve_simplified_merge_threshold=float(getattr(self, "carve_simplified_merge_threshold", 0.8)),
            carve_simplified_residual_quantile=float(getattr(self, "carve_simplified_residual_quantile", 0.9)),
            carve_simplified_lambda_attention=float(getattr(self, "carve_simplified_lambda_attention", 1.0)),
            carve_simplified_lambda_residual=float(getattr(self, "carve_simplified_lambda_residual", 1.0)),
            carve_simplified_merge_temperature=float(getattr(self, "carve_simplified_merge_temperature", 0.1)),
            carve_simplified_disable_transition=bool(getattr(self, "carve_simplified_disable_transition", False)),
            carve_dominant_window_tau=float(getattr(self, "carve_dominant_window_tau", 1.0)),
            carve_dominant_L_min=int(getattr(self, "carve_dominant_L_min", 2)),
            carve_dominant_detail_ratio=float(getattr(self, "carve_dominant_detail_ratio", 0.25)),
            carve_dominant_merge_threshold=float(getattr(self, "carve_dominant_merge_threshold", 0.8)),
            carve_dominant_residual_quantile=float(getattr(self, "carve_dominant_residual_quantile", 0.9)),
            carve_dominant_merge_temperature=float(getattr(self, "carve_dominant_merge_temperature", 0.1)),
            carve_dominant_disable_transition=bool(getattr(self, "carve_dominant_disable_transition", True)),
            carve_dominant_window_signal=str(getattr(self, "carve_dominant_window_signal", "feature")),
            carve_dominant_merge_metric=str(getattr(self, "carve_dominant_merge_metric", "feature")),
        )

    def _external_selector_attention_layer_index(self, selector_config: ExternalHuluSelectorConfig | None) -> int:
        if selector_config is None:
            return -1
        if selector_config.method == "scope":
            return int(getattr(self, "scope_attention_layer_index", SCOPE_OFFICIAL_LAYER_INDEX))
        return int(getattr(self, "external_attention_layer_index", -1))

    def _resolve_attention_artifact_plan(self, selector_config: ExternalHuluSelectorConfig | None) -> tuple[int | None, bool, bool, str]:
        if self.use_ct_prune_v5a:
            return -1, True, True, "scores_queries_keys"
        if self.use_ct_prune_v4a:
            return -1, True, False, "scores_and_keys"
        if selector_config is not None:
            method = str(selector_config.method)
            if method in {"react_v5", "react_v6", "react_v7", "carve", "carve_fast"}:
                return self._external_selector_attention_layer_index(selector_config), True, False, "scores_and_keys"
            if method == "carve_dominant" and str(getattr(selector_config, "carve_dominant_merge_metric", "feature")).strip().lower() == "attn_key":
                return self._external_selector_attention_layer_index(selector_config), True, False, "scores_and_keys"
            if method in {"visionzip", "fopru", "scope", "fastvid", "flashvid", "react_v2", "react_v3", "react_v4", "carve_simplified", "carve_dominant"}:
                return self._external_selector_attention_layer_index(selector_config), False, False, "scores_only"
            return None, False, False, "none"
        if self.use_visionzip:
            return -1, False, False, "scores_only"
        if self.token_compose:
            return -1, True, False, "scores_and_keys"
        return None, False, False, "none"

    def _external_selector_attention_summary(
        self,
        *,
        selector_config: ExternalHuluSelectorConfig,
        attn_logits,
        attn_key,
        frame_merge_sizes: torch.LongTensor,
        mm_features: torch.FloatTensor,
    ) -> dict | None:
        _summary_methods = {"visionzip", "fopru", "scope", "fastvid", "flashvid", "react_v2", "react_v3", "react_v4", "react_v5", "react_v6", "react_v7", "carve_simplified", "carve_dominant"}
        _carve_needs_attn = selector_config.method in ("carve", "carve_fast") and (
            str(getattr(selector_config, "carve_merge_basis", "feature")).strip().lower() == "attn_key"
            or bool(getattr(selector_config, "carve_use_attention", False))
            or float(getattr(selector_config, "carve_detail_att_w", 0.0)) > 0.0
        )
        if selector_config.method not in _summary_methods and not _carve_needs_attn:
            return None
        merge_reduce = (
            SCOPE_OFFICIAL_MERGE_REDUCE
            if selector_config.method == "scope"
            else str(getattr(self, "external_attention_merge_reduce", "mean"))
        )
        layer_index = self._external_selector_attention_layer_index(selector_config)
        return build_hulu_attention_summary_from_logits(
            attn_logits=attn_logits,
            frame_merge_sizes=frame_merge_sizes,
            mm_features=mm_features,
            attn_key=attn_key,
            layer_index=layer_index,
            merge_reduce=merge_reduce,
        )

    def _ct_prune_v4a_build_token_coords(
        self,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modals: List[str],
        device: torch.device,
    ) -> torch.LongTensor:
        coords = []
        for grid_size, merge_size, modal in zip(grid_sizes, merge_sizes, modals):
            if modal == "text":
                continue
            t = int(grid_size[0].item())
            h = int(grid_size[1].item())
            w = int(grid_size[2].item())
            m = max(int(merge_size.item()), 1)
            h_red = max(h // m, 1)
            w_red = max(w // m, 1)
            z = torch.arange(t, device=device, dtype=torch.long)[:, None, None].expand(t, h_red, w_red)
            y = torch.arange(h_red, device=device, dtype=torch.long)[None, :, None].expand(t, h_red, w_red)
            x = torch.arange(w_red, device=device, dtype=torch.long)[None, None, :].expand(t, h_red, w_red)
            coords.append(torch.stack([z.reshape(-1), y.reshape(-1), x.reshape(-1)], dim=1))
        if not coords:
            return torch.zeros((0, 3), dtype=torch.long, device=device)
        return torch.cat(coords, dim=0)

    def _pixel_inter_slice_change(
        self,
        pixel_values: torch.FloatTensor,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modals: List[str],
        grid_t: int,
    ) -> torch.Tensor | None:
        """Length-(t-1) pixel-domain inter-slice L1 change (MedPruner-style), aligned to the
        merged grid_t. Computed for a single video volume (selector path is batch_size=1);
        returns None if unavailable so the selector falls back to the feature-domain signal."""
        if int(grid_t) <= 1:
            return None
        try:
            batched_images = pixel_values.split(grid_sizes.prod(dim=1).tolist(), dim=0)
        except Exception:
            return None
        for images, grid_size, modal in zip(batched_images, grid_sizes, modals):
            if modal != "video":
                continue
            t = int(grid_size[0].item())
            if t != int(grid_t):
                continue
            frame_vec = images.reshape(t, -1).float()
            g = (frame_vec[1:] - frame_vec[:-1]).abs().mean(dim=-1).clamp(min=0.0)
            if int(g.numel()) == int(grid_t) - 1:
                return g.detach()
            return None
        return None

    def _ct_prune_v4a_expand_frame_merge_sizes(
        self,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modals: List[str],
        device: torch.device,
    ) -> torch.LongTensor:
        per_frame = []
        for grid_size, merge_size, modal in zip(grid_sizes, merge_sizes, modals):
            if modal == "text":
                continue
            t = int(grid_size[0].item())
            per_frame.append(torch.full((t,), int(merge_size.item()), dtype=torch.long, device=device))
        if not per_frame:
            return torch.zeros((0,), dtype=torch.long, device=device)
        return torch.cat(per_frame, dim=0)


    @staticmethod
    def _merge_patch_head_features(frame_tensor: torch.Tensor, merge_size: int) -> torch.Tensor:
        merge = max(int(merge_size), 1)
        if merge <= 1 or frame_tensor.numel() == 0:
            return frame_tensor
        group = merge * merge
        seq_len = int(frame_tensor.shape[-2])
        usable = int(seq_len // group) * group
        if usable <= 0:
            return frame_tensor
        prefix = frame_tensor[..., :usable, :].reshape(*frame_tensor.shape[:-2], usable // group, group, frame_tensor.shape[-1]).mean(dim=-2)
        if usable == seq_len:
            return prefix
        tail = frame_tensor[..., usable:, :]
        return torch.cat([prefix, tail], dim=-2)

    def _cross_slice_support_artifact_from_qk(
        self,
        *,
        attn_query,
        attn_key,
        token_coords: torch.Tensor,
        grid_sizes: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modals: List[str],
        eta: float,
        distance_decay_tau: float = 2.0,
    ) -> dict:
        if attn_query is None or attn_key is None or token_coords.numel() == 0:
            return {}

        frame_queries = [frame for frame in attn_query if isinstance(frame, torch.Tensor)] if not isinstance(attn_query, torch.Tensor) else [frame for frame in attn_query]
        frame_keys = [frame for frame in attn_key if isinstance(frame, torch.Tensor)] if not isinstance(attn_key, torch.Tensor) else [frame for frame in attn_key]
        if not frame_queries or not frame_keys:
            return {}

        device = token_coords.device
        merged_queries = []
        merged_keys = []
        sample_ids = []
        frame_cursor = 0
        sample_counter = 0
        for grid_size, merge_size, modal in zip(grid_sizes, merge_sizes, modals):
            if modal == "text":
                continue
            t = int(grid_size[0].item())
            local_token_count = 0
            for _ in range(t):
                if frame_cursor >= len(frame_queries) or frame_cursor >= len(frame_keys):
                    break
                query_frame = self._merge_patch_head_features(
                    frame_queries[frame_cursor].to(device=device, dtype=torch.float32),
                    int(merge_size.item()),
                )
                key_frame = self._merge_patch_head_features(
                    frame_keys[frame_cursor].to(device=device, dtype=torch.float32),
                    int(merge_size.item()),
                )
                query_frame = query_frame.permute(1, 0, 2).contiguous()
                key_frame = key_frame.permute(1, 0, 2).contiguous()
                merged_queries.append(query_frame)
                merged_keys.append(key_frame)
                sample_ids.append(torch.full((query_frame.shape[0],), sample_counter, dtype=torch.long, device=device))
                local_token_count += int(query_frame.shape[0])
                frame_cursor += 1
            if local_token_count > 0:
                sample_counter += 1

        if not merged_queries or not merged_keys:
            return {}

        merged_query = torch.cat(merged_queries, dim=0)
        merged_key = torch.cat(merged_keys, dim=0)
        sample_ids_tensor = torch.cat(sample_ids, dim=0) if sample_ids else torch.zeros((0,), dtype=torch.long, device=device)
        n = min(int(merged_query.shape[0]), int(merged_key.shape[0]), int(token_coords.shape[0]), int(sample_ids_tensor.shape[0]))
        if n <= 0:
            return {}
        merged_query = merged_query[:n]
        merged_key = merged_key[:n]
        token_coords = token_coords[:n].to(device=device).long()
        sample_ids_tensor = sample_ids_tensor[:n]

        z_support_local = torch.ones(n, dtype=torch.float32, device=device)
        z_support_global = torch.ones(n, dtype=torch.float32, device=device)
        z_support = torch.ones(n, dtype=torch.float32, device=device)
        z_isolation = torch.zeros(n, dtype=torch.float32, device=device)
        z_outgoing_local = torch.zeros(n, dtype=torch.float32, device=device)
        z_incoming_local = torch.zeros(n, dtype=torch.float32, device=device)
        z_incoming_global = torch.zeros(n, dtype=torch.float32, device=device)

        tau = max(float(distance_decay_tau), 1e-6)
        eta_resolved = max(0.0, min(1.0, float(eta)))
        total_columns = 0
        valid_columns = 0

        for sample_idx in sample_ids_tensor.unique(sorted=True).tolist():
            sample_mask = sample_ids_tensor == int(sample_idx)
            sample_indices = torch.nonzero(sample_mask, as_tuple=True)[0]
            if sample_indices.numel() == 0:
                continue
            sample_coords = token_coords[sample_indices]
            max_x = int(sample_coords[:, 2].max().item()) + 1 if sample_coords.numel() > 0 else 1
            group_ids = sample_coords[:, 1] * max(max_x, 1) + sample_coords[:, 2]
            for group_id in group_ids.unique(sorted=True).tolist():
                total_columns += 1
                local_mask = group_ids == int(group_id)
                local_indices = sample_indices[local_mask]
                if local_indices.numel() <= 1:
                    continue
                valid_columns += 1
                local_coords = token_coords[local_indices]
                sort_order = torch.argsort(local_coords[:, 0], stable=True)
                column_indices = local_indices[sort_order]
                z_values = token_coords[column_indices, 0].to(dtype=torch.float32)
                q_col = merged_query[column_indices]
                k_col = merged_key[column_indices]
                q_heads = q_col.permute(1, 0, 2)
                k_heads = k_col.permute(1, 0, 2)
                head_dim = int(q_heads.shape[-1])
                logits = torch.matmul(q_heads, k_heads.transpose(1, 2)) / max(float(head_dim) ** 0.5, 1e-12)
                dz = (z_values.unsqueeze(1) - z_values.unsqueeze(0)).abs()
                offdiag = ~torch.eye(column_indices.shape[0], dtype=torch.bool, device=device)
                decay = torch.exp(-dz / tau)
                logits = logits + torch.log(decay.clamp_min(1e-12)).unsqueeze(0)
                logits = logits.masked_fill(~offdiag.unsqueeze(0), float("-inf"))
                weights = torch.softmax(logits, dim=-1)
                mean_weights = weights.mean(dim=0)
                local_neighbor_mask = (dz == 1) & offdiag
                local_degree = local_neighbor_mask.sum(dim=1).clamp(min=1).to(dtype=torch.float32)
                global_degree = offdiag.sum(dim=1).clamp(min=1).to(dtype=torch.float32)
                outgoing_local = (mean_weights * local_neighbor_mask.float()).sum(dim=1) / local_degree
                incoming_local = (mean_weights * local_neighbor_mask.float()).sum(dim=0) / local_degree
                incoming_global = (mean_weights * offdiag.float()).sum(dim=0) / global_degree
                support_local = 0.5 * (outgoing_local + incoming_local)
                support_global = incoming_global
                support = (1.0 - eta_resolved) * support_local + eta_resolved * support_global
                isolation = 1.0 - support
                z_support_local[column_indices] = support_local
                z_support_global[column_indices] = support_global
                z_support[column_indices] = support
                z_isolation[column_indices] = isolation
                z_outgoing_local[column_indices] = outgoing_local
                z_incoming_local[column_indices] = incoming_local
                z_incoming_global[column_indices] = incoming_global

        return {
            "z_support_local": z_support_local.contiguous(),
            "z_support_global": z_support_global.contiguous(),
            "z_support": z_support.contiguous(),
            "z_isolation": z_isolation.clamp(min=0.0, max=1.0).contiguous(),
            "z_outgoing_local": z_outgoing_local.contiguous(),
            "z_incoming_local": z_incoming_local.contiguous(),
            "z_incoming_global": z_incoming_global.contiguous(),
            "z_support_num_columns": int(total_columns),
            "z_support_num_valid_columns": int(valid_columns),
            "z_support_distance_decay_tau": float(distance_decay_tau),
            "z_support_eta": float(eta_resolved),
            "z_support_source": "merged_qk_cross_slice_attention",
        }

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        grid_sizes: Optional[torch.LongTensor] = None,
        merge_sizes: Optional[torch.LongTensor] = None,
        modals: Optional[List[str]] = None,
    ):
        """Prepare inputs and labels for multimodal training/inference."""
        vision_encoder = self.get_vision_encoder()

        # Text-only situation
        if vision_encoder is None or pixel_values is None or input_ids.shape[1] == 1:
            if past_key_values is None:
                self.last_visual_token_stats = {}
                self.last_generation_visual_token_stats = {}
                self.last_analysis_artifact = None
            return input_ids, attention_mask, position_ids, past_key_values, None, labels

        # 1. Flatten text inputs
        B, N = input_ids.shape
        input_ids = input_ids.view(B * N)
        if attention_mask is not None:
            attention_mask = attention_mask.view(B * N)
        if position_ids is not None:
            position_ids = position_ids.view(B * N)
        if labels is not None:
            labels = labels.view(B * N)

        # 2. Embed visual tokens
        prepare_mm_t0 = time.perf_counter()
        batched_num_patches = grid_sizes.prod(dim=1).div(merge_sizes ** 2).long()
        pre_merge_visual_tokens = int(grid_sizes.prod(dim=1).sum().item())
        post_merge_visual_tokens = int(batched_num_patches.sum().item())
        selector_config = self._external_selector_config()
        attention_layer_index, return_attention_key, return_attention_query, attention_artifact_mode = self._resolve_attention_artifact_plan(selector_config)
        _sync_cuda_if_enabled(self)
        vision_t0 = time.perf_counter()
        raw_features, mm_features, attn_logits, attn_key, attn_query = self.encode_images(
            pixel_values,
            grid_sizes,
            merge_sizes,
            attention_layer_index=attention_layer_index,
            return_attention_key=return_attention_key,
            return_attention_query=return_attention_query,
        )
        _sync_cuda_if_enabled(self)
        vision_encode_ms = float((time.perf_counter() - vision_t0) * 1000.0)
        raw_features = raw_features.to(input_ids.device)
        mm_features = mm_features.to(input_ids.device)
        raw_features = self._get_valid_visual_tokens(raw_features, batched_num_patches, modals)
        mm_features = self._get_valid_visual_tokens(mm_features, batched_num_patches, modals)

        # Only native MedPruner should apply the pre-selection slice/frame compression.
        # Other baselines should run as pure selector routes in this external wrapper.
        compression_mask = torch.ones(batched_num_patches.sum(), dtype=torch.bool, device=input_ids.device)
        dyn_token_mask = torch.ones(batched_num_patches.sum(), dtype=torch.bool, device=input_ids.device)
        apply_native_precompression = bool(
            selector_config is None and not self.use_ct_prune_v4a and not self.use_ct_prune_v5a and not self.use_visionzip and self.token_compose
        )
        if apply_native_precompression:
            compression_mask = self._get_compression_mask(
                pixel_values, batched_num_patches, grid_sizes, merge_sizes, modals
            )
        mm_features, compression_mask = self._maybe_truncate_visual_tokens(
            mm_features, compression_mask, batched_num_patches, modals, input_ids, position_ids
        )
        raw_features = raw_features[: mm_features.shape[0]]
        token_coords = self._ct_prune_v4a_build_token_coords(grid_sizes, merge_sizes, modals, input_ids.device)
        if token_coords.shape[0] != mm_features.shape[0]:
            token_coords = token_coords[: mm_features.shape[0]]
        grid_t = int(token_coords[:, 0].max().item()) + 1 if token_coords.numel() > 0 else 0
        grid_h = int(token_coords[:, 1].max().item()) + 1 if token_coords.numel() > 0 else 0
        grid_w = int(token_coords[:, 2].max().item()) + 1 if token_coords.numel() > 0 else 0
        grid_thw = torch.tensor(
            [grid_t, grid_h, grid_w],
            device=input_ids.device,
            dtype=torch.long,
        )
        _sync_cuda_if_enabled(self)
        selector_t0 = time.perf_counter()
        selector_output = None
        selected_token_scores = None
        text_embeddings = None
        attention_summary = None
        if self.use_ct_prune_v4a or self.use_ct_prune_v5a:
            variant = "v5a" if self.use_ct_prune_v5a else "v4a"
            assert B == 1, f"ct_prune_{variant} is only supported for batch_size=1"
            frame_merge_sizes = self._ct_prune_v4a_expand_frame_merge_sizes(grid_sizes, merge_sizes, modals, input_ids.device)
            attention_summary = build_hulu_attention_summary_from_logits(
                attn_logits=attn_logits,
                frame_merge_sizes=frame_merge_sizes,
                mm_features=mm_features,
                attn_key=attn_key,
                layer_index=-1,
                merge_reduce="mean",
            )
            if self.use_ct_prune_v5a:
                attention_summary.update(
                    self._cross_slice_support_artifact_from_qk(
                        attn_query=attn_query,
                        attn_key=attn_key,
                        token_coords=token_coords,
                        grid_sizes=grid_sizes,
                        merge_sizes=merge_sizes,
                        modals=modals,
                        eta=float(self.ct_prune_v5a_eta),
                    )
                )
                text_embeddings = self._external_selector_text_embeddings(input_ids, attention_mask)
                selector_output = select_ct_prune_v5(
                    SelectorContext(
                        raw_features=raw_features,
                        mm_features=mm_features,
                        token_coords=token_coords,
                        grid_thw=grid_thw,
                        target_keep_ratio=float(self.ct_prune_v5a_keep_ratio),
                        attention_summary=attention_summary,
                        text_condition_embedding=text_embeddings,
                        export_analysis_artifacts=bool(getattr(self, "enable_analysis_artifacts", False)),
                    ),
                    CTPruneV5Config(
                        variant="v5a",
                        relevance_beta=float(self.ct_prune_v5a_relevance_beta),
                        lambda_z=float(self.ct_prune_v5a_lambda_z),
                        alpha=float(self.ct_prune_v5a_alpha),
                        eta=float(self.ct_prune_v5a_eta),
                    ),
                    tokenizer=getattr(self, "_ct_prune_tokenizer", None),
                    question_text=str(getattr(self, "_ct_prune_question_text", "") or ""),
                )
            else:
                text_embeddings = self._external_selector_text_embeddings(input_ids, attention_mask)
                selector_output = select_ct_prune_v4(
                    SelectorContext(
                        raw_features=raw_features,
                        mm_features=mm_features,
                        token_coords=token_coords,
                        grid_thw=grid_thw,
                        target_keep_ratio=float(self.ct_prune_v4a_keep_ratio),
                        attention_summary=attention_summary,
                        text_condition_embedding=text_embeddings,
                        export_analysis_artifacts=bool(getattr(self, "enable_analysis_artifacts", False)),
                    ),
                    CTPruneV4Config(
                        variant="v4a",
                        relevance_beta=float(self.ct_prune_v4a_relevance_beta),
                    ),
                    tokenizer=getattr(self, "_ct_prune_tokenizer", None),
                    question_text=str(getattr(self, "_ct_prune_question_text", "") or ""),
                )
            combined_mask = selector_output.selected_mask.to(device=input_ids.device)
            compression_mask = torch.ones_like(combined_mask, dtype=torch.bool)
            dyn_token_mask = combined_mask
            selected_token_scores = selector_output.meta.get("selected_token_scores")
        else:
            if selector_config is not None:
                assert B == 1, f"{selector_config.method} is only supported for batch_size=1"
                text_embeddings = self._external_selector_text_embeddings(input_ids, attention_mask)
                frame_merge_sizes = self._ct_prune_v4a_expand_frame_merge_sizes(grid_sizes, merge_sizes, modals, input_ids.device)
                attention_summary = self._external_selector_attention_summary(
                    selector_config=selector_config,
                    attn_logits=attn_logits,
                    attn_key=attn_key,
                    frame_merge_sizes=frame_merge_sizes,
                    mm_features=mm_features,
                )
                selector_output = dispatch_hulu_selector(
                    config=selector_config,
                    raw_features=raw_features,
                    mm_features=mm_features,
                    token_coords=token_coords,
                    grid_thw=grid_thw,
                    text_embeddings=text_embeddings,
                    attention_summary=attention_summary,
                    question_text=str(getattr(self, "_ct_prune_question_text", None) or ""),
                    pixel_inter_slice_change=(
                        self._pixel_inter_slice_change(pixel_values, grid_sizes, merge_sizes, modals, grid_t)
                        if str(getattr(selector_config, "carve_dominant_window_signal", "feature")).strip().lower() == "pixel"
                        else None
                    ),
                )
                dyn_token_mask = selector_output.selected_mask.to(device=input_ids.device)
                compression_mask = torch.ones_like(dyn_token_mask, dtype=torch.bool)
                combined_mask = dyn_token_mask
                selected_token_scores = (
                    selector_output.meta.get("selected_token_scores")
                    or selector_output.meta.get("scope_selected_token_scores")
                    or selector_output.meta.get("fopru_selected_token_scores")
                )
                if selector_output.compressed_raw_features is not None:
                    projected = self.get_model().mm_projector(
                        selector_output.compressed_raw_features.to(device=raw_features.device, dtype=raw_features.dtype)
                    )
                    mm_features = mm_features.clone()
                    mm_features[dyn_token_mask] = projected.to(device=mm_features.device, dtype=mm_features.dtype)
                elif selector_output.merged_mm_features is not None:
                    # react_v3: merged features are already in mm_features space (post-projector)
                    merged = selector_output.merged_mm_features.to(device=mm_features.device, dtype=mm_features.dtype)
                    mm_features = mm_features.clone()
                    mm_features[dyn_token_mask] = merged[dyn_token_mask]
            elif self.use_visionzip:
                frame_merge_sizes = self._ct_prune_v4a_expand_frame_merge_sizes(grid_sizes, merge_sizes, modals, input_ids.device)
                attn_scores = self._visionzip_attention_score(attn_logits, frame_merge_sizes, mm_features)
                compressed_raw_features, dyn_token_mask = self._visionzip_token_compose(raw_features, attn_scores)
                selected_token_scores = attn_scores[dyn_token_mask].detach().cpu().tolist()
                projected = self.get_model().mm_projector(
                    compressed_raw_features[dyn_token_mask].to(device=raw_features.device, dtype=raw_features.dtype)
                )
                mm_features = mm_features.clone()
                mm_features[dyn_token_mask] = projected.to(device=mm_features.device, dtype=mm_features.dtype)
            elif self.token_compose:
                grid_sizes_ = []
                merge_sizes_ = []
                for grid_size,merge_size in zip(grid_sizes,merge_sizes):
                    dim = grid_size[0].item()
                    merge_sizes_.append(merge_size.unsqueeze(0).expand(dim,1))
                    tmp = grid_size.unsqueeze(0).expand(dim,-1)
                    tmp[:,0] = 1
                    grid_sizes_.append(tmp)
                grid_sizes_ = torch.cat(grid_sizes_)
                merge_sizes_ = torch.cat(merge_sizes_)

                batched_num_patches_ = grid_sizes_.prod(dim=1).div(merge_sizes ** 2).long()
                mm_features, dyn_token_mask = self.dyn_token_compose(
                    mm_features,batched_num_patches_, attn_logits, attn_key,merge_sizes_
                )

            combined_mask = compression_mask & dyn_token_mask
        _sync_cuda_if_enabled(self)
        selector_ms = float((time.perf_counter() - selector_t0) * 1000.0)
        selected_visual_tokens = int(combined_mask.sum().item())
        projector_reencode_tokens = 0
        if selector_config is not None and selector_output.compressed_raw_features is not None:
            projector_reencode_tokens = selected_visual_tokens
        elif self.use_visionzip:
            projector_reencode_tokens = selected_visual_tokens

        self.compression_rate = self.cal_compose_rate(compression_mask)
        self.dyn_token_rate = self.cal_compose_rate(dyn_token_mask)
        self.select_rate = self.cal_compose_rate(combined_mask)
        selected_token_indices = torch.where(combined_mask)[0].long()
        selected_token_coords = token_coords[combined_mask].detach().cpu().tolist() if token_coords.shape[0] == combined_mask.shape[0] else []
        selected_slice_indices = (
            torch.unique(token_coords[combined_mask][:, 0]).detach().cpu().tolist()
            if token_coords.numel() > 0 and bool(combined_mask.any())
            else []
        )
        self.last_visual_token_stats = {
            "pre_merge_visual_tokens": int(pre_merge_visual_tokens),
            "post_merge_visual_tokens": int(post_merge_visual_tokens),
            "candidate_visual_tokens": int(combined_mask.numel()),
            "selected_visual_tokens": int(selected_visual_tokens),
            "projector_reencode_tokens": int(projector_reencode_tokens),
            "compression_rate": float(self.compression_rate.item()),
            "dyn_token_rate": float(self.dyn_token_rate.item()),
            "select_rate": float(self.select_rate.item()),
            "selector_method": (
                "ct_prune_v5a"
                if self.use_ct_prune_v5a
                else "ct_prune_v4a"
                if self.use_ct_prune_v4a
                else str(selector_config.method)
                if selector_config is not None
                else "visionzip"
                if self.use_visionzip
                else "medpruner" if self.token_compose else "full"
            ),
            "selected_slice_indices": [int(x) for x in selected_slice_indices],
            "selected_tokens": int(selected_visual_tokens),
            "total_tokens": int(combined_mask.numel()),
            "compression_ratio": float(self.select_rate.item()),
            "grid_t": int(grid_t),
            "grid_h": int(grid_h),
            "grid_w": int(grid_w),
            "selected_token_indices": selected_token_indices.detach().cpu().tolist(),
            "selected_token_coords": selected_token_coords,
            "attention_artifact_mode": str(attention_artifact_mode),
            "attention_layer_index_used": (
                None if attention_layer_index is None else int(attention_layer_index)
            ),
            "transfer_mode": str(getattr(self, "external_selector_transfer_mode", "3d_global") or "3d_global"),
            "transfer_family": (
                "3d_native"
                if not selector_config and not self.use_ct_prune_v4a and not self.use_ct_prune_v5a and not self.use_visionzip
                else "3d_global_adaptation"
            ),
            "transfer_granularity": (
                "no_pruning_full_pass"
                if not selector_config and not self.use_ct_prune_v4a and not self.use_ct_prune_v5a and not self.use_visionzip and not self.token_compose
                else "global_token_pool"
            ),
            "slice_budget_policy": "none_global_topk",
            "vision_encode_ms": float(vision_encode_ms),
            "selector_ms": float(selector_ms),
        }
        if selected_token_scores is not None:
            self.last_visual_token_stats["selected_token_scores"] = [float(x) for x in selected_token_scores]
        if selector_output is not None and isinstance(selector_output.meta, dict):
            for key in (
                "scope_selected_token_scores",
                "fopru_selected_token_scores",
                "fopru_significance_axis",
                "scope_saliency_axis",
                "ct_prune_v5_selected_order",
                "transfer_mode",
                "transfer_family",
                "transfer_granularity",
                "slice_budget_policy",
                "slice_budget_allocations",
                "num_active_slices",
                "num_zero_budget_slices",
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
                "carve_context_per_window",
                "carve_detail_per_window",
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
                "carve_use_attention",
                "carve_merge_basis",
                "carve_merge_basis_source",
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
                "carve_force_uniform_windows",
                "carve_disable_merge",
                "carve_merge_ignore_window",
                "carve_force_grid_ctx",
                "carve_detail_att_w",
                "carve_selection_ms",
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
                "carve_dominant_n_windows",
                "carve_dominant_window_bounds",
                "carve_dominant_window_types",
                "carve_dominant_dominant_tokens",
                "carve_dominant_protected_tokens",
                "carve_dominant_merge_candidate_tokens",
                "carve_dominant_merged_tokens",
                "carve_dominant_unmerged_tokens",
                "carve_dominant_window_merge_candidate_counts",
                "carve_dominant_window_merged_counts",
                "carve_dominant_window_merge_coverage",
                "carve_dominant_mean_window_merge_coverage",
                "carve_dominant_keep_target",
                "carve_dominant_keep_dominant_budget",
                "carve_dominant_keep_protect_budget",
                "carve_dominant_keep_actual",
                "carve_dominant_keep_error",
                "carve_dominant_residual_threshold",
                "carve_dominant_detail_ratio",
                "carve_dominant_window_signal",
                "carve_dominant_window_signal_source",
                "carve_dominant_merge_metric",
                "carve_dominant_merge_metric_source",
                "carve_dominant_stage_window_ms",
                "carve_dominant_stage_select_ms",
                "carve_dominant_stage_merge_ms",
                "carve_dominant_stage_assembly_ms",
                "carve_dominant_selection_ms",
            ):
                if key in selector_output.meta:
                    self.last_visual_token_stats[key] = selector_output.meta[key]
        self._maybe_build_analysis_artifact(
            raw_features=raw_features,
            mm_features=mm_features,
            token_coords=token_coords,
            grid_thw=grid_thw,
            combined_mask=combined_mask,
            text_embeddings=text_embeddings,
            attention_summary=attention_summary,
            selector_output=selector_output,
        )

        # 3. Apply dyn_token token selection if enabled (combines with temporal compression)
        assert B == 1, "Token compression is only supported for batch_size=1"
        _sync_cuda_if_enabled(self)
        compress_t0 = time.perf_counter()
        # 3c. Compress tokens using combined mask
        mm_features, input_ids, attention_mask, position_ids, labels = self._compress_visual_tokens(
            combined_mask, mm_features, input_ids, attention_mask, position_ids, labels
        )
        _sync_cuda_if_enabled(self)
        compress_tokens_ms = float((time.perf_counter() - compress_t0) * 1000.0)

        # 4. Embed text tokens
        _sync_cuda_if_enabled(self)
        embed_t0 = time.perf_counter()
        inputs_embeds = self.get_model().embed_tokens(input_ids).clone()

        # 5. Replace multimodal tokens with features
        image_selected = (input_ids == self.config.image_token_index)
        inputs_embeds[image_selected] = inputs_embeds[image_selected] * 0.0 + mm_features

        # 6. Reshape back to batched format
        C = inputs_embeds.shape[-1]
        inputs_embeds = inputs_embeds.reshape(B, -1, C)
        if attention_mask is not None:
            attention_mask = attention_mask.view(B, -1)
        if labels is not None:
            labels = labels.view(B, -1)
        if position_ids is not None:
            position_ids = position_ids.view(B, -1)
        _sync_cuda_if_enabled(self)
        embed_fuse_ms = float((time.perf_counter() - embed_t0) * 1000.0)
        _sync_cuda_if_enabled(self)
        prepare_multimodal_ms = float((time.perf_counter() - prepare_mm_t0) * 1000.0)
        self.last_visual_token_stats.update(
            {
                "compress_tokens_ms": float(compress_tokens_ms),
                "embed_fuse_ms": float(embed_fuse_ms),
                "prepare_multimodal_ms": float(prepare_multimodal_ms),
                "llm_prompt_tokens_after_compression": int(input_ids.shape[0]),
            }
        )
        self.last_generation_visual_token_stats = dict(self.last_visual_token_stats)

        return None, attention_mask, position_ids, past_key_values, inputs_embeds, labels


class HulumedQwen2ForCausalLM(Qwen2ForCausalLM, HulumedMetaForCausalLM):
    """HuluMed Qwen2 model for causal language modeling with multimodal support."""
    
    config_class = HulumedQwen2Config

    def __init__(self, config, **kwargs):
        super(Qwen2ForCausalLM, self).__init__(config)
        self.model = HulumedQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        self.slice_compose = kwargs.pop("slice_compose", True)
        self.token_compose = kwargs.pop("token_compose", True)
        self.tau = kwargs.pop("tau", 0.9)
        self.gamma = kwargs.pop("gamma", 0.05)
        self.use_visionzip = bool(kwargs.pop("use_visionzip", False))
        self.visionzip_keep_ratio = float(kwargs.pop("visionzip_keep_ratio", 0.2))
        self.visionzip_dominant_ratio = float(kwargs.pop("visionzip_dominant_ratio", 0.65))
        self.visionzip_contextual_ratio = float(kwargs.pop("visionzip_contextual_ratio", 0.05))
        self.use_ct_prune_v4a = bool(kwargs.pop("use_ct_prune_v4a", False))
        self.ct_prune_v4a_keep_ratio = float(kwargs.pop("ct_prune_v4a_keep_ratio", 0.2))
        self.ct_prune_v4a_relevance_beta = float(kwargs.pop("ct_prune_v4a_relevance_beta", 0.5))
        self.use_ct_prune_v5a = bool(kwargs.pop("use_ct_prune_v5a", False))
        self.ct_prune_v5a_keep_ratio = float(kwargs.pop("ct_prune_v5a_keep_ratio", 0.2))
        self.ct_prune_v5a_relevance_beta = float(kwargs.pop("ct_prune_v5a_relevance_beta", 0.5))
        self.ct_prune_v5a_lambda_z = float(kwargs.pop("ct_prune_v5a_lambda_z", 0.25))
        self.ct_prune_v5a_alpha = float(kwargs.pop("ct_prune_v5a_alpha", 0.10))
        self.ct_prune_v5a_eta = float(kwargs.pop("ct_prune_v5a_eta", 0.20))
        self.external_selector_method = str(kwargs.pop("external_selector_method", "") or "").strip().lower()
        self.external_selector_keep_ratio = float(kwargs.pop("external_selector_keep_ratio", 0.2))
        self.external_selector_transfer_mode = str(kwargs.pop("external_selector_transfer_mode", "3d_global") or "3d_global").strip().lower()
        self.external_attention_layer_index = int(kwargs.pop("external_attention_layer_index", -1))
        self.external_attention_merge_reduce = str(kwargs.pop("external_attention_merge_reduce", "mean"))
        self.scope_attention_layer_index = int(kwargs.pop("scope_attention_layer_index", SCOPE_OFFICIAL_LAYER_INDEX))
        self.fopru_strategy = str(kwargs.pop("fopru_strategy", "rank"))
        self.scope_alpha = float(kwargs.pop("scope_alpha", 1.0))
        self.scope_combine_mode = str(kwargs.pop("scope_combine_mode", "multi"))
        self.scope_saliency_axis = str(kwargs.pop("scope_saliency_axis", "column"))
        self.fastvid_dyseg_c = int(kwargs.pop("fastvid_dyseg_c", 8))
        self.fastvid_dyseg_tau = float(kwargs.pop("fastvid_dyseg_tau", 0.84))
        self.fastvid_dyseg_ignore = float(kwargs.pop("fastvid_dyseg_ignore", 0.95))
        self.fastvid_stprune_d = float(kwargs.pop("fastvid_stprune_d", 0.4))
        self.fastvid_dtm_p = int(kwargs.pop("fastvid_dtm_p", 4))
        self.fastvid_dtm_beta = float(kwargs.pop("fastvid_dtm_beta", 0.6))
        self.flashvid_alpha = float(kwargs.pop("flashvid_alpha", 0.7))
        self.flashvid_token_selection_method = str(kwargs.pop("flashvid_token_selection_method", "attn_div"))
        self.flashvid_temporal_threshold = float(kwargs.pop("flashvid_temporal_threshold", 0.8))
        self.flashvid_do_segment = bool(kwargs.pop("flashvid_do_segment", True))
        self.flashvid_segment_threshold = float(kwargs.pop("flashvid_segment_threshold", 0.9))
        self.flashvid_min_segment_num = int(kwargs.pop("flashvid_min_segment_num", 8))
        self.flashvid_complementary_segment = bool(kwargs.pop("flashvid_complementary_segment", True))
        self.flashvid_expansion = float(kwargs.pop("flashvid_expansion", 1.0))
        self.flashvid_cluster_max_k = int(kwargs.pop("flashvid_cluster_max_k", 7))
        self.react_delta_sup = float(kwargs.pop("react_delta_sup", 0.85))
        self.react_eta = float(kwargs.pop("react_eta", 2.0))
        self.react_rho_detail = float(kwargs.pop("react_rho_detail", 0.10))
        self.react_pf_w1 = float(kwargs.pop("react_pf_w1", 1.0))
        self.react_pf_w2 = float(kwargs.pop("react_pf_w2", 0.3))
        self.react_pf_w3 = float(kwargs.pop("react_pf_w3", 0.5))
        self.react_pf_w4 = float(kwargs.pop("react_pf_w4", 0.2))
        self.react_v3_ctx_w1 = float(kwargs.pop("react_v3_ctx_w1", 1.0))
        self.react_v3_ctx_w2 = float(kwargs.pop("react_v3_ctx_w2", 0.5))
        self.react_v3_ctx_w3 = float(kwargs.pop("react_v3_ctx_w3", 0.2))
        self.react_v3_ctx_w4 = float(kwargs.pop("react_v3_ctx_w4", 0.3))
        self.react_v3_merge_enabled = bool(kwargs.pop("react_v3_merge_enabled", True))
        self.react_v6_ctx_w1 = float(kwargs.pop("react_v6_ctx_w1", 0.6))
        self.react_v6_window_use_saliency = bool(kwargs.pop("react_v6_window_use_saliency", False))
        self.react_v6_alloc_base_plus_bonus = bool(kwargs.pop("react_v6_alloc_base_plus_bonus", True))
        self.react_v6_merge_enabled = bool(kwargs.pop("react_v6_merge_enabled", True))
        self.react_v6_merge_soft = bool(kwargs.pop("react_v6_merge_soft", True))
        self.react_v7_adaptive_windows = bool(kwargs.pop("react_v7_adaptive_windows", True))
        self.react_v7_redundancy_tau = float(kwargs.pop("react_v7_redundancy_tau", 1.0))
        self.react_v7_merge_enabled = bool(kwargs.pop("react_v7_merge_enabled", True))
        self.react_v7_merge_soft = bool(kwargs.pop("react_v7_merge_soft", True))
        self.react_v7_alloc_base_plus_bonus = bool(kwargs.pop("react_v7_alloc_base_plus_bonus", True))
        self.carve_rho = float(kwargs.pop("carve_rho", 0.25))
        self.carve_tau = float(kwargs.pop("carve_tau", 1.0))
        self.carve_L_min = int(kwargs.pop("carve_L_min", 2))
        self.carve_L_max = int(kwargs.pop("carve_L_max", 8))
        self.carve_delta = int(kwargs.pop("carve_delta", 1))
        self.carve_b1 = float(kwargs.pop("carve_b1", 1.0))
        self.carve_b2 = float(kwargs.pop("carve_b2", 1.0))
        self.carve_b3 = float(kwargs.pop("carve_b3", 0.5))
        self.carve_beta_temp = float(kwargs.pop("carve_beta_temp", 4.0))
        self.carve_K_min = int(kwargs.pop("carve_K_min", 1))
        self.carve_drop_size_term = bool(kwargs.pop("carve_drop_size_term", False))
        self.carve_drop_transition_pin = bool(kwargs.pop("carve_drop_transition_pin", False))
        self.carve_force_uniform_windows = bool(kwargs.pop("carve_force_uniform_windows", False))
        self.carve_disable_merge = bool(kwargs.pop("carve_disable_merge", False))
        self.carve_merge_ignore_window = bool(kwargs.pop("carve_merge_ignore_window", False))
        self.carve_force_grid_ctx = bool(kwargs.pop("carve_force_grid_ctx", False))
        self.carve_detail_att_w = float(kwargs.pop("carve_detail_att_w", 0.0))
        self.carve_target_tokens_per_slice = int(kwargs.pop("carve_target_tokens_per_slice", 32))
        self.carve_theta_merge = float(kwargs.pop("carve_theta_merge", 0.1))
        self.carve_gamma_q = float(kwargs.pop("carve_gamma_q", 0.9))
        self.carve_eta = float(kwargs.pop("carve_eta", 0.6))
        self.carve_boundary_down = float(kwargs.pop("carve_boundary_down", 0.3))
        self.carve_nms_r = int(kwargs.pop("carve_nms_r", 2))
        self.carve_kappa = int(kwargs.pop("carve_kappa", 2))
        self.carve_weighted_merge = bool(kwargs.pop("carve_weighted_merge", True))
        self.carve_merge_tau = float(kwargs.pop("carve_merge_tau", 0.1))
        self.carve_merge_basis = str(kwargs.pop("carve_merge_basis", "feature"))
        self.carve_zeta = float(kwargs.pop("carve_zeta", 0.0))
        self.carve_use_attention = bool(kwargs.pop("carve_use_attention", True))
        self.carve_att_w = float(kwargs.pop("carve_att_w", 1.0))
        self.carve_use_query_guidance = bool(kwargs.pop("carve_use_query_guidance", False))
        self.carve_q_pool = str(kwargs.pop("carve_q_pool", "topk_mean"))
        self.carve_q_topk = int(kwargs.pop("carve_q_topk", 8))
        self.carve_w_qrel = float(kwargs.pop("carve_w_qrel", 1.0))
        self.carve_w_change = float(kwargs.pop("carve_w_change", 1.0))
        self.carve_window_agg = str(kwargs.pop("carve_window_agg", "q90"))
        self.carve_slice_coverage = float(kwargs.pop("carve_slice_coverage", 0.5))
        self.carve_min_skip_ratio = float(kwargs.pop("carve_min_skip_ratio", 0.0))
        self.carve_use_soft_alloc = bool(kwargs.pop("carve_use_soft_alloc", False))
        self.carve_soft_rho_min = float(kwargs.pop("carve_soft_rho_min", 0.25))
        self.carve_soft_w_change = float(kwargs.pop("carve_soft_w_change", 1.0))
        self.carve_soft_w_res = float(kwargs.pop("carve_soft_w_res", 0.5))
        self.carve_soft_temp = float(kwargs.pop("carve_soft_temp", 1.0))
        self.carve_soft_coverage = float(kwargs.pop("carve_soft_coverage", 0.5))
        self.carve_soft_res_edge_debias = bool(kwargs.pop("carve_soft_res_edge_debias", True))
        self.carve_simplified_tau = float(kwargs.pop("carve_simplified_tau", 1.0))
        self.carve_simplified_L_min = int(kwargs.pop("carve_simplified_L_min", 2))
        self.carve_simplified_key_slices_per_window = int(kwargs.pop("carve_simplified_key_slices_per_window", 1))
        self.carve_simplified_merge_threshold = float(kwargs.pop("carve_simplified_merge_threshold", 0.8))
        self.carve_simplified_residual_quantile = float(kwargs.pop("carve_simplified_residual_quantile", 0.9))
        self.carve_simplified_lambda_attention = float(kwargs.pop("carve_simplified_lambda_attention", 1.0))
        self.carve_simplified_lambda_residual = float(kwargs.pop("carve_simplified_lambda_residual", 1.0))
        self.carve_simplified_merge_temperature = float(kwargs.pop("carve_simplified_merge_temperature", 0.1))
        self.carve_simplified_disable_transition = bool(kwargs.pop("carve_simplified_disable_transition", False))
        self.carve_dominant_window_tau = float(kwargs.pop("carve_dominant_window_tau", 1.0))
        self.carve_dominant_L_min = int(kwargs.pop("carve_dominant_L_min", 2))
        self.carve_dominant_detail_ratio = float(kwargs.pop("carve_dominant_detail_ratio", 0.25))
        self.carve_dominant_merge_threshold = float(kwargs.pop("carve_dominant_merge_threshold", 0.8))
        self.carve_dominant_residual_quantile = float(kwargs.pop("carve_dominant_residual_quantile", 0.9))
        self.carve_dominant_merge_temperature = float(kwargs.pop("carve_dominant_merge_temperature", 0.1))
        self.carve_dominant_disable_transition = bool(kwargs.pop("carve_dominant_disable_transition", True))
        self.carve_dominant_window_signal = str(kwargs.pop("carve_dominant_window_signal", "feature"))
        self.carve_dominant_merge_metric = str(kwargs.pop("carve_dominant_merge_metric", "feature"))
        self.last_visual_token_stats = {}
        self.last_generation_visual_token_stats = {}

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        # Multimodal inputs
        pixel_values: Optional[torch.FloatTensor] = None,
        grid_sizes: Optional[torch.LongTensor] = None,
        merge_sizes: Optional[torch.LongTensor] = None,
        modals: Optional[List[str]] = None,
        **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Forward pass with multimodal support."""
        if inputs_embeds is None:
            (
                input_ids,
                attention_mask,
                position_ids,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                pixel_values=pixel_values,
                grid_sizes=grid_sizes,
                merge_sizes=merge_sizes,
                modals=modals,
            )
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
            **loss_kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        # Multimodal inputs
        pixel_values: Optional[torch.FloatTensor] = None,
        grid_sizes: Optional[torch.LongTensor] = None,
        merge_sizes: Optional[torch.LongTensor] = None,
        modals: Optional[List[str]] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        """Generate with multimodal support."""
        input_ids = kwargs.pop("input_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        position_ids = kwargs.pop("position_ids", None)
        past_key_values = kwargs.pop("past_key_values", None)

        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if pixel_values is not None:
            (
                input_ids,
                attention_mask,
                position_ids,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=None,
                pixel_values=pixel_values,
                grid_sizes=grid_sizes,
                merge_sizes=merge_sizes,
                modals=modals,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(input_ids)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs
    ):
        """Prepare inputs for generation."""
        images = kwargs.pop("images", None)
        _inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            _inputs['images'] = images
        return _inputs
