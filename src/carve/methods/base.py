from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass(frozen=True)
class SelectorContext:
    raw_features: torch.Tensor
    mm_features: torch.Tensor
    token_coords: torch.Tensor
    grid_thw: torch.Tensor
    target_keep_ratio: float
    attention_weights: torch.Tensor | None = None
    attention_summary: dict | None = None
    text_condition_embedding: torch.Tensor | None = None
    slice_ids: torch.Tensor | None = None
    volume: np.ndarray | None = None
    pixel_inter_slice_change: torch.Tensor | None = None
    question_text: str | None = None
    phrase_embeddings: torch.Tensor | None = None
    phrase_types: list[str] | None = None


@dataclass
class SelectorOutput:
    selected_mask: torch.BoolTensor
    meta: dict = field(default_factory=dict)
    compressed_raw_features: torch.Tensor | None = None
    merged_mm_features: torch.Tensor | None = None  # post-projector merged features (react_v3)

    @property
    def selected_indices(self) -> torch.Tensor:
        return torch.where(self.selected_mask)[0]
