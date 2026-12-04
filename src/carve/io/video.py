from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import imageio
import numpy as np
from PIL import Image

try:
    from decord import VideoReader, cpu
except Exception:
    VideoReader = None
    cpu = None

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _sample_indices(total: int, max_frames: Optional[int], fps: Optional[float] = None, source_fps: float = 1.0) -> list[int]:
    if total <= 0:
        return []
    if fps is not None and fps > 0 and source_fps > 0:
        step = max(int(round(source_fps / fps)), 1)
        indices = list(range(0, total, step))
    else:
        indices = list(range(total))
    if max_frames is None or max_frames <= 0 or len(indices) <= max_frames:
        return indices
    if max_frames == 1:
        return [indices[0]]
    positions = np.linspace(0, len(indices) - 1, num=max_frames)
    return [indices[int(round(pos))] for pos in positions]


def _normalize_slice(slice_2d: np.ndarray) -> Image.Image:
    array = np.asarray(slice_2d, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        array = np.zeros_like(array, dtype=np.float32)
    else:
        valid = array[finite]
        vmin = float(valid.min())
        vmax = float(valid.max())
        if vmin >= 0.0 and vmax <= 1.0:
            array = np.clip(array, 0.0, 1.0) * 255.0
        elif abs(vmax - vmin) < 1e-8:
            array = np.zeros_like(array, dtype=np.float32)
        else:
            array = (array - vmin) / (vmax - vmin)
            array = np.clip(array, 0.0, 1.0) * 255.0
    return Image.fromarray(array.astype(np.uint8), mode="L").convert("RGB")


def _load_npy_dir(video_path: str, max_frames: Optional[int], fps: Optional[float]) -> tuple[list[Image.Image], list[float]]:
    refs: list[tuple[str, int]] = []
    for filename in sorted(os.listdir(video_path)):
        if not filename.endswith(".npy"):
            continue
        filepath = os.path.join(video_path, filename)
        volume = np.asarray(np.load(filepath)).squeeze()
        if volume.ndim == 2:
            refs.append((filepath, 0))
        elif volume.ndim == 3:
            for slice_idx in range(int(volume.shape[0])):
                refs.append((filepath, slice_idx))
        else:
            raise ValueError(f"Unsupported .npy shape {volume.shape} in {filepath}")
    indices = _sample_indices(len(refs), max_frames=max_frames, fps=fps, source_fps=1.0)
    frames: list[Image.Image] = []
    timestamps: list[float] = []
    for out_idx, ref_idx in enumerate(indices):
        filepath, slice_idx = refs[ref_idx]
        volume = np.asarray(np.load(filepath)).squeeze()
        slice_2d = volume if volume.ndim == 2 else volume[slice_idx]
        frames.append(_normalize_slice(slice_2d))
        timestamps.append(float(out_idx))
    return frames, timestamps


def _load_image_dir(video_path: str, max_frames: Optional[int], fps: Optional[float]) -> tuple[list[Image.Image], list[float]]:
    paths = [
        os.path.join(video_path, name)
        for name in sorted(os.listdir(video_path))
        if Path(name).suffix.lower() in IMAGE_SUFFIXES
    ]
    indices = _sample_indices(len(paths), max_frames=max_frames, fps=fps, source_fps=1.0)
    frames = [Image.open(paths[idx]).convert("RGB") for idx in indices]
    timestamps = [float(i) for i in range(len(indices))]
    return frames, timestamps


def load_video(
    video_path: str | list[str],
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    fps: Optional[float] = None,
    max_frames: Optional[int] = None,
    size: Optional[int] = None,
    size_divisible: int = 1,
    temporal_factor: int = 1,
):
    del start_time, end_time, size, size_divisible, temporal_factor
    if isinstance(video_path, list):
        video_path = video_path[0]
    if os.path.isdir(video_path):
        names = sorted(os.listdir(video_path))
        if names and all(name.endswith('.npy') for name in names):
            return _load_npy_dir(video_path, max_frames=max_frames, fps=fps)
        return _load_image_dir(video_path, max_frames=max_frames, fps=fps)
    if str(video_path).lower().endswith('.gif'):
        frames_raw = list(imageio.get_reader(video_path))
        indices = _sample_indices(len(frames_raw), max_frames=max_frames, fps=fps, source_fps=25.0)
        frames = [Image.fromarray(np.asarray(frames_raw[idx])[..., :3]).convert("RGB") for idx in indices]
        timestamps = [float(idx) / 25.0 for idx in indices]
        return frames, timestamps
    if VideoReader is None:
        raise RuntimeError("decord is required to load non-image video files")
    vr = VideoReader(video_path, ctx=cpu(0))
    source_fps = float(vr.get_avg_fps()) if len(vr) > 0 else 1.0
    indices = _sample_indices(len(vr), max_frames=max_frames, fps=fps, source_fps=source_fps)
    batch = vr.get_batch(indices).asnumpy() if indices else np.zeros((0, 1, 1, 3), dtype=np.uint8)
    frames = [Image.fromarray(frame).convert("RGB") for frame in batch]
    timestamps = [float(idx) / max(source_fps, 1e-8) for idx in indices]
    return frames, timestamps
