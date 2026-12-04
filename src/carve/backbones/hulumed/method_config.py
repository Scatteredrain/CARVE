from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SUPPORTED_HULUMED_METHODS: tuple[str, ...] = (
    "carve",
    "carve_fast",
)


def _normalize_transfer_mode(value: str | None) -> str:
    mode = str(value or "3d_global").strip().lower()
    if mode in {"2d", "2d_slice", "2d-slice", "slice", "slice_wise", "slice-wise"}:
        return "2d_slice"
    return "3d_global"


def _normalize_optional_transfer_mode(value: str | None) -> str | None:
    mode = str(value or "").strip().lower()
    if mode in {"", "auto", "default", "method_default", "method-default"}:
        return None
    return _normalize_transfer_mode(mode)


def load_hulumed_runtime_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict config at {path}, got {type(payload).__name__}")
    return payload


def resolve_hulumed_method_kwargs(
    *,
    method: str,
    config_path: str | Path,
    transfer_mode: str | None = None,
) -> dict[str, Any]:
    normalized_method = str(method or "").strip().lower()
    normalized_transfer_mode = _normalize_optional_transfer_mode(transfer_mode)
    if normalized_method not in SUPPORTED_HULUMED_METHODS:
        raise ValueError(
            f"Unsupported Hulu-Med method '{normalized_method}'. "
            f"Expected one of: {', '.join(SUPPORTED_HULUMED_METHODS)}"
        )

    payload = load_hulumed_runtime_config(config_path).get(normalized_method, {})
    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected dict config for method '{normalized_method}' in {config_path}, "
            f"got {type(payload).__name__}"
        )
    model_kwargs = dict(payload)
    model_kwargs["external_selector_transfer_mode"] = normalized_transfer_mode or str(model_kwargs.get("external_selector_transfer_mode", "3d_global"))
    return model_kwargs
