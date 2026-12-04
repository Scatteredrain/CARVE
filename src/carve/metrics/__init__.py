from __future__ import annotations

from importlib import import_module

__all__ = [
    "build_prompt",
    "evaluate_prediction",
]


def __getattr__(name: str):
    if name in {"build_prompt", "evaluate_prediction"}:
        module = import_module(".metrics", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
