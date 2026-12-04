from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    description: str
    implemented: bool


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_name: str
    description: str
    implemented: bool


ALL_RUNTIME_METHODS: tuple[str, ...] = (
    "carve",
    "carve_fast",
)


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "amosmm_report": BenchmarkSpec(
        key="amosmm_report",
        description="AMOS-MM report generation on cropped 32-slice image sequences.",
        implemented=True,
    ),
}


MODEL_SPECS: dict[str, ModelSpec] = {
    "hulumed-7b": ModelSpec(
        key="hulumed-7b",
        model_name="Hulumed_qwen2",
        description="Hulu-Med 7B via the HuluMed-Qwen2 wrapper.",
        implemented=True,
    ),
}


RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL: dict[str, tuple[str, ...]] = {
    "hulumed-7b": ("amosmm_report",),
}


RUNTIME_SUPPORTED_METHODS_BY_MODEL: dict[str, tuple[str, ...]] = {
    "hulumed-7b": ALL_RUNTIME_METHODS,
}


RUNTIME_MODEL_NOTES: dict[str, str] = {}