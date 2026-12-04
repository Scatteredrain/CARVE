from __future__ import annotations

from carve.benchmarks.registry import (
    ALL_RUNTIME_METHODS,
    BENCHMARK_SPECS,
    MODEL_SPECS,
    RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL,
    RUNTIME_SUPPORTED_METHODS_BY_MODEL,
)


def main() -> None:
    print("Benchmarks")
    for key in sorted(BENCHMARK_SPECS):
        spec = BENCHMARK_SPECS[key]
        status = "implemented" if spec.implemented else "placeholder"
        print(f"- {key}: {status} | {spec.description}")

    print("\nModels")
    for key in sorted(MODEL_SPECS):
        spec = MODEL_SPECS[key]
        status = "implemented" if spec.implemented else "placeholder"
        supported_benchmarks = ", ".join(RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL.get(key, ())) or "-"
        supported_methods = ", ".join(RUNTIME_SUPPORTED_METHODS_BY_MODEL.get(key, ())) or "-"
        print(f"- {key}: {status} | model_name={spec.model_name}")
        print(f"  benchmarks: {supported_benchmarks}")
        print(f"  methods:    {supported_methods}")

    print("\nMethods")
    for method in ALL_RUNTIME_METHODS:
        print(f"- {method}")


if __name__ == "__main__":
    main()
