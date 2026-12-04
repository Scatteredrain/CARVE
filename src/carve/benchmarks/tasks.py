from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from carve.data import read_manifest
from carve.metrics import build_prompt


T = TypeVar("T")


@dataclass(frozen=True)
class PreparedRunSample:
    sample_id: str
    dataset_key: str
    task_key: str
    question_type: str
    question: str
    answer: str
    answer_choice: str
    choices: list[str]
    input_images: Any
    source_row: Any
    metadata: dict[str, Any]
    volume_stem: str


def _apply_chunking(rows: list[T], num_chunks: int, chunk_idx: int) -> list[T]:
    num_chunks = max(int(num_chunks), 1)
    chunk_idx = int(chunk_idx)
    if chunk_idx < 0 or chunk_idx >= num_chunks:
        raise ValueError(f"Invalid chunk index: chunk_idx={chunk_idx}, num_chunks={num_chunks}")
    if num_chunks == 1:
        return rows
    return [row for idx, row in enumerate(rows) if idx % num_chunks == chunk_idx]


def _resolve_amos_image_source(row, image_root: str | None) -> Any:
    if image_root:
        candidate_dir = Path(image_root) / row.volume_stem
        if candidate_dir.is_dir():
            return str(candidate_dir)
    if row.image_paths:
        resolved: list[str] = []
        for path in row.image_paths:
            candidate = Path(path)
            if candidate.exists():
                resolved.append(str(candidate))
        if resolved:
            return resolved
    raise FileNotFoundError(
        f"Could not resolve images for sample {row.sample_id}. "
        f"Tried image_root={image_root!r} and manifest image_paths."
    )


def prepare_amosmm_report(args) -> list[PreparedRunSample]:
    manifest_rows = read_manifest(
        Path(args.manifest_json),
        split=args.split,
        limit=int(args.limit),
        question_type="open",
        seed=int(args.seed),
    )
    rows: list[PreparedRunSample] = []
    for row in manifest_rows:
        image_source = _resolve_amos_image_source(row, args.image_root)
        rows.append(
            PreparedRunSample(
                sample_id=row.sample_id,
                dataset_key="amosmm_report",
                task_key=str(row.metadata.get("report_target", "report") or "report"),
                question_type="open",
                question=row.question,
                answer=row.answer,
                answer_choice="",
                choices=[],
                input_images=image_source,
                source_row=row,
                metadata=dict(row.metadata),
                volume_stem=row.volume_stem,
            )
        )
    return _apply_chunking(rows, args.num_chunks, args.chunk_idx)


def prepare_samples(args) -> list[PreparedRunSample]:
    key = str(args.benchmark_key)
    if key == "amosmm_report":
        return prepare_amosmm_report(args)
    raise NotImplementedError(f"Benchmark '{key}' is not supported.")


def build_messages(sample: PreparedRunSample) -> dict[str, Any]:
    if sample.dataset_key != "amosmm_report":
        raise NotImplementedError(f"Message builder is not implemented for '{sample.dataset_key}'.")
    return {
        "sample_key": sample.sample_id,
        "question_text": sample.question,
        "prompt": build_prompt(sample.source_row),
        "images": sample.input_images,
    }