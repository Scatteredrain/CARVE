from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Sample:
    sample_id: str
    split: str
    task: int
    subtask: int
    dataset: str
    source_csv: str
    volume_name_csv: str
    volume_stem: str
    volume_path_npy: str
    question: str
    answer: str
    question_type: str
    answer_choice: str
    choices: list[str]
    image_paths: list[str]
    metadata: dict[str, Any]


def _normalize_question_type(value: str) -> str:
    text = (value or "").strip().lower()
    return "close" if text.startswith("close") else "open"


def _volume_stem(name: str) -> str:
    stem = name.strip()
    for suffix in [".nii.gz", ".nii", ".npy", ".npz"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _sample_id_prefix(split_root: Path, csv_path: Path) -> str:
    relative = csv_path.relative_to(split_root).with_suffix("")
    return "__".join(part.replace(" ", "_") for part in relative.parts)


def _duplicate_sample_ids(sample_ids: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample_id in sample_ids:
        counts[sample_id] = counts.get(sample_id, 0) + 1
    return {sample_id: count for sample_id, count in counts.items() if count > 1}


def _build_npy_index(images_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    collisions: dict[str, list[Path]] = {}
    for path in images_root.rglob("*.npy"):
        stem = path.stem
        if stem in out:
            collisions.setdefault(stem, [out[stem]]).append(path)
        else:
            out[stem] = path
    if collisions:
        lines = []
        for stem, paths in sorted(collisions.items()):
            rendered = ", ".join(str(p) for p in paths)
            lines.append(f"{stem}: {rendered}")
        raise RuntimeError("Found ambiguous .npy matches for 3D-RAD stems:\n" + "\n".join(lines))
    return out


def build_manifest(dataset_root: Path, out_jsonl: Path) -> dict[str, int]:
    images_root = dataset_root / "Images"
    npy_index = _build_npy_index(images_root)

    stats = {"rows": 0, "missing_npy": 0, "train": 0, "test": 0}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with out_jsonl.open("w", encoding="utf-8") as handle:
        for split in ["train", "test"]:
            split_root = dataset_root / split
            if not split_root.exists():
                continue
            csv_files = sorted(split_root.rglob("*.csv"))
            seen_sample_ids: set[str] = set()
            for csv_path in csv_files:
                sample_id_prefix = _sample_id_prefix(split_root, csv_path)
                with csv_path.open("r", encoding="utf-8", newline="") as fp:
                    reader = csv.DictReader(fp)
                    for idx, row in enumerate(reader):
                        volume_name = (row.get("VolumeName", "") or "").strip()
                        stem = _volume_stem(volume_name)
                        npy_path = npy_index.get(stem)
                        if npy_path is None:
                            stats["missing_npy"] += 1
                            continue
                        sample_id = f"{split}:{sample_id_prefix}:{idx}"
                        if sample_id in seen_sample_ids:
                            raise RuntimeError(
                                f"Duplicate sample_id generated for 3D-RAD manifest: {sample_id} "
                                f"(source_csv={csv_path})"
                            )
                        seen_sample_ids.add(sample_id)
                        item = {
                            "sample_id": sample_id,
                            "split": split,
                            "task": int(row.get("Task", 0) or 0),
                            "subtask": int(row.get("Subtask", 0) or 0),
                            "dataset": "3d-rad",
                            "source_csv": str(csv_path),
                            "volume_name_csv": volume_name,
                            "volume_stem": stem,
                            "volume_path_npy": str(npy_path),
                            "question": (row.get("Question", "") or "").strip(),
                            "answer": (row.get("Answer", "") or "").strip(),
                            "question_type": _normalize_question_type(row.get("QuestionType", "open")),
                            "answer_choice": (row.get("AnswerChoice", "") or "").strip().upper(),
                            "choices": [
                                (row.get("Choice A", "") or "").strip(),
                                (row.get("Choice B", "") or "").strip(),
                                (row.get("Choice C", "") or "").strip(),
                                (row.get("Choice D", "") or "").strip(),
                            ],
                            "image_paths": [],
                            "metadata": {},
                        }
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                        stats["rows"] += 1
                        stats[split] += 1
    return stats


def _sample_rows(rows: list[Sample], limit: int, question_type: str, seed: int) -> list[Sample]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    rng = random.Random(int(seed))
    if question_type == "all":
        close_rows = [row for row in rows if row.question_type == "close"]
        open_rows = [row for row in rows if row.question_type == "open"]
        if close_rows and open_rows:
            close_target = min(len(close_rows), limit // 2)
            open_target = min(len(open_rows), limit // 2)
            remaining = limit - close_target - open_target
            leftovers: list[Sample] = []
            if len(close_rows) > close_target:
                leftovers.extend(close_rows)
            if len(open_rows) > open_target:
                leftovers.extend(open_rows)
            sampled = rng.sample(close_rows, close_target) + rng.sample(open_rows, open_target)
            if remaining > 0:
                pool_ids = {row.sample_id for row in sampled}
                pool = [row for row in leftovers if row.sample_id not in pool_ids]
                if pool:
                    sampled.extend(rng.sample(pool, min(remaining, len(pool))))
            rng.shuffle(sampled)
            return sampled[:limit]
    return rng.sample(rows, limit)


def _iter_manifest_items(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON array manifest at {path}, got {type(payload).__name__}")
        return payload
    items: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def read_manifest(path: Path, split: str = "test", limit: int = 0, question_type: str = "all", seed: int = 3407) -> list[Sample]:
    question_type = (question_type or "all").strip().lower()
    rows: list[Sample] = []
    for item in _iter_manifest_items(path):
        if split != "all" and item["split"] != split:
            continue
        if question_type != "all" and item["question_type"] != question_type:
            continue
        rows.append(
            Sample(
                sample_id=item["sample_id"],
                split=item["split"],
                task=int(item["task"]),
                subtask=int(item["subtask"]),
                dataset=str(item.get("dataset", "3d-rad")),
                source_csv=item["source_csv"],
                volume_name_csv=item["volume_name_csv"],
                volume_stem=item["volume_stem"],
                volume_path_npy=item["volume_path_npy"],
                question=item["question"],
                answer=item["answer"],
                question_type=item["question_type"],
                answer_choice=item["answer_choice"],
                choices=list(item["choices"]),
                image_paths=list(item.get("image_paths", [])),
                metadata=dict(item.get("metadata", {})),
            )
        )
    duplicate_ids = _duplicate_sample_ids([row.sample_id for row in rows])
    if duplicate_ids:
        examples = ", ".join(f"{sample_id} x{count}" for sample_id, count in list(sorted(duplicate_ids.items()))[:10])
        raise ValueError(
            f"Manifest contains duplicate sample_id values after filtering (count={len(duplicate_ids)}). "
            f"Examples: {examples}. Regenerate the manifest with the updated 3D-RAD sample_id scheme."
        )
    return _sample_rows(rows, limit=limit, question_type=question_type, seed=seed)
