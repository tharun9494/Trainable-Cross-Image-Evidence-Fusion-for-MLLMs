"""Dataset JSON schema validation, image loading, and leakage-aware splitting."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image


@dataclass
class ObjectAssociation:
    """Represents an object/attribute link across two images."""

    image_a: int
    image_b: int
    label: int  # 1 = same object/attribute match, 0 = non-match
    description: str = ""


@dataclass
class MultiImageSample:
    """Validated representation of one multi-image QA example."""

    sample_id: str
    image_paths: List[str]
    question: str
    answer: str
    supporting_indices: List[int]
    answerable: bool
    object_associations: List[ObjectAssociation] = field(default_factory=list)
    task_type: str = "cross_image"
    source_group: Optional[str] = None
    is_synthetic: bool = False


def validate_sample_dict(raw: Dict[str, Any], base_dir: Path, check_images_exist: bool = True) -> MultiImageSample:
    """Validate a single JSON record against the project dataset schema."""
    required_fields = [
        "sample_id",
        "image_paths",
        "question",
        "answer",
        "supporting_indices",
        "answerable",
    ]
    for key in required_fields:
        if key not in raw:
            raise ValueError(f"Missing required field '{key}' in sample: {raw.get('sample_id', '<unknown>')}")

    sample_id = str(raw["sample_id"])
    image_paths = raw["image_paths"]
    if not isinstance(image_paths, list) or len(image_paths) == 0:
        raise ValueError(f"Sample '{sample_id}' must have a non-empty list of image_paths.")

    resolved_paths: List[str] = []
    for rel_or_abs in image_paths:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        if check_images_exist and not p.exists():
            raise FileNotFoundError(f"Image not found for sample '{sample_id}': {p}")
        resolved_paths.append(str(p))

    supporting_indices = [int(i) for i in raw["supporting_indices"]]
    num_images = len(resolved_paths)
    for idx in supporting_indices:
        if idx < 0 or idx >= num_images:
            raise ValueError(
                f"Sample '{sample_id}' has out-of-range supporting index {idx} for {num_images} images."
            )

    answerable = bool(raw["answerable"])
    if not answerable and len(supporting_indices) > 0:
        raise ValueError(
            f"Sample '{sample_id}' is marked unanswerable (answerable=False) but has non-empty supporting_indices."
        )

    associations: List[ObjectAssociation] = []
    for assoc in raw.get("object_associations", []):
        img_a = int(assoc["image_a"])
        img_b = int(assoc["image_b"])
        if not (0 <= img_a < num_images and 0 <= img_b < num_images):
            raise ValueError(
                f"Sample '{sample_id}' has out-of-range object_association indices ({img_a}, {img_b})."
            )
        associations.append(
            ObjectAssociation(
                image_a=img_a,
                image_b=img_b,
                label=int(assoc["label"]),
                description=str(assoc.get("description", "")),
            )
        )

    return MultiImageSample(
        sample_id=sample_id,
        image_paths=resolved_paths,
        question=str(raw["question"]).strip(),
        answer=str(raw["answer"]).strip(),
        supporting_indices=sorted(set(supporting_indices)),
        answerable=answerable,
        object_associations=associations,
        task_type=str(raw.get("task_type", "cross_image")),
        source_group=raw.get("source_group"),
        is_synthetic=bool(raw.get("is_synthetic", False)),
    )


def load_and_validate_dataset(json_path: str, check_images_exist: bool = True) -> Tuple[Dict[str, Any], List[MultiImageSample]]:
    """Load a dataset JSON file and validate metadata + all samples."""
    path = Path(json_path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "samples" in payload:
        metadata = payload.get("metadata", {})
        raw_samples = payload["samples"]
    elif isinstance(payload, list):
        metadata = {}
        raw_samples = payload
    else:
        raise ValueError("Dataset JSON must be a list of samples or an object with a 'samples' key.")

    seen_ids: Set[str] = set()
    samples: List[MultiImageSample] = []
    for raw in raw_samples:
        sample = validate_sample_dict(raw, base_dir=path.parent, check_images_exist=check_images_exist)
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id detected: '{sample.sample_id}'")
        seen_ids.add(sample.sample_id)
        samples.append(sample)

    return metadata, samples


def load_image_rgb(path: str, max_size: Optional[int] = None) -> Image.Image:
    """Safely open an image in RGB mode and optionally resize its longest side."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    if max_size is not None and max(rgb.size) > max_size:
        rgb.thumbnail((max_size, max_size), Image.Resampling.BICUBIC)
    return rgb


def compute_dhash(image_path: str, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) to detect near-duplicate images."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[row_start + col] > pixels[row_start + col + 1])
    return bits


def split_dataset_leakage_safe(
    samples: List[MultiImageSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    check_image_overlap: bool = True,
) -> Dict[str, List[MultiImageSample]]:
    """Split samples into train/val/test while grouping by source_group and shared image hashes.

    This reduces source and near-duplicate leakage across splits when metadata or
    overlapping image files exist.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    # Union-Find to group samples sharing source_group or near-duplicate image hashes
    parent = list(range(len(samples)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    group_to_idx: Dict[str, int] = {}
    hash_to_idx: Dict[int, int] = {}

    for idx, s in enumerate(samples):
        if s.source_group:
            if s.source_group in group_to_idx:
                union(idx, group_to_idx[s.source_group])
            else:
                group_to_idx[s.source_group] = idx
        if check_image_overlap:
            for img_path in s.image_paths:
                if os.path.exists(img_path):
                    h = compute_dhash(img_path)
                    if h in hash_to_idx:
                        union(idx, hash_to_idx[h])
                    else:
                        hash_to_idx[h] = idx

    clusters: Dict[int, List[MultiImageSample]] = defaultdict(list)
    for idx, s in enumerate(samples):
        clusters[find(idx)].append(s)

    cluster_list = list(clusters.values())
    rng = random.Random(seed)
    rng.shuffle(cluster_list)

    total = len(samples)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: Dict[str, List[MultiImageSample]] = {"train": [], "val": [], "test": []}
    for cluster in cluster_list:
        if len(splits["train"]) < target_train:
            splits["train"].extend(cluster)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(cluster)
        else:
            splits["test"].extend(cluster)

    return splits


def save_split_json(samples: List[MultiImageSample], out_path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
    """Serialize a list of MultiImageSample objects back to the canonical JSON format."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    serialized = []
    for s in samples:
        serialized.append(
            {
                "sample_id": s.sample_id,
                "image_paths": s.image_paths,
                "question": s.question,
                "answer": s.answer,
                "supporting_indices": s.supporting_indices,
                "answerable": s.answerable,
                "object_associations": [
                    {
                        "image_a": a.image_a,
                        "image_b": a.image_b,
                        "label": a.label,
                        "description": a.description,
                    }
                    for a in s.object_associations
                ],
                "task_type": s.task_type,
                "source_group": s.source_group,
                "is_synthetic": s.is_synthetic,
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata or {}, "samples": serialized}, f, indent=2)
