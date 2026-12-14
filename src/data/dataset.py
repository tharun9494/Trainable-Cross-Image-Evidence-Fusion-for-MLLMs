"""PyTorch Dataset and collation utilities for multi-image evidence fusion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

from src.data.schema import MultiImageSample, load_and_validate_dataset, load_image_rgb


class MultiImageEvidenceDataset(Dataset):
    """Dataset returning PIL images, question, answer, and supervision labels."""

    def __init__(
        self,
        json_path: str,
        image_size: Optional[int] = 448,
        max_images: Optional[int] = None,
    ) -> None:
        self.metadata, self.samples = load_and_validate_dataset(json_path)
        self.image_size = image_size
        self.max_images = max_images

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample: MultiImageSample = self.samples[idx]
        paths = sample.image_paths[: self.max_images] if self.max_images else sample.image_paths
        images = [load_image_rgb(p, max_size=self.image_size) for p in paths]
        num_images = len(images)

        relevance_labels = [1.0 if i in sample.supporting_indices else 0.0 for i in range(num_images)]
        assoc_labels = [
            (a.image_a, a.image_b, float(a.label), a.description)
            for a in sample.object_associations
            if a.image_a < num_images and a.image_b < num_images
        ]

        return {
            "sample_id": sample.sample_id,
            "images": images,
            "image_paths": paths,
            "question": sample.question,
            "answer": sample.answer,
            "supporting_indices": [i for i in sample.supporting_indices if i < num_images],
            "relevance_labels": relevance_labels,
            "object_associations": assoc_labels,
            "answerable": float(sample.answerable),
            "task_type": sample.task_type,
            "is_synthetic": sample.is_synthetic,
        }


def multi_image_collate_fn(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep variable-length image lists intact for per-sample VLM processing."""
    return batch
