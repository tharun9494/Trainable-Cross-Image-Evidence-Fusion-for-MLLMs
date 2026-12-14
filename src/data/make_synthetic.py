"""Generate a tiny synthetic multi-image dataset for smoke-testing the pipeline.

NOTE: This synthetic dataset is strictly for verifying data loading, schema
validation, model forward/backward passes, and evaluation scripts. It is NOT
real training data and must never be reported as real benchmark performance.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

from src.data.schema import load_and_validate_dataset, save_split_json, split_dataset_leakage_safe

SHAPES = ["circle", "square", "triangle"]
COLORS: Dict[str, Tuple[int, int, int]] = {
    "red": (210, 50, 50),
    "blue": (50, 90, 210),
    "green": (50, 170, 80),
    "orange": (230, 140, 30),
}


def _draw_shape_image(
    out_path: Path,
    shape: str,
    color_name: str,
    bg_shade: int = 240,
    offset: Tuple[int, int] = (0, 0),
    size: int = 224,
) -> None:
    img = Image.new("RGB", (size, size), (bg_shade, bg_shade, bg_shade))
    draw = ImageDraw.Draw(img)
    rgb = COLORS[color_name]
    cx, cy = size // 2 + offset[0], size // 2 + offset[1]
    r = size // 4
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=3)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=3)
    else:
        pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
        draw.polygon(pts, fill=rgb, outline=(20, 20, 20))
    img.save(out_path)


def generate_synthetic_dataset(output_dir: str, num_samples: int = 24, seed: int = 42) -> str:
    """Create synthetic images, dataset.json, and leakage-safe train/val/test splits."""
    rng = random.Random(seed)
    root = Path(output_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    samples: List[Dict[str, Any]] = []
    color_names = list(COLORS.keys())

    for idx in range(num_samples):
        sample_id = f"syn_{idx:04d}"
        source_group = f"scene_{idx:04d}"
        target_shape = rng.choice(SHAPES)
        target_color = rng.choice(color_names)
        other_color = rng.choice([c for c in color_names if c != target_color])
        other_shape = rng.choice([s for s in SHAPES if s != target_shape])

        # Create 3 images per sample: 2 supporting (or 0 if unanswerable) + distractors
        is_answerable = (idx % 4) != 3  # 25% unanswerable examples
        num_imgs = 3 if (idx % 2 == 0) else 4
        img_paths: List[str] = []

        if is_answerable:
            # Image 0 and Image 1 share the target object (different offsets/shades)
            for j in range(num_imgs):
                p = img_dir / f"{sample_id}_img{j}.png"
                if j in (0, 1):
                    _draw_shape_image(
                        p,
                        shape=target_shape,
                        color_name=target_color,
                        bg_shade=235 - j * 15,
                        offset=(rng.randint(-15, 15), rng.randint(-15, 15)),
                    )
                else:
                    _draw_shape_image(
                        p,
                        shape=other_shape,
                        color_name=other_color,
                        bg_shade=225,
                        offset=(rng.randint(-20, 20), rng.randint(-20, 20)),
                    )
                img_paths.append(os.path.join("images", f"{sample_id}_img{j}.png"))

            samples.append(
                {
                    "sample_id": sample_id,
                    "image_paths": img_paths,
                    "question": f"Which colored shape appears in multiple images, and what is its color?",
                    "answer": f"A {target_color} {target_shape} appears across the supporting images.",
                    "supporting_indices": [0, 1],
                    "answerable": True,
                    "object_associations": [
                        {
                            "image_a": 0,
                            "image_b": 1,
                            "label": 1,
                            "description": f"matching {target_color} {target_shape}",
                        },
                        {
                            "image_a": 0,
                            "image_b": 2,
                            "label": 0,
                            "description": "non-matching distractor",
                        },
                    ],
                    "task_type": "cross_image_matching",
                    "source_group": source_group,
                    "is_synthetic": True,
                }
            )
        else:
            # Unanswerable: all images are distinct distractors without the queried object
            for j in range(num_imgs):
                p = img_dir / f"{sample_id}_img{j}.png"
                _draw_shape_image(
                    p,
                    shape=SHAPES[(SHAPES.index(target_shape) + 1 + j) % len(SHAPES)],
                    color_name=color_names[(color_names.index(target_color) + 1 + j) % len(color_names)],
                    bg_shade=230,
                )
                img_paths.append(os.path.join("images", f"{sample_id}_img{j}.png"))

            samples.append(
                {
                    "sample_id": sample_id,
                    "image_paths": img_paths,
                    "question": f"How many {target_color} {target_shape}s appear across these images?",
                    "answer": "Insufficient visual evidence across the provided images to answer this question.",
                    "supporting_indices": [],
                    "answerable": False,
                    "object_associations": [],
                    "task_type": "unanswerable_check",
                    "source_group": source_group,
                    "is_synthetic": True,
                }
            )

    dataset_json = root / "dataset.json"
    metadata = {
        "name": "synthetic_smoke_test",
        "warning": "SYNTHETIC SMOKE-TEST DATA ONLY. Not real training or benchmark data.",
        "license": "MIT",
        "num_samples": len(samples),
    }
    with open(dataset_json, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "samples": samples}, f, indent=2)

    _, validated = load_and_validate_dataset(str(dataset_json))
    splits = split_dataset_leakage_safe(validated, seed=seed)
    splits_dir = root / "splits"
    for split_name, split_samples in splits.items():
        save_split_json(split_samples, str(splits_dir / f"{split_name}.json"), metadata=metadata)

    return str(dataset_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic smoke-test dataset.")
    parser.add_argument("--output-dir", default="data/synthetic", help="Output directory.")
    parser.add_argument("--num-samples", type=int, default=24, help="Number of synthetic samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    out = generate_synthetic_dataset(args.output_dir, num_samples=args.num_samples, seed=args.seed)
    print(f"Generated synthetic dataset at: {out}")


if __name__ == "__main__":
    main()
