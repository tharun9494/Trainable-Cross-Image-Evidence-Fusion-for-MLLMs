"""Smoke tests for dataset schema, leakage-safe splitting, CEFM, and evaluation."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset import MultiImageEvidenceDataset
from src.data.make_synthetic import generate_synthetic_dataset
from src.models.baseline import BaselineMLLM
from src.models.proposed import ProposedEvidenceFusionMLLM


def test_synthetic_dataset_and_models(tmp_path: Path) -> None:
    data_dir = tmp_path / "syn"
    generate_synthetic_dataset(str(data_dir), num_samples=10, seed=7)
    train_ds = MultiImageEvidenceDataset(str(data_dir / "splits" / "train.json"))
    assert len(train_ds) > 0

    cfg = {
        "seed": 7,
        "model": {
            "backbone_name_or_path": "mock",
            "use_mock_backbone": True,
            "mock_hidden_size": 64,
            "torch_dtype": "float32",
            "use_lora": False,
            "max_new_tokens": 8,
        },
        "cefm": {
            "num_fusion_tokens": 8,
            "num_cross_layers": 1,
            "num_heads": 4,
            "dropout": 0.0,
            "max_images": 6,
            "abstention_threshold": 0.5,
        },
    }
    device = torch.device("cpu")
    dtype = torch.float32

    baseline = BaselineMLLM(cfg, device=device, dtype=dtype)
    sample = train_ds[0]
    base_out = baseline.predict(sample["images"], sample["question"])
    assert isinstance(base_out["answer"], str) and len(base_out["answer"]) > 0

    proposed = ProposedEvidenceFusionMLLM(cfg, device=device, dtype=dtype)
    losses = proposed.forward_train(
        images=sample["images"],
        question=sample["question"],
        answer=sample["answer"],
        relevance_labels=sample["relevance_labels"],
        object_associations=sample["object_associations"],
        answerable=sample["answerable"],
        loss_weights={"lm": 1.0, "relevance": 1.0, "association": 0.5, "answerability": 1.0},
    )
    losses["loss"].backward()
    assert any(p.grad is not None for p in proposed.cefm.parameters())

    pred = proposed.predict(sample["images"], sample["question"])
    assert "supporting_indices" in pred
    assert "answerable_prob" in pred
    assert "abstained" in pred
