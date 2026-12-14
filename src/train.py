"""Configurable training script for the Cross-Image Evidence Fusion Module (CEFM)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import MultiImageEvidenceDataset, multi_image_collate_fn
from src.models.proposed import ProposedEvidenceFusionMLLM
from src.plotting import plot_training_curves
from src.utils.reproducibility import (
    count_parameters,
    ensure_dir,
    get_peak_memory_mb,
    measure_runtime,
    reset_peak_memory,
    resolve_device,
    resolve_dtype,
    set_seed,
)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_val_loss(
    model: ProposedEvidenceFusionMLLM,
    val_loader: DataLoader,
    loss_weights: Dict[str, float],
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            for sample in batch:
                losses = model.forward_train(
                    images=sample["images"],
                    question=sample["question"],
                    answer=sample["answer"],
                    relevance_labels=sample["relevance_labels"],
                    object_associations=sample["object_associations"],
                    answerable=sample["answerable"],
                    loss_weights=loss_weights,
                )
                total += float(losses["loss"].item())
                count += 1
    return total / max(count, 1)


def train(cfg: Dict[str, Any]) -> str:
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device()
    dtype = resolve_dtype(cfg["model"].get("torch_dtype", "bfloat16"), device)

    splits_dir = Path(cfg["data"]["splits_dir"])
    train_json = str(splits_dir / "train.json")
    val_json = str(splits_dir / "val.json")

    train_ds = MultiImageEvidenceDataset(
        train_json,
        image_size=cfg["data"].get("image_size", 448),
        max_images=cfg["cefm"].get("max_images", 8),
    )
    val_ds = MultiImageEvidenceDataset(
        val_json,
        image_size=cfg["data"].get("image_size", 448),
        max_images=cfg["cefm"].get("max_images", 8),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"].get("batch_size", 1)),
        shuffle=True,
        collate_fn=multi_image_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=multi_image_collate_fn,
    )

    model = ProposedEvidenceFusionMLLM(cfg, device=device, dtype=dtype)
    param_stats = count_parameters(model)
    print(f"Device: {device} | Dtype: {dtype}")
    print(
        f"Parameters -> Total: {param_stats['total_params']:,} | "
        f"Trainable: {param_stats['trainable_params']:,} | "
        f"Frozen: {param_stats['frozen_params']:,}"
    )

    # Separate learning rates for CEFM vs optional LoRA parameters
    cefm_params = [p for p in model.cefm.parameters() if p.requires_grad]
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    param_groups: List[Dict[str, Any]] = [
        {"params": cefm_params, "lr": float(cfg["training"].get("learning_rate", 2e-4))}
    ]
    if lora_params:
        param_groups.append(
            {"params": lora_params, "lr": float(cfg["training"].get("lora_learning_rate", 5e-5))}
        )

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
    )

    out_dir = ensure_dir(cfg["training"]["output_dir"])
    epochs = int(cfg["training"].get("epochs", 3))
    grad_accum = int(cfg["training"].get("grad_accum_steps", 4))
    max_grad_norm = float(cfg["training"].get("max_grad_norm", 1.0))
    loss_weights = cfg["training"].get("loss_weights", {})

    use_amp = device.type == "cuda" and cfg["training"].get("mixed_precision", "bf16") in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if cfg["training"].get("mixed_precision", "bf16") == "bf16" else torch.float16

    best_val_loss = float("inf")
    best_ckpt_path = os.path.join(out_dir, "best_cefm.pt")
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        model.backbone.eval() if not cfg["model"].get("use_lora", False) else model.backbone.train()

        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        reset_peak_memory(device)

        with measure_runtime(device) as epoch_timer:
            for step_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")):
                for sample in batch:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        losses = model.forward_train(
                            images=sample["images"],
                            question=sample["question"],
                            answer=sample["answer"],
                            relevance_labels=sample["relevance_labels"],
                            object_associations=sample["object_associations"],
                            answerable=sample["answerable"],
                            loss_weights=loss_weights,
                        )
                        scaled_loss = losses["loss"] / grad_accum
                    scaled_loss.backward()
                    running_loss += float(losses["loss"].item())
                    steps += 1

                if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in param_groups for p in g["params"]], max_grad_norm
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(steps, 1)
        val_loss = evaluate_val_loss(model, val_loader, loss_weights)
        peak_mb = get_peak_memory_mb(device)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "epoch_time_sec": round(epoch_timer["elapsed_sec"], 3),
            "peak_memory_mb": round(peak_mb, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch}: train_loss={record['train_loss']:.4f}, "
            f"val_loss={record['val_loss']:.4f}, time={record['epoch_time_sec']:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_payload: Dict[str, Any] = {
                "epoch": epoch,
                "val_loss": val_loss,
                "cefm_state_dict": model.cefm.state_dict(),
                "config": cfg,
            }
            if lora_params:
                save_payload["lora_state_dict"] = {
                    k: v.cpu() for k, v in model.backbone.state_dict().items() if "lora_" in k
                }
            torch.save(save_payload, best_ckpt_path)

    log_path = os.path.join(out_dir, "train_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "parameter_stats": param_stats,
                "best_val_loss": best_val_loss,
                "best_checkpoint": best_ckpt_path,
                "history": history,
            },
            f,
            indent=2,
        )
    curve_path = plot_training_curves(history, out_dir)
    print(f"Training finished. Best checkpoint saved to: {best_ckpt_path}")
    if curve_path:
        print(f"Saved training curves to: {curve_path}")
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cross-Image Evidence Fusion Module.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--use-mock", action="store_true", help="Force mock backbone for local smoke test.")
    parser.add_argument("--use-lora", action="store_true", help="Enable LoRA on the backbone.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.use_mock:
        cfg["model"]["use_mock_backbone"] = True
    if args.use_lora:
        cfg["model"]["use_lora"] = True
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    train(cfg)


if __name__ == "__main__":
    main()
