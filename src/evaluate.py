"""Evaluation script comparing Baseline, optional LoRA Baseline, and Proposed CEFM."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

from src.data.dataset import MultiImageEvidenceDataset
from src.models.baseline import BaselineMLLM
from src.models.proposed import ProposedEvidenceFusionMLLM
from src.plotting import generate_evaluation_plots, plot_cross_image_visualization
from src.utils.reproducibility import ensure_dir, resolve_device, resolve_dtype, set_seed


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def _answer_match(pred: str, gold: str, answerable: bool) -> float:
    p = _normalize_text(pred)
    g = _normalize_text(gold)
    if not answerable:
        refusal_cues = ("insufficient", "cannot answer", "not enough", "unable to determine", "no evidence")
        return 1.0 if any(cue in p for cue in refusal_cues) else 0.0
    if not g:
        return 0.0
    if g in p or p == g:
        return 1.0
    g_tokens = set(g.split())
    p_tokens = set(p.split())
    if not g_tokens:
        return 0.0
    overlap = len(g_tokens & p_tokens) / len(g_tokens)
    return 1.0 if overlap >= 0.7 else 0.0


def _prf1(y_true: List[int], y_pred: List[int]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not y_true:
        return None, None, None
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return round(float(p), 4), round(float(r), 4), round(float(f1), 4)


def evaluate_model(
    model_name: str,
    model: Any,
    dataset: MultiImageEvidenceDataset,
    distractor_counts: List[int],
    image_counts: List[int],
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a single model on held-out test samples and stress tests."""
    rng = random.Random(seed)
    per_example: List[Dict[str, Any]] = []

    ans_scores: List[float] = []
    cross_scores: List[float] = []
    unans_scores: List[float] = []
    sup_true: List[int] = []
    sup_pred: List[int] = []
    assoc_true: List[int] = []
    assoc_pred: List[int] = []
    latencies: List[float] = []
    peak_mems: List[float] = []

    # Pool of distractor images from other samples
    all_images_pool: List[Image.Image] = []
    for i in range(len(dataset)):
        all_images_pool.extend(dataset[i]["images"])

    for idx in range(len(dataset)):
        sample = dataset[idx]
        out = model.predict(sample["images"], sample["question"])
        is_answerable = bool(sample["answerable"] >= 0.5)
        correct = _answer_match(out["answer"], sample["answer"], is_answerable)

        ans_scores.append(correct)
        if is_answerable:
            if len(sample["supporting_indices"]) >= 2 or sample["task_type"].startswith("cross"):
                cross_scores.append(correct)
        else:
            unans_scores.append(1.0 if (out.get("abstained", False) or correct == 1.0) else 0.0)

        # Supporting-image P/R/F1
        n_imgs = len(sample["images"])
        pred_set = set(out.get("supporting_indices", []))
        gold_set = set(sample["supporting_indices"])
        for img_i in range(n_imgs):
            sup_true.append(1 if img_i in gold_set else 0)
            sup_pred.append(1 if img_i in pred_set else 0)

        # Object-association P/R/F1 (if gold & predicted associations exist)
        pred_assoc_map = {(a["image_a"], a["image_b"]): a["match_prob"] for a in out.get("object_associations", [])}
        for a, b, lbl, _ in sample["object_associations"]:
            pair = (min(a, b), max(a, b))
            if pair in pred_assoc_map:
                assoc_true.append(int(lbl >= 0.5))
                assoc_pred.append(1 if pred_assoc_map[pair] >= 0.5 else 0)

        latencies.append(float(out["latency_sec"]))
        peak_mems.append(float(out["peak_memory_mb"]))

        per_example.append(
            {
                "model": model_name,
                "sample_id": sample["sample_id"],
                "question": sample["question"],
                "gold_answer": sample["answer"],
                "pred_answer": out["answer"],
                "answerable_gold": is_answerable,
                "answerable_prob": out.get("answerable_prob"),
                "abstained": out.get("abstained"),
                "supporting_gold": sample["supporting_indices"],
                "supporting_pred": out.get("supporting_indices"),
                "correct": correct,
                "latency_sec": round(float(out["latency_sec"]), 4),
                "peak_memory_mb": round(float(out["peak_memory_mb"]), 2),
            }
        )

    sup_p, sup_r, sup_f1 = _prf1(sup_true, sup_pred)
    assoc_p, assoc_r, assoc_f1 = _prf1(assoc_true, assoc_pred)

    # Stress test 1: Adding k irrelevant distractor images
    distractor_curve: Dict[str, float] = {}
    for k in distractor_counts:
        k_scores = []
        for idx in range(min(len(dataset), 12)):
            sample = dataset[idx]
            extra = [rng.choice(all_images_pool) for _ in range(k)] if (k > 0 and all_images_pool) else []
            out = model.predict(sample["images"] + extra, sample["question"])
            k_scores.append(_answer_match(out["answer"], sample["answer"], bool(sample["answerable"] >= 0.5)))
        distractor_curve[str(k)] = round(sum(k_scores) / max(len(k_scores), 1), 4)

    # Stress test 2: Accuracy & Latency as total image count N scales
    image_count_latency_curve: Dict[str, float] = {}
    image_count_accuracy_curve: Dict[str, float] = {}
    for n in image_counts:
        n_lats = []
        n_accs = []
        for idx in range(min(len(dataset), 8)):
            sample = dataset[idx]
            imgs = list(sample["images"])
            while len(imgs) < n and all_images_pool:
                imgs.append(rng.choice(all_images_pool))
            out = model.predict(imgs[:n], sample["question"])
            n_lats.append(float(out["latency_sec"]))
            n_accs.append(_answer_match(out["answer"], sample["answer"], bool(sample["answerable"] >= 0.5)))
        image_count_latency_curve[str(n)] = round(sum(n_lats) / max(len(n_lats), 1), 4)
        image_count_accuracy_curve[str(n)] = round(sum(n_accs) / max(len(n_accs), 1), 4)

    metrics = {
        "num_samples": len(dataset),
        "answer_accuracy": round(sum(ans_scores) / max(len(ans_scores), 1), 4),
        "cross_image_accuracy": round(sum(cross_scores) / max(len(cross_scores), 1), 4) if cross_scores else None,
        "unanswerable_accuracy": round(sum(unans_scores) / max(len(unans_scores), 1), 4) if unans_scores else None,
        "supporting_image_precision": sup_p,
        "supporting_image_recall": sup_r,
        "supporting_image_f1": sup_f1,
        "object_assoc_precision": assoc_p,
        "object_assoc_recall": assoc_r,
        "object_assoc_f1": assoc_f1,
        "mean_latency_sec": round(sum(latencies) / max(len(latencies), 1), 4),
        "max_peak_memory_mb": round(max(peak_mems) if peak_mems else 0.0, 2),
        "distractor_curve": distractor_curve,
        "image_count_latency_curve": image_count_latency_curve,
        "image_count_accuracy_curve": image_count_accuracy_curve,
    }
    return metrics, per_example


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs proposed CEFM model.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Path to trained CEFM checkpoint (.pt).")
    parser.add_argument("--use-mock", action="store_true", help="Force mock backbone.")
    parser.add_argument("--include-lora-baseline", action="store_true", help="Also evaluate LoRA baseline.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.use_mock:
        cfg["model"]["use_mock_backbone"] = True

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device()
    dtype = resolve_dtype(cfg["model"].get("torch_dtype", "bfloat16"), device)

    test_json = str(Path(cfg["data"]["splits_dir"]) / "test.json")
    test_ds = MultiImageEvidenceDataset(
        test_json,
        image_size=cfg["data"].get("image_size", 448),
        max_images=cfg["cefm"].get("max_images", 8),
    )

    distractor_counts = list(cfg["evaluation"].get("distractor_counts", [0, 1, 2]))
    image_counts = list(cfg["evaluation"].get("image_counts", [2, 3, 4]))

    all_metrics: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []

    # 1. Pretrained Baseline
    baseline_cfg = json.loads(json.dumps(cfg))
    baseline_cfg["model"]["use_lora"] = False
    baseline = BaselineMLLM(baseline_cfg, device=device, dtype=dtype)
    m_base, r_base = evaluate_model("pretrained_baseline", baseline, test_ds, distractor_counts, image_counts)
    all_metrics["pretrained_baseline"] = m_base
    all_rows.extend(r_base)

    # 2. Optional LoRA Baseline
    if args.include_lora_baseline:
        lora_cfg = json.loads(json.dumps(cfg))
        lora_cfg["model"]["use_lora"] = True
        lora_base = BaselineMLLM(lora_cfg, device=device, dtype=dtype)
        m_lora, r_lora = evaluate_model("lora_baseline", lora_base, test_ds, distractor_counts, image_counts)
        all_metrics["lora_baseline"] = m_lora
        all_rows.extend(r_lora)

    # 3. Proposed CEFM Model
    proposed = ProposedEvidenceFusionMLLM(cfg, device=device, dtype=dtype)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        proposed.cefm.load_state_dict(ckpt["cefm_state_dict"])
        print(f"Loaded CEFM checkpoint from: {args.checkpoint}")
    m_prop, r_prop = evaluate_model("proposed_cefm", proposed, test_ds, distractor_counts, image_counts)
    all_metrics["proposed_cefm"] = m_prop
    all_rows.extend(r_prop)

    out_dir = ensure_dir(cfg["evaluation"]["output_dir"])
    summary = {"status": "completed", "is_synthetic": any(test_ds[i]["is_synthetic"] for i in range(len(test_ds))), "models": all_metrics}

    summary_path = os.path.join(out_dir, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(out_dir, "per_example_results.csv")
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    plot_paths = generate_evaluation_plots(summary, out_dir)
    for idx in range(min(len(test_ds), 2)):
        sample = test_ds[idx]
        pred = proposed.predict(sample["images"], sample["question"])
        viz_path = plot_cross_image_visualization(
            images=sample["images"],
            question=sample["question"],
            pred=pred,
            out_path=os.path.join(out_dir, f"cross_image_viz_{idx}.png"),
        )
        if viz_path:
            plot_paths.append(viz_path)
    print(f"Saved metrics to {summary_path} and {csv_path}")
    print(f"Generated plots: {plot_paths}")


if __name__ == "__main__":
    main()
