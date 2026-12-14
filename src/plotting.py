"""Matplotlib plotting utilities for training, evaluation, and cross-image visualizations."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_training_curves(history: List[Dict[str, Any]], out_dir: str) -> Optional[str]:
    """Plot training and validation loss curves across epochs."""
    if not history:
        return None
    os.makedirs(out_dir, exist_ok=True)
    epochs = [int(r["epoch"]) for r in history]
    train_losses = [float(r["train_loss"]) for r in history]
    val_losses = [float(r["val_loss"]) for r in history]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CEFM Training & Validation Loss")
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    out_path = os.path.join(out_dir, "training_curves.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cross_image_visualization(
    images: List[Image.Image],
    question: str,
    pred: Dict[str, Any],
    out_path: str,
) -> Optional[str]:
    """Render input images with predicted relevance scores and an object-association heatmap."""
    n = len(images)
    if n == 0:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    rel_scores = pred.get("relevance_scores", [0.0] * n)
    supporting = set(pred.get("supporting_indices", []))

    fig = plt.figure(figsize=(max(3.2 * n, 7.0), 6.2))
    gs = fig.add_gridspec(2, n, height_ratios=[1.2, 1.0])

    # Top row: input images with relevance scores
    for i, img in enumerate(images):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.axis("off")
        tag = "SUPPORT" if i in supporting else "NON-SUP"
        score = float(rel_scores[i]) if i < len(rel_scores) else 0.0
        ax.set_title(f"Img {i} ({tag})\nrel={score:.3f}", fontsize=9)

    # Bottom row: pairwise object-association probability matrix
    ax_mat = fig.add_subplot(gs[1, :])
    mat = np.eye(n, dtype=np.float32)
    for item in pred.get("object_associations", []):
        a, b, p = int(item["image_a"]), int(item["image_b"]), float(item["match_prob"])
        if 0 <= a < n and 0 <= b < n:
            mat[a, b] = p
            mat[b, a] = p

    im = ax_mat.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax_mat.set_xticks(range(n))
    ax_mat.set_yticks(range(n))
    ax_mat.set_xticklabels([f"Img {i}" for i in range(n)])
    ax_mat.set_yticklabels([f"Img {i}" for i in range(n)])
    ax_mat.set_title("Predicted Pairwise Object/Attribute Association Probability")
    for r in range(n):
        for c in range(n):
            ax_mat.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax_mat, fraction=0.03, pad=0.04)

    status = "ABSTAINED" if pred.get("abstained") else "ANSWERED"
    fig.suptitle(
        f"Q: {question[:90]}\nStatus: {status} (p_ans={pred.get('answerable_prob', 0.0):.3f}) | "
        f"Ans: {str(pred.get('answer', ''))[:80]}",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_evaluation_plots(summary: Dict[str, Any], out_dir: str) -> List[str]:
    """Generate comparison bar charts and stress-test line plots."""
    os.makedirs(out_dir, exist_ok=True)
    saved_paths: List[str] = []
    models_data = summary.get("models", {})
    if not models_data:
        return saved_paths

    model_names = list(models_data.keys())

    # 1. Core metrics comparison bar chart
    metric_keys = [
        ("answer_accuracy", "Answer Acc"),
        ("supporting_image_f1", "Support Img F1"),
        ("object_assoc_f1", "Obj Assoc F1"),
        ("unanswerable_accuracy", "Unanswerable Acc"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = list(range(len(metric_keys)))
    width = 0.8 / max(len(model_names), 1)
    for idx, m_name in enumerate(model_names):
        vals = [float(models_data[m_name].get(k, 0.0) or 0.0) for k, _ in metric_keys]
        offsets = [xi + (idx - (len(model_names) - 1) / 2) * width for xi in x]
        ax.bar(offsets, vals, width=width, label=m_name)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Held-Out Test Set")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = os.path.join(out_dir, "model_comparison.png")
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Performance vs. Number of Distractor Images
    fig, ax = plt.subplots(figsize=(7, 4.2))
    has_distractor_data = False
    for m_name in model_names:
        curve = models_data[m_name].get("distractor_curve", {})
        if curve:
            has_distractor_data = True
            ks = sorted(int(k) for k in curve.keys())
            accs = [float(curve[str(k)]) for k in ks]
            ax.plot(ks, accs, marker="o", label=m_name)
    if has_distractor_data:
        ax.set_xlabel("Added Irrelevant Distractor Images (k)")
        ax.set_ylabel("Answer Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Robustness to Irrelevant Distractor Images")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        p2 = os.path.join(out_dir, "distractor_robustness.png")
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        saved_paths.append(p2)
    plt.close(fig)

    # 3. Latency vs. Number of Input Images
    fig, ax = plt.subplots(figsize=(7, 4.2))
    has_scaling_data = False
    for m_name in model_names:
        curve = models_data[m_name].get("image_count_latency_curve", {})
        if curve:
            has_scaling_data = True
            ns = sorted(int(k) for k in curve.keys())
            lats = [float(curve[str(k)]) for k in ns]
            ax.plot(ns, lats, marker="s", label=m_name)
    if has_scaling_data:
        ax.set_xlabel("Number of Input Images (N)")
        ax.set_ylabel("Mean Inference Time (sec)")
        ax.set_title("Inference Latency vs. Image Count")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        p3 = os.path.join(out_dir, "latency_vs_images.png")
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        saved_paths.append(p3)
    plt.close(fig)

    # 4. Accuracy vs. Number of Input Images
    fig, ax = plt.subplots(figsize=(7, 4.2))
    has_acc_scaling = False
    for m_name in model_names:
        curve = models_data[m_name].get("image_count_accuracy_curve", {})
        if curve:
            has_acc_scaling = True
            ns = sorted(int(k) for k in curve.keys())
            accs = [float(curve[str(k)]) for k in ns]
            ax.plot(ns, accs, marker="^", label=m_name)
    if has_acc_scaling:
        ax.set_xlabel("Number of Input Images (N)")
        ax.set_ylabel("Answer Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Answer Accuracy vs. Image Count")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        p4 = os.path.join(out_dir, "accuracy_vs_images.png")
        fig.tight_layout()
        fig.savefig(p4, dpi=150)
        saved_paths.append(p4)
    plt.close(fig)

    return saved_paths
