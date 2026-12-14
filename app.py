"""Minimal Gradio demo for Trainable Cross-Image Evidence Fusion."""

from __future__ import annotations

import argparse
import os
from typing import Any, List, Tuple

import gradio as gr
import torch
import yaml
from PIL import Image

from src.models.proposed import ProposedEvidenceFusionMLLM
from src.utils.reproducibility import resolve_device, resolve_dtype


def build_demo(cfg_path: str, checkpoint_path: str | None, use_mock: bool) -> gr.Blocks:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if use_mock:
        cfg["model"]["use_mock_backbone"] = True

    device = resolve_device()
    dtype = resolve_dtype(cfg["model"].get("torch_dtype", "bfloat16"), device)
    model = ProposedEvidenceFusionMLLM(cfg, device=device, dtype=dtype)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.cefm.load_state_dict(ckpt["cefm_state_dict"])

    def run_inference(files: List[Any] | None, question: str) -> Tuple[str, str, str, str]:
        if not files:
            return "Please upload at least one image.", "[]", "{}", "N/A"
        if not question.strip():
            return "Please enter a question.", "[]", "{}", "N/A"

        images = [Image.open(f.name if hasattr(f, "name") else f).convert("RGB") for f in files]
        out = model.predict(images=images, question=question.strip())

        status = (
            f"ABSTAINED (answerable_prob={out['answerable_prob']:.3f} < threshold={model.abstention_threshold})"
            if out["abstained"]
            else f"ANSWERED (answerable_prob={out['answerable_prob']:.3f})"
        )
        sup_str = f"Supporting indices: {out['supporting_indices']} | Relevance scores: {out['relevance_scores']}"
        assoc_str = str(out["object_associations"])
        return out["answer"], sup_str, assoc_str, status

    with gr.Blocks(title="Cross-Image Evidence Fusion Demo") as demo:
        gr.Markdown("# Trainable Cross-Image Evidence Fusion for MLLMs")
        gr.Markdown("Upload multiple images and ask a cross-image question.")
        with gr.Row():
            image_files = gr.File(file_count="multiple", file_types=["image"], label="Input Images")
            question_box = gr.Textbox(label="Question", placeholder="e.g., Which object appears in both images?")
        run_btn = gr.Button("Run Inference", variant="primary")
        answer_out = gr.Textbox(label="Model Answer")
        status_out = gr.Textbox(label="Answerability / Abstention Status")
        support_out = gr.Textbox(label="Predicted Supporting Images")
        assoc_out = gr.Textbox(label="Predicted Object/Attribute Associations")

        run_btn.click(
            fn=run_inference,
            inputs=[image_files, question_box],
            outputs=[answer_out, support_out, assoc_out, status_out],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--use-mock", action="store_true")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_demo(args.config, args.checkpoint, args.use_mock)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
