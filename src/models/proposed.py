"""Proposed MLLM enhanced with the trainable Cross-Image Evidence Fusion Module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.models.baseline import apply_optional_lora, load_qwen25_vl_backbone, prepare_multimodal_inputs
from src.models.cefm import CrossImageEvidenceFusionModule
from src.utils.reproducibility import get_peak_memory_mb, measure_runtime, reset_peak_memory


class ProposedEvidenceFusionMLLM(nn.Module):
    """Pretrained MLLM backbone + trainable CEFM prefix fusion & multi-task heads.

    Connection point:
    1. Each image is encoded with the question using the backbone's public
       `forward(..., output_hidden_states=True, return_dict=True)` API.
    2. CEFM fuses the per-image hidden states into `M` evidence prefix embeddings
       and predicts image relevance, object associations, and answerability.
    3. The fused prefix embeddings are prepended to the text embeddings and passed
       via the backbone's public `inputs_embeds` interface for answer generation.
    """

    def __init__(self, cfg: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.use_mock = bool(cfg["model"].get("use_mock_backbone", False))

        self.backbone, self.processor = load_qwen25_vl_backbone(cfg, device=device, dtype=dtype)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone = apply_optional_lora(self.backbone, cfg["model"])

        hidden_size = int(getattr(self.backbone.config, "hidden_size", cfg["model"].get("mock_hidden_size", 256)))
        cefm_cfg = cfg["cefm"]
        self.cefm = CrossImageEvidenceFusionModule(
            hidden_size=hidden_size,
            num_fusion_tokens=int(cefm_cfg.get("num_fusion_tokens", 32)),
            num_cross_layers=int(cefm_cfg.get("num_cross_layers", 2)),
            num_heads=int(cefm_cfg.get("num_heads", 8)),
            max_images=int(cefm_cfg.get("max_images", 8)),
            dropout=float(cefm_cfg.get("dropout", 0.1)),
        ).to(device=device, dtype=dtype)

        self.abstention_threshold = float(cefm_cfg.get("abstention_threshold", 0.5))
        self.abstention_message = str(
            cefm_cfg.get(
                "abstention_message",
                "Insufficient visual evidence across the provided images to answer this question.",
            )
        )

    def _encode_images_and_query(
        self, images: List[Image.Image], question: str
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Extract per-image hidden token sequences and query embedding via public APIs."""
        image_token_seqs: List[torch.Tensor] = []
        lora_enabled = bool(self.cfg["model"].get("use_lora", False))
        ctx = torch.enable_grad() if (self.training and lora_enabled) else torch.no_grad()

        with ctx:
            for img in images:
                inputs = prepare_multimodal_inputs(
                    self.processor, images=[img], prompt_text=question, device=self.device, use_mock=self.use_mock
                )
                outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
                last_hidden = outputs.hidden_states[-1][0]  # [seq_len, D]
                image_token_seqs.append(last_hidden.to(dtype=self.dtype))

            # Query-only text embedding from the backbone's input embedding table
            q_inputs = self.processor(text=[question], images=None, padding=True, return_tensors="pt")
            q_ids = q_inputs["input_ids"].to(self.device)
            embed_layer = self.backbone.get_input_embeddings()
            query_embed = embed_layer(q_ids).mean(dim=1)[0].to(dtype=self.dtype)

        return image_token_seqs, query_embed

    def forward_train(
        self,
        images: List[Image.Image],
        question: str,
        answer: str,
        relevance_labels: List[float],
        object_associations: List[Tuple[int, int, float, str]],
        answerable: float,
        loss_weights: Dict[str, float],
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-task training loss for one sample."""
        image_token_seqs, query_embed = self._encode_images_and_query(images, question)
        assoc_pairs = [(a, b) for (a, b, _, _) in object_associations]

        cefm_out = self.cefm(
            image_token_seqs=image_token_seqs,
            query_embed=query_embed,
            assoc_pairs=assoc_pairs if assoc_pairs else None,
        )

        # Auxiliary losses
        rel_target = torch.tensor(relevance_labels, device=self.device, dtype=self.dtype)
        loss_rel = F.binary_cross_entropy_with_logits(cefm_out["relevance_logits"], rel_target)

        if object_associations:
            assoc_target = torch.tensor([lbl for (_, _, lbl, _) in object_associations], device=self.device, dtype=self.dtype)
            loss_assoc = F.binary_cross_entropy_with_logits(cefm_out["association_logits"], assoc_target)
        else:
            loss_assoc = torch.zeros((), device=self.device, dtype=self.dtype)

        ans_target = torch.tensor(answerable, device=self.device, dtype=self.dtype)
        loss_ans = F.binary_cross_entropy_with_logits(cefm_out["answerable_logit"], ans_target)

        # Answer-generation LM loss conditioned on fused evidence prefix
        prompt_and_answer = f"Question: {question}\nAnswer: {answer}"
        text_inputs = self.processor(text=[prompt_and_answer], images=None, padding=True, return_tensors="pt")
        text_ids = text_inputs["input_ids"].to(self.device)
        text_mask = text_inputs["attention_mask"].to(self.device)

        embed_layer = self.backbone.get_input_embeddings()
        text_embeds = embed_layer(text_ids).to(dtype=self.dtype)
        fused_prefix = cefm_out["fused_embeds"]  # [1, M, D]

        combined_embeds = torch.cat([fused_prefix, text_embeds], dim=1)
        prefix_mask = torch.ones((1, fused_prefix.shape[1]), device=self.device, dtype=text_mask.dtype)
        combined_mask = torch.cat([prefix_mask, text_mask], dim=1)

        # Mask prefix tokens with -100 in labels so LM loss is only over answer/text tokens
        prefix_labels = torch.full((1, fused_prefix.shape[1]), -100, device=self.device, dtype=torch.long)
        combined_labels = torch.cat([prefix_labels, text_ids], dim=1)

        lm_out = self.backbone(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            return_dict=True,
        )
        loss_lm = lm_out.loss if lm_out.loss is not None else torch.zeros((), device=self.device, dtype=self.dtype)

        total_loss = (
            float(loss_weights.get("lm", 1.0)) * loss_lm
            + float(loss_weights.get("relevance", 1.0)) * loss_rel
            + float(loss_weights.get("association", 0.5)) * loss_assoc
            + float(loss_weights.get("answerability", 1.0)) * loss_ans
        )

        return {
            "loss": total_loss,
            "loss_lm": loss_lm.detach(),
            "loss_rel": loss_rel.detach(),
            "loss_assoc": loss_assoc.detach(),
            "loss_ans": loss_ans.detach(),
        }

    @torch.no_grad()
    def predict(self, images: List[Image.Image], question: str, max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Run CEFM-enhanced inference with supporting-image selection and abstention."""
        self.eval()
        max_tokens = int(max_new_tokens or self.cfg["model"].get("max_new_tokens", 128))

        # Score all pairwise image associations for interpretability
        all_pairs = [(i, j) for i in range(len(images)) for j in range(i + 1, len(images))]

        reset_peak_memory(self.device)
        with measure_runtime(self.device) as timer:
            image_token_seqs, query_embed = self._encode_images_and_query(images, question)
            cefm_out = self.cefm(
                image_token_seqs=image_token_seqs,
                query_embed=query_embed,
                assoc_pairs=all_pairs if all_pairs else None,
            )

            rel_probs = cefm_out["relevance_gates"].detach().cpu().tolist()
            supporting_indices = [i for i, p in enumerate(rel_probs) if p >= 0.5]
            ans_prob = float(torch.sigmoid(cefm_out["answerable_logit"]).item())
            abstained = ans_prob < self.abstention_threshold

            pred_associations = []
            if all_pairs and cefm_out["association_logits"].numel() > 0:
                assoc_probs = torch.sigmoid(cefm_out["association_logits"]).detach().cpu().tolist()
                for (a, b), prob in zip(all_pairs, assoc_probs):
                    pred_associations.append({"image_a": a, "image_b": b, "match_prob": round(float(prob), 4)})

            if abstained:
                answer_text = self.abstention_message
            else:
                prompt = f"Question: {question}\nAnswer:"
                text_inputs = self.processor(text=[prompt], images=None, padding=True, return_tensors="pt")
                text_ids = text_inputs["input_ids"].to(self.device)
                text_mask = text_inputs["attention_mask"].to(self.device)
                text_embeds = self.backbone.get_input_embeddings()(text_ids).to(dtype=self.dtype)

                fused_prefix = cefm_out["fused_embeds"]
                combined_embeds = torch.cat([fused_prefix, text_embeds], dim=1)
                prefix_mask = torch.ones((1, fused_prefix.shape[1]), device=self.device, dtype=text_mask.dtype)
                combined_mask = torch.cat([prefix_mask, text_mask], dim=1)

                generated_ids = self.backbone.generate(
                    inputs_embeds=combined_embeds,
                    attention_mask=combined_mask,
                    max_new_tokens=max_tokens,
                )
                answer_text = self.processor.batch_decode(
                    generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0].strip()

        peak_mb = get_peak_memory_mb(self.device)
        return {
            "answer": answer_text,
            "supporting_indices": supporting_indices,
            "relevance_scores": [round(float(p), 4) for p in rel_probs],
            "answerable_prob": round(ans_prob, 4),
            "abstained": abstained,
            "object_associations": pred_associations,
            "latency_sec": timer["elapsed_sec"],
            "peak_memory_mb": peak_mb,
        }
