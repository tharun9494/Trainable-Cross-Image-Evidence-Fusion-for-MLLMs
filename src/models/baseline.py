"""Pretrained MLLM baseline wrapper (with optional LoRA fine-tuning support)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from src.models.mock_backbone import MockProcessor, MockVLMBackbone
from src.utils.reproducibility import get_peak_memory_mb, measure_runtime, reset_peak_memory


def load_qwen25_vl_backbone(cfg: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> Tuple[nn.Module, Any]:
    """Load Qwen2.5-VL (or mock backbone) and its AutoProcessor using official HF APIs."""
    model_cfg = cfg["model"]
    if model_cfg.get("use_mock_backbone", False):
        backbone = MockVLMBackbone(hidden_size=int(model_cfg.get("mock_hidden_size", 256))).to(
            device=device, dtype=dtype
        )
        processor = MockProcessor()
        return backbone, processor

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    backbone_id = model_cfg["backbone_name_or_path"]
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": model_cfg.get("attn_implementation", "sdpa"),
    }

    if model_cfg.get("use_qlora_4bit", False):
        if device.type != "cuda":
            raise RuntimeError("QLoRA 4-bit quantization via bitsandbytes requires a CUDA GPU.")
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(backbone_id, **load_kwargs)
    if not model_cfg.get("use_qlora_4bit", False):
        backbone = backbone.to(device)

    processor = AutoProcessor.from_pretrained(
        backbone_id,
        min_pixels=int(model_cfg.get("min_pixels", 256 * 28 * 28)),
        max_pixels=int(model_cfg.get("max_pixels", 640 * 28 * 28)),
    )
    return backbone, processor


def apply_optional_lora(backbone: nn.Module, model_cfg: Dict[str, Any]) -> nn.Module:
    """Attach PEFT LoRA adapters if enabled in config."""
    if not model_cfg.get("use_lora", False):
        return backbone

    from peft import LoraConfig, TaskType, get_peft_model

    if model_cfg.get("use_qlora_4bit", False):
        from peft import prepare_model_for_kbit_training

        backbone = prepare_model_for_kbit_training(backbone)

    is_mock = model_cfg.get("use_mock_backbone", False) or getattr(
        getattr(backbone, "config", None), "model_type", ""
    ) == "mock_qwen2_5_vl"
    target_modules = (
        ["linear1", "linear2"]
        if is_mock
        else list(model_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(model_cfg.get("lora_r", 16)),
        lora_alpha=int(model_cfg.get("lora_alpha", 32)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
        target_modules=target_modules,
    )
    return get_peft_model(backbone, lora_cfg)


def prepare_multimodal_inputs(
    processor: Any,
    images: List[Image.Image],
    prompt_text: str,
    device: torch.device,
    use_mock: bool = False,
) -> Dict[str, Any]:
    """Build processor inputs following Qwen2.5-VL's official multi-image chat format."""
    content: List[Dict[str, Any]] = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if use_mock:
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    else:
        from qwen_vl_utils import process_vision_info

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}


class BaselineMLLM(nn.Module):
    """Pretrained MLLM baseline (with optional LoRA) for multi-image QA."""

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

    @torch.no_grad()
    def predict(self, images: List[Image.Image], question: str, max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Run baseline multi-image generation and record latency + peak memory."""
        self.eval()
        max_tokens = int(max_new_tokens or self.cfg["model"].get("max_new_tokens", 128))
        inputs = prepare_multimodal_inputs(
            self.processor, images=images, prompt_text=question, device=self.device, use_mock=self.use_mock
        )
        reset_peak_memory(self.device)
        with measure_runtime(self.device) as timer:
            generated_ids = self.backbone.generate(**inputs, max_new_tokens=max_tokens)
        peak_mb = get_peak_memory_mb(self.device)

        in_len = inputs["input_ids"].shape[1]
        trimmed = [out[in_len:] for out in generated_ids]
        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        return {
            "answer": decoded,
            "supporting_indices": list(range(len(images))),
            "relevance_scores": [1.0 / max(len(images), 1)] * len(images),
            "answerable_prob": 1.0,
            "abstained": False,
            "object_associations": [],
            "latency_sec": timer["elapsed_sec"],
            "peak_memory_mb": peak_mb,
        }
