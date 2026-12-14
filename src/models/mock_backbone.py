"""Lightweight mock backbone for CPU/macOS unit tests without multi-GB weights."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class MockOutput:
    loss: Optional[torch.Tensor]
    logits: torch.Tensor
    hidden_states: Optional[TupleLike] = None


TupleLike = Any


class MockProcessor:
    """Minimal processor mimicking Qwen2.5-VL AutoProcessor for local smoke tests."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1

    def apply_chat_template(
        self, messages: List[Dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True
    ) -> str:
        parts = []
        for msg in messages:
            for item in msg.get("content", []):
                if item.get("type") == "text":
                    parts.append(item["text"])
                elif item.get("type") == "image":
                    parts.append("<image>")
        return " ".join(parts)

    def _tokenize(self, text: str, max_len: int = 32) -> List[int]:
        tokens = [((ord(ch) + i * 7) % (self.vocab_size - 4)) + 4 for i, ch in enumerate(text[:max_len])]
        return tokens if tokens else [4]

    def __call__(
        self,
        text: List[str],
        images: Optional[List[Image.Image]] = None,
        videos: Optional[Any] = None,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        ids_list = [self._tokenize(t) for t in text]
        max_len = max(len(x) for x in ids_list)
        padded = [x + [self.pad_token_id] * (max_len - len(x)) for x in ids_list]
        attn = [[1] * len(x) + [0] * (max_len - len(x)) for x in ids_list]
        out: Dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
        if images:
            # Encode each PIL image into a deterministic 3x32x32 tensor
            pix = []
            for img in images:
                arr = np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0
                pix.append(torch.from_numpy(arr).permute(2, 0, 1))
            out["pixel_values"] = torch.stack(pix, dim=0)
        return out

    def batch_decode(
        self, sequences: Any, skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False
    ) -> List[str]:
        return ["Mock model response based on visual evidence." for _ in range(len(sequences))]


class MockConfig:
    """Minimal Hugging Face PretrainedConfig-compatible object for PEFT/LoRA."""

    def __init__(self, hidden_size: int = 256, vocab_size: int = 512) -> None:
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.model_type = "mock_qwen2_5_vl"
        self.tie_word_embeddings = False
        self.use_cache = False

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class MockVLMBackbone(nn.Module):
    """Tiny causal LM + image encoder matching public HF forward/generate signatures."""

    def __init__(self, hidden_size: int = 256, vocab_size: int = 512) -> None:
        super().__init__()
        self.config = MockConfig(hidden_size=hidden_size, vocab_size=vocab_size)
        self.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.img_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(3 * 2 * 2, hidden_size),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=hidden_size * 2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> MockOutput:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)

        if pixel_values is not None and pixel_values.ndim == 4:
            img_feats = self.img_proj(pixel_values).unsqueeze(1)  # [N_img, 1, D]
            if img_feats.shape[0] == inputs_embeds.shape[0]:
                inputs_embeds = torch.cat([img_feats, inputs_embeds], dim=1)
            else:
                pooled = img_feats.mean(dim=0, keepdim=True).expand(inputs_embeds.shape[0], -1, -1)
                inputs_embeds = torch.cat([pooled, inputs_embeds], dim=1)

        hidden = self.transformer(inputs_embeds)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            # Align labels with the tail of logits when prefix tokens were prepended
            seq_len = labels.shape[1]
            aligned_logits = logits[:, -seq_len:, :].contiguous()
            shift_logits = aligned_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        hidden_states = (hidden,) if output_hidden_states else None
        return MockOutput(loss=loss, logits=logits, hidden_states=hidden_states)

    def prepare_inputs_for_generation(self, input_ids: Optional[torch.Tensor] = None, **kwargs: Any) -> Dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int = 16,
        **kwargs: Any,
    ) -> torch.Tensor:
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        gen = torch.full((batch_size, max_new_tokens), 5, dtype=torch.long, device=device)
        if input_ids is not None:
            return torch.cat([input_ids, gen], dim=1)
        return gen
