"""Trainable Cross-Image Evidence Fusion Module (CEFM)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class CrossImageEvidenceFusionModule(nn.Module):
    """Question-conditioned cross-image selection, object matching, fusion, and abstention.

    Operates on per-image token sequences extracted from the frozen MLLM backbone's
    public `hidden_states[-1]` output, avoiding fragile internal layer hooks.
    """

    def __init__(
        self,
        hidden_size: int,
        num_fusion_tokens: int = 32,
        num_cross_layers: int = 2,
        num_heads: int = 8,
        max_images: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_fusion_tokens = num_fusion_tokens
        self.max_images = max_images

        # Ensure num_heads divides hidden_size cleanly
        valid_heads = num_heads
        while hidden_size % valid_heads != 0 and valid_heads > 1:
            valid_heads -= 1
        self.num_heads = valid_heads

        # 1. Image relevance selection head: scores [h_img; e_q; h_img * e_q]
        self.relevance_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        # 2. Learnable image-index embeddings + cross-image Transformer encoder
        self.image_index_emb = nn.Embedding(max_images, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=self.num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.cross_image_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_cross_layers)

        # 3. Object/attribute association head over pairs of cross-image pooled tokens
        self.association_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        # 4. Question-conditioned Perceiver/Q-Former evidence fusion resampler
        self.fusion_queries = nn.Parameter(torch.randn(1, num_fusion_tokens, hidden_size) * 0.02)
        self.query_cond_proj = nn.Linear(hidden_size, hidden_size)
        self.fusion_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion_norm1 = nn.LayerNorm(hidden_size)
        self.fusion_ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.fusion_norm2 = nn.LayerNorm(hidden_size)

        # 5. Answerability / abstention head
        self.answerability_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        image_token_seqs: List[torch.Tensor],
        query_embed: torch.Tensor,
        assoc_pairs: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for a single multi-image example.

        Args:
            image_token_seqs: List of N tensors, each [L_i, D].
            query_embed: Tensor of shape [D] representing the text question.
            assoc_pairs: Optional list of (img_a, img_b) pairs for association scoring.
        """
        num_images = len(image_token_seqs)
        if num_images == 0:
            raise ValueError("CEFM requires at least one image token sequence.")

        device = query_embed.device
        dtype = query_embed.dtype

        # Pool each image and compute relevance logits + soft gates
        pooled_imgs = torch.stack([seq.mean(dim=0) for seq in image_token_seqs], dim=0)  # [N, D]
        q_exp = query_embed.unsqueeze(0).expand(num_images, -1)  # [N, D]
        rel_in = torch.cat([pooled_imgs, q_exp, pooled_imgs * q_exp], dim=-1)  # [N, 3D]
        relevance_logits = self.relevance_head(rel_in).squeeze(-1)  # [N]
        relevance_gates = torch.sigmoid(relevance_logits)  # [N]

        # Weight each image's token sequence by its relevance gate and add image-index embedding
        gated_seqs: List[torch.Tensor] = []
        img_slices: List[Tuple[int, int]] = []
        cursor = 0
        for idx, seq in enumerate(image_token_seqs):
            idx_clamped = min(idx, self.max_images - 1)
            idx_vec = self.image_index_emb(torch.tensor(idx_clamped, device=device)).to(dtype=dtype)
            gated = seq * relevance_gates[idx] + idx_vec.unsqueeze(0)
            gated_seqs.append(gated)
            img_slices.append((cursor, cursor + seq.shape[0]))
            cursor += seq.shape[0]

        concat_tokens = torch.cat(gated_seqs, dim=0).unsqueeze(0)  # [1, sum(L_i), D]
        cross_tokens = self.cross_image_encoder(concat_tokens)  # [1, sum(L_i), D]

        # Compute pooled per-image representations after cross-image interaction
        post_pooled = torch.stack(
            [cross_tokens[0, s:e].mean(dim=0) for (s, e) in img_slices], dim=0
        )  # [N, D]

        # Optional pairwise object/attribute association logits
        if assoc_pairs:
            pair_feats = []
            for a, b in assoc_pairs:
                fa, fb = post_pooled[a], post_pooled[b]
                pair_feats.append(torch.cat([fa, fb, torch.abs(fa - fb)], dim=-1))
            association_logits = self.association_head(torch.stack(pair_feats, dim=0)).squeeze(-1)
        else:
            association_logits = torch.empty(0, device=device, dtype=dtype)

        # Question-conditioned evidence fusion into M prefix tokens
        q_bias = self.query_cond_proj(query_embed).view(1, 1, self.hidden_size)
        queries = self.fusion_queries.to(device=device, dtype=dtype) + q_bias
        attn_out, _ = self.fusion_cross_attn(query=queries, key=cross_tokens, value=cross_tokens)
        fused = self.fusion_norm1(queries + attn_out)
        fused = self.fusion_norm2(fused + self.fusion_ffn(fused))  # [1, M, D]

        # Answerability / abstention prediction
        fused_summary = fused.mean(dim=1).squeeze(0)  # [D]
        ans_in = torch.cat([fused_summary, query_embed], dim=-1).unsqueeze(0)  # [1, 2D]
        answerable_logit = self.answerability_head(ans_in).squeeze()  # scalar

        return {
            "fused_embeds": fused,
            "relevance_logits": relevance_logits,
            "relevance_gates": relevance_gates,
            "association_logits": association_logits,
            "answerable_logit": answerable_logit,
        }
