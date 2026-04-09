"""
Multimodal Sentiment Classifier
Architecture: RoBERTa (text) + CLIP ViT (image) with Cross-Modal Attention Fusion
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, RobertaModel
from typing import Tuple, Optional


SENTIMENT_LABELS = {0: "negative", 1: "neutral", 2: "positive"}


class CrossModalAttention(nn.Module):
    """
    Cross-attention where text token features attend to image patch features.
    Enables the model to ground text semantics in visual context.
    """

    def __init__(self, query_dim: int, kv_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert query_dim % num_heads == 0, "query_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(kv_dim, query_dim)
        self.v_proj = nn.Linear(kv_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,   # [B, T, D_q]
        keys: torch.Tensor,       # [B, N, D_kv]
        values: torch.Tensor,     # [B, N, D_kv]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = queries.shape
        N = keys.size(1)

        Q = self.q_proj(queries).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(keys).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(values).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        out = (attn_weights @ V).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out), attn_weights  # return weights for visualization


class MultimodalSentimentClassifier(nn.Module):
    """
    Fuses text and image modalities via cross-modal attention for sentiment classification.

    Pipeline:
      1. Encode text with RoBERTa → token sequences [B, T, 768]
      2. Encode image with CLIP ViT → patch features [B, 197, 768] + global embedding [B, 512]
      3. Cross-modal attention: text tokens attend to image patches
      4. Residual + LayerNorm
      5. Concatenate attended CLS, raw text CLS, CLIP global → [B, 2048]
      6. MLP classifier → logits [B, 3]
    """

    TEXT_DIM = 768   # RoBERTa hidden size
    IMAGE_DIM = 512  # CLIP visual projection size
    PATCH_DIM = 768  # CLIP ViT hidden size (before projection)

    def __init__(
        self,
        num_classes: int = 3,
        num_heads: int = 8,
        dropout: float = 0.2,
        freeze_encoders: bool = False,
    ):
        super().__init__()

        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

        if freeze_encoders:
            for p in self.roberta.parameters():
                p.requires_grad = False
            for p in self.clip.vision_model.parameters():
                p.requires_grad = False

        # Project CLIP patch dim → RoBERTa dim for cross-attention
        self.image_patch_proj = nn.Linear(self.PATCH_DIM, self.TEXT_DIM)

        # Cross-modal attention
        self.cross_attn = CrossModalAttention(
            query_dim=self.TEXT_DIM,
            kv_dim=self.TEXT_DIM,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Post-attention norm + feed-forward
        self.norm = nn.LayerNorm(self.TEXT_DIM)
        self.ff = nn.Sequential(
            nn.Linear(self.TEXT_DIM, self.TEXT_DIM * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.TEXT_DIM * 2, self.TEXT_DIM),
        )

        # Fusion dim: cross-attended CLS + raw text CLS + CLIP global = 768+768+512 = 2048
        fusion_dim = self.TEXT_DIM * 2 + self.IMAGE_DIM

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,          # [B, T]
        attention_mask: torch.Tensor,     # [B, T]
        pixel_values: torch.Tensor,       # [B, 3, 224, 224]
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        # --- Text branch ---
        text_out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        text_seq = text_out.last_hidden_state   # [B, T, 768]
        text_cls = text_seq[:, 0, :]            # [B, 768]

        # --- Vision branch ---
        vision_out = self.clip.vision_model(pixel_values=pixel_values)
        image_patches = vision_out.last_hidden_state                           # [B, 197, 768]
        image_global = self.clip.visual_projection(vision_out.pooler_output)  # [B, 512]

        # Project patches for cross-attention
        image_patches_proj = self.image_patch_proj(image_patches)  # [B, 197, 768]

        # --- Cross-modal attention ---
        attended, attn_weights = self.cross_attn(text_seq, image_patches_proj, image_patches_proj)
        fused_seq = self.norm(text_seq + self.dropout(attended))   # residual + norm
        fused_seq = fused_seq + self.dropout(self.ff(fused_seq))   # feed-forward residual
        fused_cls = fused_seq[:, 0, :]  # [B, 768]

        # --- Fusion & classify ---
        combined = torch.cat([fused_cls, text_cls, image_global], dim=-1)  # [B, 2048]
        logits = self.classifier(combined)

        return (logits, attn_weights) if return_attn else (logits, None)

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> dict:
        self.eval()
        with torch.no_grad():
            logits, _ = self(input_ids, attention_mask, pixel_values)
            probs = torch.softmax(logits, dim=-1)
            pred = probs.argmax(dim=-1)
        return {
            "label": SENTIMENT_LABELS[pred.item()],
            "confidence": probs.max().item(),
            "probabilities": {
                "negative": probs[0, 0].item(),
                "neutral":  probs[0, 1].item(),
                "positive": probs[0, 2].item(),
            },
        }
