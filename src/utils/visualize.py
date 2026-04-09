"""
Visualization utilities:
- Cross-modal attention heatmap overlaid on image patches
- Token importance bar chart for text
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import torch
from typing import Optional


def plot_cross_attention(
    image: Image.Image,
    attn_weights: torch.Tensor,
    tokens: list[str],
    cls_token_idx: int = 0,
    head: int = 0,
    save_path: Optional[str] = None,
):
    """
    Visualize how the [CLS] text token attends to image patches.

    Args:
        image: Original PIL image.
        attn_weights: [B, num_heads, T_text, N_patches] from cross-modal attention.
        tokens: List of text tokens.
        cls_token_idx: Which text token to visualize (0 = CLS).
        head: Which attention head to visualize.
        save_path: If given, saves figure to this path.
    """
    # attn: [num_heads, T, N_patches] → take one head, one token
    attn = attn_weights[0, head, cls_token_idx, :]  # [N_patches]
    attn = attn.detach().cpu().float().numpy()

    # CLIP ViT-B/32 uses 7×7 patches for 224×224 = 49 patches + 1 CLS = 50
    # Drop the image CLS token (first one)
    attn = attn[1:] if len(attn) == 50 else attn
    grid_size = int(len(attn) ** 0.5)
    attn_map = attn.reshape(grid_size, grid_size)

    # Upsample to image size
    attn_resized = np.array(
        Image.fromarray(attn_map).resize(image.size, Image.BILINEAR)
    )
    attn_norm = (attn_resized - attn_resized.min()) / (attn_resized.max() - attn_resized.min() + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(attn_norm, alpha=0.5, cmap="jet")
    axes[1].set_title(f"Cross-Attention (head {head}, token '{tokens[cls_token_idx]}')")
    axes[1].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_token_importance(
    tokens: list[str],
    attn_weights: torch.Tensor,
    head: int = 0,
    top_k: int = 15,
    save_path: Optional[str] = None,
):
    """
    Bar chart of text token importance derived from cross-attention to image.
    Each token's importance = mean attention weight it received from image patches.
    """
    # attn_weights: [B, num_heads, T_text, N_patches]
    # Average over patches to get per-token importance
    token_importance = attn_weights[0, head].mean(dim=-1).detach().cpu().float().numpy()

    # Limit to top_k tokens (excluding special tokens at boundaries)
    k = min(top_k, len(tokens))
    top_idx = np.argsort(token_importance)[-k:][::-1]
    top_tokens = [tokens[i] for i in top_idx]
    top_vals = token_importance[top_idx]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.RdYlGn(top_vals / top_vals.max())
    ax.barh(range(k), top_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(k))
    ax.set_yticklabels(top_tokens[::-1])
    ax.set_xlabel("Attention Score")
    ax.set_title("Text Token Importance (Cross-Modal Attention)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
