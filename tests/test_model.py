"""
Unit tests for model forward pass and output shapes.
Run: pytest tests/
"""

import pytest
import torch
from src.model.classifier import MultimodalSentimentClassifier, SENTIMENT_LABELS


@pytest.fixture(scope="module")
def model():
    m = MultimodalSentimentClassifier(num_classes=3, freeze_encoders=True)
    m.eval()
    return m


@pytest.fixture(scope="module")
def dummy_batch():
    B = 2
    return {
        "input_ids": torch.randint(0, 50265, (B, 128)),
        "attention_mask": torch.ones(B, 128, dtype=torch.long),
        "pixel_values": torch.randn(B, 3, 224, 224),
    }


def test_forward_shape(model, dummy_batch):
    with torch.no_grad():
        logits, attn = model(
            dummy_batch["input_ids"],
            dummy_batch["attention_mask"],
            dummy_batch["pixel_values"],
        )
    assert logits.shape == (2, 3), f"Expected (2,3), got {logits.shape}"
    assert attn is None


def test_forward_with_attn(model, dummy_batch):
    with torch.no_grad():
        logits, attn = model(
            dummy_batch["input_ids"],
            dummy_batch["attention_mask"],
            dummy_batch["pixel_values"],
            return_attn=True,
        )
    assert attn is not None
    B, H, T, N = attn.shape
    assert B == 2
    assert H == 8     # num_heads
    assert T == 128   # text seq len
    assert N == 197   # CLIP ViT-B/32 patches + CLS


def test_predict_output(model, dummy_batch):
    result = model.predict(
        dummy_batch["input_ids"][:1],
        dummy_batch["attention_mask"][:1],
        dummy_batch["pixel_values"][:1],
    )
    assert result["label"] in SENTIMENT_LABELS.values()
    assert 0.0 <= result["confidence"] <= 1.0
    probs = result["probabilities"]
    total = sum(probs.values())
    assert abs(total - 1.0) < 1e-5, f"Probabilities don't sum to 1: {total}"


def test_label_count():
    assert len(SENTIMENT_LABELS) == 3
    assert set(SENTIMENT_LABELS.values()) == {"negative", "neutral", "positive"}
