"""
Quickstart: run inference on a single text+image example.

Usage:
    python examples/inference.py
    python examples/inference.py --text "Amazing sunset!" --image path/to/img.jpg
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import torch
from PIL import Image
from transformers import CLIPProcessor, RobertaTokenizer

from src.model.classifier import MultimodalSentimentClassifier


def load_model(checkpoint: str, device: torch.device) -> MultimodalSentimentClassifier:
    model = MultimodalSentimentClassifier()
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        print("No checkpoint found — using untrained weights (demo only).")
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="Just got my new camera and the photos are stunning!")
    parser.add_argument("--image", default=None, help="Path to image file (optional)")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Prepare inputs
    if args.image and os.path.exists(args.image):
        image = Image.open(args.image).convert("RGB")
        modality = "multimodal"
    else:
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        modality = "text-only"

    text_inputs = tokenizer(
        args.text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    clip_inputs = clip_processor(images=image, return_tensors="pt")

    with torch.inference_mode():
        logits, attn = model(
            text_inputs["input_ids"].to(device),
            text_inputs["attention_mask"].to(device),
            clip_inputs["pixel_values"].to(device),
            return_attn=True,
        )
        probs = torch.softmax(logits, dim=-1)[0]
        pred = probs.argmax().item()

    labels = ["negative", "neutral", "positive"]
    icons  = ["😞", "😐", "😊"]

    print("\n" + "=" * 45)
    print(f"  Text     : {args.text}")
    print(f"  Modality : {modality}")
    print("─" * 45)
    for i, (lbl, icon) in enumerate(zip(labels, icons)):
        bar = "█" * int(probs[i].item() * 30)
        marker = " ◀ PREDICTED" if i == pred else ""
        print(f"  {icon} {lbl:9s} {probs[i]:.3f}  {bar}{marker}")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    main()
