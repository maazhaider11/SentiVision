"""
Dataset for multimodal sentiment analysis.
Compatible with MVSA-Single / MVSA-Multiple (Twitter image-text pairs).

Dataset format expected:
  data/
    images/   <id>.jpg
    labels.csv  columns: id, text, label   (label: 0=negative,1=neutral,2=positive)
"""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, RobertaTokenizer
from typing import Optional
import torch


class MultimodalSentimentDataset(Dataset):
    """
    Loads (image, text) pairs with sentiment labels.
    Returns tensors ready for MultimodalSentimentClassifier.
    """

    LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}

    def __init__(
        self,
        csv_path: str,
        images_dir: str,
        split: str = "train",
        max_text_length: int = 128,
        image_size: int = 224,
        val_split: float = 0.1,
        test_split: float = 0.1,
        seed: int = 42,
    ):
        self.images_dir = images_dir
        self.max_text_length = max_text_length

        df = pd.read_csv(csv_path)

        # Normalize labels
        df["label"] = df["label"].apply(
            lambda x: self.LABEL_MAP[x] if isinstance(x, str) else int(x)
        )

        # Split
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(df)
        n_test = int(n * test_split)
        n_val = int(n * val_split)

        if split == "test":
            df = df.iloc[:n_test]
        elif split == "val":
            df = df.iloc[n_test: n_test + n_val]
        else:
            df = df.iloc[n_test + n_val:]

        self.data = df.reset_index(drop=True)

        # Processors
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        row = self.data.iloc[idx]
        text = str(row["text"])
        label = int(row["label"])
        img_path = os.path.join(self.images_dir, f"{row['id']}.jpg")

        # Load image (fallback to blank on missing file)
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        # Process image with CLIP
        clip_inputs = self.clip_processor(images=image, return_tensors="pt")
        pixel_values = clip_inputs["pixel_values"].squeeze(0)  # [3, 224, 224]

        # Tokenize text with RoBERTa
        text_inputs = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "pixel_values": pixel_values,
            "label": torch.tensor(label, dtype=torch.long),
            "text": text,
        }


def build_dataloaders(
    csv_path: str,
    images_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    max_text_length: int = 128,
) -> dict:
    """Build train/val/test DataLoaders."""
    common = dict(
        csv_path=csv_path,
        images_dir=images_dir,
        max_text_length=max_text_length,
    )

    datasets = {
        split: MultimodalSentimentDataset(split=split, **common)
        for split in ["train", "val", "test"]
    }

    return {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
        for split, ds in datasets.items()
    }
