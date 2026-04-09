"""
Evaluation utilities: accuracy, F1, confusion matrix, per-class metrics.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from typing import Optional


LABEL_NAMES = ["negative", "neutral", "positive"]


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["label"].to(device)

            logits, _ = model(input_ids, attention_mask, pixel_values)

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
                total += labels.size(0)

            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro"),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted"),
        "loss": total_loss / total if total > 0 else 0.0,
        "report": classification_report(
            all_labels, all_preds, target_names=LABEL_NAMES, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
    }

    return metrics


def print_report(metrics: dict) -> None:
    print(f"\nAccuracy : {metrics['accuracy']:.4f}")
    print(f"F1 Macro : {metrics['f1_macro']:.4f}")
    print(f"F1 Weighted: {metrics['f1_weighted']:.4f}")
    print("\nPer-class:")
    for cls in LABEL_NAMES:
        r = metrics["report"][cls]
        print(f"  {cls:10s}  P={r['precision']:.3f}  R={r['recall']:.3f}  F1={r['f1-score']:.3f}")
    print("\nConfusion Matrix (rows=true, cols=pred):")
    cm = metrics["confusion_matrix"]
    header = "       " + "  ".join(f"{n[:4]:>5}" for n in LABEL_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {LABEL_NAMES[i][:4]:>5}  " + "  ".join(f"{v:>5}" for v in row))
