"""
Training loop with MLflow experiment tracking, LR scheduling, and early stopping.
"""

import os
import time
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from typing import Optional
from loguru import logger

from src.model.classifier import MultimodalSentimentClassifier
from src.training.evaluate import evaluate


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train(
    model: MultimodalSentimentClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    checkpoint_dir: str = "checkpoints",
) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 1e-2),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    early_stop = EarlyStopping(patience=cfg.get("patience", 5))

    mlflow.set_experiment(cfg.get("experiment_name", "multimodal-sentiment"))

    with mlflow.start_run(run_name=cfg.get("run_name", "baseline")):
        mlflow.log_params({k: v for k, v in cfg.items() if not isinstance(v, dict)})

        best_val_f1 = 0.0

        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            t0 = time.time()

            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["label"].to(device)

                optimizer.zero_grad()
                logits, _ = model(input_ids, attention_mask, pixel_values)
                loss = criterion(logits, labels)
                loss.backward()

                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

            scheduler.step()

            train_loss = total_loss / total
            train_acc = correct / total
            elapsed = time.time() - t0

            # Validation
            val_metrics = evaluate(model, val_loader, device, criterion)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["accuracy"],
                    "val_f1": val_metrics["f1_macro"],
                    "lr": scheduler.get_last_lr()[0],
                },
                step=epoch,
            )

            logger.info(
                f"Epoch {epoch:03d} | loss {train_loss:.4f} | acc {train_acc:.4f} | "
                f"val_loss {val_metrics['loss']:.4f} | val_f1 {val_metrics['f1_macro']:.4f} | "
                f"{elapsed:.1f}s"
            )

            # Save best checkpoint
            if val_metrics["f1_macro"] > best_val_f1:
                best_val_f1 = val_metrics["f1_macro"]
                ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
                torch.save(model.state_dict(), ckpt_path)
                mlflow.pytorch.log_model(model, "model")
                logger.info(f"  Saved best model (val_f1={best_val_f1:.4f})")

            if early_stop(val_metrics["loss"]):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        mlflow.log_metric("best_val_f1", best_val_f1)
        logger.info(f"Training complete. Best val F1: {best_val_f1:.4f}")
