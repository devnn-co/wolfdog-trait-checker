"""Train the classifier.

Usage (from the project root):
    python -m wolfcheck.train --epochs 10
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DEFAULT_CHECKPOINT, PROCESSED_DIR, SEED
from .data import build_dataloaders
from .model import build_model, save_checkpoint, unfreeze_backbone


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            correct += (preds == labels).sum().item()
            seen += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return total_loss / seen, correct / seen, all_preds, all_labels


def confusion_matrix(preds, labels, num_classes):
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for p, t in zip(preds, labels):
        matrix[t][p] += 1
    return matrix


def print_confusion(matrix, classes):
    width = max(len(c) for c in classes) + 2
    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(" " * width + "".join(c[:10].rjust(12) for c in classes))
    for name, row in zip(classes, matrix):
        print(name.ljust(width) + "".join(str(v).rjust(12) for v in row))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the wolf-likeness classifier")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--unfreeze-at", type=int, default=0,
                        help="Epoch at which to fine-tune the whole network. 0 = never "
                             "(default). Full fine-tuning is VERY heavy without a GPU.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads to use (default: half your cores, so the PC "
                             "stays responsive)")
    parser.add_argument("--patience", type=int, default=3,
                        help="Stop early if val accuracy hasn't improved for this many epochs")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Skip downloading ImageNet weights (for quick tests only)")
    args = parser.parse_args(argv)

    set_seed(SEED)
    device = pick_device()
    if device == "cpu":
        threads = args.threads or max(1, (os.cpu_count() or 2) // 2)
        torch.set_num_threads(threads)
        print(f"Using device: cpu ({threads} threads)")
    else:
        print(f"Using device: {device}")

    train_loader, val_loader, classes = build_dataloaders(args.data_dir, args.batch_size)
    print(f"Classes: {classes}")
    print(f"Train images: {len(train_loader.dataset)} | Val images: {len(val_loader.dataset)}")

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr)

    best_acc, best_loss = -1.0, float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        if args.unfreeze_at and epoch == args.unfreeze_at:
            print("Unfreezing backbone for fine-tuning (lower learning rate)")
            unfreeze_backbone(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr / 10)

        train_loss, train_acc, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc, preds, labels = run_epoch(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f}")

        # Better = higher accuracy, or the same accuracy with lower loss
        # (lower loss means the model is more confident on what it gets right).
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss = val_acc, val_loss
            epochs_without_improvement = 0
            save_checkpoint(model, classes, args.out,
                            metrics={"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch})
            best_matrix = confusion_matrix(preds, labels, len(classes))
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"No improvement for {args.patience} epochs, stopping early.")
                break

    print(f"\nBest val accuracy: {best_acc:.3f} (saved to {args.out})")
    print_confusion(best_matrix, classes)


if __name__ == "__main__":
    main()
