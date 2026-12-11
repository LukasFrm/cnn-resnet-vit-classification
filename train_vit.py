import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.optim import AdamW
from tqdm.auto import tqdm

from data.dataset import RANDOM_STATE, create_train_val_dataloaders
from evaluate import NUM_CLASSES
from models.vit import VIT_WEIGHTS, create_vit


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def run_epoch(model, loader, criterion, device, *, description, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    samples = 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=description, unit="batch", leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            samples += labels.size(0)
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()

    return loss_sum / samples, correct / samples


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained ViT-B/16.")
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    train_loader, val_loader = create_train_val_dataloaders(args.batch_size)
    args.run_dir.mkdir(parents=True)

    config = {
        "model": "ViT-B/16",
        "pretrained_weights": VIT_WEIGHTS.name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "split_seed": RANDOM_STATE,
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "device": str(device),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
    }
    (args.run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}. Loading {VIT_WEIGHTS.name} weights.", flush=True)
    model = create_vit(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_accuracy = -1.0
    fields = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "elapsed_seconds")
    with (args.run_dir / "history.csv").open("w", newline="") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fields)
        writer.writeheader()
        history_file.flush()
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, device,
                description=f"Epoch {epoch}/{args.epochs} training", optimizer=optimizer,
            )
            val_loss, val_accuracy = run_epoch(
                model, val_loader, criterion, device,
                description=f"Epoch {epoch}/{args.epochs} validation",
            )
            elapsed = time.perf_counter() - start

            if val_accuracy > best_accuracy:
                temporary_checkpoint = args.run_dir / "best.pt.tmp"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": val_accuracy,
                    "model": "ViT-B/16",
                    "num_classes": NUM_CLASSES,
                }, temporary_checkpoint)
                temporary_checkpoint.replace(args.run_dir / "best.pt")
                best_accuracy = val_accuracy

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "elapsed_seconds": elapsed,
            })
            history_file.flush()
            print(f"Epoch {epoch}/{args.epochs} | validation top-1 {val_accuracy:.2%} "
                  f"| {elapsed:.1f} seconds", flush=True)

    print(f"Best validation top-1: {best_accuracy:.2%}", flush=True)


if __name__ == "__main__":
    main()
