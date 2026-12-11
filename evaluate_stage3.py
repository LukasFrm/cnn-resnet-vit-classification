import argparse
import hashlib
import json
from pathlib import Path

import torch

from data.dataset import create_test_dataloader, create_train_val_dataloaders
from evaluate import NUM_CLASSES, evaluate
from models.baseline_cnn import BaselineCNN
from models.resnet50 import create_resnet50
from models.vit import create_vit
from train_vit import select_device


def main():
    parser = argparse.ArgumentParser(description="Evaluate selected Stanford Dogs checkpoints.")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, default=Path("checkpoints/baseline_best.pt"))
    parser.add_argument("--resnet-checkpoint", type=Path, default=Path("checkpoints/resnet50_best.pt"))
    parser.add_argument("--vit-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    models = (
        ("Baseline CNN", args.baseline_checkpoint, lambda: BaselineCNN(NUM_CLASSES)),
        ("ResNet-50", args.resnet_checkpoint, lambda: create_resnet50(NUM_CLASSES, weights=None)),
        ("ViT-B/16", args.vit_checkpoint, lambda: create_vit(NUM_CLASSES, weights=None)),
    )
    for _, path, _ in models:
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")

    device = select_device(args.device)
    if args.split == "test":
        loader = create_test_dataloader(args.batch_size)
        dataset = loader.dataset
        indices = range(len(dataset))
    else:
        _, loader = create_train_val_dataloaders(args.batch_size)
        dataset, indices = loader.dataset.dataset, loader.dataset.indices

    class_names = {
        dataset.labels[index]: Path(dataset.file_list[index]).parts[0]
        for index in indices
    }
    results = {
        "dataset": "Stanford Dogs",
        "split": args.split,
        "device": str(device),
        "classes": [class_names[index] for index in range(NUM_CLASSES)],
        "models": [],
    }
    for name, path, build_model in models:
        model = build_model()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        epoch = checkpoint["epoch"]
        del checkpoint
        model.to(device)

        metrics = evaluate(model, loader, device, include_confusion=True)
        del model
        with path.open("rb") as source:
            checkpoint_digest = hashlib.file_digest(source, "sha256").hexdigest()
        results["models"].append({
            "model": name,
            "checkpoint": str(path),
            "checkpoint_sha256": checkpoint_digest,
            "checkpoint_epoch": epoch,
            **metrics,
        })
        print(f"{name} | top-1 {metrics['top1_accuracy']:.2%} | "
              f"top-5 {metrics['top5_accuracy']:.2%} | macro-F1 {metrics['macro_f1']:.4f}",
              flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(results, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
