import argparse
import fcntl
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from data.dataset import DATASET_DIR, RANDOM_STATE, create_test_dataloader, create_train_val_dataloaders
from evaluate import NUM_CLASSES, evaluate
from models.baseline_cnn import BaselineCNN
from models.resnet50 import create_resnet50
from models.vit import create_vit
from train_vit import run_epoch, select_device


MODELS = {
    "ViT-B/16": ("vit-b16", lambda: create_vit(NUM_CLASSES, weights=None)),
    "ResNet-50": ("resnet50", lambda: create_resnet50(NUM_CLASSES, weights=None)),
    "Baseline CNN": ("cnn", lambda: BaselineCNN(NUM_CLASSES)),
}
SEEDS = (42, 43)
EPOCHS = 10
BATCH_SIZE = 16
WORKERS = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01


def save(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write(temporary)
    temporary.replace(path)


def save_json(path, value):
    save(path, lambda temporary: temporary.write_text(json.dumps(value, indent=2) + "\n"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def loader(dataset, *, shuffle=False, seed=0):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=WORKERS,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=not shuffle,
    )


def train(name, seed, directory, training, validation, device):
    _, build_model = MODELS[name]
    directory.mkdir(exist_ok=True)
    resume_path = directory / "last.pt"
    history_path = directory / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text())
        if len(history) == EPOCHS:
            return history

    torch.manual_seed(seed)
    model = build_model().to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    warmup = LinearLR(optimizer, start_factor=1 / 3, total_iters=1)
    decay = CosineAnnealingLR(optimizer, T_max=EPOCHS - 1, eta_min=LEARNING_RATE / 10)
    schedule = SequentialLR(optimizer, [warmup, decay], milestones=[1])
    criterion = nn.CrossEntropyLoss()
    history = []
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
        del state
        save_json(history_path, history)

    print(f"{name}, seed {seed} | starting epoch {len(history) + 1}/{EPOCHS}", flush=True)
    best_accuracy = max((row["validation_top1"] for row in history), default=-1)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        started = time.monotonic()
        rate = optimizer.param_groups[0]["lr"]
        # Match image order and augmentation seeds across models for each epoch.
        training_loader = loader(training, shuffle=True, seed=seed * 1000 + epoch)
        train_loss, train_top1 = run_epoch(
            model, training_loader, criterion, device,
            description=f"{name} seed {seed} epoch {epoch} train", optimizer=optimizer,
        )
        val_loss, val_top1 = run_epoch(
            model, validation, criterion, device,
            description=f"{name} seed {seed} epoch {epoch} validation",
        )
        schedule.step()
        history.append({
            "epoch": epoch,
            "learning_rate": rate,
            "train_loss": train_loss,
            "train_top1": train_top1,
            "validation_loss": val_loss,
            "validation_top1": val_top1,
            "seconds": time.monotonic() - started,
        })
        if val_top1 > best_accuracy:
            best_accuracy = val_top1
            save(directory / f"best-epoch{epoch}.pt", lambda path: torch.save(model.state_dict(), path))
        save(resume_path, lambda path: torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "history": history,
        }, path))
        save_json(history_path, history)
        best_epoch = max(history, key=lambda row: row["validation_top1"])["epoch"]
        for old_checkpoint in directory.glob("best-epoch*.pt"):
            if old_checkpoint.name != f"best-epoch{best_epoch}.pt":
                old_checkpoint.unlink()
        print(
            f"{name}, seed {seed} | epoch {epoch}/{EPOCHS} | "
            f"validation top-1 {val_top1:.2%} | {history[-1]['seconds']:.0f} seconds",
            flush=True,
        )
    return history


def run(output, device):
    train_loader, val_loader = create_train_val_dataloaders(BATCH_SIZE)
    training = train_loader.dataset
    validation = loader(val_loader.dataset)
    if len(training) != 9600 or len(validation.dataset) != 2400:
        raise ValueError("Unexpected Stanford Dogs training or validation split size")
    config = {
        "dataset": "Stanford Dogs",
        "split_seed": RANDOM_STATE,
        "training_images": len(training),
        "validation_images": len(validation.dataset),
        "split_indices_sha256": hashlib.sha256(
            json.dumps([training.indices, val_loader.dataset.indices]).encode()
        ).hexdigest(),
        "train_list_sha256": digest(DATASET_DIR / "train_list.mat"),
        "test_list_sha256": digest(DATASET_DIR / "test_list.mat"),
        "training_seeds": list(SEEDS),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate_peak": LEARNING_RATE,
        "learning_rate_initial": LEARNING_RATE / 3,
        "learning_rate_schedule": "1 warmup epoch, then cosine decay to 3e-5",
        "weight_decay": WEIGHT_DECAY,
        "pretrained_weights": None,
        "checkpoint_selection": "Highest validation top-1, ties go to earliest epoch",
        "device": str(device),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
    }
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Run settings changed. Use a new experiment directory.")
    else:
        if any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError("Use an empty output directory to start a new experiment.")
        save_json(config_path, config)

    selected = []
    for seed in SEEDS:
        for name, (slug, build_model) in MODELS.items():
            directory = output / f"{slug}-seed{seed}"
            history = train(name, seed, directory, training, validation, device)
            best = max(history, key=lambda row: row["validation_top1"])
            selected.append((name, seed, directory, build_model, best))
            if device.type == "mps":
                torch.mps.empty_cache()

    # Evaluate the official test set only after every checkpoint has been selected.
    test = loader(create_test_dataloader(BATCH_SIZE).dataset)
    if len(test.dataset) != 8580:
        raise ValueError("Unexpected official Stanford Dogs test split size")
    results = []
    for name, seed, directory, build_model, best in selected:
        checkpoint = directory / f"best-epoch{best['epoch']}.pt"
        checkpoint_hash = digest(checkpoint)
        result_path = directory / "test.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["checkpoint_sha256"] != checkpoint_hash:
                raise ValueError(f"Checkpoint changed for {name}, seed {seed}")
        else:
            model = build_model()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(device)
            result = {
                "model": name,
                "seed": seed,
                "checkpoint_epoch": best["epoch"],
                "checkpoint_sha256": checkpoint_hash,
                "validation_top1": best["validation_top1"],
                **evaluate(model, test, device),
            }
            save_json(result_path, result)
            del model
        print(f"{name}, seed {seed} | official test top-1 {result['top1_accuracy']:.2%}", flush=True)
        results.append(result)
    save_json(output / "test_results.json", {"config": config, "runs": results})


def main():
    parser = argparse.ArgumentParser(description="Compare three Stanford Dogs models from scratch.")
    parser.add_argument("--output", type=Path, required=True, help="New or existing run directory")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, select_device(args.device))


if __name__ == "__main__":
    main()
