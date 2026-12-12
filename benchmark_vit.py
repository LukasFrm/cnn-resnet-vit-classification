import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
RUNS = ("vit-b16-seed42", "vit-b16-lr1e-4-seed42")
RUNTIME_FIELDS = {"device", "platform", "torch", "torchvision"}


def read_history(directory, epochs):
    with (directory / "history.csv").open(newline="") as history:
        rows = list(csv.DictReader(history))
    if [int(row["epoch"]) for row in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"{directory} has an incomplete history")
    return rows


def measure(name, output, device):
    archive = ROOT / "results/stage3" / name
    expected = json.loads((archive / "config.json").read_text())
    epochs = expected["epochs"]
    prior = read_history(archive, epochs)
    directory = output / name
    rate = expected["learning_rate"]
    print(f"Starting ViT-B/16 at learning rate {rate:g}", flush=True)

    start = datetime.now().astimezone()
    timer = time.perf_counter()
    subprocess.run(
        [
            sys.executable, "-u", str(ROOT / "train_vit.py"),
            "--run-dir", str(directory), "--epochs", str(epochs),
            "--batch-size", str(expected["batch_size"]), "--learning-rate", str(rate),
            "--weight-decay", str(expected["weight_decay"]), "--seed", str(expected["seed"]),
            "--device", device,
        ],
        cwd=ROOT, check=True,
    )
    process_seconds = time.perf_counter() - timer
    finish = datetime.now().astimezone()

    config = json.loads((directory / "config.json").read_text())
    if any(config[key] != expected[key] for key in expected.keys() - RUNTIME_FIELDS):
        raise ValueError(f"Training settings differ from the archive for {name}")
    rows = read_history(directory, epochs)
    best = max(rows, key=lambda row: float(row["val_accuracy"]))
    epoch_seconds = sum(float(row["elapsed_seconds"]) for row in rows)
    best_accuracy = float(best["val_accuracy"])
    print(f"{rate:g} finished | {epoch_seconds:.1f} epoch seconds | best validation {best_accuracy:.2%}",
          flush=True)
    return {
        "learning_rate": rate,
        "run_directory": name,
        "started_at": start.isoformat(),
        "finished_at": finish.isoformat(),
        "wall_seconds": finish.timestamp() - start.timestamp(),
        "process_seconds": process_seconds,
        "epoch_seconds": epoch_seconds,
        "previous_epoch_seconds": sum(float(row["elapsed_seconds"]) for row in prior),
        "best_validation_top1": best_accuracy,
        "best_epoch": int(best["epoch"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Time the two original ViT runs sequentially.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    runs = [measure(name, output, args.device) for name in RUNS]
    (output / "comparison.json").write_text(json.dumps(runs, indent=2) + "\n")
    print("Both ViT timing runs complete.", flush=True)


if __name__ == "__main__":
    main()
