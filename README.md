# Comparing CNN, ResNet-50, and ViT-B/16

Artificial Neural Networks course project on [Stanford Dogs](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html), with 20,580 images across 120 breeds.

## Experiment stages

1. **Stage 1 — Design.** Test whether both pretrained models outperform the scratch CNN. A stratified split (seed 42) gives 9,600 training and 2,400 validation images. The official 8,580-image test set is held out. Inputs are normalized 224 × 224 RGB, with random resized crops, flips, and small rotations for training and fixed resizing and cropping for evaluation.
2. **Stage 2 — CNN and ResNet-50.** The scratch CNN (Adam, `1e-3`, 15 epochs) peaked at **12.08%** validation top-1 at epoch 15. ResNet-50 (ImageNet-1K V2, AdamW, `1e-4`, 10 epochs) peaked at **82.96%** at epoch 8. [CNN metrics](results/baseline_validation.json) · [ResNet-50 metrics](results/resnet50_validation.json) · [Training curves](results/figures/)
3. **Stage 3 — ViT-B/16 and official test.** Fine-tuning from TorchVision ImageNet-1K V1 (AdamW, decay `1e-4`, batch size 16, seed 42, 10 epochs per rate) peaked at **89.08%** with `3e-5` and **77.71%** with `1e-4`, both at epoch 3. The `3e-5` checkpoint joined the Stage 2 checkpoints for testing. [ViT histories](results/stage3/)

| Model | Test top-1 | Test top-5 | Test macro-F1 |
|---|---:|---:|---:|
| Baseline CNN | 11.33% | 33.51% | 0.0990 |
| ResNet-50 | 82.97% | 98.36% | 0.8231 |
| **ViT-B/16** | **89.73%** | **99.24%** | **0.8924** |

These scores reflect architecture, pretraining, and optimization together. ViT classified 580 more images correctly than ResNet-50. Siberian husky and Eskimo dog were the most confused pair for both pretrained models. [Confusion matrices (true breeds by row), checkpoint epochs, and SHA-256 hashes](results/stage3_test.json)

## Reproduce the experiment

Use Python 3.11 from the root of a separate checkout to preserve the archives.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Dataset

```sh
mkdir -p data/stanford-dogs/archives
(
  set -e
  cd data/stanford-dogs
  curl -fL https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar -o archives/images.tar
  curl -fL https://vision.stanford.edu/aditya86/ImageNetDogs/lists.tar -o archives/lists.tar
  shasum -a 256 -c <<'CHECKSUMS'
a443fc2f9a851aa1a7b8e4fa4af94b8459fce2c9f5a2f4dd4669cf9673a4ec58  archives/images.tar
34b47cacd9a98b5d150e084f24d29391c084c55272295ec65c85651bc35f4d6c  archives/lists.tar
CHECKSUMS
  tar -xf archives/images.tar
  tar -xf archives/lists.tar
)
python -m data.dataset
```

### Stage 2 training and validation

The best checkpoints go under `checkpoints/`.

```sh
python -u train.py
python -u train_resnet.py
python -u evaluate.py
python -u evaluate_resnet.py
```

### Stage 3 fine-tuning and test

Each ViT run directory holds its config, history, and best checkpoint.

```sh
python -u train_vit.py --run-dir checkpoints/vit-b16-seed42
python -u train_vit.py --run-dir checkpoints/vit-b16-lr1e-4-seed42 --learning-rate 1e-4

eval_dir=$(mktemp -d)
python -u evaluate_stage3.py --split test \
  --vit-checkpoint checkpoints/vit-b16-seed42/best.pt \
  --output "$eval_dir/stage3_test.json"
```

### Matched from-scratch comparison

Random weights, shared split, 10 epochs per seed (42, 43), batch size 16, AdamW (decay `0.01`). LR starts at `1e-4`, then follows cosine decay from `3e-4` toward `3e-5` after epoch 1.

```sh
python -u train_from_scratch.py --output checkpoints/from-scratch
```

Resume with the same directory, device, and software versions. Test scores for the best validation checkpoints go to `checkpoints/from-scratch/test_results.json`. [Archived scores and hashes](results/from_scratch/test_results.json) · [Epoch histories](results/from_scratch/)

### Sequential ViT timing runs

Run both rates in sequence with a fresh output directory and an idle GPU.

```sh
python -u benchmark_vit.py --output checkpoints/vit-timing
```

Each run saves its history and best checkpoint. `checkpoints/vit-timing/comparison.json` records wall time, epoch totals, and best validation accuracy. Both new runners select CUDA, MPS, or CPU automatically, with an optional `--device` override. [Archived timings and histories](results/vit_timing/)
