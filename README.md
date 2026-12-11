# Comparing CNN, ResNet-50, and ViT-B/16

This Artificial Neural Networks course experiment compares a CNN trained from scratch with ImageNet-pretrained ResNet-50 and ViT-B/16 on [Stanford Dogs](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html), a dataset of 20,580 images across 120 breeds. The scores reflect the full configurations, including architecture, pretraining, and optimization.

## Experiment stages

### Stage 1 — Define the comparison

The hypothesis was that both pretrained models would outperform the scratch CNN. A stratified split (seed 42) of the official training set produced 9,600 training and 2,400 validation images. The 8,580 official test images were reserved for final evaluation. All models use normalized 224 × 224 RGB inputs, with random resized crops, flips, and small rotations for training and fixed resizing and cropping for evaluation. Metrics are top-1 accuracy, top-5 accuracy, and macro-F1 across breeds.

### Stage 2 — Train the CNN and ResNet-50

The scratch CNN (Adam, `1e-3`, 15 epochs) reached **12.08%** validation top-1 at epoch 15. Fine-tuned ResNet-50 (ImageNet-1K V2, AdamW, `1e-4`, 10 epochs) reached **82.96%** at epoch 8. See the [CNN metrics](results/baseline_validation.json), [ResNet-50 metrics](results/resnet50_validation.json), and [training curves](results/figures/).

### Stage 3 — Fine-tune ViT and test all three

ViT-B/16 reached **89.08%** validation top-1 at `3e-5` and **77.71%** at `1e-4`, both at epoch 3. The `3e-5` checkpoint joined the two Stage 2 checkpoints for the official test. [ViT run archive](results/stage3/)

| Model | Test top-1 | Test top-5 | Test macro-F1 |
|---|---:|---:|---:|
| Baseline CNN | 11.33% | 33.51% | 0.0990 |
| ResNet-50 | 82.97% | 98.36% | 0.8231 |
| **ViT-B/16** | **89.73%** | **99.24%** | **0.8924** |

ViT classified 580 more test images correctly than ResNet-50. Siberian husky and Eskimo dog were the most confused pair for both pretrained models. The [test archive](results/stage3_test.json) includes all three confusion matrices (true breeds by row, predicted breeds by column), checkpoint epochs, and SHA-256 hashes.

## Reproduce the experiment

Run from the repository root with Python 3.11 in a separate project copy to preserve archived results.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and verify the official dataset.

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

Train and validate the Stage 2 models. Their best checkpoints are saved under `checkpoints/`.

```sh
python -u train.py
python -u train_resnet.py
python -u evaluate.py
python -u evaluate_resnet.py
```

Fine-tune ViT-B/16 from TorchVision ImageNet-1K V1 weights with AdamW, weight decay `1e-4`, batch size 16, seed 42, and 10 epochs per rate. Each new run directory stores its configuration, history, and best checkpoint.

```sh
python -u train_vit.py --run-dir checkpoints/vit-b16-seed42
python -u train_vit.py --run-dir checkpoints/vit-b16-lr1e-4-seed42 --learning-rate 1e-4
```

Evaluate the validation-selected checkpoints on the official test split. Adjust the ViT checkpoint path if needed.

```sh
eval_dir=$(mktemp -d)
python -u evaluate_stage3.py --split test \
  --vit-checkpoint checkpoints/vit-b16-seed42/best.pt \
  --output "$eval_dir/stage3_test.json"
```
