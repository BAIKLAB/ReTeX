# ReTeX

ReTeX is a task-vector recovery module for composing task-specific CLIP image encoders from a weight-averaged backbone. This repository contains a single entry point, `ReTeX.py`, for both training and evaluation.

## Setup

```bash
git clone <your-repo-url> ReTeX
cd ReTeX
pip install -r requirements.txt
```

Or create a conda environment:

```bash
conda env create -f environment.yml
conda activate retex
```

The code expects finetuned checkpoints in this layout:

```text
<checkpoint-dir>/
  ViT-B-32/
    CarsVal/nonlinear_finetuned.pt
    DTDVal/nonlinear_finetuned.pt
    ...
```

Datasets are read from `--data-location`. No checkpoint or dataset path is hardcoded; pass both paths explicitly.

## Train

```bash
python ReTeX.py \
  --mode train \
  --checkpoint-dir /path/to/checkpoints/original \
  --output-dir outputs \
  --model ViT-B-32 \
  --num-task 8 \
  --rank 256 \
  --embed-dim 8 \
  --lr 0.1 \
  --epochs 1000
```

The ReTeX checkpoint is saved under `outputs/checkpoints/` unless `--retex-checkpoint` is provided.

## Test

```bash
python ReTeX.py \
  --mode test \
  --checkpoint-dir /path/to/checkpoints/original \
  --data-location /path/to/datasets \
  --retex-checkpoint outputs/checkpoints/retex_lr0.1_rank256_epochs1000_embed8_ViT-B-32_nt8.pth \
  --output-dir outputs \
  --model ViT-B-32 \
  --num-task 8 \
  --rank 256 \
  --embed-dim 8 \
  --batch-size 32 \
  --n-samples 32 \
  --svd-ratio 0.1
```

Evaluation builds an SVD memory bank from the weight-averaged encoder. To cache it:

```bash
python ReTeX.py ... --memory-bank outputs/memory_banks/vitb32_nt8_svd0.1.pt
```

## Notes

- `--num-task` supports `8`, `14`, `20`, `30`, and `50` dataset presets.
- `--rank` defaults to `256`.
- `--embed-dim` defaults to `--num-task`, so the 8-task preset uses `8`.
- `--layer-idx -1` uses the final image feature for SVD task routing. Non-negative values use the input to that transformer block.
- `--max-eval-batches` limits evaluation batches for quick smoke tests.
- Classification heads are cached under `--head-dir` when provided, otherwise under `--output-dir/heads`.
