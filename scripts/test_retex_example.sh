#!/usr/bin/env bash
set -euo pipefail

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
