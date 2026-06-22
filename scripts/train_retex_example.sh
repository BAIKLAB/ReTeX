#!/usr/bin/env bash
set -euo pipefail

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
