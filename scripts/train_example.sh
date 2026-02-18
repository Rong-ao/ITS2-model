#!/usr/bin/env bash
set -euo pipefail

python -m its2_model.train \
  --data data/its2_example.csv \
  --output artifacts \
  --max-len 256 \
  --batch-size 16 \
  --epochs 5 \
  --lr 1e-3
