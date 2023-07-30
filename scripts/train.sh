#!/usr/bin/env bash
# Launch LoRA training with accelerate.
set -euo pipefail

CONFIG="${1:-configs/default.yaml}"

# Make sure pythonpath includes repo root so `src.*` imports resolve.
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

accelerate launch --mixed_precision=fp16 src/train.py --config "$CONFIG"
