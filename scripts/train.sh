#!/usr/bin/env bash
# Launch LoRA training with accelerate.
set -euo pipefail

CONFIG="${1:-configs/default.yaml}"

accelerate launch --mixed_precision=fp16 src/train.py --config "$CONFIG"
