#!/usr/bin/env bash
# Sample from a trained adapter.
set -euo pipefail

ADAPTER="${1:-lora_out/final}"
OUT="${2:-samples_out}"
CONFIG="${3:-configs/default.yaml}"

python -m src.sample --adapter "$ADAPTER" --out "$OUT" --config "$CONFIG"
