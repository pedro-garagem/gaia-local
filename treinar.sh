#!/bin/bash
# Treino LoRA da Gaia sobre Gemma 3 12B (4-bit / QLoRA) — MacBook M4 16GB
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

MODEL="mlx-community/gemma-3-12b-it-4bit"

mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data ./dados \
  --fine-tune-type lora \
  --batch-size 1 \
  --num-layers 8 \
  --max-seq-length 1024 \
  --iters 700 \
  --learning-rate 1e-5 \
  --adapter-path ./adapters \
  --steps-per-report 20 \
  --steps-per-eval 100 \
  --save-every 200
