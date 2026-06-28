#!/bin/bash
# Chat com a Gaia: base Gemma 3 12B 4-bit + adapter LoRA treinado (sem system prompt)
cd "$(dirname "$0")"
source .venv/bin/activate
mlx_lm.chat --model mlx-community/gemma-3-12b-it-4bit --adapter-path ./adapters
