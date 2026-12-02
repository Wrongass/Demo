#!/bin/bash
# живой показ: v2 на 10 обращениях (есть и ошибки модели), потом inspect view
set -e
cd "$(dirname "$0")"
./start_ollama.sh
uv run --offline inspect eval bank_eval.py@bank_support -T prompt=v2 \
    --model ollama/qwen2.5:1.5b --log-dir logs/live --max-connections 2 \
    --sample-id 2,7,13,26,28,30,36,45,46,49
uv run --offline inspect view --log-dir logs/live --port 7575
