#!/bin/bash
# маленький пример бенчмарк-харнесса: lm-evaluation-harness на CPU, по 50 примеров из двух задач
set -e
cd "$(dirname "$0")"
uv run lm-eval run --model hf \
    --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=float32 \
    --tasks arc_easy,belebele_rus_Cyrl \
    --limit 50 --device cpu --batch_size 4 \
    --output_path results --log_samples
