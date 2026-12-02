#!/bin/bash
# прогон v1 и v2 на отложенных 30 обращениях, промпты по нему не подбирались
set -e
cd "$(dirname "$0")"
if [ -d logs/holdout ]; then
    echo "logs/holdout уже есть: отложенный набор прогоняется один раз."
    exit 1
fi
./start_ollama.sh
for p in v1 v2; do
    uv run inspect eval bank_eval.py@bank_support -T prompt=$p -T data=holdout \
        --model ollama/qwen2.5:1.5b --log-dir logs/holdout --max-connections 2 "$@"
done
