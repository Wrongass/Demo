#!/bin/bash
# полный прогон v1 и v2 на всех 50 обращениях
set -e
cd "$(dirname "$0")"
if [ -d logs/full ]; then
    echo "logs/full уже есть: все разметки привязаны к этим ответам, новый прогон их заменит."
    echo "Чтобы перескорить те же ответы текущим судьей: uv run python rescore.py"
    exit 1
fi
./start_ollama.sh
for p in v1 v2; do
    uv run inspect eval bank_eval.py@bank_support -T prompt=$p \
        --model ollama/qwen2.5:1.5b --log-dir logs/full --max-connections 2 "$@"
done
