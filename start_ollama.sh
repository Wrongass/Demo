#!/bin/bash
# запускает сервер Ollama, если он еще не запущен, и прогревает обе модели
if ! curl -s localhost:11434 > /dev/null; then
    echo "Запускаю ollama serve"
    nohup ollama serve > /tmp/ollama.log 2>&1 &
    for i in $(seq 1 30); do
        curl -s localhost:11434 > /dev/null && break
        sleep 1
    done
fi
curl -s localhost:11434 > /dev/null || { echo "Ollama не запустилась, смотри /tmp/ollama.log"; exit 1; }
for m in qwen2.5:1.5b qwen2.5:7b; do
    echo "Прогреваю $m"
    curl -s localhost:11434/api/generate -d "{\"model\": \"$m\", \"keep_alive\": \"2h\"}" > /dev/null
done
ollama ps
echo "Ollama готова"
