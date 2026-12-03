#!/usr/bin/env bash
set -u
while kill -0 "$1" 2>/dev/null; do sleep 8; done
py=/root/air-protocol/venv/bin/python
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for model in deepseek-coder-1.3b-base starcoder2-3b Qwen2.5-Coder-3B; do
    dir="results/air_cross_matched_backbones/$model"
    for attempt in 1 2; do
        if test -s "$dir/full.json"; then break; fi
        "$py" -u air_cross_matched_backbones.py "$model" --phase full --fraction .88 >>"$dir/full.log" 2>&1
    done
    if ! test -s "$dir/full.json"; then echo "$model full control requires inspection"; fi
done
