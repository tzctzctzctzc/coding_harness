#!/bin/bash
set -eu
cd /root/autodl-tmp/rlcoder_exp
ENV=/root/air-protocol/venv
WD=/dev/shm/air-wheels
export TMPDIR=/dev/shm/air-install
mkdir -p "$TMPDIR"
while [ "$(find "$WD" -maxdepth 1 -name '*.whl' -type f | wc -l)" -lt 174 ]; do sleep 8; done
"$ENV/bin/python" -m pip install --no-index --no-cache-dir --no-deps "$WD"/*.whl
"$ENV/bin/python" -c 'import torch,transformers,vllm; print("versions",torch.__version__,transformers.__version__,vllm.__version__); print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())'
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
"$ENV/bin/python" -u air_dependencies.py air_development_blind.jsonl results/air_df_dev.jsonl >results/air_df_dev.log 2>&1
