#!/bin/bash
set -eu
cd /root/autodl-tmp/rlcoder_exp
parent="$1"
engine="$2"
[[ "$(tr '\0' ' ' < /proc/"$parent"/cmdline)" == *"air_decode_queue.py dev"* ]]
[[ "$(cat /proc/"$engine"/comm)" == VLLM* ]]
test -s results/air_compact/cceval_pilot_inputs.jsonl.gz
test -s results/air_compact/repoapi_pilot_inputs.jsonl.gz
before=$(grep -c '^generated predictions' results/air_generate_dev.log)
while [ -d "/proc/$parent" ] && [ "$(grep -c '^generated predictions' results/air_generate_dev.log)" -le "$before" ]; do sleep 1; done
if [ -d "/proc/$parent" ]; then kill -TERM "$parent"; fi
for step in $(seq 1 20); do
    if [ ! -d "/proc/$engine" ]; then break; fi
    sleep 1
done
if [ -d "/proc/$engine" ] && [[ "$(cat /proc/"$engine"/comm)" == VLLM* ]]; then kill -TERM "$engine"; sleep 4; fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 AIR_GPU_FRACTION=.72 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
PY=/root/air-protocol/venv/bin/python
"$PY" -u air_compact.py pilot --paired-air >results/air_compact_pilot.log 2>&1 || echo "pilot exited with $?"
"$PY" -u air_decode_queue.py dev >results/air_generate_dev_resumed.log 2>&1
