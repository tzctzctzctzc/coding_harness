#!/usr/bin/env bash
set -u
py=/root/air-protocol/venv/bin/python
fixed=results/air_same_cap96
callee=results/air_callee_evidence
usage=results/air_usage_trial
initial=$1
while kill -0 "$initial" 2>/dev/null; do sleep 5; done

run_job() {
    local result=$1 log=$2
    shift 2
    if [ -s "$result" ]; then return 0; fi
    for attempt in 1 2; do
        printf 'starting %s attempt %s\n' "$result" "$attempt"
        "$py" -u "$@" >>"$log" 2>&1
        if [ -s "$result" ]; then return 0; fi
        sleep 5
    done
    printf 'failed %s\n' "$result"
    return 1
}

for model in deepseek-coder-1.3b-base Qwen2.5-Coder-3B; do
    run_job "$callee/$model/dev_repoapi_256.json" "$callee/$model/trial256.log" \
        air_callee_evidence.py trial "$model" dev --limit 256 --fraction .83
done
model=Qwen2.5-Coder-3B
run_job "$fixed/$model/confirmation.json" "$fixed/$model.log" air_same_cap.py "$model" --until confirmation --fraction .88
for model in deepseek-coder-1.3b-base Qwen2.5-Coder-7B starcoder2-3b Qwen2.5-Coder-3B; do
    if [[ "$model" == deepseek* || "$model" == Qwen2.5-Coder-3B ]]; then
        run_job "$fixed/$model/full.json" "$fixed/$model.log" air_joint_controls.py "$model" --pilot 128
    fi
    run_job "$fixed/$model/full.json" "$fixed/$model.log" air_same_cap.py "$model" --fraction .88
done
run_job "$usage/Qwen2.5-Coder-7B/dev_128_cceval.json" "$usage/Qwen2.5-Coder-7B.dev.log" \
    air_usage_trial.py Qwen2.5-Coder-7B dev --limit 128 --fraction .86
