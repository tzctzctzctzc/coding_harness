set -u
P=/root/air-protocol/venv/bin/python
D=results/air_same_cap96
U=results/air_usage_trial
while [ ! -f "$D/Qwen2.5-Coder-7B/development.json" ]; do kill -0 1748 || exit 1; sleep 10; done
if ps -o args= -p 1748 | grep -q 'air_same_cap.py Qwen2.5-Coder-7B'; then kill -TERM 1748; fi
for attempt in $(seq 1 30); do
  if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -qx 1760; then break; fi
  sleep 2
done
for m in deepseek-coder-1.3b-base starcoder2-3b; do
  ( "$P" -u air_usage_trial.py "$m" dev --limit 128 --fraction .43 >"$U/$m.dev.log" 2>&1
    "$P" -u air_same_cap.py "$m" --fraction .43 --until confirmation >"$D/$m.log" 2>&1 ) &
done
wait
for m in Qwen2.5-Coder-3B Qwen2.5-Coder-7B; do
  "$P" -u air_usage_trial.py "$m" dev --limit 128 --fraction .87 >"$U/$m.dev.log" 2>&1
  "$P" -u air_same_cap.py "$m" --fraction .88 --until confirmation >>"$D/$m.log" 2>&1
done
for m in deepseek-coder-1.3b-base starcoder2-3b Qwen2.5-Coder-3B Qwen2.5-Coder-7B; do
  "$P" -u air_same_cap.py "$m" --fraction .88 >>"$D/$m.log" 2>&1
done
