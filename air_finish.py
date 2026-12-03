"""Finish CPU-only checks when the remote generation stages have committed their outputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from air_chunks import ROOT

results = ROOT / "results"

def wait_for(path, generation_pid):
    while not path.is_file():
        if not Path(f"/proc/{generation_pid}").exists():
            raise RuntimeError(f"Generation stopped before {path.name} was written")
        time.sleep(12)

def run(*args, publisher=False):
    env = dict(os.environ)
    if publisher:
        env["PYTHONPATH"] = "/root/air-protocol/benchmark:" + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    print("start", time.ctime(), *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True, cwd=ROOT, env=env)
    print("end", time.ctime(), *args, flush=True)

def finish(pid):
    for stage in ("confirm", "full"):
        wait_for(results / f"air_repoapi_{stage}_scores.json", pid)
        export = results / f"air_replay_{stage}.jsonl.gz"
        if not export.exists():
            run("air_study.py", stage, f"results/air_{stage}_selection.json", "--export-prompts", str(export))
        if not (results / f"air_benchmark_em_{stage}.json").exists():
            run("air_benchmark_score.py", stage, "--jobs", "4", publisher=True)
    wait_for(results / "air_missing_fallback_predictions.jsonl", pid)
    run("air_results.py")
    run("air_diagnose.py")
    # nvidia-smi records system-level metadata without starting CUDA inference.
    run("air_run_manifest.py")
    run("air_bundle.py", "build", "results/air_evidence.zip")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("generation_pid", type=int)
    finish(p.parse_args().generation_pid)
