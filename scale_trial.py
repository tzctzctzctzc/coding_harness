"""Run a separately cached 32B matched pair after checking the model identity and token protocol."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from panel_run import run

ROOT=Path(__file__).resolve().parent
PORT=18433
def request(route,data=None):
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}/"+route,data=json.dumps(data).encode() if data is not None else None,
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=10) as response:return json.load(response)


def main():
    data=json.loads((ROOT/"results/scale_model_provenance.json").read_text())
    model=Path("/root/rlcoder-experiment-assets")/data["filename"]
    if model.stat().st_size!=data["size"] or "32B" not in model.name:raise ValueError("invalid model file")
    log=(ROOT/"results/service_scale32.log").open("wb")
    proc=subprocess.Popen([str(ROOT/"llama-build/bin/llama-server"),"-m",str(model),"-ngl","99","-c","15360","-np","6",
                           "-b","2048","-ub","512","-fa","-t","4","--port",str(PORT),"--host","127.0.0.1"],stdout=log,stderr=log)
    try:
        for attempt in range(90):
            if proc.poll() is not None:raise RuntimeError("model service exited")
            try:
                if request("health").get("status")=="ok":break
            except OSError:
                pass
            time.sleep(2)
        else:raise RuntimeError("service start timeout")
        if request("detokenize",dict(tokens=[220,198]))["content"]!=" \n":raise ValueError("broken decoder")
        expected=[151659,151661,151660]
        if request("tokenize",dict(content="<|fim_prefix|><|fim_suffix|><|fim_middle|>",parse_special=True,add_special=False))["tokens"]!=expected:
            raise ValueError("incompatible FIM tokens")
        os.environ["RLCODER_PORT"]=str(PORT)
        os.environ["RLCODER_CACHE_NAMESPACE"]="qwen32_q4km"
        for split in sys.argv[1:] or ["dev","confirm"]:
            panel = ROOT / "results/larger_panels/cceval_full_pair.jsonl.gz" if split == "full" else None
            run("cceval",split,["baseline","anchor"],6,panel=panel)
    finally:
        proc.terminate()
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()


if __name__=="__main__":
    main()

