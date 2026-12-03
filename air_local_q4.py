"""Repeat the three native-format development arms on an 8 GB GPU, using their original token IDs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
import urllib.request

from air_score import score

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"
MODEL=ROOT/".staging/Qwen2.5-Coder-7B.Q4_K_M.gguf"
EXPECTED="06464f568e707c24e1decee3827a0fae01071734f054892a1f3ec071099f1794"
SERVER=ROOT/".staging/llama-win-b5046/llama-server.exe"
ARMS=("native_air","native_joint","source_native")
BASE="http://127.0.0.1:18464"

def ask(path,data=None,timeout=180):
    payload=json.dumps(data).encode() if data is not None else None
    req=urllib.request.Request(BASE+path,data=payload,headers={"Content-Type":"application/json"})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req,timeout=timeout) as response:return json.load(response)

def check_model():
    digest=hashlib.sha256()
    with MODEL.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):digest.update(chunk)
    if digest.hexdigest()!=EXPECTED:raise ValueError("GGUF digest differs from fixed 7B base release")

def gpu():
    result=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.used","--format=csv,noheader,nounits"],text=True)
    name,capacity,used=result.splitlines()[0].rsplit(",",2)
    return name.strip(),int(capacity),int(used)

def save_metrics(ids,answers,elapsed,peak,hardware):
    references={r["metadata"]["task_id"]:r["groundtruth"] for r in map(json.loads,(ROOT/"assets/test.jsonl").read_text(encoding="utf8").splitlines()) if r["metadata"]["task_id"] in ids}
    pairs=[i for i in ids if all((i,a) in answers for a in ARMS)]
    metrics={a:{i:score(references[i],answers[i,a]["text"]) for i in pairs} for a in ARMS}
    comparisons={}
    for b in ARMS[:-1]:
        old=metrics[b];new=metrics["source_native"]
        comparisons[b]={"wins":sum(new[i]>old[i] for i in pairs),"losses":sum(new[i]<old[i] for i in pairs)}
    report=dict(benchmark="CrossCodeEval Python development",requested=len(ids),complete=len(pairs),correct={a:sum(v.values()) for a,v in metrics.items()},
                primary="source_native",paired_vs=comparisons,gpu=hardware[0],gpu_total_mib=hardware[1],sampled_device_peak_mib=peak,
                measured_session_seconds=round(elapsed,1),model_sha256=EXPECTED,quantization="Q4_K_M",engine="llama.cpp b5046",max_output_tokens=48)
    (RESULTS/"air_local_q4_scores.json").write_text(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("--first",type=int,default=128);opts=p.parse_args()
    planned=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]["dev"][:opts.first]
    with gzip.open(RESULTS/"air_native_cceval_dev.jsonl.gz","rt",encoding="utf8") as f:records={r["id"]:r for r in map(json.loads,f) if r["id"] in planned}
    ids=[i for i in planned if i in records];out=RESULTS/"air_local_q4_predictions.jsonl"
    old=[json.loads(l) for l in out.read_text(encoding="utf8").splitlines()] if out.exists() else []
    answers={(r["id"],r["arm"]):r for r in old};cached={r["prompt_sha256"]:r for r in old}
    check_model();hardware=gpu();start=time.monotonic();peak=hardware[2]
    args=[str(SERVER),"-m",str(MODEL),"-ngl","99","-c","8192","-np","1","-b","512","-ub","256","-fa","--threads","4","--host","127.0.0.1","--port","18464","--no-warmup"]
    with (RESULTS/"air_local_q4_server.log").open("a",encoding="utf8") as logs,out.open("a",encoding="utf8",buffering=1) as f:
        process=subprocess.Popen(args,stdout=logs,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for _ in range(90):
                if process.poll() is not None:raise RuntimeError("local inference server exited during load")
                try:
                    if ask("/health",timeout=1).get("status")=="ok":break
                except OSError:pass
                time.sleep(1)
            else:raise TimeoutError("local model did not load")
            # Confirm this GGUF uses the explicit empty-suffix IDs in the transferred prompts.
            end=ask("/tokenize",{"content":"<|fim_suffix|><|fim_middle|>","add_special":False,"parse_special":True})["tokens"]
            for pos,tid in enumerate(ids):
                row=records[tid]
                for arm in ARMS:
                    seq=row["arms"][arm]
                    if not (len(seq)==row["n"]<=8000 and seq[-2:]==end):raise ValueError(("invalid prompt",tid,arm,end))
                    key=hashlib.sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()
                    if (tid,arm) in answers:
                        if answers[tid,arm]["prompt_sha256"]!=key:raise ValueError("input changed")
                        continue
                    if key in cached:
                        previous=cached[key]
                        result={k:previous[k] for k in ("text","output_tokens")}
                    else:
                        response=ask("/completion",{"prompt":seq,"n_predict":48,"temperature":0,"seed":27,"cache_prompt":True})
                        result=dict(text=response["content"],output_tokens=response["tokens_predicted"])
                        if result["output_tokens"]>48 or response.get("truncated",False):raise ValueError(("generation budget",tid))
                    saved=dict(id=tid,repo=row["repo"],arm=arm,prompt_sha256=key,input_tokens=len(seq),**result)
                    f.write(json.dumps(saved)+"\n");answers[tid,arm]=saved;cached[key]=saved
                if pos%8==0 or pos+1==len(ids):
                    peak=max(peak,gpu()[2]);save_metrics(ids,answers,time.monotonic()-start,peak,hardware)
                    print("local paired cases",pos+1,"/",len(ids),"device MiB",peak,flush=True)
        finally:
            process.terminate()
            try:process.wait(timeout=12)
            except subprocess.TimeoutExpired:process.kill();process.wait()
if __name__=="__main__":main()
