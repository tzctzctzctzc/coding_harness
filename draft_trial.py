"""Measure speculative decoding on short and multiline completions; restore active clients on every exit."""
import concurrent.futures
import gzip
import json
import os
import random
import signal
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

def predict(port,task):
    tag,tokens=task
    stop=["\n"] if tag=="cceval" else ["<|fim_prefix|>","<|fim_suffix|>","<|fim_middle|>","<|file_sep|>","<|repo_name|>"]
    data=dict(prompt=tokens,cache_prompt=False,temperature=0,top_k=0,top_p=1,seed=11627,n_predict=64,stop=stop)
    req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=150) as response:out=json.load(response)
    return out["content"],out["tokens_predicted"]
def active_clients():
    owned=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/"cmdline").read_bytes().split(b"\0")
            if b"panel_run.py" in args and (p/"cwd").resolve()==Path.cwd():owned.append(int(p.name))
        except (PermissionError,FileNotFoundError,ProcessLookupError):pass
    return owned
def main():
    rng=random.Random(5432);tasks=[]
    for tag,count in (("cceval",12),("repoapi",24)):
        with gzip.open(f"results/larger_panels/{tag}_dev.jsonl.gz","rt") as f:rows=list(map(json.loads,f))
        tasks.extend((tag,r["prompts"]["anchor"]) for r in rng.sample(rows,count))
    rng.shuffle(tasks);reports=[];ref=None
    clients=active_clients()
    try:
        for pid in clients:os.kill(pid,signal.SIGSTOP)
        time.sleep(10)
        for port in (18430,18432):predict(port,tasks[0])
        for port in (18430,18432):
            t=time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(lambda x:predict(port,x),tasks))
            duration=time.monotonic()-t
            if ref is None:ref=rows
            result=dict(port=port,n=len(rows),seconds=duration,items_per_min=60*len(rows)/duration,
                        generated_tokens_per_s=sum(x[1] for x in rows)/duration,
                        exact=sum(x[0]==y[0] for x,y in zip(ref,rows)))
            reports.append(result);print(result,flush=True)
        Path("results/draft_controlled.json").write_text(json.dumps(reports,indent=2))
    finally:
        for pid in clients:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
if __name__=="__main__":main()

