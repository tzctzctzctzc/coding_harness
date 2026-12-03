"""Run a fixed panel using matching token-ID caches; write one resumable log per method set."""
import argparse
import concurrent.futures
import gzip
import json
import os
import time
import urllib.request
from full_run import ROOT, key, pilot

def read_cache(path, cache):
    for line in path.open():
        try:
            r=json.loads(line)
        except json.JSONDecodeError:
            continue
        cache[r["key"]]=r["text"]

def run(tag, split, modes, workers, panel=None, label=None):
    d=ROOT/"results"; name=label or "_".join(modes)
    with gzip.open(panel or d/"larger_panels"/f"{tag}_{split}.jsonl.gz","rt") as stream:
        rows=list(map(json.loads,stream))
    backend=os.environ.get("RLCODER_CACHE_NAMESPACE","")
    if backend:
        if not backend.replace("_","").isalnum():raise ValueError("invalid backend namespace")
        d=d/backend;d.mkdir(exist_ok=True)
    cache={k:v[0] for k,v in pilot("7B").items()} if not backend and tag=="cceval" and split=="dev" else {}
    files=[] if backend else list((ROOT/"full"/tag).glob("*cache_*.jsonl"))
    files+=list(d.glob(f"pc_{tag}_*.jsonl"))
    for p in files:read_cache(p,cache)
    jobs={}; ids=[]
    for r in rows:
        mapping={}
        for m in modes:
            tokens=r["prompts"][m]
            k=key(tag,tokens)
            mapping[m]=k
            if k not in cache: jobs.setdefault(k,tokens)
        ids.append(mapping)
    print(tag,split,len(rows),"new",len(jobs),flush=True)
    def infer(item):
        k,tokens=item
        data=dict(prompt=tokens,n_predict=64,temperature=0,top_k=0,top_p=1.,cache_prompt=True,seed=11627,
                  stop=["\n"] if tag=="cceval" else ["<|fim_prefix|>","<|fim_suffix|>","<|fim_middle|>","<|file_sep|>","<|repo_name|>"])
        port=int(os.environ.get("RLCODER_PORT","18430"))
        req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
        for retry in range(3):
            try:
                with urllib.request.urlopen(req,timeout=240) as ans:
                    response=json.load(ans)
                return k,response["content"],response["tokens_predicted"]
            except Exception:
                if retry==2:raise
                time.sleep(2)
    start=time.monotonic()
    with (d/f"pc_{tag}_{split}_{name}.jsonl").open("a",buffering=1) as log, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        source=iter(jobs.items())
        pending={pool.submit(infer,item) for _,item in zip(range(workers),source)}
        finished=0
        while pending:
            done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                k,text,n=f.result();cache[k]=text
                log.write(json.dumps(dict(key=k,text=text,n=n))+"\n")
                finished+=1
                if finished%64==0: print(finished,round(time.monotonic()-start),flush=True)
                item=next(source,None)
                if item is not None:pending.add(pool.submit(infer,item))
    dest=d/f"panel_{tag}_{split}_{name}.jsonl"
    with dest.with_suffix(".tmp").open("w") as f:
        for r,mapping in zip(rows,ids):
            preds={m:r.get("prefixes",{}).get(m,"")+cache[k] for m,k in mapping.items()}
            if "baseline" in preds:
                preds["baseline_copy"]=r.get("copy") or preds["baseline"]
            f.write(json.dumps(dict(id=r["id"],repo=r["repo"],predictions=preds))+"\n")
    dest.with_suffix(".tmp").replace(dest)
    print("DONE",dest,len(rows),round(time.monotonic()-start),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag");p.add_argument("split");p.add_argument("modes");p.add_argument("--workers",type=int,default=6);p.add_argument("--panel");p.add_argument("--label")
    a=p.parse_args();run(a.tag,a.split,a.modes.split(","),a.workers,a.panel,a.label)

