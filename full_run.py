"""Run both official benchmarks from atomic prompt shards on one local model server."""
import argparse
import array
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request
ROOT=Path(__file__).resolve().parent

def key(tag,ids):
    return tag+"-"+hashlib.sha256(array.array("I",ids).tobytes()).hexdigest()

def pilot(model):
    cache={}
    old=ROOT/"results"
    if not (old/"hold_prompts.jsonl.gz").exists():return cache
    with gzip.open(old/"hold_prompts.jsonl.gz","rt") as f:prompts={r["id"]:r["prompts"] for r in map(json.loads,f)}
    for mode in ("left_newline","left_newline_uses"):
        path=old/f"hold_{model}_{mode}_n1.jsonl"
        if not path.exists():continue
        for r in map(json.loads,path.open()):
            cache[key("cceval",prompts[r["id"]][mode])]=(r["predictions"][0],r.get("completion_tokens",0))
    return cache

def score_shard(tag,i,port,workers,cache,model):
    d=ROOT/"full"/tag; final=d/f"{model}_pred_{i:03}.jsonl"; tmp=d/f"{model}_cache_{i:03}.jsonl"
    if final.exists():return
    with gzip.open(d/f"prompts_{i:03}.jsonl.gz","rt") as f:rows=list(map(json.loads,f))
    if tmp.exists():
        for obj in map(json.loads,tmp.open()):cache[obj["key"]]=(obj["text"],obj["n"])
    jobs={};mappings=[]
    for row in rows:
        modes={}
        for mode,ids in row["prompts"].items():
            sig=key(tag,ids)
            modes[mode]=sig
            if sig not in cache:jobs.setdefault(sig,ids)
        mappings.append(modes)
    def complete(pair):
        sig,ids=pair
        payload={"prompt":ids,"n_predict":64,"temperature":0,"top_k":0,"top_p":1.,"cache_prompt":True,"seed":11627,
                 "stop":["\n"] if tag=="cceval" else ["<|fim_prefix|>","<|fim_suffix|>","<|fim_middle|>","<|file_sep|>","<|repo_name|>"]}
        req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",json.dumps(payload).encode(),{"Content-Type":"application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=240) as ans:r=json.load(ans)
                return sig,r["content"],r.get("tokens_predicted",0)
            except Exception:
                if attempt==2:raise
                time.sleep(2+attempt)
    t=time.monotonic()
    with tmp.open("a",buffering=1) as log,concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(complete,p) for p in jobs.items()]):
            sig,txt,n=fut.result();cache[sig]=(txt,n);log.write(json.dumps(dict(key=sig,text=txt,n=n))+"\n")
    out=final.with_suffix(".tmp")
    with out.open("w") as f:
        for row,modes in zip(rows,mappings):
            preds={m:cache[s][0] for m,s in modes.items()}
            preds["anchor_copy"]=row["copy"] or preds["anchor"]
            preds["baseline_copy"]=row["copy"] or preds["baseline"]
            f.write(json.dumps({"id":row["id"],"repo":row["repo"],"predictions":preds,"copied":bool(row["copy"]),"anchor_found":row["anchor_found"]})+"\n")
    out.replace(final)
    print("done",tag,i,"items",len(rows),"unique new generations",len(jobs),"seconds",round(time.monotonic()-t,1),flush=True)

def main(model,port,workers,fresh=False):
    cache={} if fresh else pilot(model)
    print("seeded predictions",len(cache),flush=True)
    sizes={"cceval":42,"repoapi":25}; pending={tag:set(range(n)) for tag,n in sizes.items()}
    while any(pending.values()):
        progress=False
        for tag,ids in pending.items():
            d=ROOT/"full"/tag
            ready=next((i for i in sorted(ids) if (d/f"prompts_{i:03}.jsonl.gz").exists()),None)
            if ready is None:continue
            score_shard(tag,ready,port,workers,cache,model);ids.remove(ready);progress=True
        if not progress:time.sleep(3)
    print("COMPLETE",model,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",default="7B");p.add_argument("--port",type=int,default=18429);p.add_argument("--workers",type=int,default=12)
    p.add_argument("--fresh",action="store_true")
    a=p.parse_args();main(a.model,a.port,a.workers,a.fresh)

