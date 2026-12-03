"""Prioritize only the cases on which the prespecified direct-reuse policy can change the baseline."""
import concurrent.futures
import gzip
import json
import os
import time
import urllib.request
from full_run import ROOT,key

def predict(tag,ids):
    p={"prompt":ids,"n_predict":64,"temperature":0,"top_k":0,"top_p":1.,"cache_prompt":True,"seed":11627,
       "stop":["\n"] if tag=="cceval" else ["<|fim_prefix|>","<|fim_suffix|>","<|fim_middle|>","<|file_sep|>","<|repo_name|>"]}
    req=urllib.request.Request("http://127.0.0.1:18430/completion",json.dumps(p).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=240) as f:r=json.load(f)
    return r["content"],r.get("tokens_predicted",0)

def main(tag):
    d=ROOT/"full"/tag;count={"repoapi":25,"cceval":42}[tag];dest=d/"priority_baselines.jsonl"
    outputs={r["id"]:r for r in map(json.loads,dest.open())} if dest.exists() else {}
    with dest.open("a",buffering=1) as out,concurrent.futures.ThreadPoolExecutor(4) as ex:
        for i in reversed(range(count)):
            with gzip.open(d/f"prompts_{i:03}.jsonl.gz","rt") as f:
                rows=[r for r in map(json.loads,f) if r["copy"] and r["id"] not in outputs]
            if not rows:continue
            cp=d/f"7B_cache_{i:03}.jsonl"; cache={}
            if cp.exists():
                with cp.open() as f:
                    for line in f:
                        try:r=json.loads(line)
                        except json.JSONDecodeError:continue
                        cache[r["key"]]=(r["text"],r["n"])
            extra={};futures={}
            for row in rows:
                ids=row["prompts"]["baseline"];s=key(tag,ids)
                if s not in cache and s not in futures:futures[s]=ex.submit(predict,tag,ids)
            for s,future in futures.items():extra[s]=future.result()
            cache.update(extra)
            for row in rows:
                s=key(tag,row["prompts"]["baseline"]);r={"id":row["id"],"repo":row["repo"],"baseline":cache[s][0],"copy":row["copy"]}
                out.write(json.dumps(r)+"\n");outputs[r["id"]]=r
            # Atomically prefill future shards. A production cache in use is never modified.
            p=d/f"priority_cache_{i:03}.jsonl"
            if extra and not cp.exists():
                p.write_text("".join(json.dumps({"key":s,"text":t,"n":n})+"\n" for s,(t,n) in extra.items()))
                try:os.link(p,cp)
                except FileExistsError:pass
            print(tag,"triggered baseline predictions",len(outputs),flush=True)
    print("COMPLETE",tag,len(outputs),flush=True)
if __name__=="__main__":
    for benchmark in ("repoapi","cceval"):main(benchmark)

