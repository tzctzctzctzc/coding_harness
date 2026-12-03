"""Evaluate rows through a loopback llama.cpp server. No labels enter this process."""
import argparse
import concurrent.futures
import gzip
import json
from pathlib import Path
import threading
import time
import urllib.request

def main():
    p=argparse.ArgumentParser()
    p.add_argument("tag");p.add_argument("model");p.add_argument("modes");p.add_argument("--limit",type=int,default=100000)
    p.add_argument("--n",type=int,default=1);p.add_argument("--workers",type=int,default=6);p.add_argument("--port",type=int,default=18426)
    p.add_argument("--pack",default="prompts")
    a=p.parse_args()
    root=Path(__file__).resolve().parent/"results"
    with gzip.open(root/(a.tag+"_"+a.pack+".jsonl.gz"),"rt") as f:
        rows=[json.loads(l) for l in f][:a.limit]
    jobs=[];streams={}; seen={}
    modes=a.modes.split(",")
    for mode in modes:
        dest=root/f"{a.tag}_{a.model}_{mode}_n{a.n}.jsonl"
        seen[mode]={r["id"] for r in (json.loads(l) for l in dest.read_text().splitlines())} if dest.exists() else set()
        streams[mode]=dest.open("a",buffering=1)
    duplicates={}
    for i,row in enumerate(rows):
        unique={}
        for mode in modes:
            if row["id"] not in seen[mode]:
                signature=json.dumps(row["prompts"][mode],sort_keys=True) if a.n==1 else mode
                if signature in unique:
                    duplicates.setdefault((row["id"],unique[signature]),[]).append(mode)
                else:
                    unique[signature]=mode
                    jobs.append((i,row,mode))
    def predict(job):
        i,row,mode=job
        predictions=[]; nt=0
        for s in range(a.n):
            item=row["prompts"][mode]
            options=item if isinstance(item,dict) else {"prompt":item}
            data={"prompt":options["prompt"],"n_predict":64,"temperature":0 if a.n==1 else .8,
                  "top_k":0,"top_p":.95 if a.n>1 else 1.,"stop":["\n"],"cache_prompt":True,"seed":11627+i*17+s}
            if "grammar" in options:data["grammar"]=options["grammar"]
            req=urllib.request.Request(f"http://127.0.0.1:{a.port}/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=180) as ans:reply=json.load(ans)
            content=reply["content"]
            rewind=options.get("rewind","")
            if not content.startswith(rewind):raise ValueError(("rewind mismatch",repr(content),repr(rewind)))
            predictions.append(content[len(rewind):]);nt+=reply.get("tokens_predicted",0)
        return mode,{"id":row["id"],"predictions":predictions,"completion_tokens":nt}
    t=time.monotonic()
    print("jobs",len(jobs),"workers",a.workers,flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(a.workers) as executor:
            futures=[executor.submit(predict,j) for j in jobs]
            for k,future in enumerate(concurrent.futures.as_completed(futures),1):
                mode,out=future.result()
                for target in [mode]+duplicates.get((out["id"],mode),[]):
                    streams[target].write(json.dumps(out)+"\n")
                if k%50==0 or k==len(jobs):print("completed",k,"seconds",round(time.monotonic()-t,1),flush=True)
    finally:
        for f in streams.values():f.close()
if __name__=="__main__":main()

