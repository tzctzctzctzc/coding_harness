"""Repeat a fixed sample with fresh greedy decoding and no saved prediction or prompt cache."""
import concurrent.futures
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def run():
    d=ROOT/"results"
    with gzip.open(d/"larger_panels/cceval_confirm.jsonl.gz","rt") as f:rows=list(map(json.loads,f))
    rows=sorted(rows,key=lambda r:hashlib.sha256(("repeat-7b-44027-"+r["id"]).encode()).digest())[:64]
    names=("baseline","anchor")
    def infer(job):
        row,name=job
        data=dict(prompt=row["prompts"][name],n_predict=64,temperature=0,top_k=0,top_p=1.,cache_prompt=False,seed=11627,stop=["\n"])
        req=urllib.request.Request("http://127.0.0.1:18430/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=180) as resp:return row["id"],name,json.load(resp)["content"]
    by_id={r["id"]:{} for r in rows}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for tid,name,prediction in pool.map(infer,[(r,n) for r in rows for n in names]):
            by_id[tid][name]=prediction
    dest=d/"fresh_cceval_confirm64_7b.jsonl"
    with dest.with_suffix(".tmp").open("w") as f:
        for r in rows:f.write(json.dumps(dict(id=r["id"],repo=r["repo"],predictions=by_id[r["id"]]))+"\n")
    dest.with_suffix(".tmp").replace(dest)
    print("fresh paired generations",len(rows)*2,flush=True)


if __name__=="__main__":
    run()

