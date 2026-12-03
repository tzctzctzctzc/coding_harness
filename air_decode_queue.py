"""Stream completed retrieval shards through a single vLLM instance for both benchmarks."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from vllm import LLM, SamplingParams
from air_chunks import CACHE,ROOT,dataset

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=["dev","confirm","full"])
    ap.add_argument("--arms",default="air,evidence,gate,local,joint,boundary")
    ap.add_argument("--tags",default="repoapi,cceval")
    a=ap.parse_args();tags=a.tags.split(",");arms=a.arms.split(",")
    selection=ROOT/f"results/air_{a.split}_selection.json"
    if selection.exists():
        from air_study import run
        return run(a.split,json.loads(selection.read_text()))
    out=ROOT/"results/air_predictions";out.mkdir(exist_ok=True);rank=ROOT/"results/air_rank_official"
    stages=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    streams={};pending=set();seen=set();files=set();pred={}
    for p in (ROOT/"results/air_compact").glob("*_predictions.jsonl"):
        for r in map(json.loads,p.read_text().splitlines()):pred[r["sha256"]]=r["text"]
    for tag in tags:
        eligible={r["metadata"]["task_id"] for r in dataset(tag) if (CACHE/(r["metadata"]["repository"]+".pkl.gz")).exists()}
        if a.split!="full":eligible&=set(stages[tag][a.split])
        pending.update((tag,i,k) for i in eligible for k in arms)
        dest=out/f"{tag}_{a.split}.jsonl"
        for p in sorted(out.glob(tag+"_*.jsonl")):
            for l in p.read_text().splitlines():
                z=json.loads(l);pred[z["sha256"]]=z["text"]
                if p==dest:seen.add((tag,z["id"],z["arm"]))
        streams[tag]=dest.open("a")
    llm=None;params=SamplingParams(temperature=0,max_tokens=48)
    start=time.monotonic()
    while pending-seen:
        by_hash=defaultdict(list);texts={}
        for tag in tags:
            for p in sorted(rank.glob(f"{tag}_{a.split}_*.jsonl.gz")):
                if p in files:continue
                with gzip.open(p,"rt") as f:
                    for row in map(json.loads,f):
                        for k,t in row["arms"].items():
                            key=(tag,row["id"],k)
                            if key not in pending or key in seen:continue
                            h=hashlib.sha256(t.encode()).hexdigest()
                            texts[h]=t;by_hash[h].append((key,row["repo"],row["meta"]["tokens"][k]))
                files.add(p)
        if not texts:time.sleep(6);continue
        hashes=sorted(texts,key=lambda h:(h not in pred,by_hash[h][0][-1]))
        for i in range(0,len(hashes),128):
            batch=hashes[i:i+128];new=[h for h in batch if h not in pred]
            if new:
                if llm is None:
                    llm=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,
                        gpu_memory_utilization=float(os.environ.get("AIR_GPU_FRACTION",".74")),max_num_seqs=64,enforce_eager=True)
                generated=llm.generate([texts[h] for h in new],params,use_tqdm=False)
                for h,v in zip(new,generated):pred[h]=v.outputs[0].text
            for h in batch:
                for key,repo,n in by_hash[h]:
                    tag,tid,arm=key
                    if key in seen:raise RuntimeError(("duplicate task",key))
                    streams[tag].write(json.dumps(dict(id=tid,repo=repo,arm=arm,sha256=h,input_tokens=n,text=pred[h]))+"\n")
                    seen.add(key)
            for f in streams.values():f.flush()
            print("generated predictions",len(seen&pending),"/",len(pending),"seconds",round(time.monotonic()-start),flush=True)
    for f in streams.values():f.close()
if __name__=="__main__":main()
