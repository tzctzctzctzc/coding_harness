"""Run BF16 greedy vLLM line completion, deduplicating identical prompts across harness arms."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from vllm import LLM,SamplingParams

ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("split");ap.add_argument("--arms",default="air,evidence,gate,local,joint,boundary");a=ap.parse_args()
    out=ROOT/"results/air_predictions";out.mkdir(exist_ok=True)
    dest=out/f"{a.tag}_{a.split}.jsonl"
    cached={}
    for p in out.glob(a.tag+"_*.jsonl"):
        for l in p.read_text().splitlines():
            z=json.loads(l);cached[z["sha256"]]=z["text"]
    done={(y["id"],y["arm"]) for y in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    by_hash=defaultdict(list)
    for p in sorted((ROOT/"results/air_rank_official").glob(f"{a.tag}_{a.split}_*.jsonl.gz")):
        with gzip.open(p,"rt") as f:
            for row in map(json.loads,f):
                for key,text in row["arms"].items():
                    if key not in a.arms.split(",") or (row["id"],key) in done:continue
                    h=hashlib.sha256(text.encode()).hexdigest()
                    by_hash[h].append((row["id"],row["repo"],key,text,row["meta"]["tokens"][key]))
    if not by_hash:return
    llm=None
    with dest.open("a") as file:
        todo=sorted(by_hash,key=lambda h:(h not in cached,by_hash[h][0][-1]))
        for k in range(0,len(todo),128):
            hashes=todo[k:k+128]
            new=[h for h in hashes if h not in cached]
            if new:
                if llm is None:
                    llm=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),gpu_memory_utilization=float(os.environ.get("AIR_GPU_FRACTION",".82")),
                            dtype="bfloat16",max_model_len=10000,max_num_seqs=64,enforce_eager=True)
                results=llm.generate([by_hash[h][0][3] for h in new],SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
                for h,r in zip(new,results):cached[h]=r.outputs[0].text
            for h in hashes:
                for tid,repo,arm,_,n in by_hash[h]:
                    file.write(json.dumps(dict(id=tid,repo=repo,arm=arm,sha256=h,input_tokens=n,text=cached[h]))+"\n")
            file.flush()
            print("completed unique prompts",k+len(hashes),"/",len(todo),flush=True)
if __name__=="__main__":main()
