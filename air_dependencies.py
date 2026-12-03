"""Batch the upstream Qwen3 dependency prompts locally and replay its exact answer parser."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
UP=ROOT/"air_source/AIRCoder/src"
sys.path.insert(0,str(UP))
from vllm import LLM, SamplingParams
import llm_dep_ext as dep

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data");ap.add_argument("dest")
    ap.add_argument("--model",default="/dev/shm/air-models/Qwen3-8B")
    ap.add_argument("--batch",type=int,default=96)
    a=ap.parse_args()
    data=[json.loads(s) for s in Path(a.data).read_text().splitlines()]
    dest=Path(a.dest)
    prior={r["id"] for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    pending=[r for r in data if r["metadata"]["task_id"] not in prior]
    if not pending:return
    dep.const.MODEL_DICT["Qwen3-8B"]=a.model
    original=dep.VClient()
    dep.VClient=lambda:original
    dep.utils.tqdm=lambda items:items
    # Keep GPU headroom for the separate UniXcoder retrieval process.
    llm=LLM(model=a.model,dtype="bfloat16",max_model_len=4300,gpu_memory_utilization=float(os.environ.get("AIR_DEP_FRACTION",".69")),
            max_num_seqs=int(os.environ.get("AIR_DEP_SEQS","64")),enforce_eager=True)
    params=SamplingParams(temperature=0,max_tokens=100)
    for start in range(0,len(pending),a.batch):
        batch=pending[start:start+a.batch]
        prompts=[]
        def capture(**req):
            assert req["max_tokens"]==100 and req["temperature"]==0
            prompts.append(req["prompt"])
            return SimpleNamespace(choices=[SimpleNamespace(text="")])
        original.client=SimpleNamespace(completions=SimpleNamespace(create=capture))
        dep.utils.load_data=lambda _:batch
        dep.utils.save_jsonl=lambda *_:None
        dep.run("capture.jsonl","python")
        outs=[r.outputs[0].text for r in llm.generate(prompts,params,use_tqdm=False)]
        # Feed the generated strings through the authors' splitting/tag handling.
        it=iter(outs)
        original.client.completions.create=lambda **kw:SimpleNamespace(choices=[SimpleNamespace(text=next(it))])
        dep.run("replay.jsonl","python")
        with dest.open("a") as f:
            for row,raw in zip(batch,outs):
                f.write(json.dumps(dict(id=row["metadata"]["task_id"],pred_df=row["metadata"]["pred_df"],raw=raw))+"\n")
        print("dependencies",start+len(batch),"/",len(pending),flush=True)
if __name__=="__main__":main()
