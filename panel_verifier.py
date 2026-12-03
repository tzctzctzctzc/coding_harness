"""Use a small open model to compare alternative argument lists under visible local scope."""
import argparse
import json
import math
import re
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from full_prepare import paths
from prepare import ASSETS,RESULTS,load_jsonl
from member_gate import member

def run(split,wide=False):
    tag="cceval"
    rows=load_jsonl(RESULTS/f"panel_cceval_{split}_baseline_signatures_uses.jsonl")
    if wide:
        banks={x["id"]:x["predictions"] for x in load_jsonl(RESULTS/f"panel_cceval_{split}_anchor_budget_only.jsonl")}
        for r in rows:r["predictions"].update(banks[r["id"]])
    inputs={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
    path=ASSETS/"Qwen2.5-Coder-1.5B";tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16).eval().cuda()
    prefix,suffix,middle=[tok.convert_tokens_to_ids("<|fim_"+s+"|>") for s in ("prefix","suffix","middle")]
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    def compare(left,options):
        prompt=[prefix]+enc(left)[-1240:]+[suffix]+enc("\n")+[middle]
        toks=[enc(x)[:63]+enc("\n") for x in options]
        width=max(map(len,toks));batch=[prompt+s+[tok.pad_token_id]*(width-len(s)) for s in toks]
        ids=torch.tensor(batch,device="cuda")
        hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[:,len(prompt)-1:-1]
        logits=model.lm_head(hidden).float().log_softmax(-1)
        res=[]
        for j,(text,s) in enumerate(zip(options,toks)):
            scores=logits[j,:len(s)].gather(1,torch.tensor(s,device="cuda").view(-1,1)).flatten().tolist()
            leading=member(text);offset=min(len(enc(leading)),len(s)-1)
            tail=scores[offset:]
            res.append((sum(scores)/len(scores)**.75,sum(tail)/len(tail)**.75))
        return res
    output=[];n=0;start=time.monotonic()
    with torch.inference_mode():
        for r in rows:
            p=r["predictions"];chosen=p["signatures_uses"];head=member(chosen)
            modes=["signatures_uses","baseline"]+(["anchor","budget_only"] if wide else [])
            options=list(dict.fromkeys(p[m] for m in modes if member(p[m])==head))
            best=chosen
            if head and len(options)>1:
                scores=compare(inputs[r["id"]],options);ix=max(range(len(options)),key=lambda i:scores[i][1])
                if scores[ix][1]-scores[0][1]>=.25:best=options[ix]
                n+=1
            p["scope_verifier"]=best;output.append(r)
    dest=RESULTS/f"panel_cceval_{split}_verifier_{int(wide)}.jsonl"
    with dest.open("w") as f:
        for r in output:f.write(json.dumps(r)+"\n")
    print("verified differing arguments for",n,"of",len(rows),"seconds",round(time.monotonic()-start),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--wide",action="store_true");a=p.parse_args();run(a.split,a.wide)

