"""Compare candidate API names and arguments under evidence-present and local-scope contexts."""
import argparse
import gzip
import json
import re
import time
from collections import Counter
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from prepare import ASSETS,RESULTS,load_jsonl
from full_prepare import paths
from member_gate import member

def run(split):
    tag="cceval";d=RESULTS;prefix=f"panel_cceval_{split}_"
    rows=load_jsonl(d/(prefix+"baseline_signatures_uses.jsonl"))
    aux={r["id"]:r["predictions"] for r in load_jsonl(d/(prefix+"anchor_budget_only.jsonl"))}
    with gzip.open(d/"larger_panels"/f"{tag}_{split}.jsonl.gz","rt") as f:packed={r["id"]:r["prompts"] for r in map(json.loads,f)}
    visible={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
    path=ASSETS/"Qwen2.5-Coder-1.5B";tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16).eval().cuda()
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    def features(text):
        obj=tok(text,add_special_tokens=False,return_offsets_mapping=True);name=re.match(r"\s*[A-Za-z_]\w*",text)
        ids=obj["input_ids"][:63]+enc("\n")
        boundary=sum(i<(name.end() if name else 0) for i,j in obj["offset_mapping"][:63])
        return ids,boundary
    def compare(context,codes):
        scores=[]
        for i in range(0,len(codes),2):
            part=codes[i:i+2];w=max(len(s) for s,h in part)
            ids=torch.tensor([context+s+[tok.pad_token_id]*(w-len(s)) for s,h in part],device="cuda")
            hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[:,len(context)-1:-1]
            probs=model.lm_head(hidden).float().log_softmax(-1)
            for j,(s,h) in enumerate(part):
                ll=probs[j,:len(s)].gather(1,torch.tensor(s,device="cuda")[:,None]).flatten().tolist()
                score=lambda a:sum(a)/max(1,len(a))**.75
                scores.append((score(ll[:h]),score(ll[h:]),score(ll)))
        return scores
    changed=0;start=time.monotonic()
    with torch.inference_mode():
        for r in rows:
            p=r["predictions"];tid=r["id"];p.update(aux[tid])
            choices=[p["anchor"],p["signatures_uses"],p["budget_only"],p["baseline"]]
            options=list(dict.fromkeys(choices));counts=Counter(choices)
            p["majority"]=max(options,key=counts.get)
            for name in ("local_choice","evidence_choice","span_verified"):p[name]=options[0]
            if len(options)<2:continue
            changed+=1;src=packed[tid]["signatures_uses"];local=enc(visible[tid])
            retained=0
            for x,y in zip(reversed(local),reversed(src[:-3])):
                if x!=y:break
                retained+=1
            if not retained:raise ValueError(tid)
            # Same actual local tokens before and after removing repository evidence.
            null=src[:1]+local[-retained:]+src[-3:]
            full_local=src[:1]+local[-1400:]+src[-3:]
            codes=[features(x) for x in options]
            e=compare(src,codes);n=compare(null,codes);l=compare(full_local,codes) if full_local!=null else n
            p["local_choice"]=options[max(range(len(options)),key=lambda i:l[i][2])]
            p["evidence_choice"]=options[max(range(len(options)),key=lambda i:e[i][2])]
            # Restrict choices to observed candidates with named API heads.
            byhead={}
            head0=member(options[0])
            if not head0:continue
            for i,opt in enumerate(options):
                h=member(opt)
                if h:byhead.setdefault(h,[]).append(i)
            support={h:max(e[i][0]+.5*(e[i][0]-n[i][0]) for i in group) for h,group in byhead.items()}
            best=max(support,key=support.get)
            if support[best]-support[head0]<.5:best=head0
            idxs=byhead[best];old=idxs[0];ix=max(idxs,key=lambda i:l[i][1])
            if l[ix][1]-l[old][1]<.25:ix=old
            p["span_verified"]=options[ix]
            if changed%80==0:print(changed,"disagreements",round(time.monotonic()-start),flush=True)
    dest=d/(prefix+"factor.jsonl")
    with dest.open("w") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
    print(changed,"disagreements",round(time.monotonic()-start),"seconds",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

