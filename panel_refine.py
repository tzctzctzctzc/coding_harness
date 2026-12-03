"""Condition argument generation on the model's chosen member and repository-specific use sites."""
import argparse
import gzip
import json
import re
from functools import lru_cache
from pathlib import Path
from api_context import bindings,definitions,terms
from full_prepare import root_for
from prepare import ASSETS,RESULTS,load_jsonl
from transformers import AutoTokenizer
NAME=re.compile(r"([A-Za-z_]\w*)")
@lru_cache(maxsize=400)
def use_lines(src):
    from collections import defaultdict
    res=defaultdict(list)
    for line in src.splitlines():
        s=line.strip()
        if not s or s[0]=="#" or len(s)>370:continue
        for member in set(re.findall(r"\.([A-Za-z_]\w*)\s*\(",s)):
            if len(res[member])<120:res[member].append(s)
    return res
def evidence(r,member):
    left=r["left"];rec,owners,mods=bindings(left)
    q=terms("\n".join(left.splitlines()[-9:]))
    snippets={}
    def add(text,weight):
        if text:snippets[text]=max(weight,snippets.get(text,-1))
    for f in r["files"]:
        path=f["path"];module=Path(path).stem
        for owner,n,s in definitions(path,f["text"]):
            if n==member:add(owner+" | "+s,5+4*(owner in owners)+2*(module in mods))
        for s in use_lines(f["text"]).get(member,[]):
            w=len(terms(s)&q)/max(1,len(terms(s))**.5)
            add(s,1.+w+int(bool(rec) and rec+"."+member in s))
    return "\n".join("# "+s for s,w in sorted(snippets.items(),key=lambda it:(-it[1],it[0]))[:12])
def main(split):
    tag="cceval";d=RESULTS/"larger_panels";tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    outputs=load_jsonl(RESULTS/f"panel_cceval_{split}_baseline_signatures_uses.jsonl")
    lookup={x["id"]:x["predictions"] for x in outputs}
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    left_token,right_token,middle=[tok.convert_tokens_to_ids("<|fim_"+s+"|>") for s in ("prefix","suffix","middle")]
    rows={}
    for file in sorted(root_for(tag).glob("features_*.jsonl.gz")):
        with gzip.open(file,"rt",encoding="utf8") as stream:
            for r in map(json.loads,stream):
                tid=r["id"]
                if tid not in lookup:continue
                ps=lookup[tid];p=ps["signatures_uses"];b=ps["baseline"];m=NAME.match(p)
                if b.strip()==p.strip() or not m or "(" not in p:continue
                name=m[0];extra=evidence(r,name)
                if not extra:continue
                path=enc("\n\n# file path: "+r["path"]+"\n\n");local=enc(r["left"]+name)
                def prompt(cross):
                    cross=enc(cross[:9000])[:768];remaining=2038-len(cross)-len(path)-4
                    return [left_token]+cross+path+local[-remaining:]+[right_token]+enc("\n")+[middle]
                rows[tid]=dict(id=tid,repo=r["repo"],prompts=dict(conditioned=prompt(r["context"]),targeted=prompt(extra+"\n\n"+r["context"])),prefixes=dict(conditioned=name,targeted=name))
    dest=d/f"cceval_{split}_targeted.jsonl.gz"
    with gzip.open(dest,"wt",encoding="utf8") as f:
        for row in outputs:
            if row["id"] in rows:f.write(json.dumps(rows[row["id"]],separators=(",",":"))+"\n")
    print("eligible",len(rows),"of",len(outputs),dest,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

