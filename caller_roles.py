"""Rank repository uses by code visible before a candidate member, contrasting other members on the receiver."""
import argparse
import gzip
import json
import keyword
import math
import re
from collections import Counter
from functools import lru_cache
from transformers import AutoTokenizer
from api_context import bindings,catalog,terms
from panel_protocol import aliases
from full_prepare import root_for
from prepare import ASSETS,RESULTS

TOKEN=re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|:=|[^\s]")
USE=re.compile(r"\b([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)")
COMMON={"self","cls","the","return","true","false","none"}

def cues(before,previous):
    ts=TOKEN.findall(before);features=set();stack=[];statement="expr"
    for i,t in enumerate(ts):
        if t in ("return","assert","if","elif","while","with","for","raise","yield","await"):
            statement=t
        elif t=="=" and not stack:statement="assign"
        if t in ("(","[","{"):
            name=ts[i-1] if i and ts[i-1].isidentifier() else ""
            stack.append([t,name,0])
        elif t in (")","]","}") and stack:stack.pop()
        elif t=="," and stack:stack[-1][2]+=1
    features.add("stmt_"+statement)
    if stack:
        br,name,pos=stack[-1];features.add("arg_"+br+str(min(4,pos)))
        if name:features.add("outer_"+name)
    for t in terms(before)-COMMON:features.add("w_"+t)
    for t in terms(previous)-COMMON:features.add("prev_"+t)
    return features

@lru_cache(maxsize=256)
def sites(source):
    raw=source.splitlines();out=[];prev=""
    for line in raw:
        s=line.strip()
        if not s or s.startswith("#"):continue
        if len(s)<225 and not s.startswith(("from ","import ","def ","class ")):
            for m in USE.finditer(s):
                recv,name=m.groups()
                if name.startswith("__"):continue
                out.append((recv,name,s,prev,cues(s[:m.start(1)],prev)))
        prev=s[:150]
    return out

def pick(row,known):
    left=row["left"];lines=left.split("\n");full,_,_=bindings(left)
    if not full:return None
    leaf=full.split(".")[-1];start=lines[-1].rfind(full+".")
    if start<0:return None
    prior=next((l.strip() for l in reversed(lines[:-1]) if l.strip()),"")
    focus=cues(lines[-1][:start],prior);alias=aliases(left).get(leaf)
    pool={};by_member={};freq=Counter()
    sources=[("", "\n".join(lines[:-1]))]+[(f["path"],f["text"]) for f in row["files"]]
    for path,src in sources:
        sym=aliases(src) if alias else {}
        for var,name,s,prev,feat in sites(src):
            same=var==leaf and (var!="self" or not path)
            equivalent=bool(alias and sym.get(var)==alias)
            if not same and not equivalent and name not in known:continue
            # A local member name supported only by an unrelated 'self' is insufficient.
            if name not in known and not equivalent and path and var in {"self","cls"}:continue
            key=(name,s)
            prior_weight=1.1*equivalent+.8*same+.35*(not path)+.4*(name in known)
            if key not in pool or pool[key][0]<prior_weight:pool[key]=(prior_weight,feat,path)
            by_member.setdefault(name,set()).update(feat);freq[name]+=1
    if len(by_member)<2:return None
    frequency=Counter(f for fs in by_member.values() for f in fs)
    idf={f:math.log((len(by_member)+.5)/(v+.5)) for f,v in frequency.items()}
    rank1=[];rank2=[];best_discrimination=0
    for (name,line),(weight,fs,path) in pool.items():
        shared=focus&fs;weak=weight+.17*math.log1p(freq[name])+.22*len(shared)/math.sqrt(max(1,len(fs)))
        discriminative=sum(idf[f]*(1.8 if f.startswith("outer_") else 1.4 if f.startswith(("stmt_","arg_")) else .6 if f.startswith("prev_") else 1.) for f in shared)
        best_discrimination=max(best_discrimination,discriminative)
        rank1.append((-weak,path,line,name));rank2.append((-(weight+discriminative),path,line,name))
    if best_discrimination<1.:return None
    def render(candidates):
        selected=[];names=Counter()
        for _,path,s,name in sorted(candidates):
            if names[name]>=2 or s in selected:continue
            selected.append(s);names[name]+=1
            if len(selected)==4:break
        return "# Repository uses:\n"+"\n".join("# "+s for s in selected)+"\n"
    return render(rank1),render(rank2)

def main(split):
    root=RESULTS/"larger_panels";tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    with gzip.open(root/f"cceval_{split}.jsonl.gz","rt") as f:packed={r["id"]:r for r in map(json.loads,f)}
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    result={};changed=0;distinct=0
    for path in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
        with gzip.open(path,"rt",encoding="utf8") as f:
            for r in map(json.loads,f):
                tid=r["id"]
                if tid not in packed:continue
                base=packed[tid]["prompts"]["anchor"];modes=dict(surface=base,role=base)
                head,known=catalog(r,r["files"],False)
                texts=pick(r,set(known))
                if texts:
                    marker=enc("\n\n# file path: "+r["path"]+"\n\n")
                    pos=next((i for i in range(len(base)-len(marker),0,-1) if base[i:i+len(marker)]==marker),0)
                    if not pos:raise ValueError(("path boundary",tid))
                    weak,strong=map(enc,texts);n=min(145,(pos-1)//2,len(weak),len(strong))
                    if n>=10:
                        for mode,block in (("surface",weak),("role",strong)):
                            modes[mode]=base[:1]+block[:n]+base[1:pos-n]+base[pos:]
                            assert len(modes[mode])==len(base)
                        changed+=1;distinct+=modes["surface"]!=modes["role"]
                result[tid]=dict(id=tid,repo=r["repo"],prompts=modes)
    dest=root/f"cceval_{split}_roles.jsonl.gz"
    with gzip.open(dest,"wt") as f:
        for tid in packed:f.write(json.dumps(result[tid],separators=(",",":"))+"\n")
    print(split,len(packed),"injected",changed,"different rankings",distinct,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

