"""Recover repository use sites when a visible receiver has no retrievable definition."""
import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from api_context import bindings,terms,definitions
from full_prepare import paths,root_for
from prepare import ASSETS,RESULTS,load_jsonl
from transformers import AutoTokenizer
IDENT=re.compile(r"[A-Za-z_]\w*|\d+|[^\s]")
DOT=re.compile(r"\b([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)")
@lru_cache(maxsize=512)
def aliases(source):
    out={}
    for line in source.splitlines():
        m=re.match(r"\s*import\s+([\w.]+)(?:\s+as\s+(\w+))?\s*(?:#.*)?$",line)
        if m:out[m[2] or m[1].split(".")[0]]=m[1]
        m=re.match(r"\s*from\s+([\w.]+)\s+import\s+([\w]+)(?:\s+as\s+(\w+))?\s*(?:#.*)?$",line)
        if m:out[m[3] or m[2]]=m[1]+"."+m[2]
    return out
@lru_cache(maxsize=384)
def usages(source):
    lines=source.splitlines();seen=defaultdict(list)
    for i,s in enumerate(lines):
        if len(s)>350 or s.lstrip().startswith(("#","import ","from ")):continue
        for m in DOT.finditer(s):
            if len(seen[m[1]])<1200:seen[m[1]].append((i,m[2],s[:m.start(1)],s.strip()))
    return lines,seen
def build(r):
    left=r["left"];lines=left.split("\n");full,_,_=bindings(left);leaf=full.rsplit(".",1)[-1]
    if not leaf:return ""
    partial=lines[-1];start=partial.rfind(full+".")
    if start<0:return ""
    prefix=IDENT.findall(partial[:start]);local_alias=aliases(left).get(leaf)
    qnear=terms(" ".join(lines[-5:-1]));query=terms(" ".join(prefix)+" "+r["path"])
    histogram=defaultdict(float);examples={}
    sources=[("", "\n".join(lines[:-1]))]+[(f["path"],f["text"]) for f in r["files"]]
    for path,src in sources:
        if path and leaf=="self":continue
        alias=aliases(src);keys={leaf}
        if local_alias:
            keys|={a for a,t in alias.items() if t==local_alias}
            if leaf in alias and alias[leaf]!=local_alias:keys.discard(leaf)
        raw,idx=usages(src)
        for k in keys:
            for i,mem,before,s in idx.get(k,[]):
                body=IDENT.findall(before);matched=0
                for x,y in zip(reversed(prefix),reversed(body)):
                    if x!=y:break
                    matched+=1
                near=" ".join(raw[max(0,i-2):i])
                context=terms(near);shape=terms(before);loc=not path
                s1=len(shape&query)/max(1,len(shape|query))**.5
                s2=len(qnear&context)/max(1,len(qnear|context))**.5
                score=.65*min(matched,7)+s1+s2+.55*loc+.35*(local_alias is not None and alias.get(k)==local_alias)
                if prefix and matched==len(prefix):score+=1.2
                if loc:score+=.3*i/max(1,len(raw))
                histogram[mem]+=1
                ident=(mem,s)
                if ident not in examples or score>examples[ident]:examples[ident]=score
    inherited=[]
    if leaf=="self":
        classes=re.findall(r"^\s*class\s+(\w+)\s*(?:\(([^)]*)\))?\s*:",left,re.M)
        if classes:
            owner,bases=classes[-1];active={owner,*re.findall(r"\w+",bases)}-{"object"}
            for f in r["files"]:
                for parent,member,sig in definitions(f["path"],f["text"]):
                    if parent in active:inherited.append((len(terms(member)&(qnear|query)),parent,sig))
    if not examples and not inherited:return ""
    ranked=sorted(examples,key=lambda k:-(examples[k]+.14*math.log1p(histogram[k[0]])))
    selected=[];count=defaultdict(int)
    for m,s in ranked:
        if count[m]>=2:continue
        selected.append("# "+s);count[m]+=1
        if len(selected)>=12:break
    headings=["# Earlier repository uses of "+full+":"]+selected if selected else []
    if inherited:
        headings+=["# Inherited members:"]+["# "+p+" | "+s for _,p,s in sorted(set(inherited),key=lambda x:(-x[0],x[1],x[2]))[:16]]
    return "\n".join(headings)
def main(split):
    tag="cceval";d=RESULTS/"larger_panels";tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    with gzip.open(d/f"cceval_{split}.jsonl.gz","rt") as f:packed={r["id"]:r for r in map(json.loads,f)}
    visible={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
    enc=lambda a:tok.encode(a,add_special_tokens=False)
    n=0;dest=d/f"cceval_{split}_protocol.jsonl.gz"
    with gzip.open(dest,"wt") as out:
        for file in sorted(root_for(tag).glob("features_*.jsonl.gz")):
            with gzip.open(file,"rt",encoding="utf8") as f:
                for r in map(json.loads,f):
                    tid=r["id"]
                    if tid not in packed:continue
                    p=packed[tid]["prompts"]
                    if p["baseline"]!=p["signatures_uses"]:continue
                    r["left"]=visible[tid];extra=build(r)
                    if not extra:continue
                    path=enc("\n\n# file path: "+r["path"]+"\n\n");cross=enc((extra+"\n\n"+r["context"])[:15360])[:1536]
                    local=enc(r["left"]);old=p["baseline"];budget=2038-len(cross)-len(path)-4
                    ids=old[:1]+cross+path+local[-budget:]+old[-3:]
                    out.write(json.dumps(dict(id=tid,repo=r["repo"],prompts=dict(protocol=ids)))+"\n");n+=1
    print("unresolved receiver with visible use sites",n,len(packed),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

