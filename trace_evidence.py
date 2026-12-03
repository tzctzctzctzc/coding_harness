"""Locate another implementation at the same point in a sequence of visible API uses."""
import argparse
import builtins
import gzip
import json
import keyword
import math
import re
from collections import defaultdict
from functools import lru_cache
from transformers import AutoTokenizer
from api_context import terms
from full_prepare import paths,root_for
from prepare import ASSETS,RESULTS,load_jsonl

DEF=re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(")
CALL=re.compile(r"\b([A-Za-z_]\w*)\s*\(")
SKIP=set(keyword.kwlist)|set(dir(builtins))|{"append","items","keys","values","get","format","copy","join"}
def names(line):
    if line.lstrip().startswith(("#","def ","async def ","class ")):return []
    return [x for x in CALL.findall(line.split("#",1)[0]) if x not in SKIP]

@lru_cache(maxsize=1800)
def indexed(source):
    lines=source.splitlines();funcs=[];posting=defaultdict(list);idx=-1;indent=-1
    for i,line in enumerate(lines):
        if not line.strip():continue
        d=DEF.match(line)
        if d:
            funcs.append((d[2],[]));idx=len(funcs)-1;indent=len(d[1]);continue
        if idx<0:continue
        if len(line)-len(line.lstrip())<=indent:
            idx=-1;continue
        seq=funcs[idx][1]
        for n in names(line):
            if seq and seq[-1]==(n,i):continue
            posting[n].append((idx,len(seq)));seq.append((n,i))
    return lines,funcs,posting

def caller(left,inline):
    lines=left.split("\n")
    end=len(lines)-1 if inline else len(lines)
    prior=lines[:end];nonempty=[i for i,l in enumerate(prior) if l.strip()]
    if not nonempty:return "",[],[]
    level=len(lines[-1])-len(lines[-1].lstrip()) if inline else len(prior[nonempty[-1]])-len(prior[nonempty[-1]].lstrip())
    start=0;fn=""
    for i in reversed(nonempty):
        m=DEF.match(prior[i])
        if m and len(m[1])<level:
            start=i+1;fn=m[2];break
    seq=[n for s in prior[start:] for n in names(s)]
    return fn,seq[-8:],prior[:max(0,start-1)]
def monotone(q,t,w):
    scores=[0.]*(len(t)+1)
    for i,n in enumerate(q):
        nxt=[0.]
        for j,v in enumerate(t):
            val=scores[j]+w[n]*(.55+.45*(i+1)/len(q)) if n==v else 0.
            nxt.append(max(nxt[-1],scores[j+1],val))
        scores=nxt
    return scores[-1]
def retrieve(row,tag):
    fn,q,past=caller(row["left"],tag=="cceval")
    if len(set(q))<2:return None
    files=[(f["path"],indexed(f["text"])) for f in row["files"]]
    if past:files.append((row["path"]+" (earlier)",indexed("\n".join(past))))
    total=sum(len(fs) for _,(_,fs,_) in files)
    wt={}
    for name in set(q):
        frequency=sum(len({x[0] for x in inv.get(name,[])}) for _,(_,_,inv) in files)
        wt[name]=min(5.,math.log1p((1+total)/(1+frequency)))
    anchors=list(dict.fromkeys(reversed(q[-4:])))
    ranked=[]
    for path,(raw,funcs,inv) in files:
        positions=set()
        for n in anchors:
            hits=inv.get(n,())
            if len(hits)<=90:positions.update(hits)
        for fi,j in positions:
            f,seq=funcs[fi]
            if j+1>=len(seq):continue
            start=seq[j][1];nextline=seq[j+1][1]
            if nextline-start>12:continue
            trace=[v for v,_ in seq[max(0,j-9):j+1]]
            shared=set(q)&set(trace)
            if len(shared)<2 or not shared.intersection(q[-2:]):continue
            overlap=sum(wt[n]*(.55+.45*(max(i for i,v in enumerate(q) if v==n)+1)/len(q)) for n in shared)
            sim=len(terms(f)&terms(fn))/max(1,len(terms(f)|terms(fn)))
            prior=1.25*sim+.5*(seq[j][0]==q[-1])-.04*min(8,nextline-start)
            score=prior+overlap
            snippet="\n".join(raw[max(0,start-1):min(len(raw),max(start+4,nextline+3))])
            if len(snippet)>1500:continue
            ranked.append((score,prior,trace,path,f,snippet))
    if not ranked:return None
    shortlist=sorted(ranked,key=lambda v:(-v[0],v[3],v[4],v[5]))[:40]
    seqsort=sorted(shortlist,key=lambda v:(-(v[1]+monotone(q,v[2],wt)),v[3],v[4],v[5]))
    def block(rows):
        _,_,_,path,f,body=rows[0]
        return "# Related implementation: "+path+" | "+f+"\n"+"\n".join("# "+s for s in body.splitlines())+"\n"
    return block(shortlist),block(seqsort)

def main(tag,split):
    d=RESULTS/"larger_panels";tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    refs={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
    with gzip.open(d/f"{tag}_{split}.jsonl.gz","rt") as f:rows={r["id"]:r for r in map(json.loads,f)}
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    dest=d/f"{tag}_{split}_trace.jsonl.gz";outrows={};changed=different=0
    for src in sorted(root_for(tag).glob("features_*.jsonl.gz")):
        with gzip.open(src,"rt",encoding="utf8") as f:
            for r in map(json.loads,f):
                tid=r["id"]
                if tid not in rows:continue
                r["left"]=refs[tid]
                base=rows[tid]["prompts"]["anchor"];modes=dict(trace_bag=base,trace_order=base)
                evidence=retrieve(r,tag)
                if evidence:
                    mark=enc("\n\n# file path: "+r["path"]+"\n\n")
                    pos=next((i for i in range(len(base)-len(mark),0,-1) if base[i:i+len(mark)]==mark),None)
                    if pos is None:raise ValueError(("missing path",tid))
                    bag,order=map(enc,evidence);n=min(175,(pos-1)//2,len(bag),len(order))
                    if n>=14:
                        for m,b in (("trace_bag",bag),("trace_order",order)):modes[m]=base[:1]+b[:n]+base[1:pos-n]+base[pos:]
                        changed+=1;different+=modes["trace_bag"]!=modes["trace_order"]
                outrows[tid]=dict(id=tid,repo=r["repo"],prompts=modes)
    with gzip.open(dest,"wt") as out:
        for tid in rows:out.write(json.dumps(outrows[tid],separators=(",",":"))+"\n")
    print(tag,split,len(rows),changed,different,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("split");a=p.parse_args();main(a.tag,a.split)

