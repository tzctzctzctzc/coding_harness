"""Rerank a fixed pool using repository declarations and competing calls' use sites."""
import ast
import argparse
import json
import math
import re
from collections import Counter
from functools import lru_cache
from api_context import bindings, catalog
from evidence import first, signals
from prepare import RESULTS,load_jsonl,write_line

@lru_cache(maxsize=768)
def signatures(source,module):
    try: tree=ast.parse(source)
    except (SyntaxError,ValueError,RecursionError):return {}
    out={}
    def add(owner,node):
        a=node.args
        params=list(a.posonlyargs)+list(a.args)
        defaults=len(a.defaults)
        if params and params[0].arg in ("self","cls"):params=params[1:]
        required={p.arg for p in params[:max(0,len(params)-defaults)]}
        required.update(p.arg for p,d in zip(a.kwonlyargs,a.kw_defaults) if d is None)
        out[owner,node.name]=([p.arg for p in params],{p.arg for p in a.kwonlyargs},required,bool(a.vararg),bool(a.kwarg))
    for obj in tree.body:
        if isinstance(obj,(ast.FunctionDef,ast.AsyncFunctionDef)):add(module,obj)
        elif isinstance(obj,ast.ClassDef):
            for node in obj.body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):add(obj.name,node)
    return out

def call_args(c):
    p=c.find("(")
    if p<0:return None
    for i in range(p+1,len(c)):
        if c[i]!=")":continue
        try: t=ast.parse("f"+c[p:i+1],mode="eval").body
        except (ValueError,SyntaxError):continue
        if not isinstance(t,ast.Call):continue
        if any(isinstance(a,ast.Starred) for a in t.args) or any(k.arg is None for k in t.keywords):return None
        return len(t.args),{k.arg for k in t.keywords}
    return None

def binds(spec,args):
    positions,keys,required,varargs,kwargs=spec
    n,keywords=args
    if n>len(positions) and not varargs:return False
    if keywords&set(positions[:n]):return False
    if not kwargs and keywords-(keys|set(positions)):return False
    return not (required-(set(positions[:n])|keywords))

def build(tag,model,mode,n,limit):
    read=lambda name: {r["id"]:r for r in load_jsonl(RESULTS/name)}
    rows=load_jsonl(RESULTS/(tag+"_inputs.jsonl"))[:limit]
    files=read(tag+"_files.jsonl")
    greedy=read(f"{tag}_{model}_{mode}_n1.jsonl")
    sample=read(f"{tag}_{model}_{mode}_n{n}.jsonl")
    pools=[]
    for row in rows:
        tid=row["id"]
        if tid not in sample or tid not in greedy:raise ValueError("incomplete: "+tid)
        fs=files[tid]["files"]
        cs=[first(greedy[tid]["predictions"][0])]+[first(c) for c in sample[tid]["predictions"]]
        counts=Counter(cs)
        unique=list(counts)
        ev,nearest=signals(row,fs,unique,mode.startswith("fim"))
        _,valid=catalog(row,fs,mode.startswith("fim"));valid=set(valid)
        receiver,owners,paths=bindings(row["left"])
        specs={}
        for src in fs:
            mod=src["path"].replace("\\","/").rsplit("/",1)[-1].rsplit(".",1)[0]
            for (owner,name),spec in signatures(src["text"],mod).items():
                if owner in owners:specs.setdefault(name,[]).append(spec)
        type_scores={};argument_scores={}
        for c in unique:
            m=re.match(r"[A-Za-z_]\w*",c);k=m.group() if m else ""
            type_scores[c]=float(bool(valid) and k in valid)
            shape=call_args(c)
            matches=specs.get(k,[])
            argument_scores[c]=(.4 if any(binds(s,shape) for s in matches) else -1.) if matches and shape is not None else 0.
        vote={c:math.log(1+counts[c]) for c in unique}
        cscores={k:(v-sum(ev.values())/len(ev)) for k,v in ev.items()}
        nscores={k:(v-sum(nearest.values())/len(nearest)) for k,v in nearest.items()}
        pred={"greedy":cs[0],"vote":max(unique,key=vote.get)}
        for name,wt,wa,we,wn in [("type",1.,0,0,0),("shape",.7,.7,0,0),("paired",0,0,4.,0),("nearest",0,0,0,4.),("contract_use",.7,.7,4.,0)]:
            pred[name]=max(unique,key=lambda c:vote[c]+wt*type_scores[c]+wa*argument_scores[c]+we*cscores.get(c,0)+wn*nscores.get(c,0))
        pools.append({"id":tid,"repo":row["repo"],"pred":pred,"choices":cs,"typed":bool(valid),"paired_evidence":bool(ev)})
    with (RESULTS/f"{tag}_{model}_{mode}_pool{n+1}.jsonl").open("w") as f:
        for r in pools:write_line(f,r)
    for key in pools[0]["pred"]:
        if key=="greedy":continue
        with (RESULTS/f"{tag}_{model}_{mode}_pool{n+1}_{key}_n1.jsonl").open("w") as f:
            for r in pools:write_line(f,{"id":r["id"],"predictions":[r["pred"][key]]})
    return pools
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("model");p.add_argument("mode");p.add_argument("n",type=int);p.add_argument("--limit",type=int,default=100000)
    a=p.parse_args();rs=build(a.tag,a.model,a.mode,a.n,a.limit)
    print("pool evaluation inputs",len(rs),"paired witnesses",sum(r["paired_evidence"] for r in rs),flush=True)

