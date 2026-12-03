"""Align visible repository examples, consistently rename locals, and retain multiple witnesses."""
import argparse
import builtins
import gzip
import json
import keyword
import re
from collections import defaultdict
from functools import lru_cache
from anchor import overlap
from full_prepare import root_for,paths
from prepare import RESULTS,load_jsonl
from transformers import AutoTokenizer
from prepare import ASSETS

TOKEN=re.compile(r'''(?:[rRbBuUfF]{0,2})"(?:\\.|[^"\\])*"|(?:[rRbBuUfF]{0,2})'(?:\\.|[^'\\])*'|[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s]''')
PROTECT=set(keyword.kwlist)|set(dir(builtins))|{"self","cls"}
def tokens(s):return tuple(TOKEN.findall(s))
def variable(ts,i):
    t=ts[i]
    return t.isidentifier() and t not in PROTECT and not t[:1].isupper() and not (i and ts[i-1] in (".","def","class","import","from")) and not (i+1<len(ts) and ts[i+1] in ("(","=") and i and ts[i-1] in ("(",","))
def shape(ts):
    return tuple("~" if variable(ts,i) else t for i,t in enumerate(ts))
@lru_cache(maxsize=128)
def index(source):
    lines=source.splitlines();positions=[i for i,x in enumerate(lines) if x.strip()]
    lex=[tokens(lines[i]) for i in positions]
    exact=defaultdict(list);shapes=defaultdict(list)
    for j,ts in enumerate(lex):
        exact[ts].append(j);shapes[shape(ts)].append(j)
    return lines,positions,lex,exact,shapes
def aligned(a,b,mapping):
    if len(a)!=len(b):return None
    f=mapping.copy();rev={v:k for k,v in f.items()}
    for i,(x,y) in enumerate(zip(a,b)):
        if variable(a,i) and variable(b,i):
            if f.get(x,y)!=y or rev.get(y,x)!=x:return None
            f[x]=y;rev[y]=x
        elif x!=y:return None
    return f
def rewrite(line,mapping):
    parts=list(TOKEN.finditer(line));ts=[p.group() for p in parts];end=0;result=[]
    for i,p in enumerate(parts):
        result.extend([line[end:p.start()],mapping.get(p.group(),p.group()) if variable(ts,i) else p.group()]);end=p.end()
    return "".join(result)+line[end:]
def proposals(row,tok):
    left=row["left"];hist=[tokens(x) for x in left.splitlines() if x.strip()][-6:]
    if not hist:return []
    sources=[("",left)]+[(f["path"],f["text"]) for f in row["files"]]
    anchor=hist[-1];groups={}
    for path,source in sources:
        lines,pos,lex,ex,sh=index(source); local=not path
        hits=list(dict.fromkeys(ex.get(anchor,[])[-90:]+sh.get(shape(anchor),[])[-90:]))
        for j in hits:
            if j+1>=len(pos):continue
            if local and j+2>=len(pos):continue
            mapping={};run=nt=exact=0
            for lag in range(min(6,len(hist),j+1)):
                a,b=lex[j-lag],hist[-1-lag]
                m=aligned(a,b,mapping)
                if m is None:break
                mapping=m;run+=1;nt+=len(b);exact+=int(a==b)
            if nt<6:continue
            rename={k:v for k,v in mapping.items() if k!=v}
            p=pos[j+1];nextlines=lines[p:p+12]
            if local and j+1+len(nextlines)>=len(pos): # never copy beyond visible prefix
                nextlines=nextlines[:max(1,len(lines)-p)]
            raw="\n".join(rewrite(s,rename) for s in nextlines).rstrip()
            if not raw or len(raw)>3000:continue
            first=raw.splitlines()[0].strip()
            if not first or first.startswith("#"):continue
            preceding=overlap(hist[-1-run],lex[j-run]) if run<len(hist) and run<=j else 0.
            score=min(nt,68)*.035+min(run,5)*.32+exact*.08+.25*preceding+.12*local-.15*len(rename)
            entry=groups.setdefault(first,dict(sites=set(),score=-100))
            entry["sites"].add((path,p))
            if score>entry["score"]:entry.update(score=score,raw=raw,run=run,nt=nt,renamed=bool(rename),local=local)
    winners=[]
    for entry in groups.values():
        entry["sites"]=len(entry["sites"]);entry["score"]+=min(3,entry["sites"]-1)*.20;winners.append(entry)
    winners.sort(key=lambda e:-e["score"])
    for c in winners[:5]:
        c["raw"]=tok.decode(tok.encode(c["raw"],add_special_tokens=False)[:64],clean_up_tokenization_spaces=False)
    return winners[:5]
def main(split):
    tag="repoapi";wanted=set(json.loads((RESULTS/"larger_panel_ids.json").read_text())[tag][split])
    prefixes={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    dest=RESULTS/f"clones_{tag}_{split}.jsonl"
    with dest.with_suffix(".tmp").open("w") as out:
        for p in sorted(root_for(tag).glob("features_*.jsonl.gz")):
            with gzip.open(p,"rt",encoding="utf8") as f:
                for r in map(json.loads,f):
                    if r["id"] in wanted:
                        r["left"]=prefixes[r["id"]]
                        out.write(json.dumps(dict(id=r["id"],candidates=proposals(r,tok)))+"\n")
    dest.with_suffix(".tmp").replace(dest)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

