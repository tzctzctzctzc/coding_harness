"""Transfer a repeated source continuation by aligning variable names in the visible preceding code."""
import argparse
import builtins
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import keyword
from pathlib import Path
import re
from air_chunks import ROOT, dataset
from air_witness import source

R=ROOT/"results"
TOKEN=re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\#[^\n]*|[A-Za-z_]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|->|:=|\*\*|//|[^\s]''')
FIXED=set(keyword.kwlist)|set(dir(builtins))|{"self","cls"}

def parse(line):
    tokens=[m[0] for m in TOKEN.finditer(line) if not m[0].startswith("#")]
    shape=[]
    for i,t in enumerate(tokens):
        variable=(t.isidentifier() and t not in FIXED and t[:1].islower()
                  and (i==0 or tokens[i-1]!=".") and (i+1==len(tokens) or tokens[i+1]!="(")
                  and not (0<i<len(tokens)-1 and tokens[i-1] in ("(",",") and tokens[i+1]=="="))
        shape.append("$" if variable else t)
    return tuple(shape),tokens

def lines_of(text):
    lines=text.splitlines(); records=[]
    for i,s in enumerate(lines):
        if len(s)>500 or not s.strip() or s.lstrip().startswith("#"):continue
        shape,tokens=parse(s)
        if tokens:records.append((i,shape,tokens))
    return lines,records

def alignment(old,new,i):
    mapping={};reverse={};matched=0;literal=0;num=0
    while matched<8 and i>=0 and matched<len(new):
        _,shape,a=old[i];_,other,b=new[-1-matched]
        if shape!=other:break
        additions={};back={};valid=True
        for s,x,y in zip(shape,a,b):
            if s!="$":continue
            if mapping.get(x,additions.get(x,y))!=y or reverse.get(y,back.get(y,x))!=x:
                valid=False;break
            additions[x]=y;back[y]=x
        if not valid:break
        mapping.update(additions);reverse.update(back)
        literal+=sum(x==y and x.isidentifier() and x not in FIXED for x,y in zip(a,b))
        num+=len(shape);matched+=1;i-=1
    return matched,literal,num,{x:y for x,y in mapping.items() if x!=y}

def substitute(text,mapping):
    if not mapping:return text
    last="";pieces=[];end=0
    for m in TOKEN.finditer(text):
        t=m[0];pieces.append(text[end:m.start()])
        pieces.append(mapping.get(t,t) if last!="." else t)
        last=t;end=m.end()
    return "".join(pieces)+text[end:]

def repository(job):
    repo,queries=job
    files={};inverted=defaultdict(list);pairs=defaultdict(list)
    for entry in source(repo,"repoapi"):
        path=entry["path"];raw,rec=lines_of(entry["text"]);files[path]=(raw,rec)
        for i in range(len(rec)-1):
            key=rec[i][1];inverted[key].append((path,i))
            if i:pairs[(rec[i-1][1],key)].append((path,i))
    result=[]
    for tid,file,left in queries:
        visible,query=lines_of(left);hits=[]
        aligned_file=file in files and files[file][0][:len(visible)]==visible
        if query:
            key=query[-1][1]
            near=pairs.get((query[-2][1],key),[]) if len(query)>1 else []
            def permitted_site(pair):
                path,i=pair
                return path!=file or (aligned_file and files[file][1][i+1][0]<len(visible))
            near=[site for site in near if permitted_site(site)]
            places=near if near else (inverted.get(key,[]) if any(t.isidentifier() for t in key) else [])
            best={}
            for path,i in places:
                raw,rec=files[path];n=rec[i+1][0]
                if path==file:
                    if not aligned_file or n>=len(visible):continue
                    permitted=visible
                else:permitted=raw
                k,lit,nt,mapping=alignment(rec,query,i)
                if not k or (lit==0 and nt<8):continue
                line=permitted[n].strip()
                if not line or line.startswith(("#","import ","from ","class ","def ","async def ")):continue
                block="\n".join(permitted[n:n+10]).rstrip()
                candidate=substitute(block,mapping)
                first=candidate.splitlines()[0].strip()
                proximity=min(len(set(Path(file).parts[:-1])&set(Path(path).parts[:-1])),3)
                merit=2*k+min(lit,12)*.22+min(nt,45)*.045+.22*proximity+.6*(path==file)
                item=(merit,k,lit,nt,candidate,path,n,len(mapping))
                if first not in best:best[first]=[item,1]
                else:
                    best[first][1]+=1
                    if item[0]>best[first][0][0]:best[first][0]=item
            hits=sorted(best.values(),key=lambda v:(-v[0][0],-v[1],v[0][5],v[0][6]))[:3]
        packed=[]
        for (merit,k,lit,nt,copy,path,pos,changes),support in hits:
            packed.append(dict(text=copy,file=path,line=pos,score=round(merit,3),run=k,literal=lit,tokens=nt,support=support,renames=changes))
        result.append(dict(id=tid,repo=repo,choices=packed))
    return result

def run(split):
    raw=dataset("repoapi");panel=json.loads((R/"larger_panel_ids.json").read_text())["repoapi"]
    ids=set(panel[split]) if split in panel else {r["metadata"]["task_id"] for r in raw}
    work=defaultdict(list)
    for r in raw:
        m=r["metadata"];tid=m["task_id"]
        if tid in ids:work[m["repository"]].append((tid,m["file"],r["prompt"]))
    dest=R/f"air_adapt_calls_{split}.jsonl";tmp=dest.with_suffix(".tmp")
    with ProcessPoolExecutor(3) as pool,tmp.open("w") as f:
        for part in pool.map(repository,work.items()):
            for row in part:f.write(json.dumps(row)+"\n")
    tmp.replace(dest)
    print("visible continuation proposals",split,len(ids),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","confirm","full"])
    run(p.parse_args().split)
