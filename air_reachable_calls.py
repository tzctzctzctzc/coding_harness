"""Retrieve plausible next API statements from their preceding context and the names visible at this cursor."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import re
from pathlib import Path
from air_chunks import ROOT,dataset
from air_witness import source
from api_context import terms

R=ROOT/"results"
NAME=re.compile(r"\b[A-Za-z_]\w*\b")
CALL=re.compile(r"(?:(\b[A-Za-z_]\w*)\s*\.\s*)?\b([A-Za-z_]\w*)\s*\(")
DECL=re.compile(r"^\s*(?:async\s+def|def|class)\s+(\w+)")
BORING=set("self cls return for if in is else from import with as def class true false none and or not assert super len range str int pass".split())

def words(s):
    return {t for t in terms(s) if len(t)>=3 and t not in BORING}

def active_name(lines):
    for line in reversed(lines):
        match=DECL.match(line)
        if match:return match[1]
    return ""

def prepare_files(repo):
    files={};defs=defaultdict(list)
    for f in source(repo,"repoapi"):
        p=f["path"];rows=f["text"].splitlines();files[p]=rows
        for i,line in enumerate(rows):
            m=DECL.match(line)
            if m:defs[m[1]].append((p,i,line.strip()[:180]))
    points=[];post=defaultdict(list);by_file=Counter();freq=defaultdict(Counter)
    for p,rows in files.items():
        history=[];owner=""
        for i,line in enumerate(rows):
            if not line.strip():continue
            decl=DECL.match(line)
            if decl:owner=decl[1]
            if not decl and len(line)<360 and not line.lstrip().startswith(("#","from ","import ")):
                calls=[(r,n) for r,n in CALL.findall(line) if n.lower() not in BORING]
                if calls:
                    near="\n".join(history[-4:])
                    feat=words(near+" "+owner)
                    idx=len(points);points.append((p,i,calls,feat,owner))
                    by_file[p]+=1
                    for key in feat:post[key].append(idx);freq[p][key]+=1
            if len(line)<400:history.append(line)
    return files,defs,points,post,by_file,freq

def for_repo(job):
    repo,queries=job
    files,defs,points,post,by_file,freq=prepare_files(repo);out=[]
    for tid,path,left in queries:
        visible=left.splitlines();aligned=path in files and files[path][:len(visible)]==visible
        recent=[s for s in visible if s.strip()]
        owner=active_name(recent);last=words("\n".join(recent[-5:])+" "+owner)
        context=words("\n".join(recent[-16:])+" "+owner)
        n_docs=len(points)-by_file[path]
        def idf(k):
            df=len(post.get(k,()))-freq[path][k]
            return math.log(1+(n_docs-df+.5)/(df+.5)) if df else 0.
        live=set(NAME.findall("\n".join(recent[-65:])))
        imports=set(NAME.findall("\n".join(s for s in recent if s.lstrip().startswith(("import ","from ")))))
        focus=words((recent[-1] if recent else "")+" "+owner)
        localdefs={m[1] for s in visible if (m:=DECL.match(s))}
        counts=Counter()
        for key in sorted(context,key=lambda k:(-idf(k),k))[:22]:
            weight=idf(key)*(2 if key in last else .5)
            for j in post.get(key,()):
                if points[j][0]!=path:counts[j]+=weight
        best={}
        for j,overlap in counts.most_common(260):
            p,i,calls,features,base_owner=points[j]
            src=files[p]
            available=[]
            for receiver,name in calls:
                locations=[d for d in defs.get(name,()) if d[0]!=path or (aligned and d[1]<len(visible))]
                if not locations and name not in localdefs:continue
                reachable=(receiver in live or name in imports or receiver in imports or name in localdefs)
                affinity=len(words(name)&focus)
                available.append((reachable,affinity,name,locations))
            if not available:continue
            reachable,affinity,callee,sigs=max(available,key=lambda x:(x[0],x[1],x[2]))
            line=src[i].strip();variables=set(NAME.findall(line))-BORING
            shared=len(variables&live)/max(1,len(variables))
            weighted=sum(idf(w) for w in (last|features))
            lexical=sum(idf(w) for w in last&features)/max(1,weighted)
            value=4.0*lexical+1.1*reachable+.65*min(affinity,3)+.8*shared+.45*(owner==base_owner)
            if value<1.:continue
            entry=(value,p,i,callee,sigs,src)
            if line not in best or value>best[line][0]:best[line]=entry
        picked=[];seen=set()
        for val,p,i,callee,sigs,src in sorted(best.values(),key=lambda x:(-x[0],x[1],x[2])):
            if len(picked)>=4:break
            key=(p,callee)
            if key in seen:continue
            seen.add(key)
            sig=next((d[2] for d in sigs if d[0]==p),sigs[0][2] if sigs else "")
            picked.append(dict(path=p,line=i,callee=callee,signature=sig,score=round(val,3),
                               previous=src[i-1].strip()[:150] if i else "",statement="\n".join(src[i:i+3])[:420]))
        out.append(dict(id=tid,repo=repo,choices=picked))
    return out

def main(split):
    ds=dataset("repoapi");panel=json.loads((R/"larger_panel_ids.json").read_text())["repoapi"]
    ids=set(panel[split]) if split in panel else {r["metadata"]["task_id"] for r in ds}
    work=defaultdict(list)
    for r in ds:
        m=r["metadata"];i=m["task_id"]
        if i in ids:work[m["repository"]].append((i,m["file"],r["prompt"]))
    dest=R/f"air_reachable_{split}.jsonl";tmp=dest.with_suffix(".tmp")
    with ProcessPoolExecutor(3) as pool,tmp.open("w") as f:
        for batch in pool.map(for_repo,work.items()):
            for row in batch:f.write(json.dumps(row)+"\n")
    tmp.replace(dest);print("ranked visible API statements",len(ids),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("split");main(a.parse_args().split)
