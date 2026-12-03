"""Retrieve what follows a similar *visible* code prefix in other files."""
import math
import re
from collections import Counter,defaultdict
from functools import lru_cache

WORD=re.compile(r"[A-Za-z_]\w*|\d+|[^\s]")
INFO=re.compile(r"[A-Za-z_]\w{2,}|\d+")
SKIP={"self","the","for","from","import","return","None","True","False","and","with","def","class"}
def sequence(line):
    return tuple(WORD.findall(line))

@lru_cache(maxsize=256)
def index(path,source):
    lines=source.splitlines()
    nonempty=[i for i,l in enumerate(lines) if l.strip()]
    norms=[sequence(lines[i]) for i in nonempty]
    exact=defaultdict(list);post=defaultdict(list)
    for j,(i,key) in enumerate(zip(nonempty,norms)):
        exact[key].append(j)
        for w in set(INFO.findall(lines[i]))-SKIP:post[w].append(j)
    return lines,nonempty,norms,exact,post

def overlap(a,b):
    if a==b:return 1.
    aa,bb=set(a),set(b)
    return len(aa&bb)/max(1,len(aa|bb))

def find(row,files,inline):
    left=row["left"];lines=left.split("\n")
    partial=lines[-1].lstrip() if inline else ""
    before=lines[:-1] if inline else lines
    history=[sequence(l) for l in before[-14:] if l.strip()][-4:]
    if not history:return [],""
    anchor=history[-1];words=set(w for w in anchor if INFO.fullmatch(w) and w not in SKIP)
    matches={}
    def record(path,raw,positions,norms,j):
        if j+1>=len(positions):return
        if inline:
            nextline=raw[positions[j+1]].lstrip()
            if not nextline.startswith(partial):return
            proposed=nextline[len(partial):].strip()
        else:
            pos=positions[j+1];proposed="\n".join(raw[pos:pos+12]).rstrip()
        if not proposed or len(proposed)>2500:return
        sim=overlap(anchor,norms[j])
        if sim<.4:return
        before_sim=0.; exact_run=0; nt=0
        for k,w in enumerate((1.,.55,.30,.17)):
            if k>=len(history) or k>j:break
            before_sim+=w*overlap(history[-1-k],norms[j-k])
            if k==exact_run and history[-1-k]==norms[j-k]:exact_run+=1;nt+=len(norms[j-k])
        score=before_sim+.08*min(len(anchor),18)/18
        first=proposed.splitlines()[0].strip()
        if not first:return
        context="\n".join(raw[max(0,positions[j]-1):positions[j+1]+4])
        item=(score,exact_run,nt,proposed,context,path)
        if first not in matches or score>matches[first][0]:matches[first]=item
    for file in files:
        path=file["path"]
        raw,positions,norms,exact,post=index(path,file["text"])
        exact_hits=exact.get(anchor,[])
        if exact_hits:hits=exact_hits[:70]
        else:
            buckets=sorted((post[w] for w in words if w in post),key=len)
            counter=Counter(i for b in buckets[:4] if len(b)<100 for i in b)
            hits=[i for i,_ in counter.most_common(24)]
        for j in hits:record(path,raw,positions,norms,j)
    top=sorted(matches.values(),key=lambda x:(-x[0],-x[1],x[5],x[3]))[:3]
    snippets=[(t[5],t[4]) for t in top]
    if not top:return [],""
    best=top[0];margin=best[0]-top[1][0] if len(top)>1 else 2.
    safe=(best[1]>=2 and best[2]>=10 and margin>=.10) or (best[1]>=3 and best[2]>=18)
    return snippets,best[3] if safe else ""

