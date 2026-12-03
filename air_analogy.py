"""Find preceding code with a similar cursor in the visible prefix or in a different source file."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import argparse
import json
import re
from air_chunks import ROOT,CACHE,dataset
from air_witness import source
from api_context import terms

TOK=re.compile(r"[A-Za-z_]\w*|\d+|[^\w\s]")
BORING={"self","cls","def","for","in","if","else","with","from","return","None","True","False","and","or","the","is","not"}
def features(lines):
    return terms("\n".join(lines[-4:]))-{s.lower() for s in BORING}
def match_tail(a,b):
    length=0
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y:break
        length+=1
    return length
def signals(seq):
    return [t for t in seq[-16:] if t.isidentifier() and t not in BORING]

def sites(path,text,dot):
    lines=text.split("\n");tail=[];active=[]
    for i,line in enumerate(lines):
        if not line.strip() or len(line)>420 or line.lstrip().startswith("#"):continue
        tokens=TOK.findall(line)
        if dot:
            for m in re.finditer(r"\.\s*([A-Za-z_]\w*)",line):
                tt=TOK.findall(line[:m.start()+1])
                if not tt:continue
                proposal=line[m.start(1):].strip()
                yield (path,i,tuple((tail+tt)[-40:]),tuple(tt[-16:]),features(active+[line[:m.start()+1]]),proposal)
        elif tail:
            yield (path,i,tuple(tail[-40:]),tuple(TOK.findall(active[-1])[-16:]),features(active),line.strip())
        tail=(tail+tokens)[-40:];active=(active+[line])[-4:]

def index_files(files,dot):
    words=defaultdict(list);points=[]
    for item in files:
        for pt in sites(item["path"],item["text"],dot):
            ix=len(points);points.append(pt)
            for k in set(signals(pt[2])):words[k].append(ix)
    return words,points

def suggest(left,file,idx,known,dot):
    lines=left.split("\n")
    nonblank=[l for l in lines if l.strip() and not l.lstrip().startswith("#")]
    if not nonblank:return ""
    tail=TOK.findall("\n".join(nonblank[-12:]))[-40:];line=TOK.findall(nonblank[-1])[-16:]
    if not tail:return ""
    words,points=idx;sig=signals(tail);focus=features(nonblank)
    lists=sorted((words[t] for t in set(sig) if t in words),key=len)
    candidates=set(i for l in lists[:6] for i in l[:1000])
    if sig and sig[-1] in words:candidates.update(words[sig[-1]][:1500])
    others=(points[i] for i in sorted(candidates) if points[i][0]!=file)
    local=sites(file,left,dot)
    best={}
    for group in (others,local):
        for path,pos,tokens,line_tokens,lex,proposal in group:
            if not proposal:continue
            equal=match_tail(tail,tokens)
            if equal<2:continue
            info=[t for t in tail[-equal:] if t.isidentifier() and t not in BORING]
            if not info and equal<4:continue
            first=re.match(r"[A-Za-z_]\w*",proposal)
            typed=dot and known and first and first[0] in known
            if dot and known and not typed:continue
            jacc=len(lex&focus)/max(1,len(lex|focus))
            exact=int(tuple(line)==line_tokens and len(line)>=3)
            locality=path==file
            value=.7*min(equal,24)+1.6*exact+2.5*jacc+.7*locality+.3*bool(typed)
            prev=best.get(proposal)
            if prev is None or value>prev[0]:best[proposal]=(value,path,pos)
    top=sorted(best.items(),key=lambda r:(-r[1][0],r[0]))[:5]
    top=[(s,v) for s,v in top if v[0]>=2.5]
    if not top:return ""
    return "# Completions seen after similar code in this repository\n"+"\n".join("# "+v[1]+":"+str(v[2]+1)+" | "+s[:145] for s,v in top)

def work(arg):
    repo,rows=arg;files=source(repo,"")
    indices={flag:index_files(files,flag) for flag in {r[3] for r in rows}}
    return [{"id":tid,"hints":suggest(left,path,indices[dot],members,dot)} for tid,path,left,dot,members in rows]

def main():
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--jobs",type=int,default=2);a=p.parse_args()
    panel=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    s=ROOT/f"results/air_static_{a.split}.jsonl"
    names={v["id"]:{m["name"] for m in v["members"]} for v in map(json.loads,s.read_text().splitlines())}
    path=ROOT/f"results/air_analogy_{a.split}.jsonl"
    prior={r["id"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    jobs=defaultdict(list)
    for tag in ("cceval","repoapi"):
        active=set(panel[tag].get(a.split,[]))
        for r in dataset(tag):
            m=r["metadata"];tid=m["task_id"];repo=m["repository"]
            if (a.split!="full" and tid not in active) or tid in prior or not (CACHE/(repo+".pkl.gz")).exists():continue
            left=r["prompt"];dot=left.endswith(".")
            jobs[repo].append((tid,m["file"],left,dot,names.get(tid,set())))
    with ProcessPoolExecutor(a.jobs) as pool,path.open("a") as out:
        for f in as_completed([pool.submit(work,job) for job in jobs.items()]):
            for item in f.result():out.write(json.dumps(item)+"\n")
            out.flush()
    print(path)
if __name__=="__main__":main()
