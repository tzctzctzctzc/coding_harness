"""Retrieve repository usage lines that match the visible receiver and its statically resolved members."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor,as_completed
from anchor import find
from api_context import terms

ROOT=Path(__file__).resolve().parent
TOK=re.compile(r"[A-Za-z_]\w*|\d+|[^\w\s]")
SITE=re.compile(r"(?P<recv>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\.\s*(?P<member>[A-Za-z_]\w*)")
def source(repo,tag):
    base=ROOT/"air_source/air-repositories"/repo
    return [{"path":p.relative_to(base).as_posix(),"text":p.read_bytes().decode("utf8",errors="replace").replace("\r\n","\n")}
            for p in sorted(base.rglob("*.py")) if p.is_file() and not p.is_symlink() and p.name!="config_batch_dict.py"]

def tokenrow(line):
    return TOK.findall(line)

def uses_index(files):
    sites=defaultdict(list)
    for obj in files:
        lines=obj["text"].splitlines()
        for i,line in enumerate(lines):
            if len(line)>220 or line.lstrip().startswith(("#","import ","from ")):continue
            for m in re.finditer(r"\.\s*([A-Za-z_]\w*)",line):
                prev=line[:m.start()]
                rc=re.search(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*$",prev)
                if rc is None:continue
                sites[m[1]].append((obj["path"],i,rc[1],prev,line.strip(),lines[i-1:i]))
    return sites

def evidence(left,file,members,sites):
    if not members:return "",{}
    live=left.split("\n");tail=live[-1].rstrip();before=tail[:-1] if tail.endswith(".") else tail
    rc=re.search(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$",before);recv=rc[1] if rc else ""
    focus=terms("\n".join(live[-5:]));tokens=tokenrow(before);now=terms(before)
    choices=[];decl=[]
    for member in members:
        name=member["name"];best=None
        for path,num,r,prefix,line,prev in sites.get(name,()):
            if path==file:continue
            tok=tokenrow(prefix);equal=0
            for x,y in zip(reversed(tokens),reversed(tok)):
                if x!=y:break
                equal+=1
            match=(r==recv and recv not in ("self","cls","")) or (r in ("self","cls") and path==member["file"])
            feats=terms(" ".join(prev)+" "+prefix)
            overlap=len(feats&focus)/max(1,len(feats|focus))
            merit=2.5*match+min(equal,8)*.43+2*overlap+.2*len(terms(name)&focus)
            item=(merit,line,path,num)
            if best is None or item>best:best=item
        if best:choices.append((best[0],name,best[1],best[2]))
        score=(best[0] if best else 0)+.75*len(terms(name)&focus)
        decl.append((score,name,member.get("decl",name),member["file"]))
    choices.sort(reverse=True);decl.sort(reverse=True)
    lines=[]
    for merit,name,line,path in choices[:6]:
        if merit<.6:continue
        lines.append("# "+path+" | "+line[:185])
    if lines:lines.insert(0,"# Repository calls")
    lines+=["# Members of "+(recv or "the receiver")]
    for _,name,sig,path in decl[:20]:lines.append("# "+sig[:165])
    return "\n".join(lines),dict(known=len(decl),sites=len(choices),receiver=recv)

def job(args):
    tag,repo,rows=args;files=source(repo,tag);idx=uses_index(files) if tag=="cceval" else {}
    answer=[]
    for tid,path,left,members in rows:
        if tag=="cceval":
            hints,info=evidence(left,path,members,idx);copy=""
        else:
            hints="";info={};other=[f for f in files if f["path"]!=path]
            _,copy=find({"left":left},other,False)
        answer.append(dict(id=tid,repo=repo,hints=hints,info=info,copy=copy))
    return answer
def main():
    a=argparse.ArgumentParser();a.add_argument("split");a.add_argument("--jobs",type=int,default=4);args=a.parse_args()
    from air_chunks import dataset,CACHE
    panel=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    sp=ROOT/f"results/air_static_{args.split}.jsonl"
    static={r["id"]:r["members"] for r in map(json.loads,sp.read_text().splitlines())}
    destination=ROOT/f"results/air_witness_{args.split}.jsonl"
    done={r["id"] for r in map(json.loads,destination.read_text().splitlines())} if destination.exists() else set()
    groups=defaultdict(list)
    for tag in ("cceval","repoapi"):
        ids=set(panel[tag].get(args.split,[]))
        for r in dataset(tag):
            m=r["metadata"];tid=m["task_id"];repo=m["repository"]
            if (args.split!="full" and tid not in ids) or tid in done or not (CACHE/(repo+".pkl.gz")).exists():continue
            groups[tag,repo].append((tid,m["file"],r["prompt"],static.get(tid,[])))
    with ProcessPoolExecutor(args.jobs) as pool,destination.open("a") as f:
        futures=[pool.submit(job,(tag,repo,rows)) for (tag,repo),rows in groups.items()]
        for fut in as_completed(futures):
            for row in fut.result():f.write(json.dumps(row)+"\n")
            f.flush()
    print(destination)
if __name__=="__main__":main()
