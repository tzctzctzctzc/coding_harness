"""Rank visible call sites for an unfinished member access, retaining their actual argument spellings."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import re
from air_chunks import ROOT,CACHE,dataset
from air_witness import source
from air_analogy import TOK,features,match_tail
from api_context import terms

R=ROOT/"results"
LAST=re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.\s*$")
WORD=re.compile(r"[A-Za-z_]\w*")
OWNER=re.compile(r"^\s*(?:async\s+)?def\s+(\w+)")
GENERIC={"self","cls"}

def sites(path,text):
    past=[];owner=""
    for pos,line in enumerate(text.splitlines()):
        if not line.strip() or len(line)>450 or line.lstrip().startswith("#"):continue
        m=OWNER.match(line)
        if m:owner=m[1]
        # Every dot is a possible cursor, including later parts of a chain.
        for match in re.finditer(r"\.\s*([A-Za-z_]\w*)",line):
            head=line[:match.start()+1];recv=LAST.search(head)
            if not recv:continue
            name=match[1];tail=line[match.start(1):].strip()
            yield (path,pos,recv[1],name,tail,TOK.findall(head)[:-2][-14:],features(past+[head]),owner)
        past=(past+[line])[-4:]

def build(job):
    repo,rows=job;project=source(repo,"cceval")
    catalog={};by_receiver=defaultdict(list);by_name=defaultdict(list)
    for f in project:
        for point in sites(f["path"],f["text"]):
            i=len(catalog);catalog[i]=point
            by_receiver[point[2].split(".")[-1]].append(i);by_name[point[3]].append(i)
    out=[]
    for tid,file,left,members in rows:
        last=left.split("\n")[-1];mt=LAST.search(last)
        if not mt:
            out.append(dict(id=tid,repo=repo,choices=[],known=[]));continue
        receiver=mt[1];leaf=receiver.split(".")[-1]
        types={m["name"]:m for m in members}
        owner=next((m[1] for s in reversed(left.splitlines()) if (m:=OWNER.match(s))),"")
        around=features(left.splitlines()[-5:]);focus=terms(last[:mt.start()]+" "+owner)
        head=TOK.findall(last)[:-2][-14:]
        visible=set(WORD.findall(left[-5000:]))
        def not_current(index):return catalog[index][0]!=file
        candidates={i for i in by_receiver[leaf] if not_current(i)} if leaf not in GENERIC or not types else set()
        for name in types:candidates.update(i for i in by_name[name] if not_current(i))
        samples=(catalog[i] for i in sorted(candidates))
        best={}; freqs=defaultdict(int)
        for group in (samples,sites(file,left)):
            for path,pos,rc,name,tail,tokens,lex,fn in group:
                typed=name in types;same=rc==receiver or rc.split(".")[-1]==leaf
                if not typed and (not same or leaf in GENERIC):continue
                if len(tail)>260:continue
                run=match_tail(head,tokens);nt=terms(name)
                call_args=set(WORD.findall(tail[len(name):]))-{"self","cls","True","False","None"}
                binding=len(call_args&visible)/max(1,len(call_args))
                owner_match=float(bool(fn and owner) and (fn==owner))
                shared=len(around&lex)/max(1,len(around|lex))
                source_owner=typed and rc in GENERIC and path==types[name]["file"]
                value=2.3*(same and leaf not in GENERIC)+.8*source_owner+.85*typed+min(run,9)*.36+2.0*shared+.9*binding+.7*owner_match+.8*len(nt&focus)/max(1,len(nt))
                if path==file:value+=.4
                freqs[name]+=int(same and leaf not in GENERIC)
                key=(name,tail)
                row=(value,path,pos,tail,name,run,typed,same)
                if key not in best or row[0]>best[key][0]:best[key]=row
        ranked=sorted(best.values(),key=lambda x:(-x[0],x[1],x[2]))
        chosen=[];seen=defaultdict(int)
        for val,path,pos,tail,name,run,typed,same in ranked:
            if seen[name]>=2:continue
            chosen.append(dict(name=name,tail=tail,file=path,line=pos,score=round(val,3),run=run,typed=typed,same=same))
            seen[name]+=1
            if len(chosen)>=16:break
        scores={n:max((v["score"] for v in chosen if v["name"]==n),default=0)+min(.5,.1*freqs[n]) for n in types}
        known=[dict(name=m["name"],decl=m["decl"],kind=m["kind"]) for m in sorted(members,key=lambda m:(-scores[m["name"]],m["name"]))]
        out.append(dict(id=tid,repo=repo,choices=chosen,known=known))
    return out

def main(split):
    panel=json.loads((R/"larger_panel_ids.json").read_text())["cceval"]
    ds=dataset("cceval");ids=set(panel.get(split,[r["metadata"]["task_id"] for r in ds]))
    source_types={r["id"]:r["members"] for r in map(json.loads,(R/"air_static_full.jsonl").read_text().splitlines())}
    jobs=defaultdict(list)
    for r in ds:
        m=r["metadata"];tid=m["task_id"]
        if tid in ids and (CACHE/(m["repository"]+".pkl.gz")).exists():
            jobs[m["repository"]].append((tid,m["file"],r["prompt"],source_types.get(tid,[])))
    dest=R/f"air_member_calls_{split}.jsonl";tmp=dest.with_suffix(".tmp")
    with ProcessPoolExecutor(4) as pool, tmp.open("w") as f:
        for batch in pool.map(build,jobs.items()):
            for r in batch:f.write(json.dumps(r)+"\n")
    tmp.replace(dest);print("ranked member calls",sum(map(len,jobs.values())),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("split");main(a.parse_args().split)
