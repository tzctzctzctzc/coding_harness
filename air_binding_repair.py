"""Recover one identifier using source matches on both sides of a model-proposed binding."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import keyword
from zipfile import ZipFile

from air_call_suffix import lex
from air_chunks import STAGE
from air_early_source import cross_outputs, model_tokenizer
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_score import score
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


@dataclass
class Hole:
    path: str
    old: str
    pos: int
    before: list
    after: list
    allowed: set
    best: dict = field(default_factory=dict)


def inspect(text,path,requests,local=False):
    words=lex(text)
    tokens=[m[0] for m in words]
    for i in range(2,len(words)-2):
        name=tokens[i]
        if not name.isidentifier() or keyword.iskeyword(name):
            continue
        key=(tokens[i-2],tokens[i-1],tokens[i+1],tokens[i+2])
        for q in requests.get(key,()):
            if local!=(q.path==path) or (name!=q.old and name not in q.allowed):
                continue
            l=r=2
            while l<min(len(q.before),i) and tokens[i-1-l]==q.before[-1-l]:
                l+=1
            while r<min(len(q.after),len(tokens)-1-i) and tokens[i+r+1]==q.after[r]:
                r+=1
            agreement=l+r+min(l,r)
            prev=q.best.get(name)
            if not prev or agreement>prev[0]:
                q.best[name]=(agreement,1,path,words[i].start(),l,r)
            elif agreement==prev[0]:
                q.best[name]=(agreement,prev[1]+1,*prev[2:])


def run(tag,phase,threshold):
    cross=tag=="cceval"
    refs=references(tag)
    ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))
    previous={}
    groups=defaultdict(lambda:defaultdict(list))
    local=defaultdict(lambda:defaultdict(list))
    cases=defaultdict(list)
    known=load_definitions() if not cross else {}
    members={r["id"]:{x["name"] for x in r["known"]} for r in rows(RESULTS/"air_member_calls_full.jsonl")} if cross else {}
    models=list(read("air_unified_table.json")["table"])
    for model in models:
        if cross:
            outputs=cross_outputs(model)
        else:
            outputs={r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
        for i in ids:
            ref=refs[i]
            left=ref["prompt"]
            m=ref["metadata"]
            repo,path=m["repository"],m["file"]
            text=outputs[i]["text"]
            if not cross:
                text=variants(text,left,path,known[repo],"",None)["repo_call"]
            previous[model,i]=text
            lines=text.splitlines(keepends=True)
            if not lines or not lines[0].strip():
                continue
            allowed={w[0] for w in lex(left[-7000:]) if w[0].isidentifier()}
            cursor=[w[0] for w in lex(left[-1000:])][-24:]
            line=lines[0]
            if '<|' in line or '<｜' in line:
                continue
            body=lex(line)
            names=[w[0] for w in body]
            for j,match in enumerate(body[:-2]):
                name=match[0]
                if not name.isidentifier() or name in ("self","cls") or keyword.iskeyword(name):
                    continue
                before=(cursor+names[:j])[-24:]
                after=names[j+1:j+25]
                if len(before)<2:
                    continue
                scope=allowed|members.get(i,set()) if cross and j==0 else allowed
                if not cross and after[0]=="(":
                    scope=scope|{k for k,v in known[repo].items() if v-{path}}
                q=Hole(path,name,match.start(),before,after,scope)
                key=(*before[-2:],*after[:2])
                groups[repo][key].append(q)
                local[i][key].append(q)
                cases[model,i].append(q)
    if cross:
        for repo,requests in groups.items():
            root=STAGE/"air-repositories"/repo
            for p in root.rglob("*.py"):
                if p.is_file() and not p.is_symlink() and p.name!="config_batch_dict.py":
                    inspect(p.read_text(encoding="utf8",errors="replace"),p.relative_to(root).as_posix(),requests)
    else:
        with ZipFile(STAGE/"air_repoeval_official.zip") as z:
            for name in z.namelist():
                if name.endswith(".py") and not name.endswith("/config_batch_dict.py"):
                    repo,file=name.split("/",1)
                    if repo in groups:
                        inspect(z.read(name).decode("utf8",errors="replace").replace("\r\n","\n"),file,groups[repo])
    for i,requests in local.items():
        inspect(refs[i]["prompt"],refs[i]["metadata"]["file"],requests,True)
    summary={}
    for model in models:
        reports={}
        for minimum in ([10,16,24,32,48] if threshold is None else [threshold]):
            counts=Counter(n=len(ids))
            edits=[]
            for i in ids:
                base=previous[model,i]
                target=refs[i]["groundtruth"]
                a=score(target,base)
                counts["baseline"]+=a
                proposals=[]
                for q in cases[model,i]:
                    hits=sorted(q.best.items(), key=lambda kv:kv[1][0],reverse=True)
                    if not hits:
                        continue
                    name,(strength,frequency,file,offset,l,r)=hits[0]
                    rival=hits[1][1][0] if len(hits)>1 else 0
                    if name==q.old or strength<minimum or strength-rival<4 or min(l,r)<3:
                        continue
                    proposals.append((strength-rival,strength,q.pos,q.old,name,file,offset))
                if not proposals:
                    continue
                _,_,pos,old,name,file,offset=max(proposals)
                assert base[pos:pos+len(old)]==old
                new=base[:pos]+name+base[pos+len(old):]
                b=score(target,new)
                counts.update(changed=1,wins=int(b>a),losses=int(a>b))
                edits.append(dict(id=i,start=pos,old=old,new=name,file=file,source_offset=offset))
            counts["correct"]=counts["baseline"]+counts["wins"]-counts["losses"]
            reports[minimum]=dict(counts=counts,edits=edits)
            print(model,minimum,counts["wins"],counts["losses"],counts["changed"],flush=True)
        summary[model]=reports
    write_json(RESULTS/f"air_binding_repair_{tag}_{phase}.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=("cceval","repoapi"))
    p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--threshold",type=int)
    a=p.parse_args()
    if a.phase!="dev" and a.threshold is None:
        p.error("specify the development threshold")
    run(a.tag,a.phase,a.threshold)
