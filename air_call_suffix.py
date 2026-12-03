"""Finish open API calls from matching visible uses. Never read past the active file's cursor."""
import argparse
from collections import Counter, defaultdict
from array import array
from dataclasses import dataclass
from zipfile import ZipFile

from air_adapt_calls import TOKEN
from air_chunks import STAGE
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_repo_open_call_budget import complete_call, open_call
from air_score import score
from air_stop_attribution import baseline
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


@dataclass
class Request:
    file: str
    draft: str
    tokens: list
    best: int
    endings: Counter
    evidence: dict


def lex(text):
    return [m for m in TOKEN.finditer(text) if not m[0].startswith("#")]


def inspect_at(req, text, path, local, tokens, pos, offset):
    tail=req.tokens
    if not tokens[pos].startswith(tail[-1]):
        return
    n=3
    while n<min(pos,len(tail)-1,64) and tail[-2-n]==tokens[pos-n-1]:
        n+=1
    if n<max(req.best,7):
        return
    cut=offset+len(tail[-1])
    call=complete_call(req.draft.rstrip()+text[cut:cut+1600])
    if not call or not call.startswith(req.draft.lstrip().rstrip()) or len(call)>len(req.draft)+1000:
        return
    if n>req.best:
        req.endings.clear()
        req.evidence.clear()
        req.best=n
    completion=call.rstrip()
    req.endings[completion]+=1
    req.evidence.setdefault(completion,dict(file=path,local=local,offset=cut))


def inspect_file(text, path, requests, local=False):
    matches=lex(text)
    tokens=[m[0] for m in matches]
    for pos in range(3,len(tokens)):
        key=tuple(tokens[pos-3:pos])
        for req in requests.get(key, ()):
            if local:
                assert req.file==path
            if not local and req.file==path:
                continue
            inspect_at(req,text,path,local,tokens,pos,matches[pos].start())


class SourceIndex:
    """Index the static repository once. Each query excludes its complete active file."""

    def __init__(self, records):
        self.files=[]
        self.positions=defaultdict(list)
        for record in records:
            path,text=record["path"],record["text"]
            tokens=[]
            offsets=array("I")
            number=len(self.files)
            for match in lex(text):
                pos=len(tokens)
                if pos>=7:
                    self.positions[tuple(tokens[-3:])].append((number,pos))
                tokens.append(match[0])
                offsets.append(match.start())
            self.files.append((path,text,tokens,offsets))

    def query(self, req, visible_prefix):
        anchor=tuple(req.tokens[-4:-1])
        for number,pos in self.positions.get(anchor,()):
            path,text,tokens,offsets=self.files[number]
            if path!=req.file:
                inspect_at(req,text,path,False,tokens,pos,offsets[pos])
        inspect_file(visible_prefix,req.file,{anchor:[req]},True)


def run(phase):
    data=references("repoapi")
    known=load_definitions()
    ids=set(read("larger_panel_ids.json")["repoapi"].get(phase,list(data)))
    models=list(read("air_unified_table.json")["table"])
    grouped=defaultdict(lambda: defaultdict(list))
    by_id=defaultdict(list)
    tasks={}
    scores=defaultdict(dict)
    for m in models:
        streams={r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/m/"predictions.jsonl")}
        fixed=baseline(m)
        for i in sorted(ids):
            ref=data[i]
            meta=ref["metadata"]
            for mode,record,cap in (("online",streams[i],96),("fixed",fixed[i],48)):
                draft=variants(record["text"],ref["prompt"],meta["file"],known[meta["repository"]],"",None)["repo_call"]
                scores[m,mode][i]=score(ref["groundtruth"],draft)
                if record.get("emitted_tokens",record.get("generated_tokens"))!=cap or not open_call(draft):
                    continue
                tokens=[w[0] for w in lex(draft)]
                if len(tokens)<8:
                    continue
                entry=Request(meta["file"],draft,tokens,0,Counter(),{})
                key=tuple(tokens[-4:-1])
                grouped[meta["repository"]][key].append(entry)
                by_id[i].append((key,entry))
                tasks[m,mode,i]=entry
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for name in z.namelist():
            if not name.endswith(".py") or name.endswith("/config_batch_dict.py"):
                continue
            repo,path=name.split("/",1)
            if repo in grouped:
                inspect_file(z.read(name).decode("utf8",errors="replace"),path,grouped[repo])
    for i,entries in by_id.items():
        local=defaultdict(list)
        for key,entry in entries:
            local[key].append(entry)
        inspect_file(data[i]["prompt"],data[i]["metadata"]["file"],local,True)
    out={}
    for (model,mode),values in scores.items():
        counts=Counter()
        counts["n"]=len(values)
        counts["baseline"]=sum(values.values())
        edits=[]
        for i,old in values.items():
            req=tasks.get((model,mode,i))
            if req is None or len(req.endings)!=1:
                continue
            candidate=next(iter(req.endings))
            new=score(data[i]["groundtruth"],candidate)
            counts.update(changed=1,wins=int(new>old),losses=int(new<old))
            edits.append(dict(id=i,matched_tokens=req.best,support=req.endings[candidate],
                              evidence=req.evidence[candidate],prediction=candidate))
        counts["correct"]=counts["baseline"]+counts["wins"]-counts["losses"]
        out.setdefault(model,{})[mode]=dict(summary=counts,edits=edits)
        print(model,mode,counts,flush=True)
    write_json(RESULTS/f"air_call_suffix_{phase}.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev","confirm","full"))
    run(p.parse_args().phase)
