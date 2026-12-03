"""Select one prompt and one output policy from the observable Python cursor."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

def cursor_kind(prefix):
    line=prefix.rsplit("\n",1)[-1]
    if line.endswith(".") and not line.endswith("..") and not line.lstrip().startswith("#"):
        return "member"
    return "next_statement"

def select(prefix,methods):
    arm,policy=methods[cursor_kind(prefix)].rsplit("/",1)
    return arm,policy

def replay(split,output=None):
    from air_chunks import ROOT,dataset
    R=ROOT/"results";T=R/"air_method_trials";official=R/"air_official_protocol"
    if split=="paper":
        source=json.loads((T/"selection.json").read_text())["choices"]
        methods={"member":source["cceval"],"next_statement":source["repoapi"]}
        records={r["metadata"]["task_id"]:r["prompt"] for tag in ("cceval","repoapi") for r in dataset(tag)}
        stream=gzip.open(T/"full_replay.jsonl.gz","rt")
        def prepared():
            for row in map(json.loads,stream):
                for tag,i,arm,repo,inner in row["assignments"]:
                    yield i,arm,row["sha256"]
        missing=set(json.loads((R/"air_source_validation.json").read_text())["missing_tasks"])
    else:
        source=json.loads((official/"selection.json").read_text())
        methods={"member":source["cceval"],"next_statement":source["repoapi"]}
        with gzip.open(official/"official_cross_rg1_blind.jsonl.gz","rt") as f:records={r["id"]:r["left"] for r in map(json.loads,f)}
        with (official/"repocoder/official_cursors_1k.jsonl").open() as f:records.update({r["id"]:r["left"] for r in map(json.loads,f)})
        stream=None;missing=set()
        def prepared():
            from air_official_eval import get_rows
            for tag in ("cceval","repoapi"):
                for row in get_rows(tag):
                    for a,ids in row["arms"].items():
                        yield row["id"],a,hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    chosen={}
    for i,arm,h in prepared():
        wanted,policy=select(records[i],methods)
        if arm!=wanted:continue
        assert i not in chosen
        chosen[i]=dict(id=i,kind=cursor_kind(records[i]),method=arm,policy=policy,prompt_sha256=h)
    if stream is not None:stream.close()
    assert set(chosen)==set(records)-missing
    if missing:
        for row in map(json.loads,(R/"air_missing_fallback_predictions.jsonl").read_text().splitlines()):
            i=row["id"];assert i in missing
            chosen[i]=dict(id=i,kind=cursor_kind(records[i]),method="shared_missing_source_fallback",policy="raw",prompt_sha256=row["prompt_sha256"])
    same={}
    for tag in ("cceval","repoapi"):
        correct=0
        if split=="paper":
            predpath=T/"full_upstream"/(tag+"_full.jsonl")
        else:predpath=official/(tag+"_predictions.jsonl")
        for r in map(json.loads,predpath.read_text().splitlines()):
            if chosen[r["id"]]["method"]==r["arm"]:
                assert chosen[r["id"]]["prompt_sha256"]==r["sha256"]
                correct+=1
        same[tag]=correct
    assert sum(same.values())+len(missing)==len(records)
    if output:
        with gzip.open(output,"wt") as f:
            for i,v in sorted(chosen.items()):f.write(json.dumps(v)+"\n")
    print(split,methods,same,"fallback",len(missing),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("protocol",choices=("paper","official"));p.add_argument("--output",type=Path)
    a=p.parse_args();replay(a.protocol,a.output)
