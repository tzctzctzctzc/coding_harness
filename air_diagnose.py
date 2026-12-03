"""Attribute frozen-method gains to member selection and the remaining completion on fixed pairs."""
from collections import defaultdict
import gzip
import json
import re
from air_chunks import ROOT,dataset
from air_score import score
R=ROOT/"results"
def names(s):
    code="\n".join(l.strip() for l in s.splitlines() if l.strip() and not l.lstrip().startswith("#"))
    return re.findall(r"[A-Za-z_]\w*",code)
def load(p):
    return {r["id"]:r for r in map(json.loads,p.read_text(encoding="utf8").splitlines())}
def analyze(tag,split,winner,control):
    rows={r["metadata"]["task_id"]:r for r in dataset(tag)}
    if split=="fresh":
        panel=json.loads((R/"larger_panel_ids.json").read_text())[tag]
        excluded=set(panel["dev"])|set(panel["confirm"])
    else:excluded=set()
    stage="full" if split=="fresh" else split
    stat=load(R/f"air_static_{stage}.jsonl") if tag=="cceval" else {}
    wit=load(R/f"air_witness_{stage}.jsonl")
    preds=defaultdict(dict)
    with (R/f"air_predictions/{tag}_{stage}.jsonl").open() as f:
        for l in f:
            r=json.loads(l)
            if r["id"] not in excluded and r["arm"] in (winner,control):preds[r["id"]][r["arm"]]=r
    rank={}
    for path in (R/"air_rank_official").glob(f"{tag}_{stage}_*.jsonl.gz"):
        with gzip.open(path,"rt") as f:
            for r in map(json.loads,f):rank[r["id"]]=r["meta"]
    buckets=defaultdict(lambda:dict(n=0,base_em=0,method_em=0,wins=0,losses=0,base_first_identifier=0,method_first_identifier=0,
                                   wins_recover_first=0,wins_same_first=0,losses_lose_first=0,losses_same_first=0))
    for tid,choices in preds.items():
        r=rows[tid];gt=r["groundtruth"];a=choices[control]["text"];b=choices[winner]["text"]
        x=score(gt,a);y=score(gt,b);g=names(gt)[:1];aa=bool(g) and names(a)[:1]==g;bb=bool(g) and names(b)[:1]==g
        keys=["all"]
        if tag=="cceval":keys+=["receiver_resolved" if stat.get(tid,{}).get("members") else "receiver_unresolved"]
        else:keys+=["unique_matching_previous_lines" if wit.get(tid,{}).get("copy") else "no_unique_match"]
        meta=rank[tid];lost=meta["original_local"]-meta["local_tokens"]
        keys+=["at_least_800_visible_tokens_dropped" if lost>=800 else "fewer_than_800_visible_tokens_dropped"]
        for key in keys:
            j=buckets[key];j["n"]+=1;j["base_em"]+=x;j["method_em"]+=y;j["wins"]+=int(x<y);j["losses"]+=int(y<x)
            j["base_first_identifier"]+=int(aa);j["method_first_identifier"]+=int(bb)
            if y>x:j["wins_recover_first" if bb and not aa else "wins_same_first"]+=1
            if x>y:j["losses_lose_first" if aa and not bb else "losses_same_first"]+=1
    return buckets
def main():
    frozen=json.loads((R/"air_frozen_methods.json").read_text());out={}
    for tag,z in frozen.items():
        out[tag]={}
        for split in ("dev","confirm","full","fresh"):
            out[tag][split]={k:analyze(tag,split,z["primary"],k) for k in z["arms"] if k!=z["primary"]}
    (R/"air_frozen_mechanism.json").write_text(json.dumps(out,indent=2))
    from air_symbol_coverage import summarize
    summarize()
if __name__=="__main__":main()
