"""Score fixed panels using the original metrics, with complete ID checks."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from full_score import aggregate,score_one,get_parser,eval_metric
from full_prepare import paths,root_for
from prepare import RESULTS,load_jsonl

def evaluate(tag,split,files,out):
    expected=json.loads((RESULTS/"larger_panel_ids.json").read_text())[tag][split]
    eval_metric.parser=get_parser("python")
    refs={r["metadata"]["task_id"]:r for r in load_jsonl(paths(tag)[0])}
    byid=defaultdict(dict)
    for path in files:
        rows=load_jsonl(path)
        if len(rows)!=len(expected) or {r["id"] for r in rows}!=set(expected):
            raise ValueError(("incomplete panel",path,len(rows)))
        for r in rows:
            byid[r["id"]].update(r["predictions"])
    scored=[]
    for tid in expected:
        ref=refs[tid];vals={};scores={}
        for mode,pred in byid[tid].items():
            if pred not in vals:vals[pred]=score_one(tag,tid,pred,ref)
            em,es=vals[pred];scores[mode]=dict(em=em,es=es)
        scored.append(dict(id=tid,repo=ref["metadata"].get("repository") or tid.split("/")[0],scores=scores))
    all_stats=aggregate(scored,tag)
    exposed=json.loads((root_for(tag)/"literal_exposure.json").read_text())
    absent=[r for r in scored if not exposed[r["id"]]]
    per_repo={}
    if tag=="repoapi":
        for repo in dict.fromkeys(r["repo"] for r in scored):
            subset=[r for r in scored if r["repo"]==repo]
            per_repo[repo]={k:sum(v["scores"][k]["em"] for v in subset) for k in subset[0]["scores"]}
    result=dict(benchmark=tag,split=split,overall=all_stats,away_from_literal_copies=aggregate(absent,tag),per_repo_correct=per_repo)
    dest=RESULTS/(out+".json");dest.write_text(json.dumps(result,indent=2))
    print(dest, json.dumps(all_stats), flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("split");p.add_argument("out");p.add_argument("files",nargs="+")
    a=p.parse_args();evaluate(a.tag,a.split,a.files,a.out)

