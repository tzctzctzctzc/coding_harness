"""Pair identical task IDs, score with the published function, and quantify missing-source bounds."""
from collections import defaultdict
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parent
ST=ROOT/(".staging" if (ROOT/".staging/AIRCoder/src").exists() else "air_source")
source=ST/"AIRCoder/src/evaluation.py"
node=next(n for n in ast.parse(source.read_text(encoding="utf8")).body if isinstance(n,ast.FunctionDef) and n.name=="compute_EM")
scope={}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),scope)
score=scope["compute_EM"]

def read(path):
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()]

def main():
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("split");p.add_argument("--arms",required=True);a=p.parse_args()
    if a.tag=="cceval":raw=ROOT/"assets/test.jsonl"
    else:raw=(ROOT/".staging/air_repoeval_inputs.jsonl" if ST.name==".staging" else ROOT/"air_repoeval_inputs.jsonl")
    rows=read(raw); panel=json.loads((ROOT/"results/larger_panel_ids.json").read_text())[a.tag]
    keep=set(panel[a.split]) if a.split in panel else {r["metadata"]["task_id"] for r in rows}
    gt={r["metadata"]["task_id"]:r["groundtruth"] for r in rows if r["metadata"]["task_id"] in keep}
    byid=defaultdict(dict);repos={}
    for r in read(ROOT/f"results/air_predictions/{a.tag}_{a.split}.jsonl"):
        tid=r["id"];arm=r["arm"]
        assert tid in gt and arm not in byid[tid]
        byid[tid][arm]=score(gt[tid],r["text"]);repos[tid]=r["repo"]
    arms=a.arms.split(",");used=sorted(byid);missing=sorted(keep-set(used))
    assert used and all(all(k in byid[i] for k in arms+["air"]) for i in used)
    n=len(used);N=len(keep)
    result={"tag":a.tag,"split":a.split,"n":n,"expected":N,"missing":missing,
            "scorer_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"candidates":{}}
    for arm in arms:
        groups=defaultdict(list)
        for tid in used:groups[repos[tid]].append((byid[tid]["air"],byid[tid][arm]))
        cluster={k:(len(v),sum(b-a for a,b in v)) for k,v in groups.items()}
        vals=list(cluster.values());rng=random.Random(270026);boot=[]
        for _ in range(4000):
            samp=rng.choices(vals,k=len(vals));boot.append(100*sum(v[1] for v in samp)/sum(v[0] for v in samp))
        boot.sort();correct=sum(byid[i][arm] for i in used)
        wins=sum(byid[i][arm]>byid[i]["air"] for i in used);losses=sum(byid[i][arm]<byid[i]["air"] for i in used)
        result["candidates"][arm]=dict(correct=correct,em=100*correct/n,base_correct=sum(byid[i]["air"] for i in used),
             wins=wins,losses=losses,delta=100*(wins-losses)/n,repo_bootstrap_95=[boot[99],boot[3899]],
             absolute_coverage_bounds=[100*correct/N,100*(correct+len(missing))/N],
             delta_coverage_bounds=[100*(wins-losses-len(missing))/N,100*(wins-losses+len(missing))/N],by_repo=cluster)
    dest=ROOT/f"results/air_{a.tag}_{a.split}_scores.json";dest.write_text(json.dumps(result,indent=2))
    print("paired",n,"/",N,"repos",len(set(repos.values())))
    for arm,v in result["candidates"].items():print(arm,v["correct"],round(v["em"],3),v["wins"],v["losses"],v["repo_bootstrap_95"])
if __name__=="__main__":main()
