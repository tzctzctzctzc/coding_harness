"""Paired EM and input costs for a fixed panel, including untouched full-set examples."""
import argparse
from collections import defaultdict
import json
from math import comb
import random
from statistics import mean
from air_chunks import ROOT,dataset
from air_score import score

def cluster_interval(clusters):
    rng=random.Random(270026)
    draws=[]
    for _ in range(4000):
        sample=rng.choices(clusters,k=len(clusters))
        draws.append(100*sum(net for n,net in sample)/sum(n for n,net in sample))
    draws.sort()
    return [draws[99],draws[3899]]

def compare(tag,split,arm,control,allow_partial=False,predictions_dir=None):
    stage={"devpilot":"dev","fresh":"full","heldrepos":"full","newrepos":"full"}.get(split,split)
    panel=json.loads((ROOT/"results/larger_panel_ids.json").read_text())[tag]
    data=dataset(tag)
    truth={r["metadata"]["task_id"]:r["groundtruth"] for r in data}
    ids=set(truth)
    if split=="devpilot":ids=set(panel["dev"][:128])
    elif split=="fresh":ids-=set(panel["dev"])|set(panel["confirm"])
    elif split in ("heldrepos","newrepos"):
        excluded=set(panel["dev"])|(set(panel["confirm"]) if split=="newrepos" else set())
        repositories={r["metadata"]["repository"] for r in data if r["metadata"]["task_id"] in excluded}
        ids={r["metadata"]["task_id"] for r in data if r["metadata"]["repository"] not in repositories}
    elif split in panel:ids=set(panel[split])
    pred=defaultdict(dict)
    location=predictions_dir if predictions_dir is not None else ROOT/"results/air_predictions"
    with (location/f"{tag}_{stage}.jsonl").open(encoding="utf8") as f:
        for line in f:
            if not line.endswith("\n"):continue
            r=json.loads(line);tid=r["id"]
            if tid not in ids or r["arm"] not in (arm,control):continue
            if r["arm"] in pred[tid]:raise ValueError(("duplicate",tid,r["arm"]))
            pred[tid][r["arm"]]=r
    pairs=[(i,v[control],v[arm]) for i,v in sorted(pred.items()) if arm in v and control in v]
    n=len(pairs);full=len(ids)
    if not n:return {"available":0,"expected":full}
    if not allow_partial:
        manifest=json.loads((ROOT/"results/air_source_validation.json").read_text())
        missing=set(manifest["missing_tasks"]) if tag=="cceval" else set()
        assert {i for i,_,_ in pairs}==ids-missing
    count=lambda x:sum(x)
    stats=defaultdict(lambda:[0,0,0,0])
    nt0=[];nt1=[];wins=losses=correct=base=0
    for i,a,b in pairs:
        x=score(truth[i],a["text"]);y=score(truth[i],b["text"])
        current=stats[a["repo"]];current[0]+=1;current[1]+=x;current[2]+=y;current[3]+=y-x
        wins+=int(y>x);losses+=int(y<x);correct+=y;base+=x
        nt0.append(a["input_tokens"]);nt1.append(b["input_tokens"])
    interval=cluster_interval([(v[0],v[3]) for v in stats.values()])
    discordant=wins+losses
    p=min(1.0,2*sum(comb(discordant,t) for t in range(min(wins,losses)+1))/2**discordant) if discordant else 1.0
    return dict(tag=tag,split=split,control=control,arm=arm,n=n,expected=full,repos=len(stats),
        correct=correct,baseline=base,em=100*correct/n,base_em=100*base/n,delta_pp=100*(correct-base)/n,
        wins=wins,losses=losses,paired_exact_p=p,repo_bootstrap_95=interval,
        avg_input_tokens=[mean(nt0),mean(nt1)],same_length_pairs=sum(x==y for x,y in zip(nt0,nt1)),
        absolute_bounds=[100*correct/full,100*(correct+full-n)/full],
        delta_bounds=[100*(correct-base-(full-n))/full,100*(correct-base+(full-n))/full],
        repos_positive=sum(v[3]>0 for v in stats.values()),repos_negative=sum(v[3]<0 for v in stats.values()),by_repo=dict(stats))

def main():
    p=argparse.ArgumentParser()
    for item in ("tag","split","arm","control"):p.add_argument(item)
    p.add_argument("--partial",action="store_true")
    from pathlib import Path
    p.add_argument("--predictions-dir",type=Path)
    args=p.parse_args();result=compare(args.tag,args.split,args.arm,args.control,args.partial,args.predictions_dir)
    if not args.partial:
        output=args.predictions_dir if args.predictions_dir is not None else ROOT/"results"
        path=output/f"air_{args.tag}_{args.split}_{args.arm}_vs_{args.control}.json"
        path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="by_repo"}))
if __name__=="__main__":main()
