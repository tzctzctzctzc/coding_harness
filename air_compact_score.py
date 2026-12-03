"""Compare compact methods against both the paper harness and their formatting-matched controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from air_score import ROOT,ST,read,score
def main():
    ap=argparse.ArgumentParser();ap.add_argument("split");ap.add_argument("--arms",default="air,compact_plain_air,compact_plain_joint,compact_fim_air,compact_fim_joint");a=ap.parse_args()
    file=ROOT/f"results/air_compact/{a.split}_predictions.jsonl"
    rows=read(file);arms=a.arms.split(",")
    result={}
    for tag in ("cceval","repoapi"):
        raw=ROOT/"assets/test.jsonl" if tag=="cceval" else (ST/"air_repoeval_inputs.jsonl" if ST.name==".staging" else ROOT/"air_repoeval_inputs.jsonl")
        gt={r["metadata"]["task_id"]:r for r in read(raw)}
        bins=defaultdict(dict)
        for r in rows:
            if tag!=r["tag"]:continue
            tid=r["id"]
            if r["arm"] in bins[tid]:raise ValueError(("duplicate",tid,r["arm"]))
            bins[tid][r["arm"]]=score(gt[tid]["groundtruth"],r["text"])
        data={tid:v for tid,v in bins.items() if all(k in v for k in arms)}
        if not data:continue
        print(tag,"fully paired",len(data))
        stat=result[tag]={"n":len(data),"scored_ids":sorted(data),"arms":{}}
        for k in arms:
            matched=k.replace("_joint","_air") if k.endswith("joint") else "air"
            for ref in dict.fromkeys(["air",matched]):
                if ref not in arms:continue
                grouped=defaultdict(list)
                for tid,v in data.items():grouped[gt[tid]["metadata"]["repository"]].append(v[k]-v[ref])
                vals=[(sum(x),len(x)) for x in grouped.values()];rng=random.Random(40026);boot=[]
                for _ in range(3500):
                    sampled=rng.choices(vals,k=len(vals));boot.append(100*sum(x for x,n in sampled)/sum(n for x,n in sampled))
                boot.sort();wins=sum(v[k]>v[ref] for v in data.values());losses=sum(v[k]<v[ref] for v in data.values())
                correct=sum(v[k] for v in data.values())
                stat["arms"][k+"_vs_"+ref]=dict(correct=correct,em=100*correct/len(data),wins=wins,losses=losses,delta=100*(wins-losses)/len(data),repo_bootstrap_95=[boot[87],boot[3412]],repos=len(vals))
                print(k,ref,correct,wins,losses,round(stat["arms"][k+"_vs_"+ref]["delta"],2))
    (ROOT/f"results/air_compact_{a.split}_scores.json").write_text(json.dumps(result,indent=1))
if __name__=="__main__":main()
