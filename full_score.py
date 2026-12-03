"""Use the released scorers on every official task; keep ID-level outputs and cluster intervals."""
import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from tree_sitter_languages import get_parser
from prepare import ASSETS,RESULTS,load_jsonl
from full_prepare import paths,root_for
from utils import eval_metric
from utils.eval_utils import cal_edit_sim
from utils.eval_repoeval import compute_EM,compute_ES

def score_one(tag,tid,text,ref):
    if tag=="repoapi":
        return int(compute_EM(ref["groundtruth"],[text],1)),compute_ES(ref["groundtruth"],[text],1)*100
    trunc,em=eval_metric.process_examples("python",({"task_id":tid,"pred":text},ref))
    return em,cal_edit_sim([trunc["target"]],[trunc["pred"]])

def score_shard(tag,i,refs,model="7B"):
    d=root_for(tag);src=d/f"{model}_pred_{i:03}.jsonl";dst=d/f"{model}_scored_{i:03}.jsonl"
    if dst.exists():return
    temp=dst.with_suffix(".tmp")
    with temp.open("w") as f:
        for row in load_jsonl(src):
            tid=row["id"];cache={};scores={}
            for name,text in row["predictions"].items():
                if text not in cache:cache[text]=score_one(tag,tid,text,refs[tid])
                em,es=cache[text];scores[name]={"em":em,"es":es}
            f.write(json.dumps({"id":tid,"repo":row["repo"],"copied":row["copied"],"anchor_found":row["anchor_found"],"scores":scores})+"\n")
    temp.replace(dst)

def aggregate(rows,tag):
    if not rows:return {}
    names=list(rows[0]["scores"]);groups=defaultdict(list)
    for r in rows:groups[r["repo"]].append(r)
    methods={}
    for name in names:
        correct=sum(r["scores"][name]["em"] for r in rows)
        def metric(k):
            if tag=="cceval":return sum(r["scores"][name][k] for r in rows)/len(rows)*(100 if k=="em" else 1)
            # Match compute_score_by_repo_with_metadata: round each repository to four decimals before averaging.
            return 100*sum(round(sum(r["scores"][name][k] for r in g)/len(g)/(1 if k=="em" else 100),4) for g in groups.values())/len(groups)
        methods[name]={"correct":correct,"em":round(metric("em"),4),"es":round(metric("es"),4)}
    pairs={}
    for name in names:
        if name=="baseline":continue
        dif=[(sum(r["scores"][name]["em"]-r["scores"]["baseline"]["em"] for r in g),len(g)) for g in groups.values()]
        rng=random.Random(619);draws=[]
        for _ in range(2000):
            cells=rng.choices(dif,k=len(dif))
            stat=(sum(x/n for x,n in cells)/len(cells) if tag=="repoapi" else sum(x for x,_ in cells)/sum(n for _,n in cells))
            draws.append(100*stat)
        draws.sort()
        ds=[r["scores"][name]["em"]-r["scores"]["baseline"]["em"] for r in rows]
        pairs[name]={"delta_pp":round(methods[name]["em"]-methods["baseline"]["em"],4),"gained":ds.count(1),"lost":ds.count(-1),"cluster_ci95":[round(draws[50],2),round(draws[1949],2)]}
    return {"n":len(rows),"repositories":len(groups),"methods":methods,"paired_vs_baseline":pairs}

def summarize(tag,refs,model="7B"):
    d=root_for(tag);rs=[r for p in sorted(d.glob(model+"_scored_*.jsonl")) for r in load_jsonl(p)]
    ids=[r["id"] for r in rs]
    if len(ids)!=len(set(ids)) or set(ids)!=set(refs):raise ValueError(("ID mismatch",tag,len(ids),len(refs)))
    summary={"benchmark":tag,"model":model,"full_official_test":aggregate(rs,tag),"copy_route":aggregate([r for r in rs if r["copied"]],tag),"other_cases":aggregate([r for r in rs if not r["copied"]],tag)}
    exposure_path=d/"literal_exposure.json"
    if exposure_path.exists():
        exposure=json.loads(exposure_path.read_text())
        if set(exposure)!=set(refs):raise ValueError("incomplete exposure audit")
        summary["literal_answer_found_in_another_file"]=aggregate([r for r in rs if exposure[r["id"]]],tag)
        summary["literal_answer_absent_from_other_files"]=aggregate([r for r in rs if not exposure[r["id"]]],tag)
    if tag=="cceval":
        used=set().union(*json.loads((RESULTS/"manifest.json").read_text()).values())
        summary["outside_previous_600"]=aggregate([r for r in rs if r["id"] not in used],tag)
    per_repo=defaultdict(dict)
    for r in rs:
        for mode,sc in r["scores"].items():
            nums=per_repo[r["repo"]].setdefault(mode,[0,0]);nums[0]+=sc["em"];nums[1]+=1
    summary["per_repository_correct_and_total"]=per_repo
    prefix="" if model=="7B" else model+"_"
    (d/(prefix+"official_scores.json")).write_text(json.dumps(summary,indent=2))
    with (d/(prefix+"paired_predictions.csv")).open("w",newline="",encoding="utf-8-sig") as f:
        fields=["id","repo","gold","copied"]+list(rs[0]["scores"])
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for p in sorted(d.glob(model+"_pred_*.jsonl")):
            for r in load_jsonl(p):w.writerow(dict(id=r["id"],repo=r["repo"],gold=refs[r["id"]]["groundtruth"],copied=int(r["copied"]),**r["predictions"]))
    print(tag,json.dumps(summary["full_official_test"],separators=(",",":")),flush=True)

def main(tag,model="7B"):
    eval_metric.parser=get_parser("python")
    refs={r["metadata"]["task_id"]:r for r in load_jsonl(paths(tag)[0])};d=root_for(tag)
    for i in range((len(refs)+63)//64):
        while not (d/f"{model}_pred_{i:03}.jsonl").exists():time.sleep(2)
        score_shard(tag,i,refs,model)
    summarize(tag,refs,model)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=["cceval","repoapi"]);p.add_argument("--model",default="7B");a=p.parse_args();main(a.tag,a.model)

