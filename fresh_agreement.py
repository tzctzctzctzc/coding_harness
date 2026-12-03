"""Compare cache-free redecoding to the frozen full predictions on the predefined pair sample."""
import hashlib
import json
from full_score import aggregate,eval_metric,get_parser,score_one
from full_prepare import paths
from prepare import RESULTS,load_jsonl

def main():
    fresh=load_jsonl(RESULTS/"fresh_cceval_confirm64_7b.jsonl")
    prior={r["id"]:r for r in load_jsonl(RESULTS/"panel_cceval_full_baseline_anchor.jsonl")}
    refs={r["metadata"]["task_id"]:r for r in load_jsonl(paths("cceval")[0])}
    plan=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]["confirm"]
    wanted=sorted(plan,key=lambda tid:hashlib.sha256(("repeat-7b-44027-"+tid).encode()).digest())[:64]
    if [r["id"] for r in fresh]!=wanted:raise ValueError("fresh sample ID mismatch")
    eval_metric.parser=get_parser("python")
    methods=("baseline","anchor")
    raw={m:0 for m in methods};agreement=raw.copy();first=[];second=[]
    for r in fresh:
        tid=r["id"];a={};b={}
        for m in methods:
            new=r["predictions"][m];old=prior[tid]["predictions"][m]
            raw[m]+=old==new
            for target,prediction in ((a,old),(b,new)):
                em,es=score_one("cceval",tid,prediction,refs[tid]);target[m]=dict(em=em,es=es)
            agreement[m]+=a[m]["em"]==b[m]["em"]
        first.append(dict(id=tid,repo=r["repo"],scores=a))
        second.append(dict(id=tid,repo=r["repo"],scores=b))
    out=dict(n=len(wanted),raw_identical=raw,em_label_identical=agreement,original=aggregate(first,"cceval"),fresh=aggregate(second,"cceval"))
    (RESULTS/"cc_fresh_reproduction.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out),flush=True)

if __name__=="__main__":
    main()

