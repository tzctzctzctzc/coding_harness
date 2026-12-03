"""Select and audit fixed candidate pools. Reference answers are used only by evaluation."""
import argparse
import json
import math
import statistics
import random
from collections import Counter,defaultdict
from pathlib import Path
from prepare import RESULTS,load_jsonl,write_line
from evidence import first,signals

def keyed(name):
    return {r["id"]:r for r in load_jsonl(RESULTS/name)}

def centered(scores):
    if not scores:return {}
    mean=statistics.mean(scores.values())
    return {k:v-mean for k,v in scores.items()}

def get_predictors(candidates,a,b):
    count=Counter(candidates); unique=list(count)
    vote={c:math.log(1+n) for c,n in count.items()}
    ev,kn=centered(a),centered(b)
    out={"greedy":candidates[0],"vote":max(unique,key=vote.get)}
    for method,scores in (("paired",ev),("nearest",kn)):
        for w in (1.5,4.,9.):
            key=f"{method}_{w:g}"
            out[key]=max(unique,key=lambda c:vote[c]+w*scores.get(c,0))
    return out

def build(tag,model,mode,n):
    ins=keyed(tag+"_inputs.jsonl")
    files=keyed(tag+"_files.jsonl")
    greedy=keyed(f"{tag}_{model}_{mode}_n1.jsonl")
    sample=keyed(f"{tag}_{model}_{mode}_n{n}.jsonl")
    assert set(ins)==set(greedy)==set(sample), (len(ins),len(greedy),len(sample))
    out=[]
    for tid,entry in ins.items():
        cs=[first(greedy[tid]["predictions"][0])]+[first(x) for x in sample[tid]["predictions"]]
        labels=list(dict.fromkeys(cs))
        ev,kn=signals(entry,files[tid]["files"],labels,mode.startswith("fim"))
        pred=get_predictors(cs,ev,kn)
        out.append(dict(id=tid,repo=entry["repo"],choices=cs,evidence=ev,nearest=kn,pred=pred))
    path=RESULTS/f"{tag}_{model}_{mode}_scored.jsonl"
    with path.open("w") as f:
        for row in out:write_line(f,row)
    return out

def norm(s):
    return s.strip()
def evaluate(rows,refs):
    summ=defaultdict(int)
    for row in rows:
        tid=row["id"]; gold=norm(refs[tid]["gold"]); pred=row["pred"]
        for key,c in pred.items():summ[key]+=int(norm(c)==gold)
        summ["oracle"]+=any(norm(c)==gold for c in row["choices"])
        summ["trigger"]+=bool(row["evidence"])
        if row["evidence"] and norm(pred["vote"])!=gold and gold in row["evidence"]:
            summ["recoverable_trigger"]+=1
    return dict(summ)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("model");p.add_argument("mode");p.add_argument("n",type=int)
    p.add_argument("--eval",action="store_true");args=p.parse_args()
    rows=build(args.tag,args.model,args.mode,args.n)
    if args.eval:
        print("tasks",len(rows),json.dumps(evaluate(rows,keyed(args.tag+"_references.jsonl")),sort_keys=True))

