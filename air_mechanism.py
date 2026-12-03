"""Attribute frozen paired outcomes to observable routing decisions and post-hoc identifier exposure."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median
from air_score import ROOT,read,score

def main():
    ap=argparse.ArgumentParser();ap.add_argument("tag");ap.add_argument("split");ap.add_argument("method");a=ap.parse_args()
    raw=ROOT/"assets/test.jsonl" if a.tag=="cceval" else (ROOT/".staging/air_repoeval_inputs.jsonl" if (ROOT/".staging/air_repoeval_inputs.jsonl").exists() else ROOT/"air_repoeval_inputs.jsonl")
    rows={r["metadata"]["task_id"]:r for r in read(raw)}
    predictions=defaultdict(dict)
    for x in read(ROOT/f"results/air_predictions/{a.tag}_{a.split}.jsonl"):
        predictions[x["id"]][x["arm"]]=x["text"]
    strata=defaultdict(Counter);lengths=defaultdict(list)
    def add(label,b,m):
        c=strata[label];c["n"]+=1;c["base_correct"]+=b;c["method_correct"]+=m;c["wins"]+=m>b;c["losses"]+=m<b
    for p in sorted((ROOT/"results/air_rank_official").glob(f"{a.tag}_{a.split}_*.jsonl.gz")):
        with gzip.open(p,"rt") as f:
            for row in map(json.loads,f):
                tid=row["id"];r=rows[tid];pred=predictions[tid]
                if "air" not in pred or a.method not in pred:continue
                b=score(r["groundtruth"],pred["air"]);m=score(r["groundtruth"],pred[a.method])
                meta=row["meta"];add("all",b,m)
                add("recovered_at_least_800" if meta["original_local"]-meta["local_tokens"]>=800 else "recovered_under_800",b,m)
                add("gate_on" if meta["gate"] else "gate_off",b,m)
                lengths["air"].append(meta["tokens"]["air"]);lengths[a.method].append(meta["tokens"][a.method])
                if a.tag=="cceval" and r["prompt"].rstrip().endswith("."):
                    ident=re.match(r"\s*([A-Za-z_]\w*)",r["groundtruth"])
                    if ident:
                        target=r"\b"+re.escape(ident[1])+r"\b"
                        present=[bool(re.search(target,row["arms"][k])) for k in ("air",a.method)]
                        add("target_visibility_"+str(int(present[0]))+str(int(present[1])),b,m)
    out={"tag":a.tag,"split":a.split,"method":a.method,"strata":strata,
         "input_tokens":{k:{"median":median(v),"mean":sum(v)/len(v),"max":max(v)} for k,v in lengths.items()}}
    (ROOT/f"results/air_{a.tag}_{a.split}_{a.method}_mechanism.json").write_text(json.dumps(out,indent=1))
    print(dict(strata))
if __name__=="__main__":main()
