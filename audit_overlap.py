"""Audit exact-copy exposure and disagreements on the frozen comparison."""
import argparse
import gzip
import json
from collections import Counter
from transformers import AutoTokenizer
from prepare import ASSETS,RESULTS,load_jsonl

def analyze(tag,model,baseline,method):
    refs={r["id"]:r["gold"].strip() for r in load_jsonl(RESULTS/(tag+"_references.jsonl"))}
    predictions={}
    for m in (baseline,method):
        predictions[m]={r["id"]:r["predictions"][0].strip() for r in load_jsonl(RESULTS/f"{tag}_{model}_{m}_n1.jsonl")}
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    stats={}; groups=Counter()
    with gzip.open(RESULTS/(tag+"_prompts.jsonl.gz"),"rt") as f:
        for row in map(json.loads,f):
            tid=row["id"]; gold=refs[tid]
            if any(tid not in predictions[m] for m in (baseline,method)):raise ValueError(tid)
            a,b=[row["prompts"][m] for m in (baseline,method)]
            aa,bb=[gold in tok.decode(x,clean_up_tokenization_spaces=False) for x in (a,b)]
            key="present_in_both" if aa and bb else "only_baseline" if aa else "only_method" if bb else "absent_from_both"
            v=stats.setdefault(key,Counter()); v["n"]+=1
            x=predictions[baseline][tid]==gold;y=predictions[method][tid]==gold
            v["baseline_correct"]+=x;v["method_correct"]+=y;v["gained"]+=y and not x;v["lost"]+=x and not y
            groups["identical_prompts"]+=a==b
            groups["identical_prompt_disagreements"]+=(a==b and predictions[baseline][tid]!=predictions[method][tid])
            groups["identical_prompt_net_correct"]+=int(a==b)*(int(y)-int(x))
    output={"split":tag,"model":model,"baseline":baseline,"method":method,"literal_gold_in_visible_prompt":stats,"controls":groups}
    dest=RESULTS/f"{tag}_{model}_{method}_overlap.json"
    dest.write_text(json.dumps(output,indent=2))
    print(json.dumps(output))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("model");p.add_argument("baseline");p.add_argument("method")
    a=p.parse_args();analyze(a.tag,a.model,a.baseline,a.method)

