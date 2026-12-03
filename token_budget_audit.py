"""Measure realized input lengths separately from the common maximum token budget."""
import gzip
import json
import statistics
from prepare import RESULTS


def compare(file, first, second):
    with gzip.open(RESULTS/"larger_panels"/file,"rt") as stream:
        rows=list(map(json.loads,stream))
    size=[(len(r["prompts"][first]),len(r["prompts"][second])) for r in rows]
    delta=[b-a for a,b in size]
    return dict(n=len(rows),control=first,method=second,control_mean=round(statistics.mean(a for a,_ in size),1),
                method_mean=round(statistics.mean(b for _,b in size),1),same_length=delta.count(0),
                method_longer=sum(x>0 for x in delta),method_shorter=sum(x<0 for x in delta),
                median_delta=statistics.median(delta),max_abs_delta=max(map(abs,delta)),maximum=max(max(pair) for pair in size))


if __name__=="__main__":
    output={}
    for tag in ("cceval","repoapi"):
        for split in ("dev","confirm"):
            file=f"{tag}_{split}.jsonl.gz"
            output[tag+"_"+split]=compare(file,"budget_only","anchor")
    for split in ("dev","confirm"):
        output["rg1_"+split]=compare(f"cceval_{split}_rg1.jsonl.gz","rg1_budget","rg1_evidence")
    print(json.dumps(output),flush=True)
    (RESULTS/"token_budget_audit.json").write_text(json.dumps(output,indent=2))

