"""Hold every local token and the exact number of cross-file tokens fixed for each paired task."""
import gzip
import json
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare import ASSETS,RESULTS
from full_prepare import paths


def equalize(control, method, marker):
    def position(seq):
        return next(i for i in range(len(seq)-len(marker),0,-1) if seq[i:i+len(marker)]==marker)
    j, k = position(control), position(method)
    if k < j:
        raise ValueError("candidate cross-file context shorter than control")
    return method[:j] + control[j:]


def build(tag):
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    filenames={}
    for p in paths(tag)[1]:
        for r in pq.read_table(p,columns=["task_id","path"]).to_pylist():
            filenames[r["task_id"]]=r["path"]
    d=RESULTS/"larger_panels"
    audit={}
    for label,first,second,method in [("","budget_only","anchor","exact_anchor")]+([("_rg1","rg1_budget","rg1_evidence","exact_rg1")] if tag=="cceval" else []):
        for split in ("dev","confirm"):
            key=f"{tag}_{split}{label}"
            n=changed=0
            with gzip.open(d/(key+".jsonl.gz"),"rt") as src,gzip.open(d/(key+"_exact.jsonl.gz"),"wt") as out:
                for row in map(json.loads,src):
                    r=row["prompts"]; a,b=r[first],r[second]
                    marker=tok.encode("\n\n# file path: "+filenames[row["id"]]+"\n\n",add_special_tokens=False)
                    candidate=equalize(a,b,marker)
                    out.write(json.dumps(dict(id=row["id"],repo=row["repo"],prompts={method:candidate,first:a}),separators=(",",":"))+"\n")
                    changed+=candidate!=b;n+=1
            audit[key]=dict(n=n,additional_prompts=changed)
    (RESULTS/f"{tag}_exact_input_audit.json").write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)


if __name__=="__main__":
    import sys
    build(sys.argv[1])

