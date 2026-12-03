"""Remove only the matched-prefix examples while holding the original token budget rule fixed."""
import argparse
import gzip
import json
from transformers import AutoTokenizer
from api_context import catalog
from pack_prompts import add_examples
from full_prepare import root_for
from prepare import ASSETS,RESULTS
def run(split):
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    d=RESULTS/"larger_panels"
    with gzip.open(d/f"cceval_{split}.jsonl.gz","rt") as f:packed={r["id"]:r for r in map(json.loads,f)}
    enc=lambda s:tok.encode(s,add_special_tokens=False);new=0
    dest=d/f"cceval_{split}_ablation.jsonl.gz"
    with gzip.open(dest,"wt") as out:
        for file in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
            with gzip.open(file,"rt",encoding="utf8") as f:
                for r in map(json.loads,f):
                    if r["id"] not in packed:continue
                    row=packed[r["id"]];ps=row["prompts"];b=ps["baseline"]
                    if ps["signatures_uses"]==b:ids=ps["budget_only"]
                    else:
                        head,names=catalog(r,r["files"],False);uses=add_examples(r,r["files"],head,names,False) if head else ""
                        path=enc("\n\n# file path: "+r["path"]+"\n\n");local=enc(r["left"])
                        limit=min(1536,max(512,2038-len(path)-4-min(len(local),1400)))
                        cross=enc((uses+"\n\n"+r["context"])[:limit*10])[:limit] if uses else enc(r["context"][:15360])[:limit]
                        ids=b[:1]+cross+path+local[-max(1,2038-len(cross)-len(path)-4):]+b[-3:]
                    new+=int(ids not in ps.values())
                    out.write(json.dumps(dict(id=r["id"],repo=r["repo"],prompts=dict(no_mirrors=ids)))+"\n")
    print("new prompts",new,"of",len(packed),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

