"""Build larger development panels and repository-disjoint replications from official benchmark IDs."""
import gzip
import json
import random
import sys
from pathlib import Path
from prepare import ASSETS,RESULTS,load_jsonl
from full_prepare import paths,root_for

def create():
    old=json.loads((RESULTS/"manifest.json").read_text())
    cc=load_jsonl(paths("cceval")[0])
    cm={r["metadata"]["task_id"]:r["metadata"]["repository"] for r in cc}
    dev=list(old["hold"])+list(old["dev"][:112]);seen=set(old["hold"]+old["dev"])
    excluded={cm[i] for i in seen}
    # Exclude previously generated initial full shards from new replication cases as well.
    already={r["id"] for p in root_for("cceval").glob("7B_pred_*.jsonl") for r in load_jsonl(p)}
    candidates=[i for i,r in cm.items() if r not in excluded and i not in already]
    random.Random(851227).shuffle(candidates)
    if len(candidates)<256:raise ValueError(("new-repo records",len(candidates)))
    cf=candidates[:256];assert not {cm[i] for i in dev}&{cm[i] for i in cf}
    repo=load_jsonl(paths("repoapi")[0]);groups={}
    for r in repo:
        tid=r["metadata"]["task_id"];groups.setdefault(tid.split("/")[0],[]).append(tid)
    devrepos=["huggingface_diffusers","awslabs_fortuna","google_vizier","pytorch_rl"]
    rv=[];rc=[]
    for k,items in sorted(groups.items()):
        items=sorted(items);random.Random("851227-"+k).shuffle(items)
        if k in devrepos:rv.extend(items[:128])
        else:rc.extend(items[:64])
    for arr in (rv,rc):random.Random(6718).shuffle(arr)
    return {"cceval":{"dev":dev,"confirm":cf},"repoapi":{"dev":rv,"confirm":rc}}

def pack(refs,tag,split):
    wanted=refs[tag][split]; ids=set(wanted);items={}
    for p in sorted(root_for(tag).glob("prompts_*.jsonl.gz")):
        with gzip.open(p,"rt") as f:
            for line in f:
                r=json.loads(line)
                if r["id"] in ids:items[r["id"]]=r
    if set(items)!=ids:raise ValueError((tag,split,len(items),len(wanted)))
    # Some repository exports include more history than the official visible prompt.
    # Rebuild the affected records before writing the independent replication panel.
    if tag=="repoapi":
        from transformers import AutoTokenizer
        from full_pack import make
        tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
        official={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
        for p in sorted(root_for(tag).glob("features_*.jsonl.gz")):
            with gzip.open(p,"rt",encoding="utf8") as f:
                for r in map(json.loads,f):
                    tid=r["id"]
                    if tid in ids and r["left"]!=official[tid]:
                        r["left"]=official[tid]
                        items[tid]=make(tok,r,tag)
    d=RESULTS/"larger_panels";d.mkdir(exist_ok=True)
    dest=d/f"{tag}_{split}.jsonl.gz"
    with gzip.open(dest,"wt",compresslevel=5) as f:
        for tid in wanted:f.write(json.dumps(items[tid],separators=(",",":"))+"\n")
    print(tag,split,len(wanted),len({r["repo"] for r in items.values()}),dest.stat().st_size,flush=True)
if __name__=="__main__":
    p=RESULTS/"larger_panel_ids.json"
    if p.exists():plan=json.loads(p.read_text())
    else:plan=create();p.write_text(json.dumps(plan,indent=1))
    for t in ("cceval","repoapi"):
        for s in ("dev","confirm"):pack(plan,t,s)

