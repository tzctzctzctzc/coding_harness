"""Run the released UniXcoder RG1 retrieval with the same generator, visible context, and budget rules."""
import argparse
import gzip
import json
import tarfile
from transformers import AutoTokenizer
from full_pack import make
from equal_input import equalize
from full_prepare import paths,root_for
from prepare import ASSETS,RESULTS,load_jsonl

def main(full=False):
    ids=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]
    if full:
        ids={"full":[r["metadata"]["task_id"] for r in load_jsonl(paths("cceval")[0])]}
    wanted=set().union(*ids.values()) if full else set(ids["dev"]+ids["confirm"])
    sources={}
    with tarfile.open(ASSETS.parent/".staging"/"canonical_crosscodeeval_data.tar.xz",mode="r|xz") as archive:
        for entry in archive:
            if entry.name!="python/line_completion_rg1_unixcoder_cosine_sim.jsonl":continue
            for line in archive.extractfile(entry):
                record=json.loads(line);tid=record["metadata"]["task_id"]
                if tid in wanted:sources[tid]=(record["prompt"],record["crossfile_context"]["text"])
            break
    if set(sources)!=wanted:raise ValueError("official RG1 coverage")
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B");packed={}
    for source in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
        with gzip.open(source,"rt",encoding="utf8") as stream:
            for r in map(json.loads,stream):
                tid=r["id"]
                if tid not in wanted:continue
                left,context=sources[tid]
                if r["left"]!=left:raise ValueError(tid)
                r["context"]=context
                p=make(tok,r,"cceval")["prompts"]
                modes=dict(rg1=p["baseline"],rg1_budget=p["budget_only"],rg1_evidence=p["anchor"])
                if full:
                    marker=tok.encode("\n\n# file path: "+r["path"]+"\n\n",add_special_tokens=False)
                    modes=dict(rg1_budget=p["budget_only"],exact_rg1=equalize(p["budget_only"],p["anchor"],marker))
                packed[tid]=dict(id=tid,repo=r["repo"],prompts=modes)
    if set(packed)!=wanted:raise ValueError("packed coverage")
    for split in (("full",) if full else ("dev","confirm")):
        suffix="_exact" if full else ""
        dest=RESULTS/"larger_panels"/f"cceval_{split}_rg1{suffix}.jsonl.gz"
        temp=dest.with_suffix(".tmp")
        with gzip.open(temp,"wt") as out:
            for tid in ids[split]:out.write(json.dumps(packed[tid],separators=(",",":"))+"\n")
        temp.replace(dest)
        print(split,len(ids[split]),dest.stat().st_size,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    main(p.parse_args().full)

