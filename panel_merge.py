"""Combine blind predictions and freeze deterministic routing on aligned source-code witnesses."""
import argparse
import gzip
import json
from difflib import SequenceMatcher
from pathlib import Path
from prepare import RESULTS,load_jsonl
from panel_clones import tokens

def first(s):
    return next((x.strip() for x in s.splitlines() if x.strip()),"")
def clone_routes(base,copied,candidates):
    original=base["baseline"];literal=copied or original
    if not candidates:return dict(clone_structural=literal,clone_supported=literal,clone_model_agreement=original)
    best=candidates[0];margin=best["score"]-candidates[1]["score"] if len(candidates)>1 else 10.
    reliable=(best["run"]>=2 and best["nt"]>=13 and margin>=.34) or (best["run"]>=3 and best["nt"]>=16) or (best["sites"]>=2 and best["nt"]>=14 and margin>=.28)
    hard=best["raw"] if reliable else literal
    mt=tokens(first(original));scored=[]
    for c in candidates:
        ct=tokens(first(c["raw"]));sim=SequenceMatcher(None,ct,mt,autojunk=False).ratio()
        if len(ct)<4:continue
        if sim<.60 or c["nt"]<8:continue
        scored.append((c["score"]+sim*2,sim,c))
    scored.sort(key=lambda x:-x[0])
    supported=hard
    if not reliable and not copied and scored:
        _,sim,c=scored[0]
        if (c["run"]>=2 or c["sites"]>=2) and sim>=.72:supported=c["raw"]
    gated=original
    if scored:
        _,sim,c=scored[0]
        if (sim>=.72 and c["run"]>=2 and c["nt"]>=10) or (c["sites"]>=2 and sim>=.65 and c["nt"]>=14):
            gated=c["raw"]
    return dict(clone_structural=hard,clone_supported=supported,clone_model_agreement=gated)
def main(tag,split):
    if tag=="repoapi":
        rows=load_jsonl(RESULTS/f"panel_repoapi_{split}_baseline.jsonl")
        with gzip.open(RESULTS/"larger_panels"/f"repoapi_{split}.jsonl.gz","rt") as f:copies={r["id"]:r["copy"] for r in map(json.loads,f)}
        candidates={r["id"]:r["candidates"] for r in load_jsonl(RESULTS/f"clones_repoapi_{split}.jsonl")}
        for r in rows:
            p=r["predictions"];copy=copies[r["id"]]
            p["baseline_copy"]=copy or p["baseline"]
            p.update(clone_routes(p,copy,candidates[r["id"]]))
    else:
        rows=load_jsonl(RESULTS/f"panel_cceval_{split}_baseline_signatures_uses.jsonl")
        more={r["id"]:r["predictions"] for r in load_jsonl(RESULTS/f"panel_cceval_{split}_refinements.jsonl")}
        for r in rows:
            p=r["predictions"]
            for name in ("conditioned","targeted"):p[name]=more.get(r["id"],{}).get(name,p["signatures_uses"])
            # Two independent, member-conditioned passes can veto an uncertain rewrite.
            p["agreed_refinement"]=p["targeted"] if p["targeted"].strip()==p["conditioned"].strip() else p["signatures_uses"]
    out=RESULTS/f"panel_{tag}_{split}_merged.jsonl"
    with out.open("w") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("split");a=p.parse_args();main(a.tag,a.split)

