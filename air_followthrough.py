"""Finish the frozen comparison in order, while preparing only blind inputs in parallel."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from air_chunks import ROOT,CACHE,dataset
from air_next_stage import call
from air_routes import dependencies
R=ROOT/"results"

def wait_for(pid):
    while Path(f"/proc/{pid}").exists():time.sleep(8)

def rows_ready(tag,split):
    ds=dataset(tag)
    ids=set(json.loads((R/"larger_panel_ids.json").read_text())[tag].get(split,[]))
    repos={r["metadata"]["repository"] for r in ds if (split=="full" or r["metadata"]["task_id"] in ids) and (CACHE/(r["metadata"]["repository"]+".pkl.gz")).exists()}
    return all((R/"air_rank_official"/f"{tag}_{split}_{repo}.jsonl.gz").is_file() for repo in repos)

def rank_full(tag,prior):
    wait_for(prior)
    if not rows_ready(tag,"confirm"):
        call(f"confirm_rank_retry_{tag}","air_rank.py",tag,"confirm","--wait-df")
    if rows_ready(tag,"full"):return
    while not (R/f"air_df_{tag}.jsonl").exists():time.sleep(8)
    call(f"official_rank_{tag}_full","air_rank.py",tag,"full","--wait-df")
    if not rows_ready(tag,"full"):raise ValueError(("incomplete full ranking",tag))

def score_split(split,sel,frozen):
    for tag,arms in sel.items():
        call(f"score_{tag}_{split}","air_score.py",tag,split,"--arms",",".join(arms))
        primary=frozen[tag]["primary"]
        for part in ([split,"fresh"] if split=="full" else [split]):
            for ctrl in dict.fromkeys(["air",frozen[tag]["matched_control"],frozen[tag]["strongest_control"]]):
                call(f"paired_{tag}_{part}_{ctrl}","air_compare.py",tag,part,primary,ctrl)

def pack_and_run(split,sel):
    sel={tag:dependencies(tag,arms) for tag,arms in sel.items()}
    if any(any(a.startswith(("compact_","matched_compact_","typed_fim_","witness_","typed_witness_","analogy_fim")) for a in arms) for arms in sel.values()):
        call(f"compact_pack_{split}","air_compact.py",split,"--pack-only")
    for tag,arms in sel.items():
        if "matched_compact_air" in arms:
            call(f"equal_pack_{tag}_{split}","air_equal_compact.py",split,tag)
    if any(a in {"source_native","native_air","native_joint"} for a in sel["cceval"]):
        call(f"native_pack_{split}","air_native.py",split)
    if any(any(a.startswith("analogy_") for a in arms) for arms in sel.values()):
        call(f"analogy_prepare_{split}","air_analogy.py",split,"--jobs","2")
    call(f"frozen_generation_{split}","air_study.py",split,f"results/air_{split}_selection.json")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("gpu_stage",type=int);p.add_argument("cross_confirm",type=int);p.add_argument("repo_confirm",type=int)
    args=p.parse_args()
    with ThreadPoolExecutor(2) as pool:
        workers=[pool.submit(rank_full,tag,pid) for tag,pid in (("cceval",args.cross_confirm),("repoapi",args.repo_confirm))]
        wait_for(args.gpu_stage)
        audit=R/"air_upstream_decode_audit.json"
        if not audit.exists():
            try:call("upstream_decode","air_upstream_decode.py")
            except subprocess.CalledProcessError:
                print("upstream default engine failed, preserving eager protocol for every paired arm",flush=True)
        if not (R/"air_expanded_selection.json").is_file():
            call("shortlist","air_freeze.py","expand")
        else:
            shortlist=json.loads((R/"air_expanded_selection.json").read_text())
            screened=json.loads((R/"air_development_screen.json").read_text())
            assert shortlist=={tag:record["expanded"] for tag,record in screened.items()}
        call("expanded_dev","air_study.py","dev","results/air_expanded_selection.json")
        call("freeze","air_freeze.py","freeze")
        sel=json.loads((R/"air_confirm_selection.json").read_text())
        frozen=json.loads((R/"air_frozen_methods.json").read_text())
        score_split("dev",sel,frozen)
        os.environ["AIR_EXECUTION"]="upstream" if audit.exists() else "eager"
        for tag in sel:
            if not rows_ready(tag,"confirm"):raise ValueError(("incomplete confirmation ranking",tag))
        pack_and_run("confirm",sel);score_split("confirm",sel,frozen)
        for worker in workers:worker.result()
        pack_and_run("full",sel);score_split("full",sel,frozen)
        if not (R/"air_missing_fallback_predictions.jsonl").exists():call("missing_fallback","air_missing.py")
        print("FINISHED frozen development, confirmation, full run and source-failure fallback",flush=True)
if __name__=="__main__":main()
