"""Compare routing policies with the same raw baseline text wherever the prompt is unchanged."""
import argparse
import json
from prepare import RESULTS, load_jsonl

def run(split):
    basefile = "panel_cceval_dev_chosen_wide.jsonl" if split=="dev" else "panel_cceval_full_baseline_anchor.jsonl"
    anchor={r["id"]:r["predictions"]["anchor"] for r in load_jsonl(RESULTS/basefile)}
    entries=load_jsonl(RESULTS/f"panel_cceval_{split}_inherited.jsonl")
    changes=json.loads((RESULTS/f"cc_inherited_{split}_coverage.json").read_text())
    types=json.loads((RESULTS/"cc_member_features.json").read_text())
    if {r["id"] for r in entries}!=set(changes):raise ValueError("missing rows")
    dest=RESULTS/f"panel_cceval_{split}_inherited_routes.jsonl"
    with dest.open("w") as f:
        for r in entries:
            tid=r["id"];a=anchor[tid]
            extended=r["predictions"]["inherited"] if changes[tid]["changed"] else a
            gated=a if types[tid]["has_owner_match"] else extended
            result=dict(anchor=a,inherited=extended,inherited_if_unresolved=gated)
            f.write(json.dumps(dict(id=tid,repo=r["repo"],predictions=result))+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

