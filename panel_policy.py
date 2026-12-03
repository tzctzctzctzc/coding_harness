"""Route by receiver evidence, with a paired ablation for changes to argument generation."""
import argparse
import json
from collections import Counter
from member_gate import member
from prepare import RESULTS,load_jsonl
def make(split,wide):
    root=f"panel_cceval_{split}_"
    rows=load_jsonl(RESULTS/(root+"baseline_signatures_uses.jsonl"))
    protocol={r["id"]:r["predictions"]["protocol"] for r in load_jsonl(RESULTS/(root+"receiver_usage.jsonl"))}
    second={r["id"]:r["predictions"] for r in load_jsonl(RESULTS/(root+"refinements.jsonl"))} if (RESULTS/(root+"refinements.jsonl")).exists() else {}
    contexts={r["id"]:r["predictions"] for r in load_jsonl(RESULTS/(root+"anchor_budget_only.jsonl"))} if wide else {}
    for r in rows:
        p=r["predictions"];tid=r["id"];original=p["signatures_uses"]
        p["receiver_routed"]=protocol.get(tid,original)
        if tid in second:
            focus=second[tid]["targeted"];plain=second[tid]["conditioned"]
        else:focus=plain=original
        p["receiver_refined"]=protocol.get(tid,focus)
        p["receiver_consistent"]=protocol.get(tid,focus if plain.strip()==focus.strip() else original)
        if not wide:continue
        p.update(contexts[tid]);v=p["receiver_routed"];head=member(v)
        # A local-context view and a repository-evidence view must agree on a full candidate.
        # The selected member stays fixed. Use an independent argument estimate to break ties.
        evidence=p["anchor"];scope=p["budget_only"]
        if head and member(scope)==head and scope.strip()==evidence.strip():
            v=scope
        elif head and member(evidence)==head and evidence.strip()==focus.strip() and tid in second:
            v=focus
        p["context_consensus"]=v
    dest=RESULTS/(root+("chosen_wide" if wide else "chosen")+".jsonl")
    with dest.open("w") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--wide",action="store_true");a=p.parse_args();make(a.split,a.wide)

