"""Let cross-file usage override the baseline only when it changes the predicted member."""
import argparse
import json
import re
from prepare import RESULTS,load_jsonl,write_line

def member(code):
    match=re.match(r"[A-Za-z_]\w*",code.lstrip())
    return match.group() if match else ""

def route(base,proposed):
    # On agreement the baseline keeps its scope-local arguments and surrounding syntax.
    return proposed if member(proposed) and member(proposed)!=member(base) else base

def main(tag,model):
    def pred(mode):
        return {r["id"]:r["predictions"][0] for r in load_jsonl(RESULTS/f"{tag}_{model}_{mode}_n1.jsonl")}
    base=pred("left_newline");added=pred("left_newline_uses")
    if set(base)!=set(added):raise ValueError("unpaired predictions")
    path=RESULTS/f"{tag}_{model}_left_member_gate_n1.jsonl"
    with path.open("w") as f:
        for tid,text in base.items():
            write_line(f,dict(id=tid,predictions=[route(text,added[tid])]))
    print("paired routes",len(base))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("model");a=p.parse_args();main(a.tag,a.model)

