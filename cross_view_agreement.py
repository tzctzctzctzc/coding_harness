"""Test whether an independent retriever and open model can arbitrate between two 7B completions."""
import argparse
import json
from prepare import RESULTS,load_jsonl


def run(split):
    source = "chosen_wide" if split == "dev" else "baseline_budget_only_anchor"
    primary = load_jsonl(RESULTS/f"panel_cceval_{split}_{source}.jsonl")
    other = {r["id"]:r["predictions"] for r in load_jsonl(RESULTS/"qwen15_utf8_f16"/f"panel_cceval_{split}_transfer.jsonl")}
    records=[]
    for r in primary:
        a=r["predictions"]["anchor"]
        b=r["predictions"]["budget_only"]
        p=other[r["id"]]
        agrees = b.strip()==p["rg1_evidence"].strip() and bool(b.strip())
        backs_both = agrees and b.strip()==p["rg1_budget"].strip()
        records.append(dict(id=r["id"],repo=r["repo"],predictions=dict(
            cross_agreement=b if agrees else a,
            strict_agreement=b if backs_both else a,
            anchor=a)))
    out=RESULTS/f"panel_cceval_{split}_cross_view.jsonl"
    with out.open("w") as f:
        for row in records:
            f.write(json.dumps(row)+"\n")
    print(split,{m:sum(r["predictions"][m]!=r["predictions"]["anchor"] for r in records) for m in ("cross_agreement","strict_agreement")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

