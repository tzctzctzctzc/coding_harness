"""Locate which part of the completion changed when the frozen repository-context method gained or lost EM."""
import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from api_context import catalog
from full_prepare import paths, root_for
from full_score import eval_metric, get_parser, score_one
from prepare import RESULTS, load_jsonl

NAME = re.compile(r"\s*([A-Za-z_]\w*)")
def first(s):
    m = NAME.match(s)
    return m[1] if m else ""


def features():
    refs = {r["metadata"]["task_id"]:r for r in load_jsonl(paths("cceval")[0])}
    mapping = {}
    for source in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
        with gzip.open(source,"rt",encoding="utf8") as stream:
            for row in map(json.loads,stream):
                head, names = catalog(row,row["files"])
                tid=row["id"]
                gold=first(refs[tid]["groundtruth"])
                mapping[tid]=dict(has_catalog=bool(head),has_owner_match=bool(names),reference_in_owner_members=bool(gold and gold in names))
    if set(mapping)!=set(refs):
        raise ValueError("repository coverage")
    (RESULTS/"cc_member_features.json").write_text(json.dumps(mapping))
    print("prepared",len(mapping),flush=True)


def score(split):
    files={"dev":"chosen_wide","confirm":"baseline_budget_only_anchor","full":"baseline_anchor"}
    rows=load_jsonl(RESULTS/f"panel_cceval_{split}_{files[split]}.jsonl")
    refs={r["metadata"]["task_id"]:r for r in load_jsonl(paths("cceval")[0])}
    facets=json.loads((RESULTS/"cc_member_features.json").read_text())
    eval_metric.parser=get_parser("python")
    groups=defaultdict(Counter)
    for row in rows:
        tid=row["id"]; p=row["predictions"]; ref=refs[tid]
        gold=first(ref["groundtruth"]); a=first(p["anchor"]); b=first(p["baseline"])
        ea=score_one("cceval",tid,p["anchor"],ref)[0]
        eb=score_one("cceval",tid,p["baseline"],ref)[0] if p["anchor"]!=p["baseline"] else ea
        delta=ea-eb; f=facets[tid]
        labels=["all","owner_match" if f["has_owner_match"] else "no_owner_match"]
        if f["has_owner_match"]:
            labels.append("reference_member_in_catalog" if f["reference_in_owner_members"] else "reference_member_missing")
        for label in labels:
            d=groups[label];d["n"]+=1;d["baseline_em"]+=eb;d["anchor_em"]+=ea
            d["baseline_first_name"]+=bool(gold and b==gold);d["anchor_first_name"]+=bool(gold and a==gold)
            if delta:
                kind="gained" if delta==1 else "lost"
                d[kind]+=1
                same=bool(gold and a==b==gold)
                d[kind+("_same_correct_member" if same else "_different_or_missing_member")]+=1
    path=RESULTS/f"cc_member_diagnosis_{split}.json"
    path.write_text(json.dumps(groups,indent=2))
    print(json.dumps(groups),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action");a=p.parse_args()
    if a.action=="features":features()
    else:score(a.action)

