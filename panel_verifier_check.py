"""Compare the verifier against voting on the same candidate pool and count regressions."""
import argparse
import json
from collections import Counter
from member_gate import member
from full_score import aggregate,score_one,get_parser,eval_metric
from full_prepare import paths
from prepare import RESULTS,load_jsonl
def main(split):
    rows=load_jsonl(RESULTS/f"panel_cceval_{split}_verifier_1.jsonl")
    ids=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"][split]
    assert len(rows)==len(ids) and {r["id"] for r in rows}==set(ids)
    refs={r["metadata"]["task_id"]:r for r in load_jsonl(paths("cceval")[0])}
    eval_metric.parser=get_parser("python");scores=[]
    for r in rows:
        tid=r["id"];p=r["predictions"];votes=[p[x] for x in ("anchor","signatures_uses","budget_only","baseline")]
        counts=Counter(votes);h=member(p["signatures_uses"])
        candidates=[p[x] for x in ("signatures_uses","anchor","budget_only","baseline") if member(p[x])==h]
        choices={m:p[m] for m in ("baseline","anchor","scope_verifier")}
        choices["exact_vote"]=max(votes,key=counts.get)
        choices["same_head_vote"]=max(candidates,key=counts.get)
        cache={};s={}
        for m,t in choices.items():
            if t not in cache:cache[t]=score_one("cceval",tid,t,refs[tid])
            em,es=cache[t];s[m]=dict(em=em,es=es)
        scores.append(dict(id=tid,repo=r["repo"],scores=s))
    a=aggregate(scores,"cceval")
    def rebase(base,treatment,items):
        tmp=[dict(id=r["id"],repo=r["repo"],scores=dict(baseline=r["scores"][base],verified=r["scores"][treatment])) for r in items]
        return aggregate(tmp,"cceval")["paired_vs_baseline"]["verified"]
    correct=[r for r in scores if r["scores"]["baseline"]["em"]]
    out=dict(split=split,overall=a,verifier_vs={m:rebase(m,"scope_verifier",scores) for m in ("anchor","exact_vote","same_head_vote")},
             retained_baseline_correct_vs_anchor=rebase("anchor","scope_verifier",correct),originally_correct_n=len(correct))
    (RESULTS/f"panel_verifier_{split}_controlled.json").write_text(json.dumps(out,indent=2))
    print(split,a["methods"],out["verifier_vs"],out["retained_baseline_correct_vs_anchor"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

