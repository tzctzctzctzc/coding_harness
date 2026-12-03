"""Report prespecified, paired controls and repository-level uncertainty for the selected single-pass method."""
import argparse
import json
from collections import Counter
from full_prepare import paths,root_for
from full_score import aggregate,score_one,get_parser,eval_metric
from prepare import RESULTS,load_jsonl
def compare(split):
    names={"dev":"chosen_wide","confirm":"baseline_budget_only_anchor","full":"baseline_anchor"}
    data=load_jsonl(RESULTS/f"panel_cceval_{split}_{names[split]}.jsonl")
    raw={r["metadata"]["task_id"]:r for r in load_jsonl(paths("cceval")[0])}
    plan=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]
    expected=set(plan[split]) if split!="full" else set(raw)
    if len(data)!=len(expected) or {r["id"] for r in data}!=expected:raise ValueError("unpaired or incomplete set")
    eval_metric.parser=get_parser("python");scores=[]
    for r in data:
        tid=r["id"];p=r["predictions"];cache={}
        args={}
        for m in ("baseline","budget_only","anchor"):
            if m not in p:continue
            if p[m] not in cache:cache[p[m]]=score_one("cceval",tid,p[m],raw[tid])
            em,es=cache[p[m]];args[m]=dict(em=em,es=es)
        scores.append(dict(id=tid,repo=raw[tid]["metadata"]["repository"],scores=args))
    out=dict(split=split,official_metric="CrossCodeEval Python exact match",primary=aggregate(scores,"cceval"))
    if "budget_only" in scores[0]["scores"]:
        paired=[dict(id=r["id"],repo=r["repo"],scores=dict(baseline=r["scores"]["budget_only"],anchor=r["scores"]["anchor"])) for r in scores]
        out["vs_same_budget_only"]=aggregate(paired,"cceval")["paired_vs_baseline"]["anchor"]
    if split=="full":
        by_id={r["id"]:r["predictions"] for r in data}
        agreement={}
        for panel,name in (("dev","chosen_wide"),("confirm","baseline_budget_only_anchor")):
            older=load_jsonl(RESULTS/f"panel_cceval_{panel}_{name}.jsonl")
            agreement[panel]={"n":len(older),**{m:sum(r["predictions"][m]==by_id[r["id"]][m] for r in older) for m in ("baseline","anchor")}}
        out["archived_panel_raw_prediction_agreement"]=agreement
        exposure=json.loads((root_for("cceval")/"literal_exposure.json").read_text())
        out["no_literal_target_in_other_allowed_files"]=aggregate([r for r in scores if not exposure[r["id"]]],"cceval")
        old=json.loads((RESULTS/"manifest.json").read_text());ex=set(old["dev"]+old["hold"]+plan["confirm"])
        priorrepos={raw[t]["metadata"]["repository"] for t in ex}
        out["outside_development_and_replication_ids"]=aggregate([r for r in scores if r["id"] not in ex],"cceval")
        out["outside_development_and_replication_repositories"]=aggregate([r for r in scores if r["repo"] not in priorrepos],"cceval")
        previously_scored={r["id"] for p in root_for("cceval").glob("*_scored_*.jsonl") for r in load_jsonl(p)}
        all_prior=ex|previously_scored
        prior_repos={raw[t]["metadata"]["repository"] for t in all_prior}
        out["excluding_all_previous_scored_task_ids"]=aggregate([r for r in scores if r["id"] not in all_prior],"cceval")
        out["excluding_all_previous_scored_repository_ids"]=aggregate([r for r in scores if r["repo"] not in prior_repos],"cceval")
    dest=RESULTS/f"panel_cc_{split}_primary.json";dest.write_text(json.dumps(out,indent=2))
    print(dest,json.dumps(out),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");compare(p.parse_args().split)

