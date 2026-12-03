"""Join published targets, fixed-pair comparisons, and the shared missing-source fallback."""
from collections import Counter
import json
from air_chunks import ROOT
from air_compare import compare
R=ROOT/"results"
def load(path):
    return json.loads(path.read_text())
def combine():
    frozen=load(R/"air_frozen_methods.json")
    missing=[json.loads(l) for l in (R/"air_missing_fallback_predictions.jsonl").read_text().splitlines()]
    expected=set(load(R/"air_source_validation.json")["missing_tasks"])
    assert {r["id"] for r in missing}==expected and all(r["output_tokens"]<=48 for r in missing)
    out={}
    for tag,method in frozen.items():
        ctrl=method["matched_control"];strong=method["strongest_control"];primary=method["primary"]
        record=dict(primary=primary,matched_control=ctrl,development_strongest_control=strong,
                    published_aircoder_r_em={"cceval":37.97,"repoapi":50.69}[tag],split={})
        for split in (["dev","confirm","full","fresh","heldrepos"]+(["newrepos"] if tag=="cceval" else [])):
            record["split"][split]={}
            for baseline in dict.fromkeys(["air",ctrl,strong,*method["arms"]]):
                if baseline==primary:continue
                path=R/f"air_{tag}_{split}_{primary}_vs_{baseline}.json"
                if split in ("heldrepos","newrepos") or not path.exists():
                    stats=compare(tag,split,primary,baseline)
                    path.write_text(json.dumps(stats,indent=2))
                else:stats=load(path)
                record["split"][split][baseline]={k:v for k,v in stats.items() if k not in ("by_repo","control","arm","split","tag")}
        full=record["split"]["full"]["air"];N=full["expected"];c=full["correct"]
        add=sum(x["em"] for x in missing) if tag=="cceval" else 0
        nmiss=len(missing) if tag=="cceval" else 0
        assert full["n"]+nmiss==N
        record["full_including_shared_fallback"]=dict(n=N,fallback_n=nmiss,fallback_correct=add,
            method_correct=c+add,method_em=100*(c+add)/N,baseline_correct=full["baseline"]+add,baseline_em=100*(full["baseline"]+add)/N,
            delta_pp=100*(c-full["baseline"])/N,gap_to_published_pp=100*(c+add)/N-record["published_aircoder_r_em"],
            strict_source_worst_case_em=100*c/N,
            strict_source_best_case_em=100*(c+nmiss)/N)
        out[tag]=record
    (R/"air_final_results.json").write_text(json.dumps(out,indent=2))
    for tag,v in out.items():print(tag,v["primary"],v["full_including_shared_fallback"])
if __name__=="__main__":combine()
