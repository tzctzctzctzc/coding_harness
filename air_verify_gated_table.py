"""Score the deployed label-free retry policy and pair it with an equally equipped fixed-budget control."""
import argparse
from collections import defaultdict
from statistics import mean

from air_compare import cluster_interval
from air_multimodel_table1 import references,rows,write_json
from air_output_policy import official
from air_table1 import RESULTS,UPSTREAM,read,scorer
from air_weights import digest


def run(partial):
    refs=references("repoapi")
    manifest=read("air_run_manifest.json")
    score=scorer(manifest["author_sources"]["evaluation.py"])
    official_em=official()
    modes=["fixed48","fixed48_source","adaptive"] if partial else ["fixed48","fixed48_source","adaptive","fixed96"]
    summaries={mode:read(f"air_call_fallback_{mode}.json") for mode in modes}
    original=read("air_source_completion_table.json")
    main={}
    pooled=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for model in original:
        papers=original[model]["repoapi"]["online"]["published_reference"]
        scores={};outputs={};cost={};hashes={}
        for mode in modes:
            path=RESULTS/"air_call_fallback"/f"{model}_{mode}.jsonl.gz"
            hashes[mode]=digest(path)
            rec={r["id"]:r for r in rows(path)}
            assert set(rec)==set(refs) and all(not r["alternate"] or r["requested"] for r in rec.values())
            verified={}
            for i,r in rec.items():
                gold=refs[i]["groundtruth"]
                m=score["compute_EM"](gold,r["text"])
                s=official_em(gold,[r["text"]],1)
                assert m==r["em"] and s==r["official_em"]
                verified[i]=(m,score["compute_ES"](gold,r["text"]),*score["compute_identifier_match"](r["text"],gold),s)
            metrics=dict(zip((*UPSTREAM,"original_scorer_EM"),[100*mean(col) for col in zip(*verified.values())]))
            expected=summaries[mode]["table"][model]["full"]["source_unparsed"]
            assert abs(metrics["EM"]*16-expected["correct"])<1e-8 and abs(metrics["original_scorer_EM"]*16-expected["official_correct"])<1e-8
            scores[mode]=metrics
            outputs[mode]=rec
            cost[mode]=dict(extra_requests=sum(r["requested"] for r in rec.values()),mean_emitted=mean(r["emitted"] for r in rec.values()),
                            mean_total_input=mean(r["total_input_tokens"] for r in rec.values()),
                            max_total_model_tokens=max(r["emitted"] for r in rec.values()))
        comparisons={}
        for mode in modes:
            if mode=="adaptive": continue
            by_repo=defaultdict(lambda:[0,0])
            wins=losses=0
            for i,primary in outputs["adaptive"].items():
                base=outputs[mode][i]
                assert (base["primary_sha256"],base["alternate_sha256"])==(primary["primary_sha256"],primary["alternate_sha256"])
                delta=primary["em"]-base["em"]
                g=by_repo[primary["repo"]];g[0]+=1;g[1]+=delta
                shared=pooled[mode][primary["repo"]];shared[0]+=1;shared[1]+=delta
                wins+=delta>0;losses+=delta<0
            comparisons[mode]=dict(wins=wins,losses=losses,gain_pp=100*(wins-losses)/len(refs),repo_ci95=cluster_interval(list(by_repo.values())))
        main[model]=dict(repoeval_published=papers,repoeval=scores,repoeval_cost=cost,paired_adaptive_vs=comparisons,
                         crosscodeeval=original[model]["cceval"],predictions_sha256=hashes,
                         gain_to_paper={k:v-papers[k] for k,v in scores["adaptive"].items() if k in papers})
    macro={mode:dict(gain_pp=100*sum(delta for n,delta in groups.values())/sum(n for n,delta in groups.values()),
                     repo_ci95=cluster_interval(list(groups.values())),repositories=len(groups))
           for mode,groups in pooled.items()}
    out=dict(scorer_sha256=manifest["author_sources"]["evaluation.py"],table=main,paired_four_model_macro=macro,
             inference="No fitted ranker. When the first suggestion lacks a parseable call, try the alternative prompt and accept it only with source support.",
             budgets=dict(fixed48="Up to two 48-token generations; per-suggestion cap 48.",fixed48_source="Up to two 48-token generations with identical eligibility for source suffixes.",
                          adaptive="First generation 48 to 96, optional second up to 48; eligible source suffixes allowed.",
                          fixed96="First generation fixed at 96, same secondary up to 48, same source lookups."))
    write_json(RESULTS/("air_gated_frozen_interim.json" if partial else "air_gated_main_table.json"),out)
    for m,x in main.items():print(m,x["repoeval"]["adaptive"],x["paired_adaptive_vs"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true")
    run(p.parse_args().partial)
