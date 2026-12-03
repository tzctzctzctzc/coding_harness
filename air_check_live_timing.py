"""Pair live requests with archived outcomes and recompute latency quantiles from recorded times."""
import argparse
from collections import Counter
from statistics import mean

import numpy as np

from air_multimodel_table1 import rows,references,write_json
from air_score import score
from air_table1 import RESULTS,read


def check(model):
    folder=RESULTS/"air_timing_study"/model
    data=read(f"air_timing_study/{model}/paired64.json")
    refs=references("repoapi")
    assert data["concurrency"]==4 and not data["prefix_caching"]
    frozen={m:{r["id"]:r for r in rows(RESULTS/"air_call_fallback"/f"{model}_{mode}.jsonl.gz")}
            for m,mode in (("adaptive_retry","adaptive"),("fixed96_retry","fixed96"))}
    table={}
    groups={}
    for arm,summary in data["summary"].items():
        records=[r for r in data["records"] if r["arm"]==arm]
        assert len(records)==len({r["id"] for r in records})==64 and len({r["repo"] for r in records})==8
        assert all(r["em"]==score(refs[r["id"]]["groundtruth"],r["text"]) for r in records)
        assert abs(mean(r["emitted"] for r in records)-summary["mean_model_tokens"])<1e-8
        seconds=[r["seconds"] for r in records]
        assert abs(float(np.percentile(seconds,50))-summary["p50_s"])<1e-6
        assert abs(float(np.percentile(seconds,95))-summary["p95_s"])<1e-6
        groups[arm]={r["id"] for r in records}
        t=dict(summary)
        if arm in frozen:
            pairs=Counter()
            for r in records:
                sim=frozen[arm][r["id"]]
                pairs.update(same_text=int(r["text"]==sim["text"]),same_em=int(r["em"]==sim["em"]),
                             same_retry_decision=int(r["requested"]==sim["requested"]),
                             same_secondary_accepted=int(r["alternate_selected"]==sim["alternate"]),
                             live_correct=r["em"],replay_correct=sim["em"])
            t["full_run_comparison"]=pairs
        table[arm]=t
    assert all(v==groups["adaptive"] for v in groups.values())
    open_set=set(read("larger_panel_ids.json")["repoapi"]["dev"]+read("larger_panel_ids.json")["repoapi"]["confirm"])
    assert not groups["adaptive"]&open_set
    write_json(folder/"paired64_checked.json",dict(model=model,concurrency=4,index_build_seconds=data["prepared_repository_seconds"],
        prepared_prompt_to_response=table))
    for arm,t in table.items(): print(arm,round(t["p50_s"],3),round(t["p95_s"],3),t.get("full_run_comparison",{}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");check(p.parse_args().model)
