"""Screen agreement rules on previously decoded, distinct 48-token repository views."""
from collections import Counter

from air_binding_consensus import select
from air_multimodel_table1 import references,rows,write_json
from air_output_policy import variants
from air_prefix_recovery import model_drafts
from air_score import score
from air_table1 import RESULTS,read
from air_verify_multimodel_table1 import load_definitions


def run():
    data=references("repoapi")
    known=load_definitions()
    ids=read("larger_panel_ids.json")["repoapi"]["dev"]
    report={}
    for model in read("air_unified_table.json")["table"]:
        original=model_drafts(model,"repoapi")
        opts={i:[original[i][0],original[i][1]] for i in ids}
        for label in ("air_repo_layout_iteration","air_repo_call_witness"):
            for r in rows(RESULTS/label/model/"predictions.jsonl"):
                if r["id"] in opts:
                    opts[r["id"]].append(r["text"])
        assert all(len(x)==5 for x in opts.values())
        counts=Counter(n=len(ids))
        for i,raw in opts.items():
            ref=data[i]
            m=ref["metadata"]
            defs=known[m["repository"]]
            choices=[variants(s,ref["prompt"],m["file"],defs,"",None)["repo_call"] for s in raw]
            names={s for s,paths in defs.items() if paths-{m["file"]}}
            rule=select(choices,False,names)
            em=[score(ref["groundtruth"],s) for s in choices]
            for j,x in enumerate(em):
                counts["view"+str(j)]+=x
            counts["oracle"]+=max(em)
            for arm,j in rule.items():
                counts[arm]+=em[j]
        print(model,counts,flush=True)
        report[model]=counts
    write_json(RESULTS/"air_multiview_vote_dev.json",report)


if __name__=="__main__": run()
