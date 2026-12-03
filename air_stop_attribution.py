"""Audit which emitted-length strata contribute the paired 48-to-adaptive gain."""
import json
from collections import Counter, defaultdict
from zipfile import ZipFile

from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_score import score
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


def baseline(model):
    if model=="Qwen2.5-Coder-7B":
        path=RESULTS/"air_dual_evidence.zip"
        item="air_method_trials/full_upstream/repoapi_full.jsonl"
        arm="long_local_native"
    else:
        path=RESULTS/"air_table1_v1_evidence.zip"
        item=f"results/air_multimodel_table1/{model}/predictions.jsonl"
        arm="harness" if model=="Qwen2.5-Coder-3B" else "air"
    with ZipFile(path) as z, z.open(item) as stream:
        return {r["id"]: r for r in map(json.loads,stream)
                if r.get("tag","repoapi")=="repoapi" and r["arm"]==arm}


def main():
    data=references("repoapi")
    known=load_definitions()
    table=read("air_unified_table.json")["table"]
    out={}
    for model in table:
        control=baseline(model)
        groups=defaultdict(Counter)
        seen=set()
        for row in rows(RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl"):
            tid=row["id"]
            assert tid not in seen and row["prompt_sha256"]==control[tid]["sha256"]
            seen.add(tid)
            ref=data[tid]
            m=ref["metadata"]
            target=ref["groundtruth"]
            em=[]
            for text in (control[tid]["text"],row["text"]):
                candidate=variants(text,ref["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
                em.append(score(target,candidate))
            old,new=em
            k="continued" if row["emitted_tokens"]>48 else "closed_before_48" if row["stop"]=="closed_call" and row["emitted_tokens"]<48 else "other"
            c=groups[k]
            c.update(n=1,control=old,online=new,wins=int(new>old),losses=int(old>new),
                     original_tokens=control[tid]["generated_tokens"],emitted=row["emitted_tokens"])
        assert seen==set(data)==set(control)
        expected=table[model]["repoapi"]
        for key,arm in (("control","same_prompt_fixed_48"),("online","method")):
            assert abs(sum(c[key] for c in groups.values())/len(seen)*100-expected[arm]["EM"])<1e-6
        out[model]=dict(groups)
    write_json(RESULTS/"air_stop_attribution.json",out)
    for model,g in out.items():
        print(model,{k:(c["n"],c["wins"],c["losses"],c["emitted"]-c["original_tokens"]) for k,c in g.items()})


if __name__=="__main__":
    main()
