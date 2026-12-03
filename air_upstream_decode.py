"""Rerun fixed development cases through the unmodified author's Generator with its default execution engine."""
import gzip
import hashlib
import json
import sys
from air_chunks import ROOT,STAGE,dataset
from air_score import score
sys.path.insert(0,str(STAGE/"AIRCoder/src"))
from generator import Generator

def main():
    plan=json.loads((ROOT/"results/larger_panel_ids.json").read_text());batches={}
    for tag in ("cceval","repoapi"):
        ds={r["metadata"]["task_id"]:r["groundtruth"] for r in dataset(tag)}
        old={r["id"]:r for r in map(json.loads,(ROOT/f"results/air_predictions/{tag}_dev.jsonl").read_text().splitlines()) if r["arm"]=="air"}
        ids=[i for i in plan[tag]["dev"] if i in old][:48];inputs={}
        for p in (ROOT/"results/air_rank_official").glob(f"{tag}_dev_*.jsonl.gz"):
            with gzip.open(p,"rt") as f:
                for r in map(json.loads,f):
                    if r["id"] in ids:inputs[r["id"]]=r["arms"]["air"]
        assert set(ids)==set(inputs)
        batches[tag]=[(i,inputs[i],old[i]["text"],ds[i]) for i in ids]
    gen=Generator(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    if gen.backend!="vllm":raise RuntimeError("upstream default vLLM unavailable; see the upstream fallback message")
    details=[];summary={}
    for tag,rows in batches.items():
        preds=gen.generate([r[1] for r in rows],max_new_tokens=48)
        for (i,prompt,eager,truth),default in zip(rows,preds):
            details.append(dict(tag=tag,id=i,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),eager=eager,upstream_default=default,
                              same_text=eager==default,eager_em=score(truth,eager),upstream_em=score(truth,default)))
        now=[r for r in details if r["tag"]==tag]
        summary[tag]=dict(n=len(now),same_text=sum(r["same_text"] for r in now),
            same_em=sum(r["eager_em"]==r["upstream_em"] for r in now),eager_correct=sum(r["eager_em"] for r in now),upstream_correct=sum(r["upstream_em"] for r in now))
    (ROOT/"results/air_upstream_decode_audit.json").write_text(json.dumps(dict(summary=summary,details=details),indent=2))
    print(summary)
if __name__=="__main__":main()
