"""Paired, counterbalanced wall-time measurements with identical prepared prompts."""
import argparse
import asyncio
from collections import defaultdict
import hashlib
from statistics import mean
from time import perf_counter

from air_call_suffix import SourceIndex
from air_call_validation import UseSites,alternate_prompts
from air_grounded_completion import GroundedCompletion
from air_chunks import STAGE
from air_multimodel_table1 import references,write_json
from air_repo_layout_iteration import weights,definitions
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read
from zipfile import ZipFile


async def run(model):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    token=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    start=perf_counter()
    data=references("repoapi")
    defs=definitions(data)
    corpus={};uses={}
    with ZipFile(STAGE/"air_repoeval_official.zip") as archive:
        for repo in defs:
            items=[dict(path=p.split("/",1)[1],text=archive.read(p).decode("utf8",errors="replace"))
                   for p in archive.namelist() if p.startswith(repo+"/") and p.endswith(".py")
                   and not p.endswith("/config_batch_dict.py")]
            corpus[repo],uses[repo]=SourceIndex(items),UseSites(items)
    index_seconds=perf_counter()-start
    entries={i:r for i,arm,r in prompts(model) if arm=="selected"}
    alternatives=alternate_prompts(model)
    sampled=defaultdict(list)
    panel=read("larger_panel_ids.json")["repoapi"]
    blocked=set(panel["dev"]+panel["confirm"])
    for i,ref in data.items():
        if i not in blocked: sampled[ref["metadata"]["repository"]].append(i)
    key=lambda i:hashlib.sha256(("timing-96-48/"+i).encode()).hexdigest()
    ids=sorted((i for group in sampled.values() for i in sorted(group,key=key)[:8]),key=key)
    assert len(ids)==64 and len(sampled)==8
    modes=("fixed48","fixed96","adaptive","fixed96_retry","adaptive_retry")
    engine=AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(weights(model)),dtype="bfloat16",max_model_len=10000,
               gpu_memory_utilization=.88,max_num_seqs=32,disable_log_stats=True,enable_prefix_caching=False))
    harness=GroundedCompletion(engine,token,defs,corpus,uses)
    async def one(i,arm,tag):
        ref=data[i]
        meta=ref["metadata"]
        result=await harness.complete(meta["repository"],meta["file"],ref["prompt"],entries[i]["prompt"],
                                      alternatives[i]["prompt"],arm,tag+"/"+arm+"/"+i)
        return dict(id=i,arm=arm,repo=meta["repository"],em=score(ref["groundtruth"],result["text"]),**result)
    try:
        warm=sorted(blocked,key=key)[:4]
        await asyncio.gather(*(one(i,"fixed96","warm") for i in warm))
        records=[];waves=[]
        for j in range(0,len(ids),4):
            batch=ids[j:j+4]
            offset=(j//4)%len(modes)
            order=modes[offset:]+modes[:offset]
            for arm in (order if (j//4//len(modes))%2==0 else order[::-1]):
                begin=perf_counter()
                batch_records=await asyncio.gather(*(one(i,arm,"measured") for i in batch))
                waves.append(dict(mode=arm,ids=batch,seconds=perf_counter()-begin))
                records.extend(batch_records)
            print(model,j+4,"paired requests",flush=True)
        def percentile(values,p):
            values=sorted(values); at=(len(values)-1)*p; k=int(at)
            return values[k]+(at-k)*(values[min(k+1,len(values)-1)]-values[k])
        summary={}
        for arm in modes:
            r=[v for v in records if v["arm"]==arm]
            assert {x["id"] for x in r}==set(ids)
            seconds=[x["seconds"] for x in r]
            summary[arm]=dict(n=len(r),p50_s=percentile(seconds,.5),p95_s=percentile(seconds,.95),
                              mean_ttft_s=mean(x["ttft"] for x in r),mean_model_tokens=mean(x["emitted"] for x in r),
                              requests_per_second=len(r)/sum(x["seconds"] for x in waves if x["mode"]==arm),
                              mean_source_s=mean(x["source_seconds"] for x in r),correct=sum(x["em"] for x in r),
                              extra_requests=sum(x["requested"] for x in r),alternate_selected=sum(x["alternate_selected"] for x in r))
        dest=RESULTS/"air_timing_study"/model
        dest.mkdir(exist_ok=True,parents=True)
        write_json(dest/"paired64.json",dict(summary=summary,prepared_repository_seconds=index_seconds,
                   prefix_caching=False,concurrency=4,records=records,waves=waves))
        print(model,summary,flush=True)
    finally:
        engine.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    asyncio.run(run(p.parse_args().model))
