"""Prepare every official example in fixed order, with reusable, atomic retrieval shards."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import pyarrow.parquet as pq
from prepare import ASSETS, RESULTS,load_jsonl

def root_for(tag):
    return RESULTS/("full_"+tag)
def paths(tag):
    if tag=="cceval":return ASSETS/"test.jsonl",[ASSETS/"test.parquet"]
    d=ASSETS/"repoeval_api";return d/"test.jsonl",[d/"test_0.parquet",d/"test_1.parquet"]

def source_rows(tag):
    _,ps=paths(tag)
    for p in ps:
        for b in pq.ParquetFile(p).iter_batches(batch_size=12):
            yield from b.to_pylist()

def cache_previous(tag):
    if tag!="cceval":return {}
    return {r["id"]:r for k in ["dev","hold"] for r in load_jsonl(RESULTS/(k+"_inputs.jsonl"))}

def inputs(block,meta,previous,ranker,verify):
    from bm25 import TaskSpecificBM25
    from datasets import CodeBlock,Example
    rows=[];examples=[];ids=[]; pending={}
    for r in block:
        tid=r["task_id"];m=meta[tid]["metadata"]
        repo=m.get("repository") or tid.split("/")[0]
        path=str(r["path"]).replace("\\","/").strip("/")
        name=m.get("file") or "/".join(m.get("fpath_tuple",[repo,path])[1:])
        name=str(name).replace("\\","/").lstrip("/")
        fs=[x for x in r["crossfile_context"] if x["text"] and x["path"] and x["path"].replace("\\","/").lstrip("/") not in (path,name) and not x["path"].replace("\\","/").endswith("/"+name)]
        row=dict(id=tid,repo=repo,path=r["path"],left=r["left_context"],right=r["right_context"],files=fs)
        if tid in previous and not verify:
            row["context"]=previous[tid]["context"]
        else:
            blocks=[CodeBlock(x["path"],f"file path: {x['path']}\nlines: 0-{len(x['text'].splitlines())}",x["text"],"python","") for x in fs]
            examples.append(Example(tid,r["path"],r["left_context"],r["right_context"],blocks,"","python"));ids.append(tid);pending[tid]=row
        rows.append(row)
    if examples:
        bm=TaskSpecificBM25.__new__(TaskSpecificBM25);bm.args=SimpleNamespace(enable_fixed_block=False);bm.bm25_indices={};bm.code_blocks={}
        for tid,blocks,index in TaskSpecificBM25._process_batch(examples,False):
            bm.bm25_indices[tid]=index;bm.code_blocks[tid]=blocks
        queries=["\n".join([line for line in e.left_context.split("\n") if line.strip()][-20:]) for e in examples]
        candidates=bm.query(ids,queries,topk=100)
        for c in candidates:c.append(CodeBlock("","Don't need cross file context for completion","","python",""))
        ranked=ranker.retrieve(queries,candidates,10)
        for tid,group in zip(ids,ranked):
            keep=[]
            for item in group:
                if not item.file_path:break
                keep.append(str(item))
            pending[tid]["context"]="\n\n".join(keep)
    return rows

def run(tag,check):
    from rank_cache import CachedRanker
    from retriever import Retriever
    import torch
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=2);torch.set_num_threads(2)
    raw,parquet=paths(tag); meta={r["metadata"]["task_id"]:r for r in load_jsonl(raw)}
    prev=cache_previous(tag)
    subset=set(list(prev)[:check]) if check else set()
    root=root_for(tag);root.mkdir(exist_ok=True)
    args=SimpleNamespace(retriever_model_path=str(ASSETS/"RLRetriever"),disable_retriever=False,retriever_query_context_length=256,retriever_candidate_context_length=512,retriever_batch_size=24,num_workers=0,enable_tqdm=False)
    ranker=CachedRanker(Retriever(args))
    t=time.monotonic(); block=[];shard=[];idx=0;n=0;same=0;seen=set()
    def handle(block,idx):
        if not check and (root/f"features_{idx:03}.jsonl.gz").exists():return []
        return inputs(block,meta,prev,ranker,bool(check))
    def flush(shard,idx):
        p=root/f"features_{idx:03}.jsonl.gz"
        if p.exists():return
        tmp=p.with_suffix(".tmp")
        with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as f:
            for row in shard:f.write(json.dumps(row,ensure_ascii=True,separators=(",",":"))+"\n")
        tmp.replace(p)
        print(tag,"ready",idx,len(shard),"elapsed",round(time.monotonic()-t,1),"cache",len(ranker.cache),flush=True)
    for r in source_rows(tag):
        tid=r["task_id"]
        if check and tid not in subset:continue
        if tid in seen:raise ValueError(tid)
        seen.add(tid);block.append(r);n+=1
        if len(block)==8:
            rows=handle(block,idx);block=[]
            if check:same+=sum(x["context"]==prev[x["id"]]["context"] for x in rows)
            else:shard+=rows
        if not check and n%64==0:
            flush(shard,idx);shard=[];idx+=1
        if check and n==check:break
    if block:
        rows=handle(block,idx)
        if check:same+=sum(x["context"]==prev[x["id"]]["context"] for x in rows)
        else:shard+=rows
    if check:
        print("reference retrieval identical",same,"/",n,flush=True)
        if same!=n:raise RuntimeError("retriever optimization differs; inspect before full run")
        return
    if shard:flush(shard,idx)
    if set(meta)!=seen:raise ValueError((len(meta),len(seen)))
    (root/"retrieval_complete.json").write_text(json.dumps({"tasks":n,"shards":(n+63)//64,"seconds":time.monotonic()-t}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=["cceval","repoapi"]);p.add_argument("--check",type=int,default=0);a=p.parse_args();run(a.tag,a.check)

