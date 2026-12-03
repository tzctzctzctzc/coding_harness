"""Prepare fixed, repository-disjoint evaluation splits and the released RLCoder retrieval."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ASSETS / "RLCoder-main"))

def load_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def write_line(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=True) + "\n")

def create_manifest():
    raw = load_jsonl(ASSETS / "test.jsonl")
    ids = sorted({r["metadata"]["repository"] for r in raw})
    random.Random(44026).shuffle(ids)
    development = set(ids[:len(ids)//2])
    parts = {}
    for tag, take in (("dev",200), ("hold",400)):
        subset = [r for r in raw if (r["metadata"]["repository"] in development) == (tag=="dev")]
        random.Random(321 if tag=="dev" else 654).shuffle(subset)
        parts[tag] = [r["metadata"]["task_id"] for r in subset[:take]]
    with (RESULTS/"manifest.json").open("w") as f:
        json.dump(parts, f, indent=1)
    print({k:len(v) for k,v in parts.items()},flush=True)

def build(tag):
    import pyarrow.parquet as pq
    from bm25 import TaskSpecificBM25
    from datasets import CodeBlock, Example
    from retriever import Retriever
    import torch
    torch.set_num_threads(3)
    args=SimpleNamespace(enable_fixed_block=False, disable_retriever=False,
        retriever_model_path=str(ASSETS/"RLRetriever"),retriever_query_context_length=256,
        retriever_candidate_context_length=512,retriever_batch_size=int(os.getenv("RLCODER_RANK_BATCH", "8")),num_workers=0,enable_tqdm=False)
    meta={r["metadata"]["task_id"]:r for r in load_jsonl(ASSETS/"test.jsonl")}
    wanted=json.load(open(RESULTS/"manifest.json"))[tag]
    wanted_set=set(wanted)
    records={}
    for batch in pq.ParquetFile(ASSETS/"test.parquet").iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if row["task_id"] in wanted_set:
                records[row["task_id"]]=row
    assert len(wanted)==len(records)
    retriever=Retriever(args)
    out=RESULTS/(tag+"_inputs.jsonl")
    witnesses=RESULTS/(tag+"_files.jsonl")
    refs=RESULTS/(tag+"_references.jsonl")
    # Skip a fully committed prefix when restarting. Score files are never read by inference.
    completed=len(load_jsonl(out)) if out.exists() else 0
    if completed:
        assert len(load_jsonl(witnesses))==len(load_jsonl(refs))==completed
    t0=time.monotonic()
    with out.open("a") as dst,witnesses.open("a") as fx,refs.open("a") as gold:
        for pos in range(completed,len(wanted),8):
            chunk=wanted[pos:pos+8]
            examples=[]
            files={}
            for tid in chunk:
                r=records[tid]
                m=meta[tid]["metadata"]
                # Provider paths can be relative or include the repository prefix.
                path=str(r["path"]).replace("\\","/").strip("/")
                rel=m["file"].replace("\\","/").lstrip("/")
                cross=[]
                for x in r["crossfile_context"]:
                    xp=str(x["path"]).replace("\\","/").lstrip("/")
                    if xp==path or xp==rel or xp.endswith("/"+rel):
                        continue
                    cross.append(x)
                files[tid]=cross
                blocks=[CodeBlock(x["path"],f"file path: {x['path']}\nlines: 0-{len(x['text'].splitlines())}",x["text"],"python","") for x in cross]
                examples.append(Example(tid,r["path"],r["left_context"],r["right_context"],blocks,"","python"))
            # Reuse upstream lexical chunking, shortlist, neural ranking, stop item and parameters.
            bm=TaskSpecificBM25.__new__(TaskSpecificBM25)
            bm.args=args; bm.bm25_indices={}; bm.code_blocks={}
            for tid,blocks,index in TaskSpecificBM25._process_batch(examples,False):
                bm.bm25_indices[tid]=index; bm.code_blocks[tid]=blocks
            queries=["\n".join([line for line in e.left_context.split("\n") if line.strip()][-20:]) for e in examples]
            candidates=bm.query(chunk,queries,topk=100)
            for blocks in candidates:
                blocks.append(CodeBlock("","Don't need cross file context for completion","","python",""))
            rankings=retriever.retrieve(queries,candidates,topk=10)
            for e,ranking in zip(examples,rankings):
                tid=e.task_id; m=meta[tid]
                context=[]
                for block in ranking:
                    if not block.file_path:break
                    context.append(str(block))
                write_line(dst,dict(id=tid,repo=m["metadata"]["repository"],path=e.file_path,
                    left=e.left_context,right=e.right_context,context="\n\n".join(context)))
                write_line(fx,dict(id=tid,files=files[tid]))
                write_line(gold,dict(id=tid,gold=m["groundtruth"],prompt=m["prompt"]))
            for stream in (dst,fx,gold):stream.flush()
            print(tag,pos+len(chunk),"seconds",round(time.monotonic()-t0,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["manifest","dev","hold"])
    a=p.parse_args()
    if a.stage=="manifest":create_manifest()
    else:build(a.stage)

