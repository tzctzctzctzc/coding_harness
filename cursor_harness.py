"""Use the frozen repository-completion prompts from a visible cursor, without a benchmark label."""
import argparse
import gzip
import json
import urllib.request
from pathlib import Path
from transformers import AutoTokenizer
from full_pack import make
from prepare import ASSETS, RESULTS


def member_cursor(left):
    current_line=left.rsplit("\n",1)[-1].strip()
    return current_line.endswith(".") and not current_line.startswith("#")


def pack(tokenizer,row):
    # The compatibility labels select the two historical prompt layouts in full_pack.make.
    profile="cceval" if member_cursor(row["left"]) else "repoapi"
    visible={k:row[k] for k in ("id","repo","path","left","files","context")}
    return profile,make(tokenizer,visible,profile)["prompts"]["anchor"]


def complete(tokenizer,row,port):
    profile,tokens=pack(tokenizer,row)
    stops=["\n"] if profile=="cceval" else ["<|fim_prefix|>","<|fim_suffix|>","<|fim_middle|>","<|file_sep|>","<|repo_name|>"]
    data=dict(prompt=tokens,n_predict=64,temperature=0,top_k=0,top_p=1.,cache_prompt=True,seed=11627,stop=stops)
    req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=240) as stream:
        return json.load(stream)["content"]


def audit():
    from full_prepare import paths
    from prepare import load_jsonl
    report={}
    for tag in ("cceval","repoapi"):
        rows=load_jsonl(paths(tag)[0])
        mismatches=[r["metadata"]["task_id"] for r in rows if member_cursor(r["prompt"])!=(tag=="cceval")]
        report[tag]=dict(n=len(rows),disagreements=mismatches)
    (RESULTS/"cursor_dispatch_audit.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    if any(x["disagreements"] for x in report.values()):raise ValueError("observable cursor differs from frozen benchmark routing")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit",action="store_true");p.add_argument("--input",type=Path);p.add_argument("--port",type=int,default=18430)
    a=p.parse_args()
    if a.audit:audit()
    else:
        if not a.input:p.error("--input is required for inference")
        tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
        opener=gzip.open if a.input.suffix==".gz" else open
        with opener(a.input,"rt",encoding="utf8") as f:
            for row in map(json.loads,f):
                print(json.dumps(dict(id=row["id"],prediction=complete(tok,row,a.port))),flush=True)

