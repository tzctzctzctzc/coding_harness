"""Validate the runtime's byte decoding and compare greedy predictions to stored Transformers outputs."""
import concurrent.futures
import gzip
import json
import os
import urllib.request
from transformers import AutoTokenizer
from prepare import ASSETS, RESULTS, load_jsonl


def run():
    port = int(os.environ["RLCODER_PORT"])
    def post(route, data):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/"+route,json.dumps(data).encode(),{"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=90) as resp:
            return json.load(resp)
    tok = AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    strings = ["\n"," ","    def method(x):\n        return x + 1\n","# 中文 é 变量\n"]
    for s in strings:
        ids = tok.encode(s,add_special_tokens=False)
        if post("detokenize",{"tokens":ids})["content"] != s:
            raise ValueError("token decoder differs")
    with gzip.open(RESULTS/"dev_prompts.jsonl.gz","rt") as stream:
        prompts = {r["id"]:r["prompts"] for r in map(json.loads,stream)}
    reference = load_jsonl(RESULTS/"dev_transformers_check.jsonl")[:12]
    def decode(row):
        answer = post("completion",dict(prompt=prompts[row["id"]][row["mode"]],n_predict=64,temperature=0,stop=["\n"],seed=11627))["content"]
        return dict(id=row["id"],mode=row["mode"],prediction=answer,reference=row["prediction"],exact=answer==row["prediction"])
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        raw = list(pool.map(decode,reference))
    summary = dict(decoder_strings=len(strings),greedy_matches=sum(r["exact"] for r in raw),n=len(raw),comparisons=raw)
    (RESULTS/"qwen15_utf8_backend_check.json").write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k!="comparisons"},flush=True)
    if summary["greedy_matches"]<len(raw)-2:
        raise ValueError("backend disagrees with Transformers, inspect before evaluation")


if __name__=="__main__":
    run()

