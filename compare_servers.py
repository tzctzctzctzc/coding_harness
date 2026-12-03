"""Compare two local llama.cpp scheduling configurations on the same prompt IDs."""
import concurrent.futures
import gzip
import json
import time
import urllib.request
from pathlib import Path

def run(port,workers,forms):
    def request(ids):
        obj={"prompt":ids,"n_predict":64,"temperature":0,"top_k":0,"top_p":1.,"cache_prompt":False,"seed":11627,"stop":["\n"]}
        req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",json.dumps(obj).encode(),{"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=180) as r:return json.load(r)["content"]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        start=time.monotonic();xs=list(pool.map(request,forms));elapsed=time.monotonic()-start
    print(port,workers,len(forms),elapsed,flush=True);return xs,elapsed
if __name__=="__main__":
    with gzip.open("full/cceval/prompts_004.jsonl.gz","rt") as f:forms=[json.loads(l)["prompts"][m] for m in ["baseline"] for l in f][:32]
    # Warm both services independently. Production is paused for the duration of this comparison.
    run(18429,12,forms[:1]);run(18430,6,forms[:1])
    a,ta=run(18429,12,forms);b,tb=run(18430,6,forms)
    print("exact output equality",sum(x==y for x,y in zip(a,b)),len(a),flush=True)
    Path("logs/server_comparison.json").write_text(json.dumps({"tasks":len(a),"original_s":ta,"flash_s":tb,"equal":sum(x==y for x,y in zip(a,b))}))

