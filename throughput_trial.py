"""Compare serving layouts on identical greedy completions without overlapping timed trials."""
import concurrent.futures
import gzip
import json
import random
import statistics
import subprocess
import threading
import time
from pathlib import Path
from compare_servers import run

def trial(name,layout,forms):
    samples=[];stop=threading.Event()
    def observe():
        while not stop.is_set():
            v=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu,power.draw","--format=csv,noheader,nounits"],text=True)
            samples.append([float(x) for x in v.strip().split(",")])
            stop.wait(1)
    obs=threading.Thread(target=observe);obs.start()
    t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(layout)) as pool:
        jobs=[pool.submit(run,port,n,forms[i::len(layout)]) for i,(port,n) in enumerate(layout)]
        pieces=[j.result()[0] for j in jobs]
    elapsed=time.monotonic()-t;stop.set();obs.join()
    result=[pieces[i%len(layout)][i//len(layout)] for i in range(len(forms))]
    return result,dict(layout=name,n=len(forms),elapsed=elapsed,items_per_min=60*len(forms)/elapsed,
                       median_util_pct=statistics.median(r[1] for r in samples),peak_mib=max(r[0] for r in samples))
if __name__=="__main__":
    with gzip.open("results/larger_panels/cceval_dev.jsonl.gz","rt") as f:rows=list(map(json.loads,f))
    rng=random.Random(873);forms=[r["prompts"][rng.choice(["anchor","baseline"])] for r in rng.sample(rows,72)]
    for port in (18430,18431):run(port,1,forms[:1])
    reports=[];ref=None
    for name,layout in [("6",[(18430,6)]),("24",[(18431,24)]),("dual",[(18430,6),(18431,24)])]:
        pred,res=trial(name,layout,forms)
        if ref is None:ref=pred
        res["identical_to_six"]=sum(x==y for x,y in zip(ref,pred))
        reports.append(res);Path("results/throughput_controlled.json").write_text(json.dumps(reports,indent=2))
        print(res,flush=True)

