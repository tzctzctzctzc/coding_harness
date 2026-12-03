"""Measure cached-evidence construction on development inputs, excluding neural retrieval and decoding."""
import json
import statistics
import time
from api_context import catalog,definitions
from pack_prompts import add_examples
from prepare import RESULTS,load_jsonl

def run():
    rows=load_jsonl(RESULTS/"dev_inputs.jsonl")
    files={r["id"]:r["files"] for r in load_jsonl(RESULTS/"dev_files.jsonl")}
    out={"n":len(rows),"timing":"CPU seconds per sample for catalog and call examples; source files already in RAM"}
    definitions.cache_clear()
    for phase in ("first_pass","second_pass"):
        times=[]
        for row in rows:
            start=time.perf_counter();fs=files[row["id"]]
            head,names=catalog(row,fs);add_examples(row,fs,head,names,False)
            times.append(time.perf_counter()-start)
        out[phase]={"total_s":round(sum(times),3),"median_ms":round(1000*statistics.median(times),2),"p95_ms":round(1000*sorted(times)[int(.95*len(times))-1],2)}
    (RESULTS/"dev_cpu_timing.json").write_text(json.dumps(out,indent=2))
    print(out)
if __name__=="__main__":run()

