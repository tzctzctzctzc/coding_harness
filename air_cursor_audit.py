"""Audit upstream current-file selection against exact public prediction coordinates."""
from collections import defaultdict
import gzip
import json
import pickle
from air_chunks import CACHE,ROOT,dataset
def main():
    out={}
    for tag in ("repoapi","cceval"):
        repos=defaultdict(list)
        for r in dataset(tag):repos[r["metadata"]["repository"]].append(r["metadata"])
        eq=[];beyond=[];n=0
        for repo,rows in repos.items():
            file=CACHE/f"{repo}.pkl.gz"
            if not file.exists():continue
            with gzip.open(file,"rb") as f:chunks,qs=pickle.load(f)
            ends=defaultdict(list)
            for c in chunks:ends[c["metadata"]["file"]].append(c["metadata"]["end_line_no"])
            for m in rows:
                tid=m["task_id"];cursor=m.get("groundtruth_start_lineno",m.get("line_no"))
                lo=qs[tid]["metadata"]["start_line_no"]
                allowed=[end for end in ends[m["file"]] if end<=lo];n+=1
                if any(end>cursor for end in allowed):beyond.append(tid)
                if cursor in allowed:eq.append(tid)
        out[tag]=dict(checked=n,candidates_past_cursor=beyond,candidates_on_cursor=eq)
    (ROOT/"results/air_cursor_audit.json").write_text(json.dumps(out,indent=1))
    print({k:(v["checked"],len(v["candidates_past_cursor"]),len(v["candidates_on_cursor"])) for k,v in out.items()})
if __name__=="__main__":main()
