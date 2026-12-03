"""Quantify visible local code omitted by the last-chunk policy without decoding or reading labels."""
import json
import pickle
import gzip
from collections import defaultdict
from statistics import median
from air_chunks import ROOT,CACHE,dataset,CodeTokenizer

def main():
    tok=CodeTokenizer(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json")
    panels=json.loads((ROOT/"results/larger_panel_ids.json").read_text());out={}
    for tag in ("repoapi","cceval"):
        byrepo=defaultdict(list)
        for r in dataset(tag):byrepo[r["metadata"]["repository"]].append(r)
        ids=set(panels[tag]["dev"]);values=[]
        for k,group in byrepo.items():
            p=CACHE/(k+".pkl.gz")
            if not p.exists():continue
            with gzip.open(p,"rb") as f:_,queries=pickle.load(f)
            for r in group:
                tid=r["metadata"]["task_id"]
                if tid not in ids:continue
                full=len(tok(r["prompt"])["input_ids"]);used=len(queries[tid]["prompt_input_ids"])
                values.append((full,used))
        out[tag]=dict(n=len(values),visible_median=median(x for x,y in values),last_chunk_median=median(y for x,y in values),
                      at_least_800_omitted=sum(x-y>=800 for x,y in values),
                      at_least_200_omitted=sum(x-y>=200 for x,y in values))
    (ROOT/"results/air_context_stats.json").write_text(json.dumps(out,indent=1));print(out)
if __name__=="__main__":main()
