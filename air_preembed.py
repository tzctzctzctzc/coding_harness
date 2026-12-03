"""Compute reusable UniXcoder CLS embeddings while the separate Qwen3 job predicts dependencies."""
import gzip
import os
import pickle
from collections import defaultdict
from air_rank import CACHE, ROOT, OUT, STAGE, const, Database, set_official_repo, dataset, get_tokenizer, load_snt_transformer, torch
import json
def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    enc=load_snt_transformer("/dev/shm/air-models/unixcoder-base")
    const.REPOS_ROOT=str(STAGE/"air-repositories")
    db=Database(tok,enc,800,use_cache=True,skelton=True,lang="python")
    plan=json.loads((ROOT/"results/larger_panel_ids.json").read_text());ordered={}
    for split in ("dev","confirm","full"):
        for tag in ("repoapi","cceval"):
            ids=set(plan[tag].get(split,[]))
            for row in dataset(tag):
                m=row["metadata"]
                if split=="full" or m["task_id"] in ids:ordered[m["repository"]]=None
    for i,repo in enumerate(ordered):
        cache=CACHE/f"{repo}.pkl.gz"
        if not cache.exists():continue
        set_official_repo(db,repo)
        print("embedding",i+1,"/",len(ordered),repo,len(db.slices),flush=True)
if __name__=="__main__":main()
