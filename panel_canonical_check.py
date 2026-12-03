"""Independently rebuild the two RepoEval panels from official visible prefixes and compare every ID."""
import gzip
import json
from full_run import key
from larger_panels import pack,RESULTS
def fingerprint(split):
    p=RESULTS/"larger_panels"/f"repoapi_{split}.jsonl.gz"
    with gzip.open(p,"rt") as f:
        return {r["id"]:{**{m:key("repoapi",v) for m,v in r["prompts"].items()},"copy":r["copy"]} for r in map(json.loads,f)}
if __name__=="__main__":
    plan=json.loads((RESULTS/"larger_panel_ids.json").read_text())
    out={}
    for split in ("dev","confirm"):
        before=fingerprint(split);pack(plan,"repoapi",split);after=fingerprint(split)
        assert set(before)==set(after)
        out[split]={m:[k for k in before if before[k][m]!=after[k][m]] for m in next(iter(before.values()))}
        print(split,{k:len(v) for k,v in out[split].items()},flush=True)
    (RESULTS/"panel_canonical_rebuild.json").write_text(json.dumps(out,indent=1))

