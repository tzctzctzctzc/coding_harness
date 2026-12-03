"""Verify the exact retained local token sequences against the benchmark's published prefixes."""
import gzip
import json
from pathlib import Path
from collections import Counter
from full_prepare import paths,root_for
from prepare import ASSETS,RESULTS,load_jsonl
from transformers import AutoTokenizer

def normalized(s,tag):
    if tag=="repoapi" and s.split("\n")[-1].strip():return s.rstrip("\n")+"\n"
    return s
def main():
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    enc=lambda x:tok.encode(x,add_special_tokens=False)
    plan=json.loads((RESULTS/"larger_panel_ids.json").read_text())
    result={}
    for tag,splits in plan.items():
        refs={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths(tag)[0])}
        byid={};stats=Counter();wrong={}
        for split in splits:
            with gzip.open(RESULTS/"larger_panels"/f"{tag}_{split}.jsonl.gz","rt") as stream:
                byid.update({r["id"]:r["prompts"] for r in map(json.loads,stream)})
        for file in sorted(root_for(tag).glob("features_*.jsonl.gz")):
            with gzip.open(file,"rt",encoding="utf8") as stream:
                for r in map(json.loads,stream):
                    tid=r["id"]
                    if tid not in byid:continue
                    a=normalized(r["left"],tag);b=normalized(refs[tid],tag);stats["n"]+=1
                    if a==b:stats["raw_equal"]+=1;continue
                    # Check both retrieval queries and all modes' actual retained suffix of local tokens.
                    def query(s):return "\n".join(l for l in s.split("\n") if l.strip()).split("\n")[-20:]
                    if query(a)!=query(b):wrong.setdefault(tid,[]).append("query")
                    old,new=enc(a),enc(b)
                    for mode,ids in byid[tid].items():
                        if len(ids)<4:raise ValueError(tid)
                        n=0
                        for u,v in zip(reversed(old),reversed(ids[:-3])):
                            if u!=v:break
                            n+=1
                        if n==0 or new[-n:]!=old[-n:]:wrong.setdefault(tid,[]).append(mode)
        result[tag]=dict(stats=stats,discrepant=wrong)
        print(tag,dict(stats),len(wrong),list(wrong.items())[:4],flush=True)
    (RESULTS/"panel_visible_prefix_audit.json").write_text(json.dumps(result,indent=1))
if __name__=="__main__":main()

