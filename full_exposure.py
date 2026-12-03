"""Measure literal target exposure in other permitted files, only after input construction."""
import argparse
from functools import lru_cache
import gzip
import json
import time
from full_prepare import root_for,paths
from prepare import load_jsonl

@lru_cache(maxsize=128)
def normalized_source(source):
    return "\n"+"\n".join(line.strip() for line in source.splitlines() if line.strip())+"\n"

def main(tag):
    refs={r["metadata"]["task_id"]:r["groundtruth"] for r in load_jsonl(paths(tag)[0])};root=root_for(tag)
    output={}
    for i in range((len(refs)+63)//64):
        p=root/f"features_{i:03}.jsonl.gz"
        while not p.exists():time.sleep(2)
        with gzip.open(p,"rt",encoding="utf8") as f:
            for row in map(json.loads,f):
                tid=row["id"];gold=refs[tid].strip()
                if tag=="repoapi":
                    target=normalized_source(gold)
                    hit=any(target in normalized_source(x["text"]) for x in row["files"])
                else:
                    hit=any(gold in x["text"] for x in row["files"])
                output[tid]=hit
    dst=root/"literal_exposure.json";tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(output));tmp.replace(dst)
    print(tag,"literal exposure",sum(output.values()),len(output),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");main(p.parse_args().tag)

