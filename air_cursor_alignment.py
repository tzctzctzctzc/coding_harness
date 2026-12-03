"""Check whether cAST preserves the final visible line, without opening any completion labels."""
from collections import Counter
import gzip
import json
from air_chunks import ROOT,dataset

def main():
    result={}
    for tag in ("cceval","repoapi"):
        data={r["metadata"]["task_id"]:r for r in dataset(tag)}
        count=Counter()
        for path in (ROOT/"results/air_rank_official").glob(f"{tag}_dev_*.jsonl.gz"):
            with gzip.open(path,"rt") as f:
                for pred in map(json.loads,f):
                    r=data[pred["id"]];marker="\n'''\n# "+r["metadata"]["file"]+"\n"
                    local=pred["arms"]["air"].rsplit(marker,1)[-1]
                    prefix=r["prompt"];count["all"]+=1
                    count["raw_suffix"]+=prefix.endswith(local)
                    count["stripped_suffix"]+=prefix.rstrip().endswith(local.rstrip())
                    count["last_nonempty_line"]+=local.rstrip().splitlines()[-1].strip()==prefix.rstrip().splitlines()[-1].strip()
                    count["raw_dot"]+=prefix.endswith(".");count["ast_dot"]+=local.endswith(".")
        result[tag]=dict(count)
    path=ROOT/"results/air_cursor_alignment.json"
    path.write_text(json.dumps(result,indent=2));print(result)
if __name__=="__main__":main()
