"""Pack all official RepoEval API tasks and audit the exact visible query used by the released retriever."""
import gzip
import json
from collections import Counter
from transformers import AutoTokenizer
from full_pack import make
from full_prepare import paths, root_for
from prepare import ASSETS, RESULTS, load_jsonl


def query(left):
    return "\n".join(line for line in left.split("\n") if line.strip()).split("\n")[-20:]


def main():
    refs = {r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths("repoapi")[0])}
    root = root_for("repoapi")
    tok = AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    stats = Counter()
    mismatched = []
    dest = RESULTS/"larger_panels"/"repoapi_full_pair.jsonl.gz"
    temp = dest.with_suffix(".tmp")
    seen = set()
    with gzip.open(temp,"wt") as out:
        for src in sorted(root.glob("features_*.jsonl.gz")):
            with gzip.open(root/src.name.replace("features_", "prompts_"),"rt") as f:
                original = {r["id"]:r for r in map(json.loads,f)}
            with gzip.open(src,"rt",encoding="utf8") as f:
                for row in map(json.loads,f):
                    tid = row["id"]
                    if tid in seen:
                        raise ValueError(tid)
                    seen.add(tid)
                    left = refs[tid]
                    if query(left) != query(row["left"]):
                        mismatched.append(tid)
                    if row["left"] == left:
                        p = original[tid]
                    else:
                        row["left"] = left
                        p = make(tok,row,"repoapi")
                        stats["rebuilt_prefix"] += 1
                    out.write(json.dumps(p,separators=(",",":"))+"\n")
    if set(refs) != seen:
        raise ValueError("ID mismatch")
    stats.update({"n":len(seen),"changed_retrieval_queries":len(mismatched)})
    (RESULTS/"repo_full_query_audit.json").write_text(json.dumps(dict(stats=stats,query_discrepancies=mismatched),indent=2))
    print(dict(stats),flush=True)
    if mismatched:
        raise ValueError("Recompute ranking for the listed tasks before using this pack")
    temp.replace(dest)


if __name__=="__main__":
    main()

