"""Generate a conventional prefix-only control with the full input budget available to the current file."""
import gzip
import json

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from full_prepare import paths
from prepare import ASSETS, RESULTS, load_jsonl


def main():
    tok = AutoTokenizer.from_pretrained(ASSETS / "Qwen2.5-Coder-1.5B")
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, suffix, middle = (tok.convert_tokens_to_ids("<|fim_" + k + "|>") for k in ("prefix", "suffix", "middle"))
    end = [suffix] + encode("\n") + [middle]
    manifest = json.loads((RESULTS / "larger_panel_ids.json").read_text())
    for tag in ("cceval", "repoapi"):
        official, shards = paths(tag)
        rows = {r["metadata"]["task_id"]: r for r in load_jsonl(official)}
        files = {r["task_id"]: r["path"] for part in shards
                 for r in pq.read_table(part, columns=["task_id", "path"]).to_pylist()}
        dest = RESULTS / "larger_panels" / f"{tag}_confirm_local_only.jsonl.gz"
        with gzip.open(dest, "wt") as out:
            for tid in manifest[tag]["confirm"]:
                row = rows[tid]
                left = row["prompt"]
                if tag == "repoapi" and left.split("\n")[-1].strip():
                    left = left.rstrip("\n") + "\n"
                path = encode("\n\n# file path: " + files[tid] + "\n\n")
                limit = 2038 - len(path) - len(end) - 1
                prompt = [prefix] + path + encode(left)[-limit:] + end
                repo = row["metadata"].get("repository") or tid.split("/")[0]
                out.write(json.dumps(dict(id=tid, repo=repo, prompts={"local_only": prompt})) + "\n")
        print(dest.name, len(manifest[tag]["confirm"]))


if __name__ == "__main__":
    main()

