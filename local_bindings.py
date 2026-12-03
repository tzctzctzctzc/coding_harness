"""Restore relevant bindings dropped from the current file without increasing prompt length."""
import argparse
import gzip
import json
import keyword
import re
from collections import Counter

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from full_prepare import paths
from prepare import ASSETS, RESULTS, load_jsonl


WORD = re.compile(r"\b[A-Za-z_]\w*\b")
DECL = re.compile(r"(?:async\s+)?(?:def|class)\s+(\w+)")
ASSIGN = re.compile(r"(?:(?:self|cls)\.)?([A-Za-z_]\w*)\s*(?::[^=]{1,50})?=(?!=)")
SKIP = set(keyword.kwlist) | {"self", "cls", "None", "True", "False", "str", "int", "bool", "list", "dict"}


def bindings(earlier, retained):
    usage = Counter(w for w in WORD.findall("\n".join(retained.splitlines()[-10:])) if w not in SKIP)
    candidates = {}
    for pos, line in enumerate(earlier.splitlines()):
        s = line.strip()
        if not s or len(s) > 155 or s in retained:
            continue
        decl = DECL.match(s)
        assigned = ASSIGN.match(s)
        if decl:
            defined = {decl[1]}
        elif assigned:
            defined = {assigned[1]}
        elif s.startswith(("import ", "from ")):
            defined = set(WORD.findall(s.partition("import ")[2])) - SKIP
        else:
            continue
        hits = defined & usage.keys()
        if hits:
            score = (sum(usage[w] for w in hits), pos)
            candidates[s] = max(candidates.get(s, score), score)
    return sorted(candidates, key=candidates.get, reverse=True)


def pack(tag, split):
    official, shards = paths(tag)
    rows = {r["metadata"]["task_id"]: r["prompt"] for r in load_jsonl(official)}
    files = {r["task_id"]: r["path"] for p in shards for r in pq.read_table(p, columns=["task_id", "path"]).to_pylist()}
    directory = RESULTS / "larger_panels"
    want = set(json.loads((RESULTS / "larger_panel_ids.json").read_text())[tag][split])
    tok = AutoTokenizer.from_pretrained(ASSETS / "Qwen2.5-Coder-1.5B")
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    dec = lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)
    stats = Counter()
    with gzip.open(directory / f"{tag}_full_pair.jsonl.gz", "rt") as src, gzip.open(directory / f"{tag}_{split}_local_bindings.jsonl.gz", "wt") as out:
        for r in map(json.loads, src):
            tid = r["id"]
            if tid not in want:
                continue
            seq = r["prompts"]["anchor"]
            marker = enc("\n\n# file path: " + files[tid] + "\n\n")
            j = next(i for i in range(len(seq)-len(marker), 0, -1) if seq[i:i+len(marker)] == marker) + len(marker)
            keep = len(seq) - j - 3
            left = rows[tid]
            if tag == "repoapi" and left.split("\n")[-1].strip():
                left = left.rstrip("\n") + "\n"
            ids = enc(left)
            if keep < 1 or ids[-keep:] != seq[j:-3]:
                raise ValueError(("unexpected local tokens",tid))
            variant = seq
            if len(ids) > keep + 48:
                stats["truncated"] += 1
                earlier = dec(ids[:-keep]).rpartition("\n")[0]
                retained = dec(ids[-keep:])
                lines = []
                for line in bindings(earlier, retained):
                    block = enc("# Earlier bindings in this file\n" + "\n".join("# " + v for v in lines+[line]) + "\n")
                    if len(block) <= min(112, keep//6):
                        lines.append(line)
                    if len(lines) >= 5:
                        break
                if lines:
                    block = enc("# Earlier bindings in this file\n" + "\n".join("# " + v for v in lines) + "\n")
                    variant = seq[:j] + block + seq[j+len(block):]
            if len(seq) != len(variant) or variant[:j] != seq[:j] or variant[-3:] != seq[-3:]:
                raise ValueError("context mismatch")
            stats["n"] += 1
            stats["changed"] += variant != seq
            out.write(json.dumps(dict(id=tid,repo=r["repo"],prompts={"anchor":seq,"local_bindings":variant}),separators=(",",":")) + "\n")
    if stats["n"] != len(want):
        raise ValueError("incomplete evaluation")
    print(tag, split, dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "confirm"])
    args = p.parse_args()
    for benchmark in ("cceval", "repoapi"):
        pack(benchmark, args.split)

