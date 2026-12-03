"""Use a first-pass completion to locate a receiver for a second retrieval pass at the original cursor."""
import argparse
import gzip
import json
import re
from collections import Counter
from transformers import AutoTokenizer

from api_context import bindings, definitions, terms
from full_prepare import paths, root_for
from panel_protocol import aliases, usages
from prepare import ASSETS, RESULTS, load_jsonl

CALL = re.compile(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.([A-Za-z_]\w*)\s*\(")


def example_sets(row, draft):
    line = next((s for s in draft.splitlines() if s.strip()), "")
    call = CALL.search(line)
    if not call:
        return None
    receiver, member = call.groups()
    leaf = receiver.split(".")[-1]
    left = row["left"]
    _, owners, modules = bindings(left + "\n" + line[:call.start(2)])
    if leaf == "self":
        owners.update(re.findall(r"^\s*class\s+(\w+)", left, re.M)[-1:])
    query = terms("\n".join(left.splitlines()[-7:]) + " " + line[:call.start(2)])
    known = aliases(left).get(leaf)
    owner_keys = {s.lower().replace("_", "") for s in owners}
    seen = {}
    signatures = {}
    sources = [(row["path"], left, True)] + [(f["path"], f["text"], False) for f in row["files"]]
    for path, src, local in sources:
        for owner, name, signature in definitions(path, src):
            if owner.lower().replace("_", "") in owner_keys and name != leaf:
                signatures.setdefault(name, "# " + owner + " | " + signature)
        if not local and leaf == "self":
            continue
        imported = aliases(src)
        keys = {leaf}
        if known:
            keys.update(k for k,v in imported.items() if v == known)
            if leaf in imported and imported[leaf] != known:
                keys.discard(leaf)
        lines, index = usages(src)
        for key in keys:
            for i, name, before, example in index.get(key, ()):
                if len(example) > 225 or not re.search(r"\."+re.escape(name)+r"\s*\(", example):
                    continue
                prefix = terms(" ".join(lines[max(0,i-2):i]) + " " + before)
                score = len(prefix & query) / max(1,len(prefix | query))**.5 + .5 * local
                entry = (name, example)
                seen[entry] = max(seen.get(entry, -1.),score)
    def block(exact):
        ordered = sorted((k for k in seen if not exact or k[0] == member),key=lambda k:(-seen[k],k))
        count = Counter()
        snippets = []
        for name, example in ordered:
            if count[name] >= (4 if exact else 2):
                continue
            snippets.append("# " + example)
            count[name] += 1
            if len(snippets) >= 5:
                break
        defs = [v for k,v in signatures.items() if k == member] if exact else [v for _,v in sorted(signatures.items(),key=lambda item:(-len(terms(item[0]) & query),item[0]))][:7]
        if not defs and not snippets:
            return ""
        return "\n".join(["# Repository API examples for " + receiver] + snippets + defs)+"\n"
    return block(False),block(True)


def run(split):
    d = RESULTS/"larger_panels"
    with gzip.open(d/f"repoapi_{split}.jsonl.gz","rt") as f:
        pool = {r["id"]:r for r in map(json.loads,f)}
    predictions = RESULTS/("panel_repoapi_dev_anchor.jsonl" if split=="dev" else "panel_repoapi_confirm_baseline_budget_only_anchor.jsonl")
    drafts = {r["id"]:r["predictions"]["anchor"] for r in load_jsonl(predictions)}
    refs = {r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(paths("repoapi")[0])}
    tok = AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    enc = lambda s: tok.encode(s,add_special_tokens=False)
    records = {}
    changed = Counter()
    for source in sorted(root_for("repoapi").glob("features_*.jsonl.gz")):
        with gzip.open(source,"rt",encoding="utf8") as f:
            for row in map(json.loads,f):
                tid = row["id"]
                if tid not in pool:
                    continue
                row["left"] = refs[tid]
                base = pool[tid]["prompts"]["anchor"]
                modes = {"masked_receiver":base,"member_contract":base}
                pair = example_sets(row,drafts[tid])
                if pair and any(pair):
                    mark = enc("\n\n# file path: "+row["path"]+"\n\n")
                    pos = next(i for i in range(len(base)-len(mark),0,-1) if base[i:i+len(mark)]==mark)
                    for m, s in zip(modes, pair):
                        evidence = enc(s)[:min(200,(pos-1)//2)]
                        n = len(evidence)
                        if n >= 10:
                            modes[m] = base[:1]+evidence+base[1:pos-n]+base[pos:]
                            changed[m] += 1
                records[tid] = dict(id=tid,repo=row["repo"],prompts=modes)
    with gzip.open(d/f"repoapi_{split}_draft_receiver.jsonl.gz","wt") as f:
        for tid in pool:
            f.write(json.dumps(records[tid],separators=(",",":"))+"\n")
    print(split,len(records),dict(changed),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split")
    run(p.parse_args().split)

