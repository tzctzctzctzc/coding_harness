"""Spend a small, fixed part of the existing evidence budget on owner members lost to truncation."""
import argparse
import gzip
import json
import re
from collections import Counter

from transformers import AutoTokenizer

from api_context import catalog
from full_prepare import paths, root_for
from member_diagnosis import first
from prepare import ASSETS, RESULTS, load_jsonl


def main(split):
    d = RESULTS / "larger_panels"
    tok = AutoTokenizer.from_pretrained(ASSETS / "Qwen2.5-Coder-1.5B")
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    decode = lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)
    refs = {r["metadata"]["task_id"]: r for r in load_jsonl(paths("cceval")[0])}
    if split == "replication384":
        keep = set(json.loads((RESULTS / "crosscode_new_method_replication_ids.json").read_text())["ids"])
    else:
        keep = set(json.loads((RESULTS / "larger_panel_ids.json").read_text())["cceval"][split])
    with gzip.open(d / "cceval_full_pair.jsonl.gz", "rt") as f:
        original = {r["id"]: r["prompts"]["anchor"] for r in map(json.loads,f) if r["id"] in keep}
    stats = Counter()
    dest = d / f"cceval_{split}_member_tail.jsonl.gz"
    with gzip.open(dest, "wt") as out:
        for shard in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
            with gzip.open(shard, "rt", encoding="utf8") as f:
                for r in map(json.loads, f):
                    tid = r["id"]
                    if tid not in keep:
                        continue
                    seq = original[tid]
                    mark = encode("\n\n# file path: " + r["path"] + "\n\n")
                    bound = next(i for i in range(len(seq)-len(mark), 0, -1) if seq[i:i+len(mark)] == mark)
                    old = set(re.findall(r"\b[A-Za-z_]\w*\b", decode(seq[1:bound])))
                    _, members = catalog(r, r["files"])
                    missing = list(dict.fromkeys(m for m in members if m not in old))
                    prompt = seq
                    if missing:
                        limit = min(96, (bound-1)//5)
                        chosen = []
                        for m in missing[:24]:
                            proposed = encode("\n# Additional members: " + ", ".join(chosen+[m]) + "\n")
                            if len(proposed) > limit:
                                break
                            chosen.append(m)
                        if chosen:
                            tail = encode("\n# Additional members: " + ", ".join(chosen) + "\n")
                            prompt = seq[:bound-len(tail)] + tail + seq[bound:]
                    if len(prompt) != len(seq) or prompt[bound:] != seq[bound:]:
                        raise ValueError("changed local context")
                    out.write(json.dumps(dict(id=tid, repo=r["repo"], prompts={"anchor":seq, "member_tail":prompt}))+"\n")
                    stats["n"] += 1
                    stats["changed"] += prompt != seq
                    # Labels are consulted only for the post-hoc visibility diagnostic.
                    if split == "dev":
                        gold = first(refs[tid]["groundtruth"])
                        new = set(re.findall(r"\b[A-Za-z_]\w*\b", decode(prompt[1:bound])))
                        stats["newly_visible"] += gold in new and gold not in old
                        stats["removed"] += gold in old and gold not in new
    if stats["n"] != len(keep):
        raise ValueError("incomplete split")
    print(stats, flush=True)
    (RESULTS / f"cc_member_tail_{split}_coverage.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","confirm","replication384"])
    main(parser.parse_args().split)

