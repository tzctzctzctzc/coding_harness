"""Measure which reference member names actually occur in the frozen, truncated cross-file input."""
import gzip
import json
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from full_prepare import paths
from full_score import eval_metric, get_parser, score_one
from member_diagnosis import first
from prepare import ASSETS, RESULTS, load_jsonl


def main():
    official, shards = paths("cceval")
    refs = {r["metadata"]["task_id"]: r for r in load_jsonl(official)}
    files = {r["task_id"]: r["path"] for shard in shards
             for r in pq.read_table(shard, columns=["task_id", "path"]).to_pylist()}
    predictions = {r["id"]: r["predictions"] for r in
                   load_jsonl(RESULTS / "panel_cceval_full_baseline_anchor.jsonl")}
    tok = AutoTokenizer.from_pretrained(ASSETS / "Qwen2.5-Coder-1.5B")
    eval_metric.parser = get_parser("python")
    groups = defaultdict(Counter)
    seen = set()
    with gzip.open(RESULTS / "larger_panels/cceval_full_pair.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            tid = row["id"]
            if tid in seen:
                raise ValueError(tid)
            seen.add(tid)
            ref = refs[tid]
            gold = first(ref["groundtruth"])
            marker = tok.encode("\n\n# file path: " + files[tid] + "\n\n", add_special_tokens=False)
            present, correct = [], []
            for mode in ("baseline", "anchor"):
                tokens = row["prompts"][mode]
                pos = next(i for i in range(len(tokens) - len(marker), 0, -1)
                           if tokens[i:i + len(marker)] == marker)
                cross = tok.decode(tokens[1:pos], clean_up_tokenization_spaces=False)
                present.append(bool(gold and gold in re.findall(r"\b[A-Za-z_]\w*\b", cross)))
                correct.append(score_one("cceval", tid, predictions[tid][mode], ref)[0])
            label = {(False, False): "neither", (False, True): "newly_visible",
                     (True, True): "both", (True, False): "removed"}[tuple(present)]
            for key in ("all", label if gold else "no_reference_identifier"):
                d = groups[key]
                d["n"] += 1
                d["baseline_correct"] += correct[0]
                d["anchor_correct"] += correct[1]
                d["gained"] += int(correct == [0, 1])
                d["lost"] += int(correct == [1, 0])
    if seen != set(refs) or set(predictions) != seen:
        raise ValueError("coverage")
    result = dict(definition="Post-hoc lexeme membership anywhere in decoded cross-file tokens, excluding the current file path and local prefix. An occurrence alone does not establish semantic relevance or causation.", groups=groups)
    (RESULTS / "cc_displayed_member_full.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(groups))


if __name__ == "__main__":
    main()

