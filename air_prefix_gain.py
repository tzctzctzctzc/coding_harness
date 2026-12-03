"""Measure whether opening a longer local window helps when it actually exposes another AST chunk."""
import argparse
from collections import defaultdict
import gzip
import json
from tokenizers import Tokenizer
from air_chunks import ROOT, dataset
from air_trial_runner import summarize

R = ROOT / "results"
T = R / "air_method_trials"
SHORT = "boundary"
LONG = "long_local_native"


def run(stage):
    folder = T / ("dev_eager" if stage == "dev" else "full_upstream")
    _, labels = summarize(stage, {"repoapi": [SHORT, LONG]}, folder)
    prompts = {r["metadata"]["task_id"]: r["prompt"] for r in dataset("repoapi")}
    tok = Tokenizer.from_file(str(ROOT / "assets/Qwen2.5-Coder-7B/tokenizer.json"))
    extra = {}
    for path in (R / "air_rank_official").glob(f"repoapi_{stage}_*.jsonl.gz"):
        with gzip.open(path, "rt") as f:
            for r in map(json.loads, f):
                visible = prompts[r["id"]]
                local = len(tok.encode(visible, add_special_tokens=False).ids)
                extended = len(tok.encode(visible + "\n", add_special_tokens=False).ids)
                budget = max(1, min(6144, r["meta"]["tokens"]["air"] - 1000))
                extra[r["id"]] = min(extended, budget) - min(local, 2200)
    paired = defaultdict(dict)
    for z in labels:
        if z["policy"] == "repo_call":
            paired[z["id"]][z["arm"]] = z
    assert len(paired) == (512 if stage == "dev" else 1600)
    def summarize_ids(ids):
        rows = [(paired[i][SHORT], paired[i][LONG], extra[i] >= 800) for i in ids]
        out = {"n": len(rows)}
        for field in ("paper", "benchmark"):
            out[field] = dict(short=sum(s[field] for s, _, _ in rows),
                              long=sum(l[field] for _, l, _ in rows),
                              routed=sum((l if more else s)[field] for s, l, more in rows),
                              wins=sum(l[field] > s[field] for s, l, _ in rows),
                              losses=sum(l[field] < s[field] for s, l, _ in rows))
        return out
    groups = {"all": sorted(paired),
              "extra_under_one_chunk": [i for i in paired if extra[i] < 800],
              "extra_at_least_one_chunk": [i for i in paired if extra[i] >= 800]}
    repos = defaultdict(list)
    for i, records in paired.items():
        repos[records[SHORT]["repo"]].append(i)
    out = {"groups": {k: summarize_ids(ids) for k, ids in groups.items()},
           "repos": {repo: summarize_ids(ids) for repo, ids in sorted(repos.items())}}
    (T / f"prefix_gain_{stage}.json").write_text(json.dumps(out, indent=2))
    print(out["groups"], flush=True)
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "full"])
    run(p.parse_args().stage)
