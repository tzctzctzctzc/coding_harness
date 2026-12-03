"""On the fixed RepoEval development panel, separate a final newline from the additional context."""
import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import time
from air_chunks import ROOT, dataset
from air_score import score as paper_em

def inspect(stage_dir):
    results = ROOT / "results"
    ids = set(json.loads((results / "larger_panel_ids.json").read_text())["repoapi"]["dev"])
    truth = {r["metadata"]["task_id"]: r["groundtruth"] for r in dataset("repoapi")}
    src = results / "air_benchmark_sources/repoeval_compute_score.py"
    fn = next(n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "compute_EM")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), scope)
    records = {tid: {} for tid in ids}
    for path in (results / "air_predictions/repoapi_full.jsonl", stage_dir / "repoapi_dev.jsonl"):
        with path.open() as stream:
            for row in map(json.loads, stream):
                tid, arm = row["id"], row["arm"]
                if tid in ids and arm in ("air", "air_newline", "joint", "boundary"):
                    assert arm not in records[tid] and row["execution"]=="upstream"
                    assert row["engine_input_tokens"]<=8000 and row["generated_tokens"]<=48
                    records[tid][arm] = row
    arms = ["air", "air_newline", "joint", "boundary"]
    assert all(set(v)==set(arms) for v in records.values())
    pairs = [("air_newline", "air"), ("boundary", "joint"), ("boundary", "air_newline"), ("joint", "air")]
    stats = {}
    for metric in ("paper", "benchmark"):
        labels = {}
        for tid, values in records.items():
            labels[tid] = {a: int(paper_em(truth[tid], r["text"]) if metric=="paper"
                                   else scope["compute_EM"](truth[tid], [r["text"]], 1)) for a, r in values.items()}
        contrasts = {}
        for a, b in pairs:
            changes = Counter(v[a]-v[b] for v in labels.values())
            contrasts[a+" vs "+b] = dict(wins=changes[1], losses=changes[-1],
                                          delta_pp=100*(changes[1]-changes[-1])/len(ids))
        stats[metric] = dict(correct={a:sum(v[a] for v in labels.values()) for a in arms}, contrasts=contrasts)
    report = dict(scope="fixed development IDs; exploratory after confirmation; excluded from frozen method selection",
                  n=len(ids), scores=stats,
                  changed_raw_prompts=sum(v["air"]["sha256"]!=v["air_newline"]["sha256"] for v in records.values()),
                  changed_augmented_prompts=sum(v["joint"]["sha256"]!=v["boundary"]["sha256"] for v in records.values()))
    (results / "air_line_ablation_dev.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

def main(pid):
    while pid and Path(f"/proc/{pid}").exists():
        time.sleep(10)
    results = ROOT / "results"
    if not (results / "air_missing_fallback_predictions.jsonl").is_file():
        raise RuntimeError("The frozen full evaluation has yet to finish")
    os.environ["AIR_EXECUTION"] = "upstream"
    from air_study import run
    from air_trial_runner import load_cache
    location = results / "air_line_ablation"
    shared={"engine":None,"texts":{},"lengths":{}}
    paths=list((results/"air_predictions").glob("repoapi_*.jsonl"))
    paths.extend((results/"air_method_trials/full_upstream").glob("repoapi_*.jsonl"))
    load_cache(shared,"upstream",paths)
    run("dev", {"repoapi": ["air_newline", "joint"]}, output_dir=location,shared=shared)
    inspect(location)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--after-pid", type=int)
    main(parser.parse_args().after_pid)
