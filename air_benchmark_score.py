"""Rescore frozen generations with the two benchmark publishers' EM implementations."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from air_chunks import ROOT, dataset
from air_score import score as paper_em
from air_compare import cluster_interval

RESULTS = ROOT / "results"
SOURCES = RESULTS / "air_benchmark_sources"
PUBLISHER_BLOBS = {
    "eval_metric.py": "453a9ce4600f87a12b58274428d1a37cb5860072",
    "eval_utils.py": "f33543a675016545fe591aaa942a3e49d569a278",
    "repoeval_compute_score.py": "ba13d530e5c795f3e7747a456414f7ddcb3c270a",
}

def initialize():
    global cross_metric, repo_em, refs
    for name, expected in PUBLISHER_BLOBS.items():
        raw = (SOURCES / name).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual != expected:
            raise ValueError(("source file differs from publisher", name, actual))
    sys.path.insert(0, str(ROOT / "assets/RLCoder-main/utils"))
    sys.path.insert(0, str(SOURCES))
    import eval_metric
    from tree_sitter_languages import get_parser
    eval_metric.parser = get_parser("python")
    cross_metric = eval_metric.process_examples
    tree = ast.parse((SOURCES / "repoeval_compute_score.py").read_text())
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "compute_EM")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "repoeval_compute_score.py", "exec"), ns)
    repo_em = ns["compute_EM"]
    refs = {tag: {r["metadata"]["task_id"]: r for r in dataset(tag)} for tag in ("cceval", "repoapi")}

def evaluate(key):
    tag, tid, text = key
    ref = refs[tag][tid]
    if tag == "repoapi":
        return int(repo_em(ref["groundtruth"], [text], 1))
    _, exact = cross_metric("python", ({"task_id": tid, "pred": text}, ref))
    return exact

def repo_line_extent(reference, prediction, exact):
    if exact:
        return "exact_line"
    if not paper_em(reference, prediction):
        return "both_wrong"
    target = [s.strip() for s in reference.splitlines() if s.strip()]
    generated = [s.strip() for s in prediction.splitlines() if s.strip()]
    lines = generated[:len(target)]
    if target and len(lines)==len(target) and lines[:-1]==target[:-1] and lines[-1].startswith(target[-1]):
        return "extra_text_on_last_line"
    target_code = [s for s in target if not s.startswith("#")]
    generated_code = [s for s in generated if not s.startswith("#")]
    if generated_code[:len(target_code)] == target_code and generated != generated_code:
        return "exact_after_skipping_comments"
    return "other_paper_only_match"

def compare_arms(labels, repositories, method):
    records = list(labels.values())
    winner = method["primary"]
    comparisons = {}
    for arm in method["arms"]:
        grouped = defaultdict(lambda: [0,0])
        for tid, r in sorted(labels.items()):
            cell = grouped[repositories[tid]]
            cell[0] += 1
            cell[1] += r[winner] - r[arm]
        comparisons[arm] = {
            "correct": sum(r[arm] for r in records), "n": len(records),
            "em": 100 * sum(r[arm] for r in records) / len(records),
            "wins_vs_arm": sum(r[winner] > r[arm] for r in records),
            "losses_vs_arm": sum(r[winner] < r[arm] for r in records),
            "delta_pp_vs_arm": 100*sum(v[1] for v in grouped.values())/len(records),
            "repo_bootstrap_95_vs_arm": cluster_interval(list(grouped.values())),
        }
    return comparisons

def run(stage, jobs):
    frozen = json.loads((RESULTS / "air_frozen_methods.json").read_text())
    panel = json.loads((RESULTS / "larger_panel_ids.json").read_text())
    missing = set(json.loads((RESULTS / "air_source_validation.json").read_text())["missing_tasks"])
    groups = defaultdict(list)
    expected = {}
    for tag, method in frozen.items():
        rows = dataset(tag)
        ids = set(panel[tag]["confirm"]) if stage == "confirm" else {r["metadata"]["task_id"] for r in rows}
        if tag == "cceval":
            ids -= missing
        expected[tag] = {(i, a) for i in ids for a in method["arms"]}
        seen = set()
        with (RESULTS / "air_predictions" / f"{tag}_{stage}.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                pair = (r["id"], r["arm"])
                if pair in seen:
                    raise ValueError(("duplicate prediction", tag, pair))
                seen.add(pair)
                groups[tag, r["id"], r["text"]].append((r["arm"], r["repo"]))
        if seen != expected[tag]:
            raise ValueError(("incomplete predictions", tag, len(seen), len(expected[tag])))
    cached = {}
    cache_path = RESULTS / "air_benchmark_em_cache.jsonl"
    if cache_path.exists():
        with cache_path.open() as f:
            for row in map(json.loads, f):
                cached[tuple(row[:3])] = row[3]
    fresh = [k for k in groups if k not in cached]
    with ProcessPoolExecutor(jobs, initializer=initialize) as pool, cache_path.open("a") as out:
        for idx, (key, value) in enumerate(zip(fresh, pool.map(evaluate, fresh, chunksize=4)), 1):
            cached[key] = value
            out.write(json.dumps([*key, value]) + "\n")
            if idx % 64 == 0:
                out.flush()
            if idx % 512 == 0:
                print("publisher metrics", idx, "/", len(fresh), flush=True)
    out_stats = {"source_git_blobs": PUBLISHER_BLOBS, "stage": stage, "scope": "verified repositories", "datasets": {}}
    values = defaultdict(lambda: defaultdict(dict))
    repositories = defaultdict(dict)
    repo_refs = {r["metadata"]["task_id"]: r["groundtruth"] for r in dataset("repoapi")}
    repo_extent = defaultdict(dict)
    for key, assigned in groups.items():
        tag, tid, _ = key
        for arm, repo in assigned:
            values[tag][tid][arm] = cached[key]
            repositories[tag][tid] = repo
            if tag == "repoapi":
                repo_extent[tid][arm] = repo_line_extent(repo_refs[tid], key[2], cached[key])
    for tag, method in frozen.items():
        out_stats["datasets"][tag] = compare_arms(values[tag], repositories[tag], method)
        if stage=="full":
            used = set(panel[tag]["dev"]) | set(panel[tag]["confirm"])
            untouched = {tid:r for tid,r in values[tag].items() if tid not in used}
            out_stats.setdefault("outside_development_and_confirmation",{})[tag] = compare_arms(untouched, repositories[tag], method)
    winner = frozen["repoapi"]["primary"]
    transitions = defaultdict(int)
    for arms in repo_extent.values():
        transitions[arms["air"]+" -> "+arms[winner]] += 1
    out_stats["repoapi_line_extent_transitions"] = dict(sorted(transitions.items()))
    target = RESULTS / f"air_benchmark_em_{stage}.json"
    target.write_text(json.dumps(out_stats, indent=2))
    print(json.dumps(out_stats["datasets"]), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["confirm", "full"])
    p.add_argument("--jobs", default=4, type=int)
    args = p.parse_args()
    run(args.stage, args.jobs)
