"""Re-score the frozen experiments from raw predictions using the released benchmark functions."""
import argparse
import hashlib
import json

from full_prepare import paths
from full_score import aggregate, eval_metric, get_parser, score_one
from prepare import RESULTS, load_jsonl


# Each row uses one generator for both the control and the proposed prompt.
RUNS = [
    ("1.5B F16", "cceval", "RLCoder", "qwen15_utf8_f16/panel_cceval_full_primary.jsonl"),
    ("1.5B F16", "repoapi", "RLCoder", "qwen15_utf8_f16/panel_repoapi_full_primary.jsonl"),
    ("7B F16", "cceval", "RLCoder", "panel_cceval_full_baseline_anchor.jsonl"),
    ("7B F16", "repoapi", "RLCoder", "panel_repoapi_full_primary.jsonl"),
    ("32B Q4_K_M", "cceval", "RLCoder", "qwen32_q4km/panel_cceval_full_baseline_anchor.jsonl"),
    ("1.5B F16", "cceval", "UniXcoder RG1", "qwen15_utf8_f16/panel_cceval_full_exact_rg1.jsonl"),
    ("7B F16", "cceval", "UniXcoder RG1", "panel_cceval_full_release_rg1_exact.jsonl"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(available):
    eval_metric.parser = get_parser("python")
    refs = {}
    for tag in {r[1] for r in RUNS}:
        refs[tag] = {r["metadata"]["task_id"]:r for r in load_jsonl(paths(tag)[0])}
    summaries = []
    hashes = {}
    for model, tag, retrieval, file in RUNS:
        if available and not (RESULTS / file).is_file():
            continue
        rows = load_jsonl(RESULTS / file)
        if len(rows) != len(refs[tag]) or {r["id"] for r in rows} != set(refs[tag]):
            raise ValueError(f"Official IDs do not match {file}")
        predictions = {r["id"]: r for r in rows}
        names = ("baseline", "anchor") if retrieval == "RLCoder" else ("rg1_budget", "exact_rg1")
        pack = (f"larger_panels/{tag}_full_pair.jsonl.gz" if retrieval == "RLCoder" else
                "larger_panels/cceval_full_rg1_exact.jsonl.gz")
        if pack not in hashes:
            hashes[pack] = digest(RESULTS / pack)
        scores = []
        for tid, ref in refs[tag].items():
            row = predictions[tid]
            repo = ref["metadata"].get("repository") or tid.split("/")[0]
            if row["repo"] != repo:
                raise ValueError(f"Repository mismatch: {tid}")
            pair = {}
            for std_name, name in zip(("baseline", "method"), names):
                em, es = score_one(tag, tid, row["predictions"][name], ref)
                pair[std_name] = dict(em=em, es=es)
            scores.append(dict(id=tid, repo=repo, scores=pair))
        metrics = aggregate(scores, tag)
        summaries.append(dict(model=model, benchmark=tag, retrieval=retrieval, pack=pack,
                              predictions=file, predictions_sha256=digest(RESULTS/file),
                              methods=names, n=metrics["n"], repositories=metrics["repositories"],
                              baseline=metrics["methods"]["baseline"], method=metrics["methods"]["method"],
                              paired=metrics["paired_vs_baseline"]["method"]))
    return dict(prompt_sha256=hashes, full_runs=summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--available", action="store_true", help="Score only files already on disk")
    p.add_argument("--save", action="store_true", help="Save results/verified_full_results.json")
    a = p.parse_args()
    result = evaluate(a.available)
    value = json.dumps(result,indent=2)
    if a.save:
        (RESULTS / "verified_full_results.json").write_text(value)
    print(value)

