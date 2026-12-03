"""Score named paired predictions with the released benchmark metrics and resample repositories."""
import argparse
import json
from collections import Counter, defaultdict

from full_prepare import paths, root_for
from full_score import aggregate, eval_metric, get_parser, score_one
from prepare import RESULTS, load_jsonl


def evaluate(tag, split, controls, methods, files, dest):
    refs = {r["metadata"]["task_id"]: r for r in load_jsonl(paths(tag)[0])}
    plan = json.loads((RESULTS / "larger_panel_ids.json").read_text())[tag]
    if split == "full":
        expected = list(refs)
    elif split == "replication384" and tag == "cceval":
        expected = json.loads((RESULTS/"crosscode_new_method_replication_ids.json").read_text())["ids"]
    else:
        expected = plan[split]
    names = list(dict.fromkeys(controls + methods))
    by_id = defaultdict(dict)
    for source in files:
        records = load_jsonl(RESULTS / source)
        if len(records) != len(expected) or {r["id"] for r in records} != set(expected):
            raise ValueError(f"Incomplete prediction set in {source}")
        for row in records:
            for name, prediction in row["predictions"].items():
                if name not in names:
                    continue
                previous = by_id[row["id"]].setdefault(name, prediction)
                if previous != prediction:
                    raise ValueError((row["id"], name, "conflicting predictions"))
    eval_metric.parser = get_parser("python")
    scores = []
    counts = defaultdict(Counter)
    for tid in expected:
        ref = refs[tid]
        repo = ref["metadata"].get("repository") or tid.split("/")[0]
        record = {}
        cache = {}
        for name in names:
            value = by_id[tid][name]
            if value not in cache:
                cache[value] = score_one(tag, tid, value, ref)
            em, es = cache[value]
            record[name] = {"em": em, "es": es}
            counts[repo][name] += em
        counts[repo]["n"] += 1
        scores.append(dict(id=tid, repo=repo, scores=record))
    out = dict(benchmark=tag, split=split, sources=files, n=len(expected), repositories=len(counts))
    for control in controls:
        compared = [n for n in names if n != control]
        # The released aggregation wrapper uses "baseline" as the reference name.
        remap = {"baseline": control, **{"method_" + n: n for n in compared}}
        pairs = [dict(r, scores={k: r["scores"][v] for k, v in remap.items()}) for r in scores]
        metrics = aggregate(pairs, tag)
        out["methods"] = {remap[k]: v for k, v in metrics["methods"].items()}
        out["against_" + control] = {remap[k]: v for k, v in metrics["paired_vs_baseline"].items()}
        if split == "full":
            used = set(plan["dev"] + plan["confirm"])
            if tag == "cceval":
                pilot = json.loads((RESULTS/"manifest.json").read_text())
                used.update(pilot["dev"] + pilot["hold"])
            early = {r["id"] for f in root_for(tag).glob("*_scored_*.jsonl") for r in load_jsonl(f)}
            previous = used | early
            exposure = json.loads((root_for(tag)/"literal_exposure.json").read_text())
            if set(exposure) != set(refs):raise ValueError("incomplete reference-exposure audit")
            subsets = {
                "outside_panels_and_early_scores": [r for r in pairs if r["id"] not in previous],
                "no_literal_target_in_other_files": [r for r in pairs if not exposure[r["id"]]],
            }
            for label, records in subsets.items():
                subset = aggregate(records, tag)
                out[label + "_against_" + control] = {
                    "n": subset["n"], "repositories": subset["repositories"],
                    "methods": {remap[k]:v for k,v in subset["methods"].items()},
                    "comparisons": {remap[k]:v for k,v in subset["paired_vs_baseline"].items()},
                }
    out["correct_by_repository"] = counts
    (RESULTS / dest).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "correct_by_repository"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("split")
    p.add_argument("controls")
    p.add_argument("methods")
    p.add_argument("dest")
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    evaluate(a.tag, a.split, a.controls.split(","), a.methods.split(","), a.files, a.dest)

