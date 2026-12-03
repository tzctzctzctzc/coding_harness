"""Check paired RepoEval runs against the released repository archive and scorer."""
import argparse
import json
from pathlib import Path
from statistics import mean

from air_multimodel_table1 import references, rows, write_json
from air_table1 import UPSTREAM, read, scorer
from air_verify_multimodel_table1 import load_definitions
from air_output_policy import variants


def verify(folder, old_predictions, control_arm):
    panels = read("larger_panel_ids.json")["repoapi"]
    data = references("repoapi")
    known = load_definitions()
    fingerprint = read("air_run_manifest.json")["author_sources"]["evaluation.py"]
    metric = scorer(fingerprint)
    controls = {(r["id"], r["arm"]): r for r in rows(old_predictions)
                if r.get("tag", "repoapi") == "repoapi" and r["arm"] in ("air", control_arm)}
    assert all((i, arm) in controls for i in data for arm in ("air", control_arm))
    predictions = {}
    for row in rows(folder / "predictions.jsonl"):
        key = row["id"], row["arm"]
        assert key not in predictions and 0 < row["input_tokens"] <= 8000 and 0 <= row["output_tokens"] <= 48
        predictions[key] = row

    def target_and_completion(row, extract):
        ref = data[row["id"]]
        meta = ref["metadata"]
        assert row["repo"] == meta["repository"]
        text = row["text"]
        if extract:
            text = variants(text, ref["prompt"], meta["file"], known[row["repo"]], "", None)["repo_call"]
        return ref["groundtruth"], text

    def evaluate(row, extract=True):
        truth, text = target_and_completion(row, extract)
        return (metric["compute_EM"](truth, text), metric["compute_ES"](truth, text),
                *metric["compute_identifier_match"](text, truth))

    def exact(row, extract=True):
        return metric["compute_EM"](*target_and_completion(row, extract))

    checked = {}
    for phase, ids in (("development", panels["dev"]), ("confirmation", panels["confirm"]), ("full", list(data))):
        path = folder / (phase + ".json")
        if not path.is_file():
            continue
        expected = json.loads(path.read_text(encoding="utf8"))
        prior = [exact(controls[i, control_arm]) for i in ids]
        air_raw = sum(exact(controls[i, "air"], extract=False) for i in ids)
        air_same_extract = sum(exact(controls[i, "air"]) for i in ids)
        checked[phase] = {}
        for arm, record in expected.items():
            generated = [predictions[i, arm] for i in ids]
            measured = [evaluate(row) for row in generated]
            em = [value[0] for value in measured]
            paired = list(zip(prior, em))
            assert len(ids) == record["n"] and sum(prior) == record["v1_correct"] and sum(em) == record["correct"]
            assert sum(b > a for a, b in paired) == record["wins"] and sum(b < a for a, b in paired) == record["losses"]
            assert all(abs(100 * mean(values) - record["metrics"][key]) < 1e-8
                       for key, values in zip(UPSTREAM, zip(*measured)))
            checked[phase][arm] = {"n": len(ids), "correct": sum(em), "v1_correct": sum(prior),
                                   "air_raw_correct": air_raw, "air_same_extractor_correct": air_same_extract}
            if phase == "full":
                raw = [evaluate(row, extract=False) for row in generated]
                checked[phase][arm]["raw_metrics"] = {key: 100 * mean(values)
                                                       for key, values in zip(UPSTREAM, zip(*raw))}
    assert "development" in checked
    return {"scorer_sha256": fingerprint, "verified": checked}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("v1_predictions", type=Path)
    cli.add_argument("--control-arm", default="harness")
    args = cli.parse_args()
    report = verify(args.folder, args.v1_predictions, args.control_arm)
    write_json(args.folder / "cpu_check.json", report)
    print(report)
