"""Evaluate an AIRCoder-R control using the same cursor and token budget as the selected method."""
from collections import defaultdict
import gzip
import hashlib
import json
import os
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from air_chunks import ROOT, STAGE, dataset
from air_dual_summary import pair
from air_table1 import RESULTS, UPSTREAM, read, scorer

OUT = RESULTS / "air_table1_cursor_control"
TRIAL = RESULTS / "air_method_trials/full_upstream/cceval_full.jsonl"
REPLAY = RESULTS / "air_replay_full.jsonl.gz"
BASELINE = "native_air"
METHOD = "source_native"


def records(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def generate():
    os.environ["AIR_EXECUTION"] = "upstream"
    # The output-policy utilities also expose a generator.py from RLCoder.
    from pathlib import Path
    import generator

    assert Path(generator.__file__).resolve() == (STAGE / "AIRCoder/src/generator.py").resolve()
    from air_study import run
    from air_trial_runner import load_cache

    shared = {"engine": None, "texts": {}, "lengths": {}}
    previous = RESULTS / "air_predictions"
    load_cache(shared, "upstream", [previous / "cceval_confirm.jsonl", previous / "cceval_full.jsonl", TRIAL])
    run("full", {"cceval": [BASELINE]}, output_dir=OUT, shared=shared)


def verify_prompts(predictions):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / "assets/Qwen2.5-Coder-7B/tokenizer.json"))
    prefix, suffix, middle = [tok.token_to_id("<|fim_" + word + "|>") for word in ("prefix", "suffix", "middle")]
    assert all(token is not None for token in (prefix, suffix, middle))
    eligible = {key: row["sha256"] for key, row in predictions.items()}
    checked = {}
    with gzip.open(REPLAY, "rt", encoding="utf8") as stream:
        for row in map(json.loads, stream):
            assignments = [(i, arm, repo) for tag, i, arm, repo, _ in row["assignments"]
                           if tag == "cceval" and (i, arm) in eligible]
            if not assignments:
                continue
            ids = row["prompt"]["prompt_token_ids"]
            assert not row["regex"] and len(ids) == row["input_tokens"]
            assert ids[-2:] == [suffix, middle]
            local = ids[len(ids) - 1 - ids[::-1].index(prefix):]
            encoded = json.dumps(row["prompt"], separators=(",", ":")).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            for tid, arm, repo in assignments:
                key = tid, arm
                pred = predictions[key]
                assert eligible.pop(key) == digest == row["sha256"] and pred["repo"] == repo
                assert len(ids) == pred["input_tokens"] == pred["engine_input_tokens"] <= 8000
                assert pred["execution"] == "upstream" and 0 <= pred["generated_tokens"] <= 48
                checked[key] = (len(ids), local)
    assert not eligible
    for tid, arm in checked:
        if arm == BASELINE:
            assert checked[tid, arm] == checked[tid, METHOD]


def summarize():
    corpus = {row["metadata"]["task_id"]: row for row in dataset("cceval")}
    manifest = read("air_run_manifest.json")
    metric = scorer(manifest["author_sources"]["evaluation.py"])
    raw = list(records(OUT / "cceval_full.jsonl"))
    proposed = [r for r in records(TRIAL) if r["arm"] == METHOD]
    inputs = {(row["id"], row["arm"]): row for row in raw + proposed}
    assert len(raw) == len(proposed) == 2644 and len(inputs) == 5288
    assert {row["id"] for row in raw} == {row["id"] for row in proposed}
    assert {row["arm"] for row in raw} == {BASELINE}
    verify_prompts(inputs)
    fallback = list(records(RESULTS / "air_missing_fallback_predictions.jsonl"))
    assert len(fallback) == 21
    for r in fallback:
        assert r["execution"] == "upstream" and r["output_tokens"] <= 48
        for arm in (BASELINE, METHOD):
            key = r["id"], arm
            assert key not in inputs
            inputs[key] = {**r, "arm": arm}
    assert len(inputs) == 2 * len(corpus) == 2 * 2665
    labels = []
    totals = defaultdict(list)
    for (tid, arm), row in inputs.items():
        reference = corpus[tid]
        assert row["repo"] == reference["metadata"]["repository"]
        text, target = row["text"], reference["groundtruth"]
        scores = (metric["compute_EM"](target, text), metric["compute_ES"](target, text),
                  *metric["compute_identifier_match"](text, target))
        totals[arm].append(scores)
        labels.append({**row, **dict(zip(UPSTREAM, scores))})
    panel = read("larger_panel_ids.json")["cceval"]
    dev = set(panel["dev"])
    confirm = set(panel["confirm"])
    dev_repos = {corpus[tid]["metadata"]["repository"] for tid in dev}
    outside = {tid for tid, row in corpus.items() if row["metadata"]["repository"] not in dev_repos}
    assert not {corpus[tid]["metadata"]["repository"] for tid in confirm} & dev_repos
    subsets = {"full": set(corpus), "development": dev, "confirmation": confirm, "outside_development_repos": outside}
    report = {
        "scorer_sha256": manifest["author_sources"]["evaluation.py"],
        "protocol": manifest["paired_candidate_protocol"],
        "shared_fallback": len(fallback),
        "identical_input_token_counts": len(raw),
        "identical_local_cursor_token_sequences": len(raw),
        "metrics_pct": {arm: {name: 100 * mean(v) for name, v in zip(UPSTREAM, zip(*items))}
                        for arm, items in totals.items()},
        "paired": {name: pair(labels, METHOD, BASELINE, "EM", ids) for name, ids in subsets.items()},
    }
    assert report["paired"]["full"]["correct"] == 1084
    target = OUT / "comparison.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf8")
    artifact = RESULTS / "air_table1_cursor_control.zip"
    tmp = artifact.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        archive.write(ROOT / "air_table1_cursor_control.py", "air_table1_cursor_control.py")
        archive.write(target, target.name)
        archive.writestr("paired_predictions.jsonl", "".join(json.dumps(row) + "\n" for row in labels))
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
    tmp.replace(artifact)
    print({k: {field: s[field] for field in ("n", "correct", "baseline_correct", "gain_pp")}
           for k, s in report["paired"].items()}, flush=True)


if __name__ == "__main__":
    generate()
    summarize()
