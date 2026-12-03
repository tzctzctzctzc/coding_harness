"""Compare the author prompt and the deployed prompt with the same 96-token cap."""
import argparse
import json
from collections import defaultdict
from statistics import mean

from air_multimodel_table1 import OUTPUT, references, rows, write_json
from air_output_policy import variants
from air_repo_call_witness import RAW_RENDERER
from air_repo_layout_iteration import BACKBONES, QWEN_7B, definitions, weights
from air_table1 import RESULTS, UPSTREAM, read, scorer


def prompts(model):
    if model == QWEN_7B:
        for row in rows(RESULTS / "air_method_trials/full_replay.jsonl.gz"):
            for tag, tid, arm, _, _ in row["assignments"]:
                if tag == "repoapi" and arm in ("air", "long_local_native"):
                    assert not row["regex"]
                    yield tid, "air" if arm == "air" else "selected", row
        return
    for row in rows(OUTPUT / model / "repoapi_inputs.jsonl.gz"):
        for arm, key in (("air", "air"), ("selected", "air" if model in RAW_RENDERER else "harness")):
            yield row["id"], arm, row["prompts"][key]


def run(model, fraction, until, engine=None):
    from vllm import LLM, SamplingParams
    folder = RESULTS / "air_same_cap96" / model
    folder.mkdir(exist_ok=True, parents=True)
    refs = references("repoapi")
    known = definitions(refs)
    metrics = scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    stream = {r["id"]: r for r in rows(RESULTS / "air_repo_streaming_budget" / model / "predictions.jsonl")}
    assert set(refs) == set(stream) and len(refs) == 1600
    path = folder / "predictions.jsonl"
    done = {r["sha256"]: r for r in rows(path)} if path.exists() else {}
    hashes = defaultdict(dict)
    unique = {}
    for tid, arm, entry in prompts(model):
        key = entry["sha256"]
        hashes[tid][arm] = key
        unique[key] = entry
    assert set(hashes) == set(refs)
    assert all(v["selected"] == stream[i]["prompt_sha256"] for i, v in hashes.items())
    panel = read("larger_panel_ids.json")["repoapi"]
    for phase, ids in (("development", panel["dev"]), ("confirmation", panel["confirm"]), ("full", list(refs))):
        pending = list(dict.fromkeys(k for i in ids for k in hashes[i].values() if k not in done))
        if pending and engine is None:
            engine = LLM(str(weights(model)), dtype="bfloat16", max_model_len=10000,
                         gpu_memory_utilization=fraction, max_num_seqs=64, disable_log_stats=True)
        with path.open("a", encoding="utf8") as output:
            for start in range(0, len(pending), 128):
                batch = pending[start:start+128]
                generated = engine.generate([unique[k]["prompt"] for k in batch],
                                            SamplingParams(temperature=0, max_tokens=96), use_tqdm=False)
                for k, sample in zip(batch, generated):
                    assert len(sample.prompt_token_ids) == unique[k]["input_tokens"] <= 8000
                    result = sample.outputs[0]
                    done[k] = dict(sha256=k, text=result.text, tokens=len(result.token_ids))
                    output.write(json.dumps(done[k]) + "\n")
                output.flush()
                print(model, phase, start + len(batch), "/", len(pending), flush=True)
        values = defaultdict(list)
        for i in ids:
            ref = refs[i]
            m = ref["metadata"]
            target = ref["groundtruth"]
            for arm in ("air", "selected", "online"):
                rec = stream[i] if arm == "online" else done[hashes[i][arm]]
                text = rec["text"]
                trimmed = variants(text, ref["prompt"], m["file"], known[m["repository"]], "", None)["repo_call"]
                for label, candidate in (("raw", text), ("extract", trimmed)):
                    values[arm + "_" + label].append((
                        metrics["compute_EM"](target, candidate), metrics["compute_ES"](target, candidate),
                        *metrics["compute_identifier_match"](candidate, target), rec.get("tokens", rec.get("emitted_tokens"))))
        scores = {}
        for key, records in values.items():
            averages = [mean(x) for x in zip(*records)]
            scores[key] = dict(zip(UPSTREAM, [100*x for x in averages[:4]]), mean_tokens=averages[4])
        report = dict(n=len(ids), max_tokens=96, temperature=0, scores=scores)
        write_json(folder / (phase+".json"), report)
        print(model, phase, {k: round(v["EM"], 2) for k,v in scores.items()}, flush=True)
        if phase == until:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=BACKBONES)
    cli.add_argument("--fraction", type=float, default=.86)
    cli.add_argument("--until", choices=("development", "confirmation", "full"), default="full")
    args = cli.parse_args()
    run(args.model, args.fraction, args.until)
