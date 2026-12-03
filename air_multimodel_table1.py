"""Run and audit the additional Table 1 backbones under the paper protocol."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from air_chunks import ROOT, dataset, use_chunk_parser
from air_dual_summary import pair
from air_table1 import RESULTS, UPSTREAM, read, scorer

MODEL_ROOT = Path("/dev/shm/air-models")
OUTPUT = RESULTS / "air_multimodel_table1"
MODELS = {
    "Qwen2.5-Coder-3B": {"cceval": (34.45, 68.83, 45.74, 69.05), "repoapi": (49.62, 74.03, 54.00, 75.84)},
    "starcoder2-3b": {"cceval": (33.77, 68.12, 43.75, 68.06), "repoapi": (46.38, 72.14, 50.88, 74.48)},
    "deepseek-coder-1.3b-base": {"cceval": (31.26, 66.63, 41.84, 66.63), "repoapi": (43.94, 70.41, 48.25, 72.70)},
}
TAGS = ("cceval", "repoapi")
ARMS = ("air", "harness")
EXPECTED = {"cceval": 2665, "repoapi": 1600}
FIM = {
    "Qwen2.5-Coder-3B": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    "starcoder2-3b": ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    "deepseek-coder-1.3b-base": ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def references(tag):
    return {row["metadata"]["task_id"]: row for row in dataset(tag)}


def visible_query(row):
    metadata = row["metadata"]
    return {"prompt": row["prompt"], "metadata": {k: metadata[k] for k in ("task_id", "file", "repository")}}


def hash_prompt(prompt):
    text = prompt if isinstance(prompt, str) else json.dumps(prompt, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def assignment(prompt, count):
    assert 0 < count <= 8000
    return {"prompt": prompt, "sha256": hash_prompt(prompt), "input_tokens": count}


def make_row(ref, baseline, method, fallback=False):
    metadata = ref["metadata"]
    return dict(id=metadata["task_id"], repo=metadata["repository"],
                query_sha256=hash_prompt(ref["prompt"]), fallback=fallback,
                prompts=dict(air=baseline, harness=method))


def fallback_row(ref, db, tok):
    visible = visible_query(ref)
    db.update_infile_context(visible, False, False)
    prompt = tok.decode(visible["prompt_input_ids"])
    entry = assignment(prompt, len(tok(prompt)["input_ids"]))
    return make_row(ref, entry, entry, fallback=True)


def prepare_qwen(model):
    from utils_transformer import get_tokenizer
    use_chunk_parser()
    from database import Database

    model_path = MODEL_ROOT / model
    prior = ROOT / "assets/Qwen2.5-Coder-7B"
    tok, old = map(lambda p: get_tokenizer(str(p)), (model_path, prior))
    # Compare the tokenizer's normalized backend, including vocabulary, BPE merges,
    # special tokens and pre/postprocessing rather than model-level configuration.
    assert json.loads(tok.backend_tokenizer.to_str()) == json.loads(old.backend_tokenizer.to_str())
    assert tok.special_tokens_map == old.special_tokens_map
    db = Database(tok, None, 800, use_cache=True, skelton=False)
    inputs = {tag: defaultdict(dict) for tag in TAGS}
    desired = {"cceval": "source_native", "repoapi": "long_local_native"}
    for row in rows(RESULTS / "air_method_trials/full_replay.jsonl.gz"):
        for tag, tid, arm, repo, _ in row["assignments"]:
            if arm not in ("air", desired[tag]):
                continue
            label = "air" if arm == "air" else "harness"
            assert label not in inputs[tag][tid] and not row["regex"]
            record = assignment(row["prompt"], row["input_tokens"])
            assert record["sha256"] == row["sha256"]
            inputs[tag][tid][label] = record
    missing = set(read("air_source_validation.json")["missing_tasks"])
    path = OUTPUT / model
    path.mkdir(parents=True, exist_ok=True)
    for tag, prompts in inputs.items():
        refs = references(tag)
        absent = missing if tag == "cceval" else set()
        assert set(refs)-set(prompts) == absent
        target = path / (tag + "_inputs.jsonl.gz")
        temp = target.with_suffix(".tmp")
        with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as out:
            for tid, ref in refs.items():
                if tid in absent:
                    row = fallback_row(ref, db, tok)
                else:
                    assert set(prompts[tid]) == set(ARMS)
                    row = make_row(ref, prompts[tid]["air"], prompts[tid]["harness"])
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
        temp.replace(target)
    print(model, "verified shared tokenizer and input prompts", {t: len(x) for t, x in inputs.items()}, flush=True)


def generate(model, fraction, eager):
    from vllm import LLM, SamplingParams

    location = OUTPUT / model
    inputs = {tag: {r["id"]: r for r in rows(location / (tag+"_inputs.jsonl.gz"))} for tag in TAGS}
    refs = {tag: references(tag) for tag in TAGS}
    panels = read("larger_panel_ids.json")
    for tag, items in inputs.items():
        assert len(items) == EXPECTED[tag] and set(items) == set(refs[tag])
        for tid,r in items.items():
            assert r["query_sha256"] == hash_prompt(refs[tag][tid]["prompt"])
            assert all(v["sha256"] == hash_prompt(v["prompt"]) and v["input_tokens"] <= 8000
                       for v in r["prompts"].values())
    target = location / "predictions.jsonl"
    finished = {}
    if target.is_file():
        for row in rows(target):
            key = row["tag"], row["id"], row["arm"]
            assert key not in finished
            finished[key] = row
    engine = None
    params = SamplingParams(temperature=0, max_tokens=48)
    for phase in ("development", "confirmation", "full"):
        for tag, items in inputs.items():
            ids = panels[tag]["dev" if phase=="development" else "confirm"] if phase!="full" else items
            tasks = defaultdict(list)
            for i in ids:
                row = items[i]
                for arm, p in row["prompts"].items():
                    key = tag, i, arm
                    if key in finished:
                        assert finished[key]["sha256"] == p["sha256"]
                        continue
                    tasks[p["sha256"]].append((key, p, row))
            if tasks and engine is None:
                engine = LLM(model=str(MODEL_ROOT / model), gpu_memory_utilization=fraction,
                             dtype="bfloat16", max_model_len=10000, enforce_eager=eager,
                             max_num_seqs=64, disable_log_stats=True)
            batches = list(tasks)
            with target.open("a", encoding="utf8") as out:
                for pos in range(0, len(batches), 256):
                    keys = batches[pos:pos+256]
                    prompts = [tasks[k][0][1]["prompt"] for k in keys]
                    outputs = engine.generate(prompts, params, use_tqdm=False)
                    for h, output in zip(keys, outputs):
                        count = len(output.prompt_token_ids)
                        v = output.outputs[0]
                        assert 0 < count <= 8000 and len(v.token_ids) <= 48
                        for key, record, row in tasks[h]:
                            assert count == record["input_tokens"] and key not in finished
                            z = dict(tag=tag,id=key[1],arm=key[2],repo=row["repo"],text=v.text,
                                     sha256=h,input_tokens=count,generated_tokens=len(v.token_ids),fallback=row["fallback"])
                            out.write(json.dumps(z) + "\n")
                            finished[key] = z
                    out.flush()
                    print(model, phase, tag, pos+len(keys), len(batches), "new prompts", flush=True)
        summarize(model, phase)


def summarize(model, phase):
    from air_output_policy import DECL, variants
    from air_witness import source
    from tokenizers import Tokenizer

    path = OUTPUT / model
    panel = read("larger_panel_ids.json")
    scorer_hash = read("air_run_manifest.json")["author_sources"]["evaluation.py"]
    score = scorer(scorer_hash)
    tok = Tokenizer.from_file(str(MODEL_ROOT / model / "tokenizer.json"))
    report = {"model": model, "phase": phase, "scorer_sha256": scorer_hash, "results": {}}
    raw = list(rows(path / "predictions.jsonl"))
    for tag in TAGS:
        refs = references(tag)
        inputs = {x["id"]: x for x in rows(path / (tag+"_inputs.jsonl.gz"))}
        wanted = set(refs if phase=="full" else panel[tag]["dev" if phase=="development" else "confirm"])
        stats = defaultdict(list)
        labels = []
        seen = set()
        definitions = {}
        for row in raw:
            tid = row["id"]
            if row["tag"] != tag or tid not in wanted:
                continue
            arm, repo = row["arm"], row["repo"]
            assert (tid,arm) not in seen
            seen.add((tid,arm))
            ref = refs[tid]
            expected = inputs[tid]["prompts"][arm]
            assert row["sha256"] == expected["sha256"] and row["input_tokens"] == expected["input_tokens"]
            assert row["generated_tokens"] <= 48 and repo == ref["metadata"]["repository"]
            policies = {"air/raw": row["text"]} if arm=="air" else {"harness/raw": row["text"]}
            if tag=="repoapi":
                if repo not in definitions:
                    defs = defaultdict(set)
                    for entry in source(repo,tag):
                        for name in DECL.findall(entry["text"]):
                            defs[name].add(entry["path"])
                    definitions[repo] = defs
                extract = variants(row["text"],ref["prompt"],ref["metadata"]["file"],definitions[repo],"",tok)["repo_call"]
                policies[arm+"/repo_call"] = extract
            for name, text in policies.items():
                ref_text = ref["groundtruth"]
                values = (score["compute_EM"](ref_text,text),score["compute_ES"](ref_text,text),
                          *score["compute_identifier_match"](text,ref_text))
                stats[name].append(values)
                labels.append(dict(id=tid,arm=name,repo=repo,EM=values[0]))
        assert len(seen) == 2 * len(wanted)
        chosen = "harness/raw" if tag=="cceval" else "harness/repo_call"
        controls = ["air/raw"] if tag=="cceval" else ["air/raw","air/repo_call"]
        metrics = {a:{key:100*mean(v) for key,v in zip(UPSTREAM,zip(*items))} for a,items in stats.items()}
        comparison = {base:pair(labels,chosen,base,"EM",wanted) for base in controls}
        published = dict(zip(UPSTREAM,MODELS[model][tag]))
        section = dict(n=len(wanted), method=chosen, metrics=metrics, comparison=comparison)
        if phase=="full":
            section.update(published=published, gain_to_published={k:v-published[k] for k,v in metrics[chosen].items()})
        report["results"][tag] = section
    write_json(path / (phase+".json"), report)
    print(model,phase,{tag:{k:round(v,2) for k,v in s["metrics"][s["method"]].items()}
                       for tag,s in report["results"].items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command",choices=("prepare-qwen","generate"))
    cli.add_argument("model",choices=tuple(MODELS))
    cli.add_argument("--fraction",type=float,default=.39)
    cli.add_argument("--eager",action="store_true")
    args = cli.parse_args()
    if args.command=="prepare-qwen":
        prepare_qwen(args.model)
    else:
        generate(args.model,args.fraction,args.eager)
