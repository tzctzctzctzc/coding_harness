"""Freeze one full-table version before selecting further harness changes."""
import argparse
import hashlib
from pathlib import Path

from air_multimodel_table1 import EXPECTED, MODELS, OUTPUT, TAGS, rows, write_json
from air_table1 import RESULTS, UPSTREAM, read
from air_weights import digest

PAPER_7B = {"cceval": (37.97, 71.35, 48.67, 71.28), "repoapi": (50.69, 74.91, 54.69, 76.85)}
SCRIPTS = ("air_multimodel_inputs.py", "air_multimodel_table1.py", "air_table1.py", "air_study.py",
           "air_native.py", "air_output_policy.py", "air_freeze_table1.py")


def state(model):
    root = OUTPUT / model
    stages = {phase: read(str(root.relative_to(RESULTS) / (phase+".json")))
              for phase in ("development","confirmation","full")}
    paths = [root / n for n in ("predictions.jsonl","cceval_inputs.jsonl.gz","repoapi_inputs.jsonl.gz")]
    paths += [root / (phase+".json") for phase in stages]
    counts = {tag: 0 for tag in TAGS}
    identifiers = set()
    for row in rows(root / "predictions.jsonl"):
        tag = row["tag"]
        key = tag,row["id"],row["arm"]
        assert key not in identifiers
        assert 0 < row["input_tokens"] <= 8000 and 0 <= row["generated_tokens"] <= 48
        identifiers.add(key)
        counts[tag] += 1
    assert counts == {tag:2*n for tag,n in EXPECTED.items()}
    full = stages["full"]
    assert full["model"] == model and all(full["results"][t]["n"] == EXPECTED[t] for t in TAGS)
    assert all(stages[p]["model"] == model for p in stages)
    provenance = read(model+"_air_files.json")
    return full, {"weights":provenance,"files":{str(p.relative_to(RESULTS)):digest(p) for p in paths}}


def qwen7b():
    summary = read("air_table1_qwen7b_metrics.json")
    assert summary["shared_crosscodeeval_fallback"] == 21
    result = {}
    for tag in TAGS:
        arm = summary["selection"][tag]
        metrics = summary["scores"][tag]
        assert metrics[arm]["n"] == EXPECTED[tag]
        assert metrics["air/raw"]["n"] == EXPECTED[tag]
        published = dict(zip(UPSTREAM,PAPER_7B[tag]))
        result[tag] = dict(n=EXPECTED[tag],method=arm,metrics=metrics,published=published,
                           gain_to_published={k:metrics[arm][k]-published[k] for k in UPSTREAM})
    names = ["air_dual_evidence.zip","air_table1_qwen7b_metrics.json","air_run_manifest.json"]
    return {"model":"Qwen2.5-Coder-7B","phase":"full","results":result,"scorer_sha256":summary["scorer_sha256"]}, {
        "weights":read("Qwen2.5-Coder-7B_air_files.json"), "files":{n:digest(RESULTS/n) for n in names}}


def freeze(version):
    assert version.isascii() and version.replace("-","").isalnum()
    table, artifacts = {}, {}
    for model in (*MODELS,"Qwen2.5-Coder-7B"):
        results, evidence = qwen7b() if model == "Qwen2.5-Coder-7B" else state(model)
        table[model] = results["results"]
        artifacts[model] = evidence
    assert len(table)==4 and all(set(x)==set(TAGS) for x in table.values())
    code = {name:hashlib.sha256((RESULTS.parent/name).read_bytes()).hexdigest() for name in SCRIPTS}
    frozen = dict(version=version, protocol={"max_input":8000,"max_output":48,"temperature":0.0,"single_generation":True},
                  selection="frozen 7B development-selected harness, ported using each backbone's native FIM tokens",
                  table=table, artifacts=artifacts, code=code)
    target = RESULTS / f"air_table1_{version}.json"
    if target.exists():
        assert read(target.name)==frozen, "a frozen version cannot be overwritten with different results"
    else:
        write_json(target,frozen)
    print("verified four-model table frozen",target,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version")
    freeze(cli.parse_args().version)
