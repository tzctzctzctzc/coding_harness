"""Recompute the four AIRCoder Table 1 metrics on saved full-set predictions."""
import ast
from collections import defaultdict
import hashlib
import json
from statistics import mean

from air_chunks import ROOT, dataset
from air_score import source

RESULTS = ROOT / "results"
UPSTREAM = ("EM", "ES", "identifier_EM", "identifier_F1")


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf8"))


def records(name):
    with (RESULTS / name).open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def scorer(expected_sha):
    data = source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected_sha
    tree = ast.parse(data)
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Import) and node.names[0].name in ("keyword", "re", "editdistance"):
            nodes.append(node)
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "nltk.tokenize"):
            nodes.append(node)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("string_pattern", "code_tokenizer", "IDENTIFIER_REGEX"):
                nodes.append(node)
        if isinstance(node, ast.FunctionDef) and node.name not in ("eval", "eval_item"):
            nodes.append(node)
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    return scope


def verify():
    manifest = read("air_run_manifest.json")
    covered = read("air_paper_full_scores_covered.json")
    selection = read("air_paper_expanded_selection.json")["choices"]
    verify_sha = manifest["author_sources"]["evaluation.py"]
    metric = scorer(verify_sha)
    expected = {"cceval": 2665, "repoapi": 1600}
    refs = {tag: {row["metadata"]["task_id"]: row["groundtruth"] for row in dataset(tag)}
            for tag in expected}
    raw = {}
    for tag, file in (("cceval", "cross"), ("repoapi", "repo")):
        for row in records(f"air_paper_{file}_full_predictions.jsonl"):
            key = tag, row["id"], row["arm"]
            assert key not in raw and row["execution"] == "upstream"
            assert row["engine_input_tokens"] == row["input_tokens"] <= 8000
            assert row["generated_tokens"] <= 48
            raw[key] = row["text"]
    predictions = defaultdict(dict)
    for row in records("air_paper_full_labels.jsonl"):
        tag, policy, task, arm = (row[k] for k in ("tag", "policy", "id", "arm"))
        text = row["text"]
        if policy == "raw":
            assert text == raw.pop((tag, task, arm))
        group = predictions[tag, f"{arm}/{policy}"]
        target = refs[tag][task]
        assert task not in group and metric["compute_EM"](target, text) == row["paper"]
        group[task] = text
    assert not raw
    fallback = {}
    for row in records("air_missing_fallback_predictions.jsonl"):
        task = row["id"]
        assert task not in fallback and row["execution"] == "upstream" and row["output_tokens"] <= 48
        assert metric["compute_EM"](refs["cceval"][task], row["text"]) == row["em"]
        fallback[task] = row["text"]
    assert len(fallback) == 21
    summaries = defaultdict(dict)
    for (tag, arm), group in predictions.items():
        assert len(group) == covered[tag][arm]["n"]
        if tag == "cceval":
            assert not set(group) & set(fallback)
            group.update(fallback)
        assert set(group) == set(refs[tag]) and len(group) == expected[tag]
        results = []
        for task, text in group.items():
            target = refs[tag][task]
            item = (metric["compute_EM"](target, text), metric["compute_ES"](target, text),
                    *metric["compute_identifier_match"](text, target))
            results.append(item)
        correct = sum(r[0] for r in results)
        shared_correct = sum(metric["compute_EM"](refs[tag][i], text) for i, text in fallback.items()) if tag == "cceval" else 0
        assert correct == covered[tag][arm]["paper"] + shared_correct
        scores = {name: round(100 * mean(values), 6) for name, values in zip(UPSTREAM, zip(*results))}
        summaries[tag][arm] = dict(n=len(group), correct=correct, **scores)
    return dict(model=manifest["paired_candidate_protocol"]["generation_model"], scorer_sha256=verify_sha, selection=selection,
                shared_crosscodeeval_fallback=len(fallback), scores=summaries)


if __name__ == "__main__":
    report = verify()
    target = RESULTS / "air_table1_qwen7b_metrics.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    temporary.replace(target)
    print(json.dumps(report["scores"], indent=2))
