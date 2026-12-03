"""Test aligned source calls on OpenCoder at its native 4096-token context."""
from collections import defaultdict
import json
from statistics import mean

from air_multimodel_table1 import MODEL_ROOT, OUTPUT, references, rows, write_json
from air_repo_call_witness import proposals
from air_repo_layout_iteration import definitions, scores
from air_table1 import RESULTS, UPSTREAM, read, scorer


MODEL = MODEL_ROOT / "OpenCoder-1.5B-Base"
FOLDER = RESULTS / "air_repo_opencoder_pilot"
MAX_INPUT = 4000


def pair_prompts(row, ref, witness, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def wrapped(ids):
        return tokenizer.build_inputs_with_special_tokens(ids)

    original = row["prompts"]["air"]["prompt"]
    marker = "\n'''\n# " + ref["metadata"]["file"] + "\n"
    context, edge, cursor = original.rpartition(marker)
    room = MAX_INPUT - len(wrapped([]))
    if not edge or not context.startswith("'''\n"):
        tokens = wrapped(encode(original)[-room:])
        return tokens, tokens
    header = encode("'''\n")
    end = encode(marker + cursor)
    limit = room - len(header) - len(end)
    if limit <= 0:
        tokens = wrapped(encode(original)[-room:])
        return tokens, tokens
    retrieval = encode(context[4:])[-limit:]
    evidence = encode(proposals(witness, ref))[:192]
    control = wrapped(header + retrieval + end)
    if not evidence or len(evidence) > len(retrieval):
        return control, control
    test = wrapped(header + retrieval[len(evidence):] + evidence + end)
    assert len(control) == len(test) <= MAX_INPUT
    return control, test


def run():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    FOLDER.mkdir(parents=True, exist_ok=True)
    data = references("repoapi")
    source = {r["id"]: r for r in rows(OUTPUT / "starcoder2-3b" / "repoapi_inputs.jsonl.gz")}
    witnesses = {r["id"]: r for r in rows(RESULTS / "air_repo_visible_continuations.jsonl")}
    panels = read("larger_panel_ids.json")["repoapi"]
    known = definitions(data)
    fingerprint = read("air_run_manifest.json")["author_sources"]["evaluation.py"]
    metric = scorer(fingerprint)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    engine = LLM(str(MODEL), trust_remote_code=True, dtype="bfloat16", max_model_len=4096,
                 gpu_memory_utilization=.36, max_num_seqs=64, disable_log_stats=True)
    settings = SamplingParams(temperature=0, max_tokens=48)
    predicted = {}
    path = FOLDER / "predictions.jsonl"
    if path.is_file():
        predicted.update({(r["id"], r["arm"]): r for r in rows(path)})

    def stage(phase, ids):
        pending = defaultdict(list)
        for tid in ids:
            prompt = pair_prompts(source[tid], data[tid], witnesses[tid], tokenizer)
            for arm, tokens in zip(("control", "aligned_calls"), prompt):
                if (tid, arm) not in predicted:
                    pending[tuple(tokens)].append((tid, arm))
        order = list(pending)
        with path.open("a", encoding="utf8") as out:
            for pos in range(0, len(order), 128):
                batch = order[pos:pos+128]
                generated = engine.generate([{"prompt_token_ids": list(t)} for t in batch], settings, use_tqdm=False)
                for tokens, result in zip(batch, generated):
                    sample = result.outputs[0]
                    assert tuple(result.prompt_token_ids) == tokens and len(sample.token_ids) <= 48
                    for tid, arm in pending[tokens]:
                        row = dict(id=tid, arm=arm, repo=source[tid]["repo"], text=sample.text,
                                   input_tokens=len(tokens), generated_tokens=len(sample.token_ids))
                        predicted[tid, arm] = row
                        out.write(json.dumps(row) + "\n")
                out.flush()
                print(phase, pos + len(batch), len(order), "prompts", flush=True)
        columns = {}
        for arm in ("control", "aligned_calls"):
            values = [scores(predicted[i, arm]["text"], data[i], known, metric) for i in ids]
            columns[arm] = {"correct": sum(v[0] for v in values),
                            "metrics": {k: 100 * mean(v) for k, v in zip(UPSTREAM, zip(*values))}}
        net = columns["aligned_calls"]["correct"] - columns["control"]["correct"]
        report = dict(n=len(ids), net=net, gain_pp=100*net/len(ids), scores=columns, scorer_sha256=fingerprint)
        write_json(FOLDER / (phase + ".json"), report)
        print(phase, len(ids), {a: v["correct"] for a, v in columns.items()}, net, flush=True)
        return net

    grouped = defaultdict(list)
    for tid in panels["dev"]:
        grouped[source[tid]["repo"]].append(tid)
    development = [tid for repo_ids in grouped.values() for tid in sorted(repo_ids)[:64]]
    assert len(development) == len(panels["confirm"]) == 256
    assert not set(grouped) & {source[i]["repo"] for i in panels["confirm"]}
    if stage("development", development) >= 5 and stage("confirmation", panels["confirm"]) >= 5:
        stage("full", list(data))


if __name__ == "__main__":
    run()
