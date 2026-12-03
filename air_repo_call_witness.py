"""Test variable-aligned repository call examples without changing the cursor."""
import argparse
import gzip
import json

from tokenizers import Tokenizer

import air_repo_layout_iteration as replay
from air_multimodel_table1 import OUTPUT, assignment, references, rows
from air_table1 import RESULTS


RUN = RESULTS / "air_repo_call_witness"
ARM = "aligned_calls"
RAW_RENDERER = {"starcoder2-3b", "deepseek-coder-1.3b-base"}


def predictions(model, arm):
    path = (RESULTS / "air_method_trials/full_upstream/repoapi_full.jsonl"
            if model == replay.QWEN_7B else OUTPUT / model / "predictions.jsonl")
    return {r["id"]: r for r in rows(path)
            if r.get("tag", "repoapi") == "repoapi" and r["arm"] == arm}


def proposals(row, ref):
    target = ref["metadata"]["file"]
    visible = len(ref["prompt"].splitlines())
    snippets = []
    for choice in row["choices"]:
        assert choice["file"] != target or 0 <= choice["line"] < visible
        lines = []
        for line in choice["text"].splitlines()[:3]:
            line = line.strip()
            if line and not line.startswith("#"):
                lines.append("# " + line[:180])
        if lines:
            snippets.append("# " + choice["file"] + "\n" + "\n".join(lines))
    if snippets:
        return "\n\n# Calls from similar repository code\n" + "\n\n".join(snippets) + "\n"
    return ""


def render(model, base, path, support, tok):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    marker = "\n'''\n# " + path + "\n"
    original = base["prompt"]
    if model in RAW_RENDERER:
        encoded = tok.encode(original, add_special_tokens=True)
        ids = encoded.ids
        delimiter = original.rfind(marker)
        if delimiter < 0 or not original.startswith("'''\n"):
            return ids, False
        # Keep the opener and original closing wrapper. Cut only retrieval text.
        head = next(i for i, (_, end) in enumerate(encoded.offsets) if end >= 4) + 1
        edge = next(i for i, (_, end) in enumerate(encoded.offsets) if end > delimiter)
    else:
        ids = original["prompt_token_ids"]
        marks = replay.FIM["Qwen2.5-Coder-3B" if model == replay.QWEN_7B else model]
        prefix = tok.token_to_id(marks[0])
        cursor = len(ids) - 1 - ids[::-1].index(prefix)
        heading = encode(marker)
        edge = cursor - len(heading)
        if edge < 1 or ids[edge:cursor] != heading:
            return ids, False
        head = len(encode("'''\n")) if ids[:len(encode("'''\n"))] == encode("'''\n") else 1
    if not support:
        return ids, False
    extra = encode(support)[:192]
    if edge - head < len(extra):
        return ids, False
    packed = ids[:head] + ids[head + len(extra):edge] + extra + ids[edge:]
    assert len(packed) == len(ids) and packed[edge:] == ids[edge:]
    return packed, True


def prepare(model):
    folder = RUN / model
    folder.mkdir(parents=True, exist_ok=True)
    weights = replay.weights(model)
    if model in RAW_RENDERER:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(weights), local_files_only=True).backend_tokenizer
    else:
        tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    data = references("repoapi")
    witnesses = {r["id"]: r for r in rows(RESULTS / "air_repo_visible_continuations.jsonl")}
    if model in RAW_RENDERER:
        base = {r["id"]: (r["repo"], r["prompts"]["air"]) for r in rows(OUTPUT / model / "repoapi_inputs.jsonl.gz")}
        old = predictions(model, "air")
    else:
        base = {tid: (repo, item) for tid, repo, item in replay.packed(model)}
        old = replay.priors(model)
    assert len(data) == 1600 and set(data) == set(base) == set(old) == set(witnesses)
    target = folder / "inputs.jsonl.gz"
    score_path = folder / "predictions.jsonl"
    assert not target.exists() and not score_path.exists(), folder
    temporary = target.with_suffix(".tmp")
    seed = score_path.with_suffix(".tmp")
    changed = set()
    with gzip.open(temporary, "wt", encoding="utf8", compresslevel=2) as out, seed.open("w", encoding="utf8") as prefilled:
        for tid, (repo, item) in base.items():
            assert old[tid]["sha256"] == item["sha256"] and old[tid]["repo"] == repo == witnesses[tid]["repo"]
            file = data[tid]["metadata"]["file"]
            tokens, used = render(model, item, file, proposals(witnesses[tid], data[tid]), tok)
            assert len(tokens) == item["input_tokens"] == old[tid]["input_tokens"] <= 8000
            p = assignment({"prompt_token_ids": tokens}, len(tokens))
            out.write(json.dumps(dict(id=tid, repo=repo, renderer_sha256=item["sha256"],
                                      evidence_used=used, prompts={ARM: p}), separators=(",", ":")) + "\n")
            if used:
                changed.add(tid)
            else:
                prior = old[tid]
                row = dict(id=tid, repo=repo, arm=ARM, sha256=p["sha256"], text=prior["text"],
                           input_tokens=len(tokens), output_tokens=prior["generated_tokens"], reused=True)
                prefilled.write(json.dumps(row) + "\n")
    target_panel = set(replay.read("larger_panel_ids.json")["repoapi"]["dev"])
    assert len(changed & target_panel) >= 100, (model, len(changed), len(changed & target_panel))
    seed.replace(score_path)
    temporary.replace(target)
    print(model, "new prompts", len(changed & target_panel), len(changed), flush=True)


def run(model, fraction):
    replay.RUN = RUN
    replay.LAYOUTS = (ARM,)
    replay.MIN_WINS = {"development": 10, "confirmation": 5}
    controls = {"air_same_extractor": predictions(model, "air")}
    if model == replay.QWEN_7B:
        controls["compact_same_extractor"] = predictions(model, "boundary")
    replay.run(model, fraction, additional_controls=controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "run"))
    p.add_argument("model", choices=replay.BACKBONES)
    p.add_argument("--fraction", type=float, default=.41)
    args = p.parse_args()
    if args.phase == "prepare":
        prepare(args.model)
    else:
        run(args.model, args.fraction)
