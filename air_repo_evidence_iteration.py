"""Replay the measured compact, source-backed RepoEval prompt across backbones."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import json
import pickle

import air_repo_layout_iteration as replay
from air_multimodel_table1 import MODEL_ROOT, OUTPUT, assignment, references, rows, visible_query
from air_table1 import RESULTS, ROOT


replay.RUN = RESULTS / "air_repo_evidence_iteration"
replay.LAYOUTS = ("boundary",)
QWEN = "Qwen2.5-Coder-3B"
BACKBONES = tuple(replay.FIM)


def boundary_prompts(model, inputs, data):
    import anchor
    from air_rank import get_tokenizer, prompts, repo_files

    tok = get_tokenizer(str(MODEL_ROOT / model))
    if model == QWEN:
        original = get_tokenizer(str(ROOT / "assets" / "Qwen2.5-Coder-7B"))
        assert json.loads(tok.backend_tokenizer.to_str()) == json.loads(original.backend_tokenizer.to_str())
        assert tok.special_tokens_map == original.special_tokens_map
        for path in sorted((RESULTS / "air_rank_official").glob("repoapi_full_*.jsonl.gz")):
            for row in rows(path):
                tid = row["id"]
                assert row["repo"] == inputs[tid]["repo"]
                yield tid, row["arms"]["boundary"]
        return

    by_repo = defaultdict(list)
    for tid, item in inputs.items():
        by_repo[item["repo"]].append(tid)
    for repo, ids in sorted(by_repo.items()):
        files = repo_files(repo, "repoapi")
        assert files
        cache = ROOT / "cache" / "slices" / (model + "-slice_size800") / (repo + ".pkl")
        with cache.open("rb") as stream:
            by_chunk = {chunk["id"]: chunk for chunk in pickle.load(stream)}
        # Reuse the existing matcher without rebuilding its index for each cursor.
        anchor.index = lru_cache(maxsize=len(files))(anchor.index.__wrapped__)
        for tid in ids:
            visible = visible_query(data[tid])
            left = visible["prompt"]
            current = visible["metadata"]["file"]
            ranked = [by_chunk[chunk_id] for chunk_id in inputs[tid]["ranked_chunks"]]
            snippets, _ = anchor.find({"left": left}, [f for f in files if f["path"] != current], False)
            if snippets:
                text = "\n\n".join("# " + path + "\n" + snippet for path, snippet in snippets)
                evidence = {"input_ids": tok.encode(text, add_special_tokens=False)[:800],
                            "metadata": {"file": "Repository context"}}
                ranked = [evidence] + ranked[:9]
            visible["prompt_input_ids"] = tok.encode(left, add_special_tokens=False)[-2200:]
            visible["rags"] = ranked
            prompt = prompts.build_rag_prompt(visible, len(ranked), tok, 7999)
            yield tid, prompt + "\n"
        anchor.index.cache_clear()
        print(model, repo, "prepared", len(ids), "prompts", flush=True)


def prepare(model):
    from tokenizers import Tokenizer

    folder = replay.RUN / model
    folder.mkdir(parents=True, exist_ok=True)
    data = references("repoapi")
    inputs = {r["id"]: r for r in rows(OUTPUT / model / "repoapi_inputs.jsonl.gz")}
    old = replay.priors(model)
    assert set(inputs) == set(data) == set(old) and len(data) == 1600
    tok = Tokenizer.from_file(str(replay.weights(model) / "tokenizer.json"))
    target = folder / "inputs.jsonl.gz"
    temp = target.with_suffix(".tmp")
    seen = set()
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as out:
        for tid, prompt in boundary_prompts(model, inputs, data):
            frozen = inputs[tid]["prompts"]["harness"]
            assert tid not in seen and frozen["sha256"] == old[tid]["sha256"]
            seen.add(tid)
            tokens = tok.encode(prompt, add_special_tokens=True).ids
            assert prompt.endswith("\n") and len(tokens) <= 8000, (tid, len(tokens))
            p = assignment({"prompt_token_ids": tokens}, len(tokens))
            row = dict(id=tid, repo=inputs[tid]["repo"], v1_sha256=frozen["sha256"], prompts={"boundary": p})
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert seen == set(inputs)
    temp.replace(target)
    print(model, "prepared", len(seen), "paired source prompts", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("prepare", "run"))
    cli.add_argument("model", choices=BACKBONES)
    cli.add_argument("--fraction", type=float, default=.41)
    args = cli.parse_args()
    if args.phase == "prepare":
        prepare(args.model)
    else:
        replay.run(args.model, args.fraction)
