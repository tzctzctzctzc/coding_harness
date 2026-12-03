"""Pair native StarCoder2 file boundaries with the frozen RepoEval cursor."""
import argparse
from functools import lru_cache
import gzip
import json
import pickle

import air_repo_layout_iteration as replay
from air_multimodel_table1 import OUTPUT, assignment, references, rows
from air_table1 import RESULTS, ROOT


MODEL = "starcoder2-3b"
replay.RUN = RESULTS / "air_repo_native_files"
replay.LAYOUTS = ("native_files",)


def prepare():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(replay.weights(MODEL) / "tokenizer.json"))
    sep = tok.token_to_id("<file_sep>")
    prefix, suffix, middle = (tok.token_to_id(token) for token in replay.FIM[MODEL])
    assert all(v is not None for v in (sep, prefix, suffix, middle))

    @lru_cache(maxsize=1)
    def chunks(repo):
        path = ROOT / "cache" / "slices" / (MODEL + "-slice_size800") / (repo + ".pkl")
        with path.open("rb") as stream:
            return {chunk["id"]: chunk for chunk in pickle.load(stream)}

    def header(path):
        return [sep] + tok.encode(path + "\n", add_special_tokens=False).ids

    folder = replay.RUN / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    refs = references("repoapi")
    old = replay.priors(MODEL)
    target = folder / "inputs.jsonl.gz"
    tmp = target.with_suffix(".tmp")
    seen = set()
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=2) as out:
        for row in rows(OUTPUT / MODEL / "repoapi_inputs.jsonl.gz"):
            tid, repo = row["id"], row["repo"]
            assert tid not in seen and refs[tid]["metadata"]["repository"] == repo
            seen.add(tid)
            frozen = row["prompts"]["harness"]
            assert frozen["sha256"] == old[tid]["sha256"]
            ids = frozen["prompt"]["prompt_token_ids"]
            assert ids[-2:] == [suffix, middle]
            cursor = ids[len(ids) - 1 - ids[::-1].index(prefix):]
            assert tok.decode(cursor[1:-2], skip_special_tokens=False).endswith("\n")
            current = header(refs[tid]["metadata"]["file"]) + cursor
            room = len(ids) - len(current)
            evidence = []
            source = chunks(repo)
            for chunk_id in row["ranked_chunks"]:
                chunk = source[chunk_id]
                title = header(chunk["metadata"]["file"])
                if len(title) >= room:
                    break
                block = (title + chunk["input_ids"])[:room]
                room -= len(block)
                evidence.append(block)
            tokens = [i for block in reversed(evidence) for i in block] + current
            assert len(tokens) <= len(ids) <= 8000
            prompt = assignment({"prompt_token_ids": tokens}, len(tokens))
            record = dict(id=tid, repo=repo, v1_sha256=frozen["sha256"], prompts={"native_files": prompt})
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
    assert len(seen) == 1600 and seen == set(refs) == set(old)
    tmp.replace(target)
    print(MODEL, "prepared", len(seen), "paired native file prompts", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("prepare", "run"))
    cli.add_argument("--fraction", type=float, default=.41)
    args = cli.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        replay.run(MODEL, args.fraction)
