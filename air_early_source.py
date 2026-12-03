"""Replay visible source lookups at fixed positions of an already generated prefix."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from zipfile import ZipFile

from tokenizers import Tokenizer

from air_call_suffix import lex
from air_chunks import STAGE
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_repo_open_call_budget import complete_call, open_call
from air_score import score
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


def cross_outputs(model):
    if model == "Qwen2.5-Coder-7B":
        path = RESULTS / "air_dual_evidence.zip"
        entry = "air_method_trials/full_upstream/cceval_full.jsonl"
        arm = "source_native"
    else:
        path = RESULTS / "air_table1_v1_evidence.zip"
        entry = f"results/air_multimodel_table1/{model}/predictions.jsonl"
        arm = "harness"
    with ZipFile(path) as archive, archive.open(entry) as f:
        records = {r["id"]:r for r in map(json.loads, f)
                   if r.get("tag", "cceval") == "cceval" and r["arm"] == arm}
    if arm == "source_native":
        records.update({r["id"]:r for r in rows(RESULTS/"air_missing_fallback_predictions.jsonl")})
    return records


def model_tokenizer(model):
    file = {"starcoder2-3b":"air_starcoder2_3b_tokenizer.json",
            "deepseek-coder-1.3b-base":"air_deepseek_13b_tokenizer.json"}.get(model,"air_qwen7b_exact_tokenizer.json")
    return Tokenizer.from_file(str(STAGE / file))


@dataclass
class Lookup:
    file: str
    draft: str
    tokens: list
    step: int
    best: int = 0
    endings: dict = field(default_factory=dict)


def collect(text, path, queries, cross, local=False):
    words = lex(text)
    names = [w[0] for w in words]
    for pos in range(3,len(words)):
        for q in queries.get(tuple(names[pos-3:pos]), ()):
            if local != (path == q.file) or not names[pos].startswith(q.tokens[-1]):
                continue
            previous = 3
            while previous < min(pos, len(q.tokens)-1) and names[pos-previous-1] == q.tokens[-previous-2]:
                previous += 1
            if previous < max(q.best, 5):
                continue
            if previous > q.best:
                q.best = previous
                q.endings.clear()
            offset = words[pos].start() + len(q.tokens[-1])
            remaining = text[offset:offset+1400]
            if cross:
                joined = q.draft + remaining.split("\n",1)[0].rstrip()
            else:
                joined = complete_call(q.draft + remaining).rstrip()
                if not joined.startswith(q.draft):
                    joined = ""
            if len(q.endings) < 2 or joined in q.endings:
                q.endings.setdefault(joined, dict(file=path, offset=offset, local=local))


def measure(tag, phase, strength):
    cross = tag == "cceval"
    refs = references(tag)
    ids = read("larger_panel_ids.json")[tag].get(phase, list(refs))
    models = list(read("air_unified_table.json")["table"])
    selected = defaultdict(list)
    by_repo = defaultdict(lambda:defaultdict(list))
    by_id = defaultdict(lambda:defaultdict(list))
    tokenizers = {m:model_tokenizer(m) for m in models}
    previous = {}
    available = {}
    fields = load_definitions() if not cross else {}
    def extract(text, q):
        m = q["metadata"]
        return text if cross else variants(text,q["prompt"],m["file"],fields[m["repository"]],"",None)["repo_call"]
    for model in models:
        tok = tokenizers[model]
        records = cross_outputs(model) if cross else {r["id"]:r for r in rows(
            RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
        assert len(records) == len(refs)
        for i in ids:
            record, ref = records[i], refs[i]
            m = ref["metadata"]
            raw = record["text"]
            previous[model,i] = extract(raw,ref)
            encoded = tok.encode(raw,add_special_tokens=False).ids
            available[model,i] = record.get("emitted_tokens",record.get("generated_tokens",record.get("output_tokens")))
            for step in ((2,4,8,16) if cross else (8,16,32,48)):
                if len(encoded) <= step or step >= available[model,i]:
                    continue
                prefix = tok.decode(encoded[:step],skip_special_tokens=False)
                if not prefix or not raw.startswith(prefix) or (cross and "\n" in prefix):
                    continue
                draft = extract(prefix,ref).strip()
                if not draft or (not cross and not open_call(draft)):
                    continue
                context = ref["prompt"].rstrip() if cross else ref["prompt"].rstrip()+"\n"
                if not cross and prefix.strip() != draft:
                    context = ""
                ordered = [w[0] for w in lex(context[-1800:]+draft)][-48:]
                if len(ordered) < 6:
                    continue
                q = Lookup(m["file"],draft,ordered,step)
                key = tuple(ordered[-4:-1])
                selected[model,i].append(q)
                by_repo[m["repository"]][key].append(q)
                by_id[i][key].append(q)
    if cross:
        for repo, requests in by_repo.items():
            root = STAGE/"air-repositories"/repo
            for p in root.rglob("*.py"):
                if p.is_file() and not p.is_symlink() and p.name != "config_batch_dict.py":
                    collect(p.read_text(encoding="utf8",errors="replace"),p.relative_to(root).as_posix(),requests,True)
    else:
        with ZipFile(STAGE/"air_repoeval_official.zip") as z:
            for name in z.namelist():
                if name.endswith(".py") and not name.endswith("/config_batch_dict.py"):
                    repo, file = name.split("/",1)
                    if repo in by_repo:
                        collect(z.read(name).decode("utf8",errors="replace").replace("\r\n","\n"),file,by_repo[repo],False)
    for i, query in by_id.items():
        collect(refs[i]["prompt"],refs[i]["metadata"]["file"],query,cross,True)
    reports = {}
    for model in models:
        policies = {}
        for required in ([5,8,12,16,24] if phase == "dev" and strength is None else [strength]):
            totals = Counter(n=len(ids))
            edits = {}
            for i in ids:
                before = previous[model,i]
                old = score(refs[i]["groundtruth"],before)
                totals["baseline_correct"] += old
                for query in selected[model,i]:
                    if query.best < required or len(query.endings) != 1:
                        continue
                    prediction, witness = next(iter(query.endings.items()))
                    if not prediction or len(tokenizers[model].encode(prediction,add_special_tokens=False).ids) > (48 if cross else 96):
                        continue
                    new = score(refs[i]["groundtruth"],prediction)
                    totals.update(applied=1, wins=int(new>old), losses=int(old>new),
                                  remaining_decode_positions=available[model,i]-query.step)
                    edits[i] = dict(prediction=prediction,evidence=witness,draft=query.draft,
                                    agreement=query.best,step=query.step)
                    break
            totals["correct"] = totals["baseline_correct"] + totals["wins"] - totals["losses"]
            policies[required] = dict(counts=totals,edits=edits)
            print(model, required, dict(totals), flush=True)
        reports[model] = policies
    write_json(RESULTS / f"air_early_source_{tag}_{phase}.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=("cceval","repoapi"))
    p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--agreement",type=int)
    a = p.parse_args()
    if a.phase != "dev" and a.agreement is None:
        p.error("freeze the required lexical agreement before confirmation")
    measure(a.tag,a.phase,a.agreement)
