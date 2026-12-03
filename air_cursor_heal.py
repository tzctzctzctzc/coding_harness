"""Regenerate the last visible BPE piece and let it join the following Python member in one decode."""
import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter
from air_chunks import ROOT, dataset

R = ROOT / "results"
T = R / "air_method_trials"
O = R / "air_official_protocol"
D = R / "air_cursor_heal"


def records(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        yield from map(json.loads, f)


def sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prepare():
    from tokenizers import Tokenizer
    from air_official_eval import get_rows
    tok = Tokenizer.from_file(str(ROOT / "assets/Qwen2.5-Coder-7B/tokenizer.json"))
    suffix, middle = [tok.token_to_id("<|fim_" + name + "|>") for name in ("suffix", "middle")]
    visible = {z["metadata"]["task_id"]: z["prompt"] for z in dataset("cceval")}
    selected = json.loads((T / "selection.json").read_text())["choices"]["cceval"].split("/")[0]
    official = json.loads((O / "selection.json").read_text())["cceval"].split("/")[0]
    def paper_inputs():
        for r in records(T / "full_replay.jsonl.gz"):
            for tag, i, arm, repo, _ in r["assignments"]:
                if tag == "cceval" and arm == selected:
                    yield i, repo, r["prompt"]["prompt_token_ids"]
    def official_inputs():
        for r in get_rows("cceval"):
            yield r["id"], r["repo"], r["arms"][official]
    for name, source, budget, n in (("paper", paper_inputs, 48, 2644), ("official", official_inputs, 50, 2665)):
        dest = D / (name + "_inputs.jsonl.gz")
        tmp = dest.with_suffix(".tmp")
        seen = set()
        with gzip.open(tmp, "wt", compresslevel=2) as f:
            for i, repo, ids in source():
                assert i not in seen and ids[-2:] == [suffix, middle]
                piece = tok.decode([ids[-3]], skip_special_tokens=False)
                assert piece.endswith(".") and visible[i].endswith(piece)
                modified = ids[:-3] + ids[-2:]
                assert len(modified) == len(ids)-1
                seen.add(i)
                original_key=sha({"prompt_token_ids":ids}) if name=="paper" else sha(ids)
                f.write(json.dumps(dict(id=i, repo=repo, ids=modified, piece=piece, baseline_sha256=original_key,
                                        prompt_sha256=sha(modified), max_output=budget), separators=(",", ":"))+"\n")
        assert len(seen) == n
        tmp.replace(dest)
        print("Prepared", name, n, flush=True)


def panel(protocol, stage):
    rows = records(D / (protocol + "_inputs.jsonl.gz"))
    if stage == "full":
        return list(rows)
    panels = json.loads((R / "larger_panel_ids.json").read_text())["cceval"]
    keep = set(panels["dev"][:128] if stage == "pilot" else panels[stage])
    return [r for r in rows if r["id"] in keep]


def generate(stage, protocols, engine=None, upstream=False):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    for protocol in protocols:
        rows = panel(protocol, stage)
        execution = "upstream" if upstream else "eager"
        dest = D / (protocol + "_" + execution + ".jsonl")
        done = {r["id"] for r in records(dest)} if dest.is_file() else set()
        todo = [r for r in rows if r["id"] not in done]
        if todo and engine is None:
            model = str(ROOT / "assets/Qwen2.5-Coder-7B")
            if upstream:
                from generator import Generator
                gen = Generator(model)
                assert gen.backend == "vllm"
                engine = gen.llm
            else:
                engine = LLM(model=model, dtype="bfloat16", max_model_len=10000, enforce_eager=True,
                             gpu_memory_utilization=.39, max_num_seqs=20)
        with dest.open("a") as f:
            for pos in range(0, len(todo), 128):
                batch = todo[pos:pos+128]
                params = [SamplingParams(temperature=0, max_tokens=r["max_output"],
                          structured_outputs=StructuredOutputsParams(regex=re.escape(r["piece"])+r"[\s\S]*")) for r in batch]
                out = engine.generate([{"prompt_token_ids":r["ids"]} for r in batch], params, use_tqdm=False)
                for result, r in zip(out, batch):
                    generation = result.outputs[0]
                    assert result.prompt_token_ids == r["ids"] and len(generation.token_ids) <= r["max_output"]
                    raw = generation.text
                    assert not raw or raw.startswith(r["piece"]), (r["id"], r["piece"], raw[:10])
                    f.write(json.dumps(dict(id=r["id"], repo=r["repo"], prompt_sha256=r["prompt_sha256"],
                         baseline_sha256=r["baseline_sha256"], execution=execution, max_output=r["max_output"],
                         generated_tokens=len(generation.token_ids), piece=r["piece"], raw=raw,
                         text=raw[len(r["piece"]):]))+"\n")
                f.flush()
                print(protocol, stage, pos+len(batch), len(todo), flush=True)
    return engine


def score(stage, protocols, upstream=False):
    from air_score import score as paper
    import air_benchmark_score as benchmark
    from air_compare import cluster_interval
    if "official" in protocols:benchmark.initialize()
    data = {r["metadata"]["task_id"]: r["groundtruth"] for r in dataset("cceval")}
    results = {}
    for protocol in protocols:
        inputs = {r["id"]: r for r in panel(protocol, stage)}
        if protocol == "official":
            path, arm = O / "cceval_predictions.jsonl", "cursor_source"
        elif stage in ("pilot","dev"):
            path, arm = T / "dev_eager/cceval_dev.jsonl", "source_native"
        else:
            path = T / "full_upstream/cceval_full.jsonl"
            arm = "source_native"
        prior = {r["id"]:r for r in records(path) if r["arm"] == arm and r["id"] in inputs}
        execution = "upstream" if upstream else "eager"
        pred = {r["id"]:r for r in records(D/(protocol+"_"+execution+".jsonl")) if r["id"] in inputs}
        assert set(inputs) == set(prior) == set(pred)
        totals = Counter()
        groups = {}
        for i, row in pred.items():
            base = prior[i]
            assert row["baseline_sha256"] == inputs[i]["baseline_sha256"] == base["sha256"]
            assert row["prompt_sha256"] == inputs[i]["prompt_sha256"]
            pair = [int(paper(data[i], x)) if protocol == "paper" else int(benchmark.evaluate(("cceval",i,x)))
                    for x in (base["text"],row["text"])]
            a,b = pair
            totals.update(dict(n=1, baseline=a, healed=b, wins=int(b>a), losses=int(b<a)))
            cell=groups.setdefault(row["repo"],[0,0]);cell[0]+=1;cell[1]+=b-a
        results[protocol] = dict(totals, gain_pp=100*(totals["wins"]-totals["losses"])/totals["n"],
                                 repo_interval=cluster_interval(list(groups.values())))
        if stage=="full":
            extra=list(records(R/"air_missing_fallback_predictions.jsonl")) if protocol=="paper" else []
            assert not {r["id"] for r in extra}&set(inputs) and all(r["execution"]=="upstream" for r in extra)
            shared=sum(paper(data[r["id"]],r["text"]) for r in extra)
            count=totals["n"]+len(extra);assert count==2665
            correct=totals["healed"]+shared;base=totals["baseline"]+shared
            target=37.97 if protocol=="paper" else 100*json.loads((O/"air_rival/comparison.json").read_text())["cceval"]["air_2k"]/count
            results[protocol]["full_benchmark"]=dict(n=count,correct=correct,previous=base,em=100*correct/count,
                                                       target_em=target,gain_to_target_pp=100*correct/count-target,
                                                       shared_fallback=len(extra),shared_correct=shared)
    dest=D/(stage+"_"+("upstream" if upstream else "eager")+"_scores.json")
    previous=json.loads(dest.read_text()) if dest.is_file() else {}
    previous.update(results);dest.write_text(json.dumps(previous,indent=2))
    print(results, flush=True)
    return results


def promote(protocol,engine=None):
    decision=D/(protocol+"_promotion.json")
    if decision.is_file():return True
    if not (D/"screen.json").is_file():return False
    dev=json.loads((D/"screen.json").read_text()).get("expanded_healing",{}).get(protocol)
    result={"expanded_development":dev,"development_min_gain_pp":2,"confirmation_min_gain_pp":1.5}
    if dev and dev["gain_pp"]>=2:
        upstream=protocol=="paper"
        engine=generate("confirm",[protocol],engine,upstream)
        confirmation=score("confirm",[protocol],upstream)[protocol]
        result["confirmation"]=confirmation
        if confirmation["gain_pp"]>=1.5:
            generate("full",[protocol],engine,upstream)
            result["full"]=score("full",[protocol],upstream)[protocol]
    tmp=decision.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2));tmp.replace(decision)
    print("Cursor promotion",protocol,result,flush=True)
    return True


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["prepare","generate","score","promote"])
    p.add_argument("--stage",choices=["pilot","dev","confirm","full"],default="pilot")
    p.add_argument("--protocols",nargs="+",choices=["paper","official"],default=["paper","official"])
    p.add_argument("--upstream",action="store_true")
    p.add_argument("--after",type=int)
    args=p.parse_args()
    D.mkdir(exist_ok=True)
    if args.command=="promote":
        while args.after and Path(f"/proc/{args.after}").exists():time.sleep(10)
        if not (D/"screen.json").exists():raise RuntimeError("development screening did not finish")
        for protocol in args.protocols:promote(protocol)
    elif args.command=="prepare":prepare()
    elif args.command=="generate":generate(args.stage,args.protocols,upstream=args.upstream)
    else:score(args.stage,args.protocols,args.upstream)
