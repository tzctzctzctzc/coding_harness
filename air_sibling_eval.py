"""Evaluate draft-conditioned transfer from aligned repository code."""
import argparse
from collections import defaultdict
from functools import lru_cache
from io import StringIO
import json
from statistics import mean
import tokenize

from air_adapt_calls import TOKEN
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_score import score
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


@lru_cache(maxsize=20000)
def statement(text):
    lines = text.strip().splitlines()
    if not lines:
        return ""
    try:
        for t in tokenize.generate_tokens(StringIO("\n".join(lines)).readline):
            if t.type == tokenize.NEWLINE:
                return "\n".join(lines[:t.start[0]])
    except (tokenize.TokenError, IndentationError):
        pass
    return lines[0]


def choice(draft, candidates):
    draft_words = TOKEN.findall(statement(draft))
    results = {}
    for example in candidates:
        proposed = statement(example["text"])
        if len(proposed.encode("utf8"))>96 or not proposed:
            continue
        words = TOKEN.findall(proposed)
        shared = 0
        for a,b in zip(words,draft_words):
            if a != b:
                break
            shared += 1
        union = set(words) | set(draft_words)
        overlap = len(set(words) & set(draft_words))/max(len(union),1)
        context = example["score"]
        value = context + 2*overlap + .32*min(shared,8)
        results[proposed] = max(value, results.get(proposed,0))
    ranked = sorted(results,key=lambda x:-results[x])
    if not ranked:
        return draft, 0, 0
    top = ranked[0]
    margin = results[top] - (results[ranked[1]] if len(ranked)>1 else 0)
    return top, results[top], margin


def run(phase, frozen=None):
    refs = references("repoapi")
    known = load_definitions()
    candidates = {r["id"]:r["choices"] for r in rows(RESULTS/f"air_sibling_{phase}.jsonl")}
    ids = read("larger_panel_ids.json")["repoapi"].get(phase,list(refs))
    assert set(ids)==set(candidates)
    thresholds = [(a,b) for a in (6,8,10,12) for b in (1,2,4)] if frozen is None else [tuple(frozen)]
    report={}
    for folder in sorted((RESULTS/"air_repo_streaming_budget").iterdir()):
        stream = {r["id"]:r["text"] for r in rows(folder/"predictions.jsonl")}
        outcomes=defaultdict(lambda: [0,0,0])
        oracle=base=0
        for i in ids:
            ref=refs[i]
            m=ref["metadata"]
            draft=variants(stream[i],ref["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
            target=ref["groundtruth"]
            before=score(target,draft)
            top,confidence,margin=choice(draft,candidates[i])
            delta=score(target,top)-before
            oracle += int(not before and any(score(target,statement(x["text"])) for x in candidates[i]))
            base += before
            for cut,gap in thresholds:
                counts=outcomes[f"{cut}_{gap}"]
                if confidence>=cut and margin>=gap and top!=draft:
                    counts[0]+=1
                    counts[1]+=delta>0
                    counts[2]+=delta<0
        report[folder.name]=dict(n=len(ids),base=base,oracle_extra=oracle,outcomes=dict(outcomes))
    write_json(RESULTS/f"air_sibling_scores_{phase}.json",report)
    for k in next(iter(report.values()))["outcomes"]:
        print(k,[v["outcomes"][k][1]-v["outcomes"][k][2] for v in report.values()])
    print("oracle extra",[v["oracle_extra"] for v in report.values()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["dev","confirm","full"])
    p.add_argument("--frozen",nargs=2,type=int)
    args=p.parse_args()
    if args.phase!="dev" and args.frozen is None:
        p.error("supply the development-selected thresholds")
    run(args.phase,args.frozen)
