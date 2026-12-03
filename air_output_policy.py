"""Evaluate single-generation output policies on released RepoEval data with the unmodified scorers."""
import argparse
import ast
from collections import defaultdict
import json
import re
from air_chunks import ROOT, dataset
from air_score import score as paper_em
from air_witness import source
from anchor import sequence
from tokenizers import Tokenizer

R = ROOT / "results"
POLICIES = ("raw","clean","echo","first_call","repo_call","copy_agrees","copy_agrees_long")
CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
DECL = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)", re.M)

def clean(text):
    lines = text.splitlines(keepends=True)
    for i,line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith(("#","~~~")) and stripped not in ("\x60\x60\x60","\x60\x60\x60python"):
            return "".join(lines[i:])
    return ""

def variants(text, left, path, definitions, witness, tok):
    initial = clean(text)
    history = [s.strip() for s in left.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    lines = initial.splitlines(keepends=True)
    echo = initial
    for k in range(min(3,len(lines),len(history)),0,-1):
        if [x.strip() for x in lines[:k]]==history[-k:] and clean("".join(lines[k:])):
            echo=clean("".join(lines[k:]));break
    lines=echo.splitlines(keepends=True)
    first_call=repo_call=echo
    local=set(DECL.findall(left))
    def relevant(line):
        return any(name in local or definitions.get(name,set())-{path} for name in CALL.findall(line))
    if lines:
        first=lines[0]
        if not CALL.search(first):
            for i,line in enumerate(lines[1:4],1):
                if not line.lstrip().startswith("#") and CALL.search(line):
                    first_call="".join(lines[i:]);break
        if not relevant(first):
            for i,line in enumerate(lines[1:4],1):
                if not line.lstrip().startswith("#") and relevant(line):
                    repo_call="".join(lines[i:]);break
    copy=clean(witness)
    cut=0
    if copy and echo:
        model_tokens=sequence(echo.splitlines()[0]); source_tokens=sequence(copy.splitlines()[0])
        for a,b in zip(model_tokens,source_tokens):
            if a!=b:break
            cut+=1
        if "(" not in model_tokens[:cut]:cut=0
    def clipped(value):
        ids=tok.encode(value,add_special_tokens=False).ids
        return value if len(ids)<=48 else tok.decode(ids[:48],skip_special_tokens=False)
    return dict(raw=text,clean=initial,echo=echo,first_call=first_call,repo_call=repo_call,
                copy_agrees=clipped(copy) if cut>=3 else echo,copy_agrees_long=clipped(copy) if cut>=7 else echo)

def official():
    path=R/"air_benchmark_sources/repoeval_compute_score.py"
    tree=ast.parse(path.read_text());fn=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="compute_EM")
    scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
    return scope["compute_EM"]

def run(split, arms, policies, out=None, preds=None):
    scorer=official();tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    data={x["metadata"]["task_id"]:x for x in dataset("repoapi")}
    witness={r["id"]:r["copy"] for r in map(json.loads,(R/f"air_witness_{split}.jsonl").read_text().splitlines())}
    files={}
    for repo in sorted({r["metadata"]["repository"] for r in data.values()}):
        defs=defaultdict(set)
        for f in source(repo,"repoapi"):
            for name in DECL.findall(f["text"]):defs[name].add(f["path"])
        files[repo]=defs
    summary=defaultdict(lambda:defaultdict(lambda:dict(n=0,correct=0,paper_correct=0,changes=0,wins=0,losses=0)))
    stream=out.open("w") if out else None
    inputs=preds or [R/f"air_predictions/repoapi_{split}.jsonl"]
    seen=set()
    for loc in inputs:
        with loc.open() as f:
            for r in map(json.loads,f):
                a=r["arm"];tid=r["id"]
                if a not in arms:continue
                if (a,tid) in seen:raise ValueError(("repeated input",a,tid))
                seen.add((a,tid))
                d=data[tid];m=d["metadata"]
                v=variants(r["text"],d["prompt"],m["file"],files[m["repository"]],witness[tid],tok)
                gt=d["groundtruth"];original=int(scorer(gt,[r["text"]],1))
                for policy in policies:
                    candidate=v[policy]; label=int(scorer(gt,[candidate],1)); j=summary[a][policy]
                    j["n"]+=1;j["correct"]+=label;j["paper_correct"]+=paper_em(gt,candidate)
                    j["changes"]+=int(candidate!=r["text"]);j["wins"]+=int(label>original);j["losses"]+=int(label<original)
                    if stream:stream.write(json.dumps(dict(id=tid,repo=m["repository"],arm=a,policy=policy,text=candidate,em=label))+"\n")
    if stream:stream.close()
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--arms",default="air,boundary")
    p.add_argument("--policies",default=",".join(POLICIES));a=p.parse_args()
    s=run(a.split,a.arms.split(","),a.policies.split(","))
    (R/f"air_output_policies_{a.split}.json").write_text(json.dumps(s,indent=2))
    print({arm:{p:(n["correct"],n["paper_correct"],n["wins"],n["losses"]) for p,n in v.items()} for arm,v in s.items()},flush=True)
