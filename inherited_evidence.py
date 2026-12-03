"""Resolve members of the visible class and typed attributes through repository-local inheritance."""
import argparse
import ast
import gzip
import json
import re
from collections import defaultdict
from functools import lru_cache
from transformers import AutoTokenizer
from api_context import bindings, catalog, terms
from full_prepare import paths, root_for
from prepare import ASSETS, RESULTS, load_jsonl

CLASS = re.compile(r"^(\s*)class\s+(\w+)\s*(?:\(([^)]*)\))?\s*:")
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
SKIP = {"self","cls","Optional","Union","List","Dict","Tuple","Any","None","typing","object","ABC","Generic","Protocol"}


def names(node):
    if node is None:
        return set()
    return {s for s in IDENT.findall(ast.unparse(node)) if s not in SKIP}


def active(left):
    lines=left.split("\n"); indent=len(lines[-1])-len(lines[-1].lstrip())
    for s in reversed(lines[:-1]):
        if not s.strip() or s.lstrip().startswith(("#","@")):continue
        level=len(s)-len(s.lstrip())
        m=CLASS.match(s)
        if m and level<indent:
            return m[2],set(IDENT.findall(m[3] or ""))-SKIP
        if level==0 and not s[0].isspace():
            break
    return "",set()


@lru_cache(maxsize=350)
def index(source):
    try:tree=ast.parse(source)
    except (SyntaxError,ValueError,RecursionError):return {}
    lines=source.splitlines();classes={}
    for cls in (c for c in tree.body if isinstance(c,ast.ClassDef)):
        members={}; attributes=defaultdict(set)
        for node in cls.body:
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                if not node.name.startswith("__"):members[node.name]=lines[node.lineno-1].strip()[:190]
                args={a.arg:names(a.annotation) for a in node.args.args+node.args.kwonlyargs}
                for expr in ast.walk(node):
                    if not isinstance(expr,(ast.AnnAssign,ast.Assign)):continue
                    target=expr.target if isinstance(expr,ast.AnnAssign) else expr.targets[0]
                    if not (isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=="self"):continue
                    value=expr.value
                    kind=names(expr.annotation) if isinstance(expr,ast.AnnAssign) else set()
                    if isinstance(value,ast.Call):kind|=names(value.func)
                    if isinstance(value,ast.Name):kind|=args.get(value.id,set())
                    attributes[target.attr].update(kind)
                    members.setdefault(target.attr,target.attr)
            elif isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name):
                members[node.target.id]=lines[node.lineno-1].strip()[:190]
                attributes[node.target.id].update(names(node.annotation))
        bases=set().union(*(names(b) for b in cls.bases))
        classes[cls.name]=(bases,dict(attributes),members)
    return classes


def resolve(row):
    left=row["left"]; files=row["files"]
    receiver, owners, _=bindings(left)
    cls,parents=active(left)
    if not receiver:
        m=re.search(r"(?:\b(\w+)\(\)|\bsuper\(\))\.\s*$",left)
        if not m:return {}
        receiver=m[0].rstrip(".");owners={m[1]} if m[1]!="super" else set(parents)
    current=defaultdict(list)
    for obj in files:
        for name,data in index(obj["text"]).items():current[name].append((obj["path"],data))
    # Only complete statements before the current line may enter the class index.
    previous="\n".join(left.split("\n")[:-1])
    for ending in ("","\n        pass","\n    pass"):
        parsed=index(previous+ending)
        if parsed:
            for name,data in parsed.items():current[name].append((row["path"],data))
            break
    def chain(seeds):
        frontier=set(seeds); seen=set()
        for _ in range(4):
            frontier-=seen
            if not frontier:break
            seen.update(frontier)
            frontier={base for n in frontier for _,data in current.get(n,()) for base in data[0]}
        return seen
    if receiver in ("self","cls"):
        owners=parents|{cls}
    elif receiver.startswith(("self.","cls.")):
        leaf=receiver.split(".")[-1]
        owners|={value for n in chain(parents|{cls}) for _,data in current.get(n,()) for value in data[1].get(leaf,())}
        for m in re.finditer(r"self\."+re.escape(leaf)+r"\s*=\s*(\w+)\b",previous):
            name=m[1]
            owners.update(re.findall(r"\b"+re.escape(name)+r"\s*:\s*(?:Optional\[)?([A-Z]\w+)",previous))
    elif receiver=="super()":
        owners=set(parents)
    context=terms("\n".join(left.splitlines()[-6:]))
    found={}
    for n in sorted(chain(owners)):
        for path,(_,_,members) in current.get(n,()):
            for member,sig in members.items():
                score=2*len(terms(member)&context)/max(1,len(terms(member))) + .15*(n in owners)
                option=(-score,member,path,n,sig)
                if member not in found or option<found[member]:found[member]=option
    return found


def run(split):
    d=RESULTS/"larger_panels";tag="cceval"
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    if split=="replication384":
        chosen=set(json.loads((RESULTS/"crosscode_new_method_replication_ids.json").read_text())["ids"])
        base={}
        for shard in sorted(root_for(tag).glob("prompts_*.jsonl.gz")):
            with gzip.open(shard,"rt") as f:
                base.update((r["id"],r) for r in map(json.loads,f) if r["id"] in chosen)
        if set(base)!=chosen:raise ValueError("missing new-method replication tasks")
    else:
        with gzip.open(d/f"{tag}_{split}.jsonl.gz","rt") as f:base={r["id"]:r for r in map(json.loads,f)}
    refs={r["metadata"]["task_id"]:r["groundtruth"] for r in load_jsonl(paths(tag)[0])} if split=="dev" else {}
    records={}; audit={}
    for src in sorted(root_for(tag).glob("features_*.jsonl.gz")):
        with gzip.open(src,"rt",encoding="utf8") as f:
            for row in map(json.loads,f):
                tid=row["id"]
                if tid not in base:continue
                old=base[tid]["prompts"]["anchor"];new=old
                _,oldnames=catalog(row,row["files"])
                existing=set(oldnames)
                options=[v for k,v in resolve(row).items() if k not in existing]
                options=sorted(options)[:16]
                displayed=set()
                if options:
                    marker=enc("\n\n# file path: "+row["path"]+"\n\n")
                    pos=next(i for i in range(len(old)-len(marker),0,-1) if old[i:i+len(marker)]==marker)
                    retained=[]
                    for _,member,path,owner,signature in options:
                        entry="# "+owner+" | "+signature+"\n"
                        if len(enc("".join(retained)+entry))>min(230,(pos-1)//2):continue
                        retained.append(entry);displayed.add(member)
                    if retained:
                        evidence=enc("".join(retained))
                        new=old[:1]+evidence+old[1:pos-len(evidence)]+old[pos:]
                # Reference use is confined to diagnostics after prompt construction.
                audit[tid]=dict(changed=new!=old,new_members=len(displayed))
                if tid in refs:
                    g=IDENT.match(refs[tid].lstrip());name=g[0] if g else ""
                    audit[tid]["reference_among_new"]=name in displayed
                records[tid]=dict(id=tid,repo=row["repo"],prompts={"inherited":new})
    with gzip.open(d/f"cceval_{split}_inherited.jsonl.gz","wt") as f:
        for tid in base:f.write(json.dumps(records[tid],separators=(",",":"))+"\n")
    (RESULTS/f"cc_inherited_{split}_coverage.json").write_text(json.dumps(audit))
    print(split,len(base),sum(v["changed"] for v in audit.values()),sum(v.get("reference_among_new",False) for v in audit.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

