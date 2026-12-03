"""Use visible receiver bindings to present repository APIs within the original token budget."""
import ast
import re
from collections import Counter
from functools import lru_cache
from pathlib import PurePosixPath
from prepare import RESULTS, load_jsonl, write_line

CAMEL=re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
def terms(text):
    return {w for w in re.findall(r"[A-Za-z0-9]+",CAMEL.sub(" ",text).lower()) if len(w)>1}

@lru_cache(maxsize=900)
def definitions(path,source):
    try:tree=ast.parse(source)
    except (SyntaxError,ValueError,RecursionError):return []
    lines=source.splitlines()
    defs=[]
    mod=PurePosixPath(path).stem
    for item in tree.body:
        if isinstance(item,ast.ClassDef):
            defs.append((mod,item.name,"class "+item.name))
            props=set()
            for child in item.body:
                if isinstance(child,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    if not child.name.startswith("__"):
                        sig=lines[child.lineno-1].strip()
                        defs.append((item.name,child.name,sig[:230]))
                    elif child.name=="__init__":
                        for node in ast.walk(child):
                            if isinstance(node,ast.Attribute) and isinstance(node.ctx,ast.Store) and isinstance(node.value,ast.Name) and node.value.id=="self":
                                props.add(node.attr)
                elif isinstance(child,ast.AnnAssign) and isinstance(child.target,ast.Name):
                    props.add(child.target.id)
            defs.extend((item.name,k,k) for k in sorted(props))
        elif isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef)):
            defs.append((mod,item.name,lines[item.lineno-1].strip()[:230]))
        elif isinstance(item,(ast.Assign,ast.AnnAssign)):
            ts=item.targets if isinstance(item,ast.Assign) else [item.target]
            defs.extend((mod,n.id,n.id) for n in ts if isinstance(n,ast.Name))
    return defs

def bindings(left):
    tail=left.rstrip()
    recv=re.search(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.\s*$",tail)
    if not recv:return "",set(),set()
    full=recv.group(1); name=full.split(".")[-1]
    exact={name}; paths=set()
    for line in left.splitlines():
        m=re.match(r"\s*from\s+([\w.]+)\s+import\s+(.+)",line)
        if m:
            for imp in m.group(2).strip("() ").split(","):
                atoms=imp.strip().split(" as ")
                if atoms[-1]==name:exact.add(atoms[0]);paths.add(m.group(1).split(".")[-1])
        m=re.match(r"\s*import\s+([\w.]+)(?:\s+as\s+(\w+))?",line)
        if m and (m.group(2) or m.group(1))==name:
            exact.add(m.group(1).split(".")[-1]);paths.add(m.group(1).split(".")[-1])
    e=re.escape(full)
    assign=re.findall(r"(?<!\w)"+e+r"\s*(?::[^=\n]+)?=\s*(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)\s*\(",left)
    annotations=re.findall(r"(?<!\w)"+e+r"\s*:\s*(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)",left)
    if assign:exact.add(assign[-1])
    if annotations:exact.add(annotations[-1])
    return full,exact,paths

def catalog(row,files,right=False):
    left=row["left"]; receiver,names,paths=bindings(left)
    if not receiver:return "",[]
    low={n.lower().replace("_","") for n in names}
    funcs=re.findall(r"^\s*(?:async\s+)?def\s+(\w+)",left,re.M)
    previous=[l for l in left.splitlines()[:-1] if l.strip()]
    intent=terms(left.split("\n")[-1]) | terms(funcs[-1] if funcs else "")
    broad=terms("\n".join(previous[-5:]))
    if right:broad|=terms("\n".join(row["right"].splitlines()[:3]))
    vals={}
    for obj in files:
        path=obj["path"]; mod=PurePosixPath(path).stem
        for owner,name,sig in definitions(path,obj["text"]):
            match=owner in names
            somewhat=owner.lower().replace("_","") in low
            if not (match or somewhat or mod in paths):continue
            tier=3 if match else 2 if somewhat else 0
            nt=terms(name)
            score=tier+1.4*len(nt&intent)/max(1,len(nt))+.4*len(nt&broad)/max(1,len(nt))
            key=(owner,name,sig)
            if key not in vals or score>vals[key]:vals[key]=score
    if not vals:return "",[]
    keys=sorted(vals,key=lambda k:(-vals[k],k))
    names_out=[k[1] for k in keys if vals[k]>=2]
    lines=["# Repository members available for "+receiver+":"]
    for owner,name,sig in keys[:35]:
        lines.append("# "+owner+" | "+sig)
    return "\n".join(lines),names_out

def build(tag):
    rows=load_jsonl(RESULTS/(tag+"_inputs.jsonl"))
    maps={x["id"]:x["files"] for x in load_jsonl(RESULTS/(tag+"_files.jsonl"))}
    dest=RESULTS/(tag+"_api.jsonl")
    with dest.open("w") as out:
        for row in rows:
            left,valid=catalog(row,maps[row["id"]],False)
            both,_=catalog(row,maps[row["id"]],True)
            write_line(out,dict(id=row["id"],left=left,fim=both,valid=valid))
    print("catalog",tag,len(rows))
if __name__=="__main__":
    import sys
    build(sys.argv[1])

