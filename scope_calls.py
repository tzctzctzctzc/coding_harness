"""Instantiate cross-file method signatures with variables already available at the cursor."""
import ast
import keyword
import re
from api_context import bindings,terms
from contract_rank import signatures

def visible_expressions(left):
    lines=left.splitlines()
    recent=lines[:-1][-80:]
    names={}
    for i,line in enumerate(recent):
        # Assignments, loop bindings and function parameters introduce available names.
        for m in re.finditer(r"(?<![.\w])((?:self\.)?[A-Za-z_]\w*)\s*(?::[\w.\[\],| ]+)?\s*=(?!=)",line):
            names[m[1]]=i
        for m in re.finditer(r"\bfor\s+([A-Za-z_]\w*)\s+in\b",line):names[m[1]]=i
        if re.search(r"\b(?:async\s+)?def\s+\w+\s*\(",line):
            try:
                f=ast.parse(line.strip()+"\n    pass").body[0]
                for arg in (*f.args.posonlyargs,*f.args.args,*f.args.kwonlyargs):names[arg.arg]=i
            except (SyntaxError,AttributeError):pass
        # Repeated access to fields is useful inside methods and test setup.
        for m in re.finditer(r"\bself\.([A-Za-z_]\w*)\b(?!\s*\()",line):names["self."+m[1]]=i
    return {n:i for n,i in names.items() if n not in ("self","cls") and not keyword.iskeyword(n)}

def propose(row,files,ranked):
    recv,owners,_=bindings(row["left"]); available=visible_expressions(row["left"])
    if not recv or not ranked or not available:return []
    ranked=list(dict.fromkeys(ranked))[:24]
    definitions={}
    for f in files:
        mod=f["path"].replace("\\","/").split("/")[-1].split(".")[0]
        for (owner,name),spec in signatures(f["text"],mod).items():
            if owner in owners and name in ranked:definitions.setdefault(name,spec)
    out=[]
    for j,name in enumerate(ranked):
        if name not in definitions:continue
        positional,kwonly,required,varargs,kwargs=definitions[name]
        if not required or len(required)>5:continue
        args=[];matched=[]
        for param in [p for p in positional if p in required]+sorted(kwonly&required):
            role=terms(param); candidates=[]
            for val,recency in available.items():
                leaf=val.split(".")[-1]
                if val==recv:continue
                vt=terms(leaf)
                score=1. if leaf.lower()==param.lower() else len(role&vt)/max(1,len(role|vt))
                if score>=.5:candidates.append((score,recency,val))
            if not candidates:break
            score,_,val=max(candidates)
            if val in matched:break
            args.append((param+"=" if param in kwonly else "")+val);matched.append(val)
        if len(args)==len(required):out.append((j,recv+"."+name+"("+", ".join(args)+")"))
    return [v for _,v in out[:6]]

