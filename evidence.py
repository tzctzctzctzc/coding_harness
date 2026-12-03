"""Score disagreements with other-file API usage; does not access references."""
import re, math
from collections import Counter,defaultdict
from pathlib import PurePosixPath

WORD=re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")
CALL=re.compile(r"(?:(\b[A-Za-z_]\w*)\s*\.\s*)?(\b[A-Za-z_]\w*)\s*\(")
RESERVED={"if","for","with","while","def","class","return","raise","assert","print","range",
          "len","str","int","list","tuple","dict","set","isinstance","super","bool","all","any"}
FLOW={"if","else","elif","for","try","except","return","raise","in","None","await","with","yield","assert","while","True","False","not","is"}
def first(text):
    lines=text.splitlines()
    return lines[0].strip() if lines else ""
def features(text,names):
    tokens=WORD.findall(text)
    tokens=["CALL" if t in names else ("N" if t.isdigit() else t) for t in tokens]
    seq=set(zip(tokens,tokens[1:]))
    return set(tokens),seq,set(tokens)&FLOW
def overlap(a,b):
    return len(a&b)/max(1,math.sqrt(len(a)*len(b)))
def match(x,y):
    return .48*overlap(x[0],y[0])+.38*overlap(x[1],y[1])+.14*overlap(x[2],y[2])
def signals(entry,files,choices,use_right):
    left=entry["left"].split("\n")
    partial=left[-1]
    right=entry["right"].splitlines()[:5] if use_right else []
    calls={}
    for cand in choices:
        matches=[(m.group(1) or "",m.group(2)) for m in CALL.finditer(partial+cand)
                if m.end()>len(partial) and m.group(2) not in RESERVED]
        if matches:calls[cand]=matches
    if not calls:return {},{}
    common=set.intersection(*(set(n for _,n in v) for v in calls.values()))
    apis={cand:next(((r,n) for r,n in v if n not in common),None) for cand,v in calls.items()}
    apis={k:v for k,v in apis.items() if v}
    names={n for _,n in apis.values()}
    if len(names)<2:return {},{}
    ctx_before="\n".join(left[-6:-1])
    ref_feats=(features(ctx_before,names),features(partial,names),features("\n".join(right),names))
    by_name=defaultdict(list)
    for file in files:
        text=file["text"]
        if not any(n in text for n in names):continue
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if not any(n in line for n in names) or line.lstrip().startswith(("#","def ","async def ","class ")):continue
            for m in CALL.finditer(line):
                n=m.group(2)
                if n not in names:continue
                before="\n".join(lines[max(0,i-5):i])
                # Identify the visible receiver or partial call, hiding the competing name.
                prefix=line[:m.start(2)]
                if partial.rstrip().endswith("."):visible=prefix
                elif partial.strip():visible=line[:min(len(line),len(partial))]
                else:visible=""
                after="\n".join(lines[i+1:i+6]) if use_right else ""
                pre=match(ref_feats[0],features(before,names))
                same=match(ref_feats[1],features(visible,names)) if partial.strip() else 0
                post=match(ref_feats[2],features(after,names)) if right else 0
                masked=.48*pre+.27*same+.25*post if right else .65*pre+.35*same
                by_name[n].append((masked,pre,m.group(1) or ""))
    scored={};knn={}
    for cand,(receiver,n) in apis.items():
        use=by_name[n]
        # Require a usage for both alternatives. A missing example is not negative evidence.
        if not use:continue
        exact=[v for v in use if receiver and v[2]==receiver]
        rows=exact or use
        ranked=sorted((v[0] for v in rows),reverse=True)
        scored[cand]=ranked[0] if len(ranked)==1 else .75*ranked[0]+.25*ranked[1]
        knn[cand]=max(v[1] for v in use)
    if len({apis[k][1] for k in scored})<2:return {},{}
    return scored,knn

