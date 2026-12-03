"""Find continuations from earlier visible lines and, optionally, other files."""
from collections import defaultdict,Counter
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from prepare import ASSETS,RESULTS,load_jsonl,write_line

IDENT=re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s]")
def words(s):
    return IDENT.findall(s)
def nearby(a,b):
    sa,sb=set(words(a)),set(words(b))
    return len(sa&sb)/max(1,len(sa|sb))
def retrieve(left,right,files=(),read_right=False):
    lines=left.split("\n")
    prefix=lines[-1].lstrip()
    pt=words(prefix)
    if not pt:return []
    # Only the existing prefix is searchable inside the edited file.
    srcs=[("prefix",lines[:-1])]+[(f["path"],f["text"].splitlines()) for f in files]
    prev="\n".join(lines[max(0,len(lines)-4):-1])
    nxt="\n".join(right.splitlines()[:3]) if read_right else ""
    choices={}
    for file,source in srcs:
        local=file=="prefix"
        for i,raw in enumerate(source):
            line=raw.lstrip()
            if not line or line.startswith("#"):continue
            # Reliable anchors share the literal nonempty tail of the cursor prefix.
            if len(pt)>1 and pt[-1] not in line:continue
            match_literal=line.startswith(prefix)
            if match_literal:
                pred=line[len(prefix):].strip()
                tail=len(pt);align=1.
            else:
                spans=list(IDENT.finditer(line)); wt=[m.group() for m in spans]
                best=0;end=-1
                for j,v in enumerate(wt[:-1]):
                    if v!=pt[-1]:continue
                    z=0
                    while z<min(j+1,len(pt)) and wt[j-z]==pt[-1-z]:z+=1
                    if z>best:best,end=z,j
                if best<2:continue
                tail=best
                pred=line[spans[end].end():].strip()
                align=best/max(1,len(pt))
            if not pred or len(pred)>350:continue
            before="\n".join(source[max(0,i-3):i])
            ctx=nearby(before,prev)
            if read_right:
                ctx=(ctx+nearby("\n".join(source[i+1:i+4]),nxt))/2
            score=.45*align+.20*min(1.,tail/6)+.22*ctx+.07*local+.06*match_literal
            if pred not in choices or score>choices[pred][0]:
                choices[pred]=(score,local)
    return sorted([(k,s,l) for k,(s,l) in choices.items()],key=lambda a:-a[1])[:12]

if __name__=="__main__":
    import sys
    part=sys.argv[1];manifest=json.load(open(RESULTS/"manifest.json"))
    ids=manifest[part]; records={x["metadata"]["task_id"]:x for x in load_jsonl(ASSETS/"test.jsonl")}
    with (RESULTS/(part+"_analog_prefix.jsonl")).open("w") as f:
        for tid in ids:
            x=records[tid]; write_line(f,dict(id=tid,rank=retrieve(x["prompt"],"")))
    if part=="dev":
        a=load_jsonl(RESULTS/(part+"_analog_prefix.jsonl"))
        print("Dev prefix-only: predictions, top1 EM, top12 oracle",
              sum(bool(x["rank"]) for x in a),
              sum(bool(x["rank"]) and x["rank"][0][0]==records[x["id"]]["groundtruth"].strip() for x in a),
              sum(any(c[0]==records[x["id"]]["groundtruth"].strip() for c in x["rank"]) for x in a))

