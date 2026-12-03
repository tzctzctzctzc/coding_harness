"""Recover a truncated multiline call when previously visible repository uses identify the continuation."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
from air_chunks import ROOT,dataset
from air_witness import source
from air_output_policy import variants,official,DECL
from air_score import score
from tokenizers import Tokenizer

R=ROOT/"results"
NAME=re.compile(r"[A-Za-z_]\w*")
CALL=re.compile(r"(?<!\w)(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\s*\(")
STR_RE=re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\#.*$""")
def balance(code):
    code=STR_RE.sub("",code)
    return sum(code.count(x) for x in "([{")-sum(code.count(x) for x in ")]}")
def statements(lines):
    for j,line in enumerate(lines):
        first=line.strip()
        if len(first)>220 or not CALL.search(first) or first.startswith(("#","def ","async def ","class ")):continue
        depth=balance(first)
        if depth<1:continue
        block=[first]
        for cont in lines[j+1:j+16]:
            s=cont.strip()
            if not s or s.startswith("#"):continue
            block.append(s);depth+=balance(s)
            if depth<=0:break
        if depth==0 and len(block)>1:
            context=frozenset(NAME.findall("\n".join(lines[max(0,j-3):j])))
            yield first,(tuple(block),context,j)
class CallTails:
    def __init__(self,files):
        self.rows=defaultdict(list)
        self.definitions=defaultdict(set)
        for d in files:
            path=d["path"]
            for name in DECL.findall(d["text"]):self.definitions[name].add(path)
            for head,(s,ctx,ln) in statements(d["text"].splitlines()):
                self.rows[head].append((path,s,ctx,ln))
    def choose(self,guess,left,path,tok):
        result={"unchanged":guess,"cut":guess,"prefix":guess,"consensus":guess}
        lines=[s.strip() for s in guess.splitlines() if s.strip() and not s.lstrip().startswith("#")]
        if len(lines)<2 or balance(lines[0])<=0:return result
        q=lines[0]
        # Remove the current file index entirely. Its separately enumerated visible prefix is safe under either publisher's input convention.
        choices=[(s,c) for p,s,c,_ in self.rows.get(q,()) if p!=path]
        visible=left.splitlines()
        choices.extend((s,c) for head,(s,c,_) in statements(visible) if head==q)
        if not choices:return result
        pred=[];depth=0
        for line in lines:
            pred.append(line);depth+=balance(line)
            if depth<=0:break
        recent=set(NAME.findall("\n".join(visible[-4:])))
        allowed=set(NAME.findall(left));obs=set(NAME.findall("\n".join(pred)))
        group=defaultdict(list)
        for block,ctx in choices:group[block].append(ctx)
        ranked=[]
        for b,views in group.items():
            text="\n".join(b)
            if len(tok.encode(text,add_special_tokens=False).ids)>48:continue
            equal=0
            for x,y in zip(pred,b):
                if x!=y:break
                equal+=1
            cut=(depth>0 and len(b)>=len(pred) and pred[:-1]==list(b[:len(pred)-1]) and b[len(pred)-1].startswith(pred[-1]))
            if not cut and equal<2:continue
            local=max(len(recent&ctx)/max(1,len(recent|ctx)) for ctx in views)
            names=set(NAME.findall(text));exposed=len(names&(allowed|obs))/max(1,len(names))
            ranked.append((cut,equal,local,exposed,len(views),text))
        if not ranked:return result
        ranked.sort(reverse=True)
        cut,matched,context,exposed,support,best=ranked[0]
        if cut and sum(z[0] for z in ranked)==1:result["cut"]=best
        result["prefix"]=result["cut"];result["consensus"]=result["cut"]
        if matched>=2 and exposed>=.75:
            if len(ranked)==1 or matched>ranked[1][1] or context>=.15 and context>ranked[1][2]+.12:
                result["prefix"]=best
            if support>=2 and (len(ranked)==1 or support>2*ranked[1][4]):result["consensus"]=best
        return result

def run(split,predictions,arms):
    ref={r["metadata"]["task_id"]:r for r in dataset("repoapi")}
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    publisher=official();indexes={};totals=defaultdict(lambda:defaultdict(Counter))
    for line in predictions.open():
        if not line.endswith("\n"):continue
        r=json.loads(line);a=r["arm"]
        if a not in arms:continue
        d=ref[r["id"]];m=d["metadata"];repo=m["repository"]
        if repo not in indexes:indexes[repo]=CallTails(source(repo,"repoapi"))
        index=indexes[repo];raw=r["text"]
        initial=variants(raw,d["prompt"],m["file"],index.definitions,"",tok)["repo_call"]
        texts=index.choose(initial,d["prompt"],m["file"],tok);gold=d["groundtruth"]
        base=int(publisher(gold,[initial],1))
        for k,v in texts.items():
            j=totals[a][k];label=int(publisher(gold,[v],1))
            j.update(n=1,official=label,paper=int(score(gold,v)),changed=int(v!=initial),won=int(label>base),lost=int(label<base))
    dest=R/f"air_call_tail_{split}.json";dest.write_text(json.dumps(totals,indent=2))
    print({a:{p:(s["n"],s["official"],s["paper"],s["changed"]) for p,s in v.items()} for a,v in totals.items()},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--predictions",type=Path);p.add_argument("--arms",default="air,boundary")
    a=p.parse_args();run(a.split,a.predictions or R/f"air_predictions/repoapi_{a.split}.jsonl",a.arms.split(","))
