"""Resolve invalid member spellings or reuse a strongly supported call without a second model generation."""
from collections import defaultdict
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from air_chunks import ROOT, dataset
from air_score import score
from api_context import terms
from tokenizers import Tokenizer

R=ROOT/"results"
MEMBER=re.compile(r"^(\s*)([A-Za-z_]\w*)")
POLICIES=("raw","spelling","only_member","aligned_call","scope_call","repair")

def variants(text, left, info, tok):
    match=MEMBER.match(text)
    if not match:return dict.fromkeys(POLICIES,text)
    name=match[2];known={r["name"]:r for r in info["known"]};rank=info["choices"]
    if not known and not rank:return dict.fromkeys(POLICIES,text)
    focus=terms("\n".join(left.splitlines()[-5:]))
    proposals=[v["name"] for v in rank]
    spell=only=text
    if name not in known and known:
        choices=[]
        for item,row in known.items():
            similar=SequenceMatcher(None,name.lower(),item.lower()).ratio()
            lexical=terms(name); rival=terms(item)
            support=bool(item in proposals[:5])
            strength=similar+.18*len(lexical&rival)/max(1,len(lexical|rival))+.07*support+.06*len(focus&rival)/max(1,len(rival))
            choices.append((strength,similar,item))
        choices.sort(reverse=True);val,sim,w=choices[0];margin=val-(choices[1][0] if len(choices)>1 else 0)
        if sim>=.64 and val>=.78 and margin>=.095:spell=text[:match.start(2)]+w+text[match.end(2):]
        if len(known)==1:
            w=next(iter(known))
            if known[w]["kind"]=="function" and text[match.end(2):].lstrip().startswith("("):
                only=text[:match.start(2)]+w+text[match.end(2):]
    def bound(value):
        ids=tok.encode(value,add_special_tokens=False).ids
        return value if len(ids)<=48 else tok.decode(ids[:48],skip_special_tokens=False)
    use=text;scope=text
    model_line=text.strip().splitlines()[0]
    binds=set(re.findall(r"\b[A-Za-z_]\w*\b",left[-6500:]))|{"self","None","True","False","int","str","len","dict","list"}
    def unknown(s):
        args=s.partition("(")[2];args=re.sub(r"'[^']*'|\"[^\"]*\"","",args)
        return {m[0] for m in re.finditer(r"(?<![\w.])[A-Za-z_]\w*(?![\w(])",args) if m[0] not in binds and not re.match(r"\s*=",args[m.end():])}
    same=[v for v in rank if v["name"]==name and v["tail"]!=model_line]
    if same:
        first=same[0];candidate=first["tail"]
        if first["run"]>=5 and first["same"] and first["score"]>=5.8:use=candidate
        if first["typed"] and first["score"]>=4 and "(" in candidate and unknown(model_line) and not unknown(candidate):
            scope=candidate
    fixed=spell if spell!=text else (only if only!=text else (scope if scope!=text else use))
    return {k:(bound(v) if v!=text else v) for k,v in {"raw":text,"spelling":spell,"only_member":only,
                                                           "aligned_call":use,"scope_call":scope,"repair":fixed}.items()}

def run(split,arms,predictions=None):
    cases={r["metadata"]["task_id"]:r for r in dataset("cceval")}
    evidence={r["id"]:r for r in map(json.loads,(R/"air_member_calls_full.jsonl").read_text().splitlines())}
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    loc=predictions or R/f"air_predictions/cceval_{split}.jsonl"
    counts=defaultdict(lambda:defaultdict(lambda:dict(n=0,correct=0,wins=0,losses=0,changed=0)))
    ceiling=defaultdict(lambda:defaultdict(int))
    with loc.open() as f:
        for r in map(json.loads,f):
            a=r["arm"];tid=r["id"]
            if a not in arms:continue
            ref=cases[tid];truth=ref["groundtruth"];text=r["text"];info=evidence[tid]
            raw=score(truth,text)
            v=variants(text,ref["prompt"],info,tok)
            for k,value in v.items():
                label=score(truth,value); s=counts[a][k];s["n"]+=1;s["correct"]+=label
                s["wins"]+=int(label>raw);s["losses"]+=int(label<raw);s["changed"]+=int(value!=text)
            c=ceiling[a];c["pool_oracle"]+=int(raw or any(score(truth,x["tail"]) for x in info["choices"]))
            m=MEMBER.match(text)
            c["name_substitution_oracle"]+=int(raw or (m and any(score(truth,text[:m.start(2)]+x["name"]+text[m.end(2):]) for x in info["known"])) or False)
    return dict(scores=counts,oracle=ceiling)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--arms",default="source_native,native_joint,native_air")
    a=p.parse_args();result=run(a.split,a.arms.split(","))
    (R/f"air_member_policies_{a.split}.json").write_text(json.dumps(result,indent=2))
    print({k:{p:v["correct"] for p,v in z.items()} for k,z in result["scores"].items()},result["oracle"],flush=True)
