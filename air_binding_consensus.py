"""Compare voting over identical sampled completions, token overlap, and API bindings."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import re

import editdistance

from air_adapt_calls import TOKEN
from air_cross_member_prior import frozen
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import clean, variants
from air_repo_call_witness import predictions
from air_repo_layout_iteration import QWEN_7B, definitions, weights
from air_repo_open_call_budget import complete_call
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS, read

FOLDER=RESULTS/"air_binding_consensus"
NAME=re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def representation(text,cross):
    stripped=clean(text).strip()
    line=stripped.split("\n",1)[0]
    first=line if cross else complete_call(stripped).strip() or line
    tokens=tuple(TOKEN.findall(first))
    binding=""
    shape=None
    try:
        tree=ast.parse("x."+first if cross else first)
        call=next((node for node in ast.walk(tree) if isinstance(node,ast.Call)),None)
        if call:
            binding=getattr(call.func,"attr",getattr(call.func,"id",""))
            shape=(len(call.args),tuple(sorted(kw.arg or "**" for kw in call.keywords)))
    except (SyntaxError,ValueError):
        pass
    if not binding:
        hit=re.match(r"[A-Za-z_]\w*",line) if cross else NAME.search(line)
        binding=(hit[0] if cross else hit[1]) if hit else ""
    return first,tokens,binding,shape


def select(candidates,cross,exposed):
    reps=[representation(s,cross) for s in candidates]
    votes=Counter(x[0] for x in reps)
    bindings=Counter(x[2] for x in reps if x[2])
    scores=[]
    for k,(text,tokens,binding,shape) in enumerate(reps):
        sim=sum(1-editdistance.eval(tokens,x[1])/max(1,len(tokens),len(x[1])) for x in reps)
        identical=votes[text]
        matched=sum(shape is not None and (binding,shape)==(x[2],x[3]) for x in reps)
        grounded=binding in exposed
        scores.append(dict(exact=(identical,-k),medoid=(sim,-k),
                           binding=(bindings[binding]+int(grounded),matched,identical,sim,-k),
                           supported=(identical+int(k==0),bindings[binding]+int(grounded),sim,-k)))
    return {policy:max(range(len(scores)),key=lambda j:scores[j][policy]) for policy in scores[0]}


def trial(model,phase,limit,fraction,engine=None):
    from vllm import LLM,SamplingParams
    folder=FOLDER/model
    folder.mkdir(exist_ok=True,parents=True)
    if engine is None:
        engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=10000,
                   max_num_seqs=72,disable_log_stats=True,enable_prefix_caching=True)
    panel=read("larger_panel_ids.json")
    symbols={r["id"]:{v["name"] for v in r["members"]} for r in rows(RESULTS/"air_static_full.jsonl")}
    for tag in ("cceval","repoapi"):
        cross=tag=="cceval"
        data=references(tag)
        ids=panel[tag].get(phase,list(data))[:limit]
        if cross:
            inputs,old=frozen(model)
            known={}
        else:
            inputs={i:r for i,arm,r in prompts(model) if arm=="selected"}
            old=predictions(model,"long_local_native" if model==QWEN_7B else
                            ("harness" if model=="Qwen2.5-Coder-3B" else "air"))
            known=definitions(data)
        path=folder/f"{phase}_{tag}.jsonl"
        saved={r["id"]:r for r in rows(path)} if path.is_file() else {}
        missing=[i for i in ids if i not in saved and i in inputs]
        with path.open("a",encoding="utf8") as f:
            for start in range(0,len(missing),24):
                batch=missing[start:start+24]
                params=[]
                for i in batch:
                    seed=int.from_bytes(hashlib.sha256(i.encode()).digest()[:4],"little") % (2**31)
                    params.append(SamplingParams(n=5,temperature=.65,top_p=.95,max_tokens=48,seed=seed))
                outs=engine.generate([inputs[i]["prompt"] for i in batch],params,use_tqdm=False)
                for i,response in zip(batch,outs):
                    assert len(response.prompt_token_ids)==inputs[i]["input_tokens"] and inputs[i]["sha256"]==old[i]["sha256"]
                    assert len(response.outputs)==5
                    item=dict(id=i,sha256=inputs[i]["sha256"],options=[x.text for x in response.outputs],
                              emitted=[len(x.token_ids) for x in response.outputs])
                    saved[i]=item
                    f.write(json.dumps(item)+"\n")
                f.flush()
        totals=Counter(n=len(ids))
        details=[]
        for i in ids:
            ref=data[i]
            meta=ref["metadata"]
            candidate=[old[i]["text"]]+saved.get(i,{}).get("options",[])
            if not cross:
                decl=known[meta["repository"]]
                exposed={s for s,paths in decl.items() if paths-{meta["file"]}} | set(re.findall(r"\bdef\s+(\w+)",ref["prompt"]))
                candidate=[variants(s,ref["prompt"],meta["file"],decl,"",None)["repo_call"] for s in candidate]
            else:
                exposed=symbols.get(i,set())
            choice=select(candidate,cross,exposed)
            em=[score(ref["groundtruth"],s) for s in candidate]
            totals["greedy"]+=em[0]
            totals["oracle"]+=max(em)
            for arm,j in choice.items():
                totals[arm]+=em[j]
            details.append(dict(id=i,choice=choice,correct=em))
        write_json(folder/f"{phase}_{tag}_{limit or 'all'}.json",dict(summary=totals,cases=details))
        print(model,tag,dict(totals),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("phase",choices=["dev","confirm","full"])
    p.add_argument("--limit",type=int)
    p.add_argument("--fraction",type=float,default=.85)
    a=p.parse_args()
    trial(a.model,a.phase,a.limit,a.fraction)
