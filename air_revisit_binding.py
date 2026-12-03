"""Revisit a predicted API name with its own arguments on the FIM suffix side."""
import argparse
from collections import Counter
import json
import keyword
from math import exp
import re

from air_cross_member_prior import frozen
from air_multimodel_table1 import FIM,references,rows,write_json
from air_output_policy import variants
from air_repo_call_witness import predictions
from air_repo_layout_iteration import QWEN_7B,definitions,weights
from air_repo_open_call_budget import complete_call
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read

NAME=re.compile(r"\b([A-Za-z_]\w*)\s*\(")
RUN=RESULTS/"air_revisit_binding"


def hole(raw,cross):
    leading=len(raw)-len(raw.lstrip())
    code=raw[leading:]
    lines=code.splitlines(keepends=True)
    if not lines: return
    # A newline certifies the first line. A complete call certifies a statement.
    if cross:
        if not lines[0].endswith("\n"): return
        statement=lines[0]
        hit=NAME.match(statement)
    else:
        statement=complete_call(code,require_newline=True)
        hit=NAME.search(statement) if statement else None
    if not hit or keyword.iskeyword(hit[1]): return
    offset=leading+hit.start(1)
    suffix=statement[hit.end(1):].strip()
    if not re.search(r"\w",suffix): return
    return offset,hit[1],suffix,raw[:leading+len(statement)]


def study(model,phase,limit,fraction,engine=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    pre,suf,mid=[tok.convert_tokens_to_ids(s) for s in FIM.get(model,FIM["Qwen2.5-Coder-3B"])]
    if engine is None:
        engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=10000,
                   max_num_seqs=64,disable_log_stats=True)
    folder=RUN/model
    folder.mkdir(exist_ok=True,parents=True)
    members={r["id"]:{x["name"] for x in r["known"]} for r in rows(RESULTS/"air_member_calls_full.jsonl")}
    for tag in ("cceval","repoapi"):
        cross=tag=="cceval"
        refs=references(tag)
        ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))[:limit]
        if cross:
            inputs,old=frozen(model)
            defs={}
        else:
            inputs={i:p for i,a,p in prompts(model) if a=="selected"}
            old=predictions(model,"long_local_native" if model==QWEN_7B else "harness" if model=="Qwen2.5-Coder-3B" else "air")
            defs=definitions(refs)
        path=folder/f"{phase}_{tag}.jsonl"
        done={r["id"]:r for r in rows(path)} if path.is_file() else {}
        jobs=[]
        targets={}
        legal={}
        for i in ids:
            ref=refs[i];m=ref["metadata"]
            original=old[i]["text"]
            h=hole(original,cross)
            if not h or i not in inputs: continue
            pos,name,suffix,draft=h
            source_names=set(re.findall(r"[A-Za-z_]\w*",ref["prompt"]))
            if cross:
                allowed=members.get(i,set()) or source_names
            else:
                allowed=source_names|{k for k,files in defs[m["repository"]].items() if files-{m["file"]}}
            if not allowed: continue
            budget=48-len(enc(draft))
            if budget<3: continue
            targets[i]=(pos,name,draft)
            legal[i]=allowed
            if i in done: continue
            r=inputs[i]
            assert old[i]["sha256"]==r["sha256"]
            prompt=r["prompt"]
            orig=tok.encode(prompt,add_special_tokens=True) if isinstance(prompt,str) else prompt["prompt_token_ids"]
            assert len(orig)==r["input_tokens"]
            prefix=(orig[:-2] if orig[-2:]==[suf,mid] else [pre]+orig)+enc(original[:pos])
            visible=enc(suffix+"\n")[:64]
            trimmed=max(0,len(prefix)+len(visible)+2-8000)
            prefix=prefix[:8]+prefix[8+trimmed:]
            for arm,tail in (("empty",[]),("arguments",visible)):
                jobs.append((i,arm,prefix+[suf]+tail+[mid],min(12,budget)))
        with path.open("a",encoding="utf8") as f:
            for start in range(0,len(jobs),64):
                batch=jobs[start:start+64]
                params=[SamplingParams(temperature=0,max_tokens=n,logprobs=1,stop=["(","\n"," ",".",")","[",":"])
                        for _,_,_,n in batch]
                generated=engine.generate([dict(prompt_token_ids=s) for _,_,s,_ in batch],params,use_tqdm=False)
                for (i,arm,seq,n),result in zip(batch,generated):
                    assert result.prompt_token_ids==seq
                    x=result.outputs[0]
                    assert len(x.token_ids)<=n
                    prob=exp(sum(d[t].logprob for t,d in zip(x.token_ids,x.logprobs))/max(1,len(x.token_ids)))
                    entry=done.setdefault(i,dict(id=i,draft_tokens_reencoded=len(enc(targets[i][2]))))
                    entry[arm]=dict(name=x.text.strip(),prob=prob,emitted=len(x.token_ids))
                    if arm=="arguments": f.write(json.dumps(entry)+"\n")
                f.flush()
        reports={}
        for threshold in (0,.65,.85):
            counts=Counter(n=len(ids),eligible=len(targets))
            for i in ids:
                r=refs[i];m=r["metadata"];raw=old[i]["text"]
                for arm in ("original","empty","arguments"):
                    text=raw
                    if i in targets and arm!="original":
                        pos,oldname,draft=targets[i]
                        rec=done[i][arm];name=rec["name"]
                        if name.isidentifier() and name!=oldname and name in legal[i] and rec["prob"]>=threshold:
                            replacement=draft[:pos]+name+draft[pos+len(oldname):]
                            if len(enc(replacement))<=48:
                                text=replacement
                                counts[arm+"_changed"]+=1
                    if not cross:
                        text=variants(text,r["prompt"],m["file"],defs[m["repository"]],"",None)["repo_call"]
                    counts[arm]+=score(r["groundtruth"],text)
            reports[threshold]=counts
        write_json(folder/f"{phase}_{tag}_{limit or 'all'}.json",reports)
        print(model,tag,"revisit",reports,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("phase")
    p.add_argument("--limit",type=int)
    p.add_argument("--fraction",type=float,default=.88)
    a=p.parse_args()
    study(a.model,a.phase,a.limit,a.fraction)
