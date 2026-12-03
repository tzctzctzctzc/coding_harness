"""Start a Python API suggestion at the indentation implied by the visible logical statement."""
import argparse
from collections import Counter
from io import StringIO
import json
import re
import tokenize

from air_multimodel_table1 import FIM,references,rows,write_json
from air_output_policy import variants
from air_repo_call_witness import predictions
from air_repo_layout_iteration import definitions,QWEN_7B,weights
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read


def block_indent(left):
    lines=left.splitlines()
    if not lines:
        return ""
    indents=[0]
    starts=[]
    first=None
    last=""
    step=None
    try:
        for token in tokenize.generate_tokens(StringIO(left).readline):
            typ,word=token.type,token.string
            if typ==tokenize.INDENT:
                width=len(word.expandtabs(8))
                if width>indents[-1]:
                    step=width-indents[-1]
                indents.append(width)
            elif typ==tokenize.DEDENT:
                if len(indents)>1:
                    indents.pop()
            elif typ==tokenize.NEWLINE:
                if first is not None:
                    starts.append((first,last))
                first=None
            elif typ not in (tokenize.NL,tokenize.COMMENT,tokenize.ENDMARKER,tokenize.ENCODING):
                if first is None:
                    first=(token.start,word,tuple(indents))
                last=word
    except (IndentationError,tokenize.TokenError):
        return ""
    if first or not starts:
        return ""
    ((lineno,_),initial,levels),terminal=starts[-1]
    source_line=lines[lineno-1]
    current=re.match(r"[ \t]*",source_line)[0]
    if "\t" in current:
        return ""
    width=len(current)
    if terminal==":":
        width+=step if step in (2,4,8) else 4
    elif initial in ("return","raise","break","continue","pass"):
        width=levels[-2] if len(levels)>1 else 0
    return " "*min(width,64)


def study(model,phase,limit,fraction,engine=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    enc=lambda text:tok.encode(text,add_special_tokens=False)
    dec=lambda ids:tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    _,s,m=(tok.convert_tokens_to_ids(x) for x in FIM.get(model,FIM["Qwen2.5-Coder-3B"]))
    folder=RESULTS/"air_block_cursor"/model
    folder.mkdir(parents=True,exist_ok=True)
    refs=references("repoapi")
    defs=definitions(refs)
    packed={i:r for i,arm,r in prompts(model) if arm=="selected"}
    base=predictions(model,"long_local_native" if model==QWEN_7B else "harness" if model=="Qwen2.5-Coder-3B" else "air")
    ids=read("larger_panel_ids.json")["repoapi"].get(phase,list(refs))[:limit]
    dest=folder/(phase+".jsonl")
    done={r["id"]:r for r in rows(dest)} if dest.exists() else {}
    jobs=[]
    for i in ids:
        if i in done:
            continue
        entry=packed[i]
        assert entry["sha256"]==base[i]["sha256"]
        indent=block_indent(refs[i]["prompt"])
        p=entry["prompt"]
        tokens=tok(p)["input_ids"] if isinstance(p,str) else p["prompt_token_ids"]
        assert len(tokens)==entry["input_tokens"]<=8000
        if not indent:
            continue
        end=[s,m] if tokens[-2:]==[s,m] else []
        left=tokens[:-2] if end else tokens
        linebreak=[] if dec(left[-5:]).endswith("\n") else enc("\n")
        for arm,spaces in (("newline",""),("indent",indent)):
            prefix=left+linebreak+enc(spaces)+end
            if len(prefix)>8000:
                prefix=prefix[:1]+prefix[len(prefix)-7999:]
            jobs.append((i,arm,spaces,prefix,48-len(enc(spaces))))
    if jobs and engine is None:
        engine=LLM(str(weights(model)),dtype="bfloat16",max_model_len=10000,gpu_memory_utilization=fraction,
                   max_num_seqs=64,enable_prefix_caching=True,disable_log_stats=True)
    with dest.open("a",encoding="utf8") as stream:
        for j in range(0,len(jobs),64):
            batch=jobs[j:j+64]
            ans=engine.generate([dict(prompt_token_ids=x[3]) for x in batch],
                                [SamplingParams(temperature=0,max_tokens=x[4]) for x in batch],use_tqdm=False)
            for (i,arm,spaces,p,cap),a in zip(batch,ans):
                out=a.outputs[0]
                assert a.prompt_token_ids==p and len(out.token_ids)<=cap
                text=spaces+out.text
                # Returning at most 48 model tokens is also required when adjacent pieces re-tokenize.
                if len(enc(text))>48:
                    text=dec(enc(text)[:48])
                row=done.setdefault(i,dict(id=i,baseline_sha256=packed[i]["sha256"]))
                row[arm]=text
                row[arm+"_tokens"]=len(out.token_ids)
                if arm=="indent":
                    stream.write(json.dumps(row)+"\n")
            stream.flush()
    stats=Counter(n=len(ids),active=sum(i in done for i in ids))
    for i in ids:
        r=refs[i]
        m=r["metadata"]
        outcomes={}
        for arm in ("baseline","newline","indent"):
            pred=done.get(i,{}).get(arm,base[i]["text"])
            suggestion=variants(pred,r["prompt"],m["file"],defs[m["repository"]],"",None)["repo_call"]
            outcomes[arm]=score(r["groundtruth"],suggestion)
            stats[arm]+=outcomes[arm]
        stats["wins"]+=outcomes["indent"]>outcomes["baseline"]
        stats["losses"]+=outcomes["indent"]<outcomes["baseline"]
    write_json(folder/f"{phase}_repoapi_{limit or 'all'}.json",stats)
    print(model,"block indentation",stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model");p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--limit",type=int);p.add_argument("--fraction",type=float,default=.86)
    a=p.parse_args();study(a.model,a.phase,a.limit,a.fraction)
