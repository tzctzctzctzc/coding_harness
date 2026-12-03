"""Use a successor from a visible analogous site as a provisional FIM suffix."""
import argparse
from collections import Counter
from functools import lru_cache
from io import StringIO
import json
import re
import tokenize
from zipfile import ZipFile

from air_chunks import STAGE
from air_cross_member_prior import frozen
from air_multimodel_table1 import FIM, references,rows,write_json
from air_output_policy import variants
from air_repo_call_witness import predictions
from air_repo_layout_iteration import definitions,weights,QWEN_7B
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read

DIRECTORY=RESULTS/"air_analogue_suffix"
WORD=re.compile(r"[A-Za-z_]\w*")


def next_line(lines,pos):
    if not 0<=pos<len(lines): return None
    first=lines[pos]
    block=first.lstrip()+"\n"+"\n".join(lines[pos+1:pos+17])
    try:
        end=next(t.start[0] for t in tokenize.generate_tokens(StringIO(block).readline) if t.type==tokenize.NEWLINE)
    except (StopIteration,tokenize.TokenError,IndentationError,SyntaxError):
        return None
    depth=len(first)-len(first.lstrip())
    for j in range(pos+end,min(pos+end+3,len(lines))):
        s=lines[j]
        bare=s.strip()
        if not bare or bare.startswith("#"): continue
        if len(s)-len(s.lstrip())!=depth or len(bare)>160 or bare.startswith(("class ","def ","async def ","@",'"""',"'''")):
            return None
        return j,bare
    return None


def prepare(tag):
    cross=tag=="cceval"
    source="air_member_calls_full.jsonl" if cross else "air_adapt_calls_full.jsonl"
    options={r["id"]:r["choices"] for r in rows(RESULTS/source)}
    refs=references(tag)
    z=None if cross else ZipFile(STAGE/"air_repoeval_official.zip")
    @lru_cache(maxsize=128)
    def other(repo,path):
        if cross:
            root=(STAGE/"air-repositories"/repo).resolve()
            try:
                file=(root/path).resolve()
                if root not in file.parents or not file.is_file(): return []
                return file.read_text(encoding="utf8",errors="replace").splitlines()
            except OSError:
                return []
        return z.read(repo+"/"+path).decode("utf8",errors="replace").splitlines()
    out={}
    for i,ref in refs.items():
        left=ref["prompt"].splitlines()
        if not left: continue
        last=left[-1]
        depth=len(last)-len(last.lstrip())
        if not cross and last.rstrip().endswith(":"): depth+=4
        identifiers=set(WORD.findall("\n".join(left[-32:]))) - {"self","cls","return","if","else","True","False","None","in","for","and","or","with","as"}
        m=ref["metadata"]
        best=None
        for c in options.get(i,())[:4]:
            if cross and not(c["typed"] or c["same"]): continue
            loc=c["file"]
            lines=left if loc==m["file"] else other(m["repository"],loc)
            next_code=next_line(lines,c["line"])
            if not next_code: continue
            at,body=next_code
            if loc==m["file"] and at>=len(left)-1: continue
            common=identifiers.intersection(WORD.findall(body))
            if not common: continue
            priority=(bool(c["run"]>=3),len(common),c["score"])
            if best is None or priority>best[0]:
                best=(priority,dict(file=loc,site=c["line"],next_line=at,body=body,indent=depth))
        if best: out[i]=best[1]
    if z: z.close()
    DIRECTORY.mkdir(exist_ok=True)
    write_json(DIRECTORY/(tag+"_evidence.json"),out)
    print(tag,len(out),len(refs),flush=True)


def study(model,phase,limit,fraction,engine=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    enc=lambda t:tok.encode(t,add_special_tokens=False)
    pre,suf,mid=[tok.convert_tokens_to_ids(k) for k in FIM.get(model,FIM["Qwen2.5-Coder-3B"])]
    folder=DIRECTORY/model
    folder.mkdir(exist_ok=True,parents=True)
    if engine is None:
        engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=10000,
                   max_num_seqs=64,disable_log_stats=True)
    for tag in ("cceval","repoapi"):
        cross=tag=="cceval"
        refs=references(tag)
        ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))[:limit]
        evidence=read(DIRECTORY/(tag+"_evidence.json"))
        if cross:
            inputs,old=frozen(model)
            known={}
        else:
            inputs={i:p for i,arm,p in prompts(model) if arm=="selected"}
            old=predictions(model,"long_local_native" if model==QWEN_7B else ("harness" if model=="Qwen2.5-Coder-3B" else "air"))
            known=definitions(refs)
        path=folder/f"{phase}_{tag}.jsonl"
        done={r["id"]:r for r in rows(path)} if path.is_file() else {}
        active=[i for i in ids if i in evidence and i in inputs and i not in done]
        with path.open("a",encoding="utf8") as out:
            for start in range(0,len(active),32):
                batch=active[start:start+32]
                requests=[]
                for i in batch:
                    ref=inputs[i]
                    assert ref["sha256"]==old[i]["sha256"]
                    prompt=ref["prompt"]
                    original=tok.encode(prompt,add_special_tokens=True) if isinstance(prompt,str) else prompt["prompt_token_ids"]
                    assert len(original)==ref["input_tokens"]
                    if original[-2:]==[suf,mid]:
                        before=original[:-2]
                    else:
                        before=[pre]+original+enc("\n")
                    e=evidence[i]
                    blank=enc("\n"+" "*e["indent"])
                    hint=enc("\n"+" "*e["indent"]+e["body"])
                    cut=max(0,len(before)+len(hint)+2-8000)
                    base=before[:8]+before[8+cut:]
                    # Identical source tokens and counts in the two position controls.
                    cursor=len(base)-1-base[::-1].index(pre)
                    options=(base+[suf]+blank+[mid],base[:cursor]+hint+base[cursor:]+[suf,mid],base+[suf]+hint+[mid])
                    assert max(map(len,options))<=8000 and len(options[1])==len(options[2])
                    requests.extend(dict(prompt_token_ids=p) for p in options)
                generated=engine.generate(requests,SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
                for j,i in enumerate(batch):
                    item=dict(id=i)
                    for k,arm in enumerate(("blank","before","after")):
                        result=generated[j*3+k]
                        assert result.prompt_token_ids==requests[j*3+k]["prompt_token_ids"]
                        item[arm]=result.outputs[0].text
                    out.write(json.dumps(item)+"\n")
                    done[i]=item
                out.flush()
        counts=Counter(n=len(ids),active=sum(i in done for i in ids))
        for i in ids:
            r=refs[i]
            vals={}
            for arm in ("original","blank","before","after"):
                txt=done.get(i,{}).get(arm,old[i]["text"])
                if not cross:
                    m=r["metadata"]
                    txt=variants(txt,r["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
                vals[arm]=score(r["groundtruth"],txt)
                counts[arm]+=vals[arm]
            counts["wins"]+=vals["after"]>vals["original"]
            counts["losses"]+=vals["after"]<vals["original"]
        write_json(folder/f"{phase}_{tag}_{limit or 'all'}.json",counts)
        print(model,tag,counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","trial"))
    p.add_argument("subject")
    p.add_argument("--phase",default="dev")
    p.add_argument("--limit",type=int)
    p.add_argument("--fraction",type=float,default=.85)
    a=p.parse_args()
    if a.action=="prepare": prepare(a.subject)
    else: study(a.subject,a.phase,a.limit,a.fraction)
