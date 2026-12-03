"""Retrieve a resolved callee after its name is available, before generating its arguments."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import json
import keyword
import re
from zipfile import ZipFile

from air_chunks import STAGE
from air_multimodel_table1 import FIM, references, rows, write_json
from air_output_policy import variants
from air_repo_layout_iteration import weights
from air_score import score
from air_table1 import RESULTS, read

RUN=RESULTS/"air_callee_evidence"
DEF=re.compile(r"^[ \t]*(?:async\s+)?(?:def|class)\s+(\w+)\b")
CALL=re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def definitions(text):
    lines=text.splitlines()
    found=defaultdict(list)
    for j,line in enumerate(lines):
        m=DEF.match(line)
        if not m:
            continue
        end=j
        while end<min(j+7,len(lines)-1) and not lines[end].split("#",1)[0].rstrip().endswith(":"):
            end+=1
        following=lines[end+1:end+2]
        if following and following[0].strip().startswith(('"""',"'''")):
            end+=1
        found[m[1]].append((j,"\n".join(lines[j:end+1])[:740]))
    return found


def prepare(model,phase):
    from air_early_source import cross_outputs, model_tokenizer
    from air_stop_attribution import baseline
    tok=model_tokenizer(model)
    folder=RUN/model
    folder.mkdir(exist_ok=True,parents=True)
    static={r["id"]:r["members"] for r in rows(RESULTS/"air_static_full.jsonl")}
    for tag in ("cceval","repoapi"):
        cross=tag=="cceval"
        archive=None if cross else ZipFile(STAGE/"air_repoeval_official.zip")
        refs=references(tag)
        ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))
        original=cross_outputs(model) if cross else baseline(model)
        @lru_cache(maxsize=10)
        def repo_index(repo):
            index=defaultdict(list)
            if cross:
                root=STAGE/"air-repositories"/repo
                files=((p.relative_to(root).as_posix(),p.read_text(encoding="utf8",errors="replace"))
                       for p in root.rglob("*.py") if p.is_file() and not p.is_symlink() and p.name!="config_batch_dict.py")
            else:
                files=((p[len(repo)+1:],archive.read(p).decode("utf8",errors="replace")) for p in archive.namelist()
                       if p.startswith(repo+"/") and p.endswith(".py") and not p.endswith("/config_batch_dict.py"))
            for path,text in files:
                for name,spans in definitions(text).items():
                    index[name].extend((path,j,s) for j,s in spans)
            return index
        active=0
        with gzip.open(folder/f"{phase}_{tag}.jsonl.gz","wt",encoding="utf8") as f:
            for i in sorted(ids,key=lambda i:refs[i]["metadata"]["repository"]):
                ref=refs[i]
                path=ref["metadata"]["file"]
                left=ref["prompt"]
                record=original[i]
                raw=record["text"]
                item=dict(id=i,original=raw)
                skipped=len(raw)-len(raw.lstrip())
                line=raw[skipped:].split("\n",1)[0]
                hit=CALL.match(line) if cross else CALL.search(line)
                if hit and not keyword.iskeyword(hit[1]):
                    name=hit[1]
                    cut=skipped+hit.end()
                    encoding=tok.encode(raw,add_special_tokens=False)
                    step=next((k for k,(_,b) in enumerate(encoding.offsets,1) if b>=cut),None)
                    if step and step<=24:
                        prefix=tok.decode(encoding.ids[:step],skip_special_tokens=False)
                        spans=[x for x in repo_index(ref["metadata"]["repository"]).get(name,()) if x[0]!=path]
                        spans.extend((path,j,s) for j,s in definitions(left).get(name,()))
                        anchors={x["file"] for x in static.get(i,()) if x["name"]==name} if cross else set()
                        def trust(span):
                            src=span[0]
                            module=src.rsplit("/",1)[-1].removesuffix(".py")
                            return (src in anchors, src==path, bool(re.search(r"\b"+re.escape(module)+r"\b",left)),
                                    sum(a==b for a,b in zip(path.split("/")[:-1],src.split("/")[:-1])))
                        spans.sort(key=trust,reverse=True)
                        if spans and raw.startswith(prefix):
                            top=trust(spans[0])
                            best=[s for s in spans if trust(s)==top]
                            by_sig={s[2].strip():s for s in best}
                            if len(by_sig)<=3:
                                snippets=[]
                                for j,(signature,(file,pos,_)) in enumerate(by_sig.items()):
                                    snippets.append("# "+file+"\n"+signature)
                                separator="" if cross or raw.startswith(("\r","\n")) else "\n"
                                item.update(left=left[-14000:]+separator,prefix=prefix,step=step,
                                            declaration="\n\n".join(snippets),member=name,
                                            static_resolution=bool(top[0]),source_spans=[(s[0],s[1]) for s in by_sig.values()])
                                active+=1
                f.write(json.dumps(item)+"\n")
        if archive:
            archive.close()
        print(model,phase,tag,active,len(ids),flush=True)


def trial(model,phase,limit,fraction):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    p,s,m=[tok.convert_tokens_to_ids(k) for k in FIM.get(model,FIM["Qwen2.5-Coder-3B"])]
    folder=RUN/model
    engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=3000,
               disable_log_stats=True,max_num_seqs=48)
    from air_repo_layout_iteration import definitions as repo_defs
    for tag in ("cceval","repoapi"):
        data=references(tag)
        ids=read("larger_panel_ids.json")[tag].get(phase,list(data))[:limit]
        inputs={r["id"]:r for r in rows(folder/f"{phase}_{tag}.jsonl.gz")}
        dest=folder/f"{phase}_{tag}_{limit or 'all'}_predictions.jsonl"
        done={r["id"]:r for r in rows(dest)} if dest.is_file() else {}
        active=[i for i in ids if i not in done and "prefix" in inputs[i]]
        with dest.open("a",encoding="utf8") as f:
            for j in range(0,len(active),48):
                batch=active[j:j+48]
                prompts=[]
                params=[]
                for i in batch:
                    r=inputs[i]
                    base=[p]+enc(r["left"])[-1700:]+enc(r["prefix"])+[s,m]
                    for evidence in ([],enc(r["declaration"]+"\n\n")[:450]):
                        prompts.append(dict(prompt_token_ids=evidence+base))
                        params.append(SamplingParams(temperature=0,max_tokens=48-r["step"]))
                generated=engine.generate(prompts,params,use_tqdm=False)
                for k,i in enumerate(batch):
                    r=inputs[i]
                    row=dict(id=i)
                    for z,arm in enumerate(("restart","declaration")):
                        output=generated[k*2+z].outputs[0]
                        assert len(output.token_ids)+r["step"]<=48
                        row[arm]=r["prefix"]+output.text
                        row[arm+"_generated"]=len(output.token_ids)
                    done[i]=row
                    f.write(json.dumps(row)+"\n")
                f.flush()
        counts=defaultdict(int)
        known=repo_defs(data) if tag=="repoapi" else {}
        for i in ids:
            ref=data[i]
            r=inputs[i]
            outcomes={}
            for arm in ("original","restart","declaration"):
                pred=done.get(i,{}).get(arm,r["original"])
                if tag=="repoapi":
                    meta=ref["metadata"]
                    pred=variants(pred,ref["prompt"],meta["file"],known[meta["repository"]],"",None)["repo_call"]
                outcomes[arm]=score(ref["groundtruth"],pred)
                counts[arm]+=outcomes[arm]
            counts["wins"]+=outcomes["declaration"]>outcomes["original"]
            counts["losses"]+=outcomes["declaration"]<outcomes["original"]
        report=dict(n=len(ids),eligible=sum("prefix" in inputs[i] for i in ids),counts=counts)
        write_json(folder/f"{phase}_{tag}_{limit or 'all'}.json",report)
        print(model,phase,tag,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","trial"))
    p.add_argument("model")
    p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--limit",type=int)
    p.add_argument("--fraction",type=float,default=.40)
    a=p.parse_args()
    if a.action=="prepare": prepare(a.model,a.phase)
    else: trial(a.model,a.phase,a.limit,a.fraction)
