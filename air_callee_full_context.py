"""Test declaration retrieval after a decoded callee without shortening the visible local file."""
import argparse
from collections import Counter
import json

from air_cross_member_prior import frozen
from air_multimodel_table1 import FIM,references,rows,write_json
from air_output_policy import variants
from air_repo_call_witness import predictions
from air_repo_layout_iteration import QWEN_7B,definitions,weights
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read


def insertion(original, prompt, file, tok, pre):
    if isinstance(prompt,dict):
        if pre in original:
            return len(original)-1-original[::-1].index(pre)
        return 0
    marker="\n'''\n# "+file+"\n"
    pos=prompt.rfind(marker)
    if pos<0:
        return 0
    offsets=tok(prompt,return_offsets_mapping=True)["offset_mapping"]
    return next((j for j,(a,b) in enumerate(offsets) if b>pos and b>a),0)


def study(model,phase,limit,fraction,engine=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    enc=lambda x:tok.encode(x,add_special_tokens=False)
    dec=lambda ids:tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    pre=tok.convert_tokens_to_ids(FIM.get(model,FIM["Qwen2.5-Coder-3B"])[0])
    folder=RESULTS/"air_callee_full_context"/model
    folder.mkdir(parents=True,exist_ok=True)
    if engine is None:
        engine=LLM(str(weights(model)),dtype="bfloat16",max_model_len=10000,
                   gpu_memory_utilization=fraction,max_num_seqs=64,disable_log_stats=True,enable_prefix_caching=True)
    for tag in ("repoapi","cceval"):
        refs=references(tag)
        cross=tag=="cceval"
        ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))[:limit]
        evidence={r["id"]:r for r in rows(RESULTS/"air_callee_evidence"/model/f"{phase}_{tag}.jsonl.gz")}
        if cross:
            inputs,old=frozen(model)
            defs={}
        else:
            inputs={i:r for i,a,r in prompts(model) if a=="selected"}
            old=predictions(model,"long_local_native" if model==QWEN_7B else "harness" if model=="Qwen2.5-Coder-3B" else "air")
            defs=definitions(refs)
        path=folder/f"{phase}_{tag}.jsonl"
        done={r["id"]:r for r in rows(path)} if path.exists() else {}
        eligible=[i for i in ids if i in inputs and i in evidence and "declaration" in evidence[i] and i not in done]
        with path.open("a",encoding="utf8") as file:
            for j in range(0,len(eligible),32):
                cases=[]
                for i in eligible[j:j+32]:
                    r=evidence[i]
                    prompt=inputs[i]["prompt"]
                    assert inputs[i]["sha256"]==old[i]["sha256"] and r["original"]==old[i]["text"]
                    a=tok(prompt)["input_ids"] if isinstance(prompt,str) else prompt["prompt_token_ids"]
                    assert len(a)==inputs[i]["input_tokens"]
                    pos=insertion(a,prompt,refs[i]["metadata"]["file"],tok,pre)
                    hint=enc("\n"+r["declaration"]+"\n")[:256]
                    if pos<len(hint)+10:
                        continue
                    # Keep the full local prefix, cursor, and total context length identical.
                    changed=a[:pos-len(hint)]+hint+a[pos:]
                    assert len(a)==len(changed)<=8000
                    cases.append((i,a,changed))
                if not cases:
                    continue
                # Recreate actual generated token IDs. Re-encoding a decoded draft can merge BPE pieces.
                warm=engine.generate([dict(prompt_token_ids=a) for _,a,_ in cases],[
                    SamplingParams(temperature=0,max_tokens=evidence[i]["step"]) for i,_,_ in cases],use_tqdm=False)
                jobs=[]
                accepted=[]
                for (i,a,changed),reply in zip(cases,warm):
                    out=reply.outputs[0]
                    prefix=list(out.token_ids)
                    if out.text!=evidence[i]["prefix"] or len(prefix)!=evidence[i]["step"]:
                        continue
                    pair=[]
                    for full in (a,changed):
                        # Count the model-generated draft within the 48-token budget.
                        pair.append(dict(prompt_token_ids=full+prefix))
                    jobs.extend(pair)
                    accepted.append((i,prefix))
                if not accepted:
                    continue
                ys=engine.generate(jobs,[SamplingParams(temperature=0,max_tokens=48-len(p))
                                        for _,p in accepted for arm in range(2)],use_tqdm=False)
                for k,(i,prefix) in enumerate(accepted):
                    row=dict(id=i,first_pass=len(prefix),sha256=inputs[i]["sha256"])
                    for n,arm in enumerate(("restart","declaration")):
                        result=ys[2*k+n].outputs[0]
                        full=prefix+list(result.token_ids)
                        assert len(full)<=48
                        row[arm]=dec(full)
                        row[arm+"_tokens"]=len(full)
                    done[i]=row;file.write(json.dumps(row)+"\n")
                file.flush()
        stats=Counter(n=len(ids),active=sum(i in done for i in ids))
        for i in ids:
            r=refs[i];m=r["metadata"];outcomes={}
            for arm in ("original","restart","declaration"):
                pred=done.get(i,{}).get(arm,old[i]["text"])
                if not cross: pred=variants(pred,r["prompt"],m["file"],defs[m["repository"]],"",None)["repo_call"]
                outcomes[arm]=score(r["groundtruth"],pred)
                stats[arm]+=outcomes[arm]
            stats["wins"]+=outcomes["declaration"]>outcomes["original"]
            stats["losses"]+=outcomes["declaration"]<outcomes["original"]
        write_json(folder/f"{phase}_{tag}_{limit or 'all'}.json",stats)
        print(model,tag,"full-context declaration",stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model");p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--limit",type=int);p.add_argument("--fraction",type=float,default=.86)
    a=p.parse_args();study(a.model,a.phase,a.limit,a.fraction)
