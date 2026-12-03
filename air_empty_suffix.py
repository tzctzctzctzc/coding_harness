"""Confirm whether the two Qwen checkpoints need an empty FIM suffix at a whole-statement cursor."""
import argparse
from collections import Counter
import json

from air_multimodel_table1 import assignment,references,rows,write_json
from air_output_policy import official,variants
from air_repo_layout_iteration import RUN as LAYOUT,QWEN_7B,definitions,priors,weights
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS,read


def study(model,fraction,engine=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    pre,suf,mid=(tok.convert_tokens_to_ids("<|fim_"+k+"|>") for k in ("prefix","suffix","middle"))
    folder=RESULTS/"air_empty_suffix"/model
    folder.mkdir(parents=True,exist_ok=True)
    refs=references("repoapi")
    data={i:p for i,k,p in prompts(model) if k=="selected"}
    old=priors(model)
    known=definitions(refs)
    raw_official=official()
    file=folder/"predictions.jsonl"
    saved={r["id"]:r for r in rows(LAYOUT/model/"predictions.jsonl") if r["arm"]=="plain"}
    if file.exists(): saved.update({r["id"]:r for r in rows(file)})
    panels=read("larger_panel_ids.json")["repoapi"]
    def stage(phase,ids):
        nonlocal engine
        new=[]
        for i in ids:
            p=data[i]
            assert old[i]["sha256"]==p["sha256"]
            full=p["prompt"]["prompt_token_ids"]
            assert full[-2:]==[suf,mid]
            pos=len(full)-1-full[::-1].index(pre)
            tokens=full[:pos]+full[pos+1:-2]
            entry=assignment(dict(prompt_token_ids=tokens),len(tokens))
            if i in saved:
                assert saved[i]["sha256"]==entry["sha256"]
            else: new.append((i,entry))
        if new and engine is None:
            engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=10000,
                       max_num_seqs=64,enable_prefix_caching=True,disable_log_stats=True)
        with file.open("a",encoding="utf8") as f:
            for start in range(0,len(new),96):
                batch=new[start:start+96]
                outs=engine.generate([e["prompt"] for _,e in batch],SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
                for (i,e),out in zip(batch,outs):
                    gen=out.outputs[0]
                    assert out.prompt_token_ids==e["prompt"]["prompt_token_ids"] and len(gen.token_ids)<=48
                    row=dict(id=i,sha256=e["sha256"],paired_sha256=old[i]["sha256"],text=gen.text,
                             output_tokens=len(gen.token_ids),input_tokens=e["input_tokens"],arm="plain")
                    f.write(json.dumps(row)+"\n");saved[i]=row
                f.flush()
        counters=Counter(n=len(ids))
        for i in ids:
            ref=refs[i];meta=ref["metadata"]
            labels=[]
            for arm,r in (("fim",old[i]),("plain",saved[i])):
                text=variants(r["text"],ref["prompt"],meta["file"],known[meta["repository"]],"",None)["repo_call"]
                encoded=tok.encode(text,add_special_tokens=False)
                if len(encoded)>48: text=tok.decode(encoded[:48],skip_special_tokens=False)
                label=score(ref["groundtruth"],text)
                labels.append(label);counters[arm]+=label
                counters[arm+"_original_em"]+=int(raw_official(ref["groundtruth"],[text],1))
            counters["wins"]+=labels[1]>labels[0];counters["losses"]+=labels[1]<labels[0]
        write_json(folder/(phase+".json"),counters)
        print(model,"suffix control",phase,counters,flush=True)
        return counters["wins"]-counters["losses"]
    development=stage("development",panels["dev"])
    confirmed=stage("confirmation",panels["confirm"])
    if development>=3 and confirmed>=2:
        stage("full",list(refs))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=(QWEN_7B,"Qwen2.5-Coder-3B"))
    p.add_argument("--fraction",type=float,default=.88)
    a=p.parse_args();study(a.model,a.fraction)
