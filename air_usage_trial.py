"""Paired greedy decoding with and without the visible-code continuation prior."""
import argparse
from functools import lru_cache

from air_chunks import ROOT
from air_cross_member_prior import frozen
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_repo_layout_iteration import BACKBONES, definitions, weights
from air_same_cap import prompts
from air_score import score
from air_table1 import RESULTS, read


@lru_cache(maxsize=64)
def source_lines(repo,file):
    base = (ROOT/"air_source/air-repositories"/repo).resolve()
    path = (base/file).resolve()
    if base not in path.parents or not path.is_file():
        return []
    return path.read_text(encoding="utf8",errors="replace").splitlines()


def evidence(tokenizer, ref, choices, tag):
    local = ref["prompt"] + ("\n" if tag=="repoapi" else "")
    m=ref["metadata"]
    visible=local.splitlines()
    fragments=[]
    used=set()
    for item in choices[:12]:
        file, pos=item["file"],item["line"]
        lines=visible if file==m["file"] else source_lines(m["repository"],file)
        if not 0<=pos<len(lines):
            continue
        text="\n".join(lines[max(0,pos-8):pos+14])
        if text not in used:
            used.add(text)
            fragments.append(tokenizer.encode(text,add_special_tokens=False)[-500:])
    prefix=tokenizer.encode(local,add_special_tokens=False)[-3500:]
    return dict(fragments=[prefix,*fragments],cursor=prefix[-16:])


def run(model, fraction, phase, limit):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    folder=RESULTS/"air_usage_trial"/model
    folder.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    engine=LLM(str(weights(model)),dtype="bfloat16",gpu_memory_utilization=fraction,max_model_len=10000,
               max_num_seqs=48,disable_log_stats=True,logits_processors=["air_usage_prior:UsagePrior"])
    panel=read("larger_panel_ids.json")
    results={}
    for tag, cap, filename in (("repoapi",96,"air_adapt_calls_full.jsonl"),
                                ("cceval",48,"air_member_calls_full.jsonl")):
        refs=references(tag)
        ids=list(panel[tag][phase]) if phase!="full" else list(refs)
        if limit:
            ids=ids[:limit]
        if tag=="repoapi":
            inputs={i:p for i,arm,p in prompts(model) if arm=="selected"}
            known=definitions(refs)
        else:
            inputs, frozen_outputs = frozen(model)
        choices={r["id"]:r["choices"] for r in rows(RESULTS/filename)}
        predictions=[]
        active=[i for i in ids if i in inputs]
        for start in range(0,len(active),64):
            batch=active[start:start+64]
            params=[]
            requests=[]
            for i in batch:
                context=evidence(tokenizer,refs[i],choices.get(i,[]),tag)
                for extras in ({},{"usage":context}):
                    params.append(SamplingParams(temperature=0,max_tokens=cap,extra_args=extras))
                    requests.append(inputs[i]["prompt"])
            outputs=engine.generate(requests,params,use_tqdm=False)
            for j,i in enumerate(batch):
                ref=refs[i]
                m=ref["metadata"]
                item=dict(id=i,repo=m["repository"],prompt_sha256=inputs[i]["sha256"])
                for k,arm in enumerate(("control","prior")):
                    sample=outputs[2*j+k]
                    assert len(sample.prompt_token_ids)==inputs[i]["input_tokens"]
                    text=sample.outputs[0].text
                    candidate=text
                    if tag=="repoapi":
                        candidate=variants(text,ref["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
                    item[arm]=dict(text=text,em=score(ref["groundtruth"],candidate),
                                   emitted=len(sample.outputs[0].token_ids))
                predictions.append(item)
        if tag=="cceval":
            for i in set(ids)-set(active):
                ref=refs[i]
                fallback=frozen_outputs[i]
                item=dict(text=fallback["text"],em=score(ref["groundtruth"],fallback["text"]),
                          emitted=fallback.get("output_tokens",fallback.get("generated_tokens")))
                assert isinstance(item["emitted"],int)
                predictions.append(dict(id=i,repo=ref["metadata"]["repository"],control=item,prior=item))
        assert len(predictions)==len(ids)
        wins=sum(r["prior"]["em"]>r["control"]["em"] for r in predictions)
        losses=sum(r["prior"]["em"]<r["control"]["em"] for r in predictions)
        key=f"{phase}_{limit or 'all'}_{tag}"
        results[tag]=dict(n=len(predictions),requested=len(ids),wins=wins,losses=losses,
                          correct={arm:sum(r[arm]["em"] for r in predictions) for arm in ("control","prior")})
        write_json(folder/(key+".json"),dict(summary=results[tag],predictions=predictions))
        print(model,key,results[tag],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=BACKBONES)
    p.add_argument("phase",choices=["dev","confirm","full"])
    p.add_argument("--fraction",type=float,default=.43)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    run(args.model,args.fraction,args.phase,args.limit)
