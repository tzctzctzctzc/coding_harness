"""Compare source completion at the soft limit against the continuation of the same decoded text."""
import argparse
from collections import Counter,defaultdict
from zipfile import ZipFile

from air_call_suffix import Request,inspect_file,lex
from air_chunks import STAGE
from air_early_source import model_tokenizer
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants,official
from air_repo_open_call_budget import open_call
from air_score import score
from air_table1 import RESULTS,read
from air_verify_multimodel_table1 import load_definitions


def run(phase,threshold):
    data=references("repoapi")
    ids=read("larger_panel_ids.json")["repoapi"].get(phase,list(data))
    known=load_definitions()
    soft=48
    tasks={}
    local=defaultdict(lambda:defaultdict(list))
    groups=defaultdict(lambda:defaultdict(list))
    rows_by_model={}
    hard_source=read("air_call_suffix_full.json")
    models=list(hard_source)
    for model in models:
        tok=model_tokenizer(model)
        stream={r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
        rows_by_model[model]=stream
        for i in ids:
            ref=data[i]
            meta=ref["metadata"]
            row=stream[i]
            if row["emitted_tokens"]<=soft: continue
            raw=row["text"]
            encoded=tok.encode(raw,add_special_tokens=False).ids
            # Lossless text round-trip is necessary; live token-ID verification is separate.
            if len(encoded)<soft or abs(len(encoded)-row["emitted_tokens"])>1: continue
            prefix=tok.decode(encoded[:soft],skip_special_tokens=False)
            if not raw.startswith(prefix): continue
            draft=variants(prefix,ref["prompt"],meta["file"],known[meta["repository"]],"",None)["repo_call"]
            words=[m[0] for m in lex(draft)]
            if len(words)<8 or not open_call(draft): continue
            q=Request(meta["file"],draft,words,0,Counter(),{})
            key=tuple(words[-4:-1])
            groups[meta["repository"]][key].append(q)
            local[i][key].append(q)
            tasks[model,i]=q
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for member in z.namelist():
            if member.endswith(".py") and not member.endswith("/config_batch_dict.py"):
                repo,path=member.split("/",1)
                if repo in groups: inspect_file(z.read(member).decode("utf8",errors="replace"),path,groups[repo])
        for i,qs in local.items():
            inspect_file(data[i]["prompt"],data[i]["metadata"]["file"],qs,True)
    strict=official()
    results={}
    for model in models:
        edits={r["id"]:r["prediction"] for r in hard_source[model]["online"]["edits"]}
        options={}
        for limit in ([7,12,20] if threshold is None else [threshold]):
            count=Counter(n=len(ids))
            changed={}
            for i in ids:
                row=rows_by_model[model][i]
                ref=data[i]
                meta=ref["metadata"]
                old=edits.get(i,variants(row["text"],ref["prompt"],meta["file"],known[meta["repository"]],"",None)["repo_call"])
                q=tasks.get((model,i))
                final=old
                if q and q.best>=limit and len(q.endings)==1:
                    final=next(iter(q.endings))
                    count.update(source_ended=1,avoided_positions=row["emitted_tokens"]-soft)
                    changed[i]=dict(prediction=final,matched=q.best,evidence=q.evidence[final])
                a=score(ref["groundtruth"],old)
                b=score(ref["groundtruth"],final)
                count.update(prior=a,correct=b,wins=int(b>a),losses=int(b<a),strict=strict(ref["groundtruth"],[final],1))
            options[limit]=dict(summary=count,edits=changed)
            print(model,limit,count["wins"],count["losses"],count["source_ended"],count["avoided_positions"],flush=True)
        results[model]=options
    write_json(RESULTS/f"air_source_at_boundary_{phase}.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--threshold",type=int)
    a=p.parse_args()
    if a.phase!="dev" and a.threshold is None: p.error("use the frozen minimum agreement")
    run(a.phase,a.threshold)
