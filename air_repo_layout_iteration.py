"""Test left-to-right RepoEval layouts against the immutable four-model table."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from air_multimodel_table1 import FIM, MODEL_ROOT, OUTPUT, assignment, references, rows, write_json
from air_selected_harness import cursor_kind
from air_table1 import RESULTS, ROOT, UPSTREAM, read, scorer

RUN = RESULTS / "air_repo_layout_iteration"
QWEN_7B = "Qwen2.5-Coder-7B"
BACKBONES = (*FIM, QWEN_7B)
LAYOUTS = ("plain","short_plain")
SHORT_PREFIX = 2200
# Six examples in development and three on separate repositories are both >1 pp.
MIN_WINS = {"development":6,"confirmation":3}


def weights(model):
    return ROOT/"assets"/model if model==QWEN_7B else MODEL_ROOT/model


def priors(model):
    if model==QWEN_7B:
        path = RESULTS/"air_method_trials/full_upstream/repoapi_full.jsonl"
        return {r["id"]:r for r in rows(path) if r["arm"]=="long_local_native"}
    return {r["id"]:r for r in rows(OUTPUT/model/"predictions.jsonl")
            if r["tag"]=="repoapi" and r["arm"]=="harness"}


def packed(model):
    if model==QWEN_7B:
        path=RESULTS/"air_method_trials/full_replay.jsonl.gz"
        for row in rows(path):
            for tag,tid,arm,repo,_ in row["assignments"]:
                if tag=="repoapi" and arm=="long_local_native":
                    assert not row["regex"]
                    yield tid,repo,row
        return
    for row in rows(OUTPUT/model/"repoapi_inputs.jsonl.gz"):
        yield row["id"],row["repo"],row["prompts"]["harness"]


def prepare(model):
    from tokenizers import Tokenizer

    folder=RUN/model
    folder.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(weights(model)/"tokenizer.json"))
    markers=FIM["Qwen2.5-Coder-3B" if model==QWEN_7B else model]
    prefix,suffix,middle=(tok.token_to_id(v) for v in markers)
    assert all(v is not None for v in (prefix,suffix,middle))
    baseline=priors(model)
    data=references("repoapi")
    assert len(baseline)==len(data)==1600
    target=folder/"inputs.jsonl.gz"
    temp=target.with_suffix(".tmp")
    seen=set()
    with gzip.open(temp,"wt",encoding="utf8",compresslevel=2) as out:
        for tid,repo,ref in packed(model):
            assert tid not in seen and cursor_kind(data[tid]["prompt"])=="next_statement"
            seen.add(tid)
            ids=ref["prompt"]["prompt_token_ids"]
            assert ids[-2:]==[suffix,middle] and len(ids)==ref["input_tokens"]
            assert baseline[tid]["sha256"]==ref["sha256"] and baseline[tid]["repo"]==repo
            cut=len(ids)-1-ids[::-1].index(prefix)
            context,cursor=ids[:cut],ids[cut+1:-2]
            assert cursor and tok.decode(cursor,skip_special_tokens=False).endswith("\n")
            prompts={}
            for arm,local in zip(LAYOUTS,(cursor,cursor[-SHORT_PREFIX:])):
                tokens=context+local
                assert len(tokens)<len(ids)<=8000
                prompts[arm]=assignment({"prompt_token_ids":tokens},len(tokens))
            out.write(json.dumps({"id":tid,"repo":repo,"v1_sha256":ref["sha256"],"prompts":prompts},
                                 separators=(",",":"))+"\n")
    assert seen==set(data)
    temp.replace(target)
    print(model,"prepared",len(seen),"paired layout choices",flush=True)


def definitions(refs):
    from air_output_policy import DECL
    from air_witness import source

    result={}
    for repo in sorted({r["metadata"]["repository"] for r in refs.values()}):
        names=defaultdict(set)
        for item in source(repo,"repoapi"):
            for name in DECL.findall(item["text"]):
                names[name].add(item["path"])
        result[repo]=names
    return result


def scores(text,ref,known,metric):
    from air_output_policy import variants

    m=ref["metadata"]
    calls=variants(text,ref["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
    goal=ref["groundtruth"]
    return (metric["compute_EM"](goal,calls),metric["compute_ES"](goal,calls),
            *metric["compute_identifier_match"](calls,goal))


def stage_scores(model,phase,ids,arms,out,inputs,baseline,additional_controls=None):
    from air_compare import cluster_interval

    tag="repoapi"
    benchmarks=read("air_table1_v1.json")["table"][model][tag]
    frozen=benchmarks["metrics"][benchmarks["method"]]
    data=references(tag)
    known=definitions(data)
    metric=scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    before={tid:scores(baseline[tid]["text"],data[tid],known,metric) for tid in ids}
    other={name:sum(scores(rows[tid]["text"],data[tid],known,metric)[0] for tid in ids)
           for name,rows in (additional_controls or {}).items()}
    if phase=="full":
        for key,values in zip(UPSTREAM,zip(*before.values())):
            assert abs(100*mean(values)-frozen[key])<1e-4
    result={}
    for arm in arms:
        after={}
        clusters=defaultdict(lambda:[0,0])
        for i in ids:
            r=out[i,arm]
            assert r["sha256"]==inputs[i]["prompts"][arm]["sha256"]
            assert r["output_tokens"]<=48 and r["input_tokens"]==inputs[i]["prompts"][arm]["input_tokens"]
            after[i]=scores(r["text"],data[i],known,metric)
            entry=clusters[r["repo"]]
            entry[0]+=1
            entry[1]+=after[i][0]-before[i][0]
        pairs=[(before[i][0],after[i][0]) for i in ids]
        total=sum(b for a,b in pairs)
        control=sum(a for a,b in pairs)
        result[arm]=dict(n=len(ids),correct=total,v1_correct=control,net=total-control,
                         gain_pp=100*(total-control)/len(ids),wins=sum(b>a for a,b in pairs),losses=sum(a>b for a,b in pairs),
                         mean_input_tokens=mean(out[i,arm]["input_tokens"] for i in ids),
                         metrics={k:100*mean(values) for k,values in zip(UPSTREAM,zip(*after.values()))},
                         repo_ci95=cluster_interval(list(clusters.values())))
        if other:
            result[arm]["additional_controls_correct"]=other
            result[arm]["net_vs_strongest"]=total-max(control,*other.values())
        if phase=="full":
            result[arm]["gain_to_published"]={k:v-benchmarks["published"][k] for k,v in result[arm]["metrics"].items()}
    print(model,phase,{a:(x["correct"],x["v1_correct"],x["n"],round(x["gain_pp"],2))
                       for a,x in result.items()},flush=True)
    return result


def run(model,fraction,additional_controls=None):
    from vllm import LLM,SamplingParams

    folder=RUN/model
    path=folder/"predictions.jsonl"
    inputs={r["id"]:r for r in rows(folder/"inputs.jsonl.gz")}
    assert len(inputs)==1600
    old=priors(model)
    expected=read("larger_panel_ids.json")["repoapi"]
    dev=expected["dev"];confirm=expected["confirm"]
    assert not {inputs[i]["repo"] for i in dev}&{inputs[i]["repo"] for i in confirm}
    records={}
    if path.is_file():
        for r in rows(path):
            key=r["id"],r["arm"]
            assert key not in records and r["sha256"]==inputs[key[0]]["prompts"][key[1]]["sha256"]
            records[key]=r
    have={r["sha256"]:r for r in records.values()}
    inference=None
    params=SamplingParams(temperature=0,max_tokens=48)

    def execute(phase,ids,arms):
        nonlocal inference
        pending=defaultdict(list)
        with path.open("a",encoding="utf8") as f:
            for tid in ids:
                case=inputs[tid]
                for arm in arms:
                    if (tid,arm) in records:
                        continue
                    p=case["prompts"][arm]
                    if p["sha256"] not in have:
                        pending[p["sha256"]].append((tid,arm,p,case["repo"]))
                    else:
                        row={**have[p["sha256"]],"id":tid,"arm":arm,"repo":case["repo"]}
                        records[tid,arm]=row
                        f.write(json.dumps(row)+"\n")
            if pending and inference is None:
                inference=LLM(str(weights(model)),dtype="bfloat16",max_model_len=10000,
                              gpu_memory_utilization=fraction,max_num_seqs=64,disable_log_stats=True)
            order=list(pending)
            for pos in range(0,len(order),256):
                hashes=order[pos:pos+256]
                prompts=[pending[key][0][2]["prompt"] for key in hashes]
                results=inference.generate(prompts,params,use_tqdm=False)
                for h,result in zip(hashes,results):
                    pred=result.outputs[0]
                    assert len(pred.token_ids)<=48
                    for tid,arm,p,repo in pending[h]:
                        assert result.prompt_token_ids==p["prompt"]["prompt_token_ids"]
                        r=dict(id=tid,repo=repo,arm=arm,sha256=h,text=pred.text,
                               input_tokens=len(result.prompt_token_ids),output_tokens=len(pred.token_ids))
                        records[tid,arm]=r
                        have[h]=r
                        f.write(json.dumps(r)+"\n")
                f.flush()
                print(model,phase,pos+len(hashes),len(order),"new prompts",flush=True)
        stage=stage_scores(model,phase,ids,arms,records,inputs,old,additional_controls)
        write_json(folder/(phase+".json"),stage)
        return stage

    def gain(record):
        return record.get("net_vs_strongest",record["net"])

    development=execute("development",dev,LAYOUTS)
    winner=max(LAYOUTS,key=lambda a:gain(development[a]))
    decision={"model":model,"layout":winner,"development_min_net":MIN_WINS["development"],
              "confirmation_min_net":MIN_WINS["confirmation"],"status":"development"}
    if gain(development[winner])>=MIN_WINS["development"]:
        check=execute("confirmation",confirm,[winner])
        decision["status"]="confirmation"
        if gain(check[winner])>=MIN_WINS["confirmation"]:
            score=execute("full",list(inputs),[winner])
            decision["status"]="accepted" if gain(score[winner])>0 else "full"
            decision["full"]=score[winner]
    write_json(folder/"decision.json",decision)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","run"))
    cli.add_argument("model",choices=BACKBONES)
    cli.add_argument("--fraction",type=float,default=.38)
    a=cli.parse_args()
    if a.phase=="prepare":prepare(a.model)
    else:run(a.model,a.fraction)
