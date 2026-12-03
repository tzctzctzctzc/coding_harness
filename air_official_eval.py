"""Run the two publishers' greedy protocols and score matched per-item outputs."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from air_chunks import ROOT
from air_compare import cluster_interval
from air_output_policy import DECL, variants
from air_witness import source

R=ROOT/"results";OUT=R/"air_official_protocol"
ARMS={"cceval":["rg1","cursor_source"],"repoapi":["infile","rg1","cursor_rg1","cursor_calls","cursor_local"]}
def get_rows(tag):
    for p in sorted(OUT.glob(tag+"_*.jsonl.gz")):
        extra={}
        if tag=="repoapi":
            supplement=OUT/"previous_context"/p.name
            with gzip.open(supplement,"rt") as f:extra={r["id"]:r["ids"] for r in map(json.loads,f)}
        with gzip.open(p,"rt") as f:
            for r in map(json.loads,f):
                if tag=="repoapi":r["arms"]["cursor_local"]=extra.pop(r["id"])
                yield r
        assert not extra
def pack_ready():
    return sum(1 for _ in get_rows("cceval"))==2665 and sum(1 for _ in get_rows("repoapi"))==1600

def generate(phase,shared=None):
    from vllm import LLM,SamplingParams
    panel=json.loads((R/"larger_panel_ids.json").read_text())
    if shared is None:shared={"engine":None}
    for tag,arms in ARMS.items():
        if phase=="pilot":keep=set(panel[tag]["dev"][:128])
        elif phase=="dev":keep=set(panel[tag]["dev"])
        else:keep=None
        if phase=="full":
            frozen=json.loads((OUT/"selection.json").read_text())[tag].split("/")[0]
            arms=list(dict.fromkeys(["rg1",frozen]))
        path=OUT/(tag+"_predictions.jsonl");done=set()
        if path.exists():
            with path.open() as f:
                for z in map(json.loads,f):done.add((z["id"],z["arm"]))
        tasks=defaultdict(list);expected=set()
        for r in get_rows(tag):
            if keep is not None and r["id"] not in keep:continue
            for arm in arms:
                pair=(r["id"],arm);expected.add(pair)
                if pair in done:continue
                ids=tuple(r["arms"][arm])
                tasks[ids].append((r["id"],r["repo"],arm,r["out"],r["visible"]))
        goal_n=2665 if tag=="cceval" else 1600
        assert len(expected)==(goal_n if keep is None else len(keep))*len(arms)
        batch=list(tasks)
        if batch and shared["engine"] is None:
            shared["engine"]=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,
                  enforce_eager=True,gpu_memory_utilization=float(os.environ.get("AIR_GPU_FRACTION",".39")),max_num_seqs=20)
        with path.open("a") as f:
            for start in range(0,len(batch),128):
                chunk=batch[start:start+128];mx=tasks[chunk[0]][0][3]
                outputs=shared["engine"].generate([{"prompt_token_ids":list(q)} for q in chunk],SamplingParams(temperature=0,max_tokens=mx),use_tqdm=False)
                for ids,result in zip(chunk,outputs):
                    assert tuple(result.prompt_token_ids)==ids
                    pred=result.outputs[0]
                    assert len(ids)+mx<=2048 and len(pred.token_ids)<=mx
                    key=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
                    for i,repo,a,k,v in tasks[ids]:
                        assert mx==k
                        f.write(json.dumps(dict(id=i,repo=repo,arm=a,text=pred.text,sha256=key,visible=v,input_tokens=len(ids),generated_tokens=len(pred.token_ids),max_output=k))+"\n");done.add((i,a))
                f.flush();print(phase,tag,len(done&expected),len(expected),flush=True)
        assert expected<=done
    return shared

def score(phase,only_tag=None):
    from tokenizers import Tokenizer
    import air_benchmark_score as b
    b.initialize()
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    panel=json.loads((R/"larger_panel_ids.json").read_text())
    cursors={}
    for size in ("1k","2k"):
        with (OUT/"repocoder"/f"official_cursors_{size}.jsonl").open() as f:
            cursors[size]={x["id"]:x for x in map(json.loads,f)}
    report={};choices={};defs={}
    result_prefix=phase+("_"+only_tag if only_tag else "")
    labels_path=OUT/(result_prefix+"_labels.jsonl")
    labels_tmp=labels_path.with_suffix(f".{os.getpid()}.tmp")
    with labels_tmp.open("w") as audit:
        for tag in ([only_tag] if only_tag else ARMS):
            seen={};a_by_id=defaultdict(dict)
            for line in (OUT/(tag+"_predictions.jsonl")).read_text().splitlines():
                x=json.loads(line);i=x["id"];a=x["arm"];repo=x["repo"]
                if phase=="pilot" and i not in panel[tag]["dev"][:128]:continue
                if phase=="dev" and i not in panel[tag]["dev"]:continue
                v={"raw":x["text"]}
                if tag=="repoapi":
                    r=cursors["2k" if a=="infile" else "1k"][i];file="/".join(r["file"][1:])
                    if repo not in defs:
                        names=defaultdict(set)
                        for s in source(repo,"repoapi"):
                            for n in DECL.findall(s["text"]):names[n].add(s["path"])
                        defs[repo]=names
                    v["repo_call"]=variants(x["text"],r["left"],file,defs[repo],"",tok)["repo_call"]
                for policy,text in v.items():
                    key=a+"/"+policy
                    if key in a_by_id[i]:raise ValueError(("duplicate",tag,i,key))
                    em=int(b.evaluate((tag,i,text)))
                    a_by_id[i][key]=em;seen[i]=repo
                    audit.write(json.dumps(dict(tag=tag,id=i,arm=key,em=em,repo=repo,text=text))+"\n")
            expected={"pilot":128,"dev":len(panel[tag]["dev"]),"full":2665 if tag=="cceval" else 1600}[phase]
            assert len(a_by_id)==expected,(phase,tag,len(a_by_id),expected)
            groups={}
            keys=set.intersection(*(set(v) for v in a_by_id.values()))
            for key in sorted(keys):
                vals=defaultdict(lambda:[0,0]);wins=losses=correct=0
                for i,v in a_by_id.items():
                    delta=v[key]-v["rg1/raw"];correct+=v[key];wins+=delta>0;losses+=delta<0
                    vals[seen[i]][0]+=1;vals[seen[i]][1]+=delta
                n=len(a_by_id)
                groups[key]=dict(n=n,correct=correct,em=round(100*correct/n,4),wins=wins,losses=losses,
                        delta_vs_rg1=round(100*(wins-losses)/n,4),repo_interval=cluster_interval(list(vals.values())))
            options=[k for k in groups if k.startswith("cursor")]
            choices[tag]=max(options,key=lambda k:(groups[k]["correct"],k))
            report[tag]=groups
    labels_tmp.replace(labels_path)
    (OUT/(result_prefix+"_scores.json")).write_text(json.dumps(report,indent=2))
    if phase=="dev" and only_tag is None:(OUT/"selection.json").write_text(json.dumps(choices,indent=2))
    print("official",phase,report,flush=True)

def main(pid):
    while (pid and Path(f"/proc/{pid}").exists()) or not pack_ready():time.sleep(12)
    shared=None
    for phase in ("pilot","dev","full"):
        shared=generate(phase,shared);score(phase)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--after",type=int);main(p.parse_args().after)
