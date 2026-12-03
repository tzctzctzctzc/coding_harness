"""Screen on fixed development IDs and rerun the winners with the authors' generator."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from air_chunks import ROOT, dataset, CACHE
from air_score import score
from air_output_policy import DECL, variants, official
from air_witness import source
from tokenizers import Tokenizer

R=ROOT/"results"
TRIALS=R/"air_method_trials"
def load(path):
    return json.loads(path.read_text())
def write(name,value):
    path=TRIALS/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True));tmp.replace(path)
def wait(pid):
    while pid and Path(f"/proc/{pid}").exists():time.sleep(12)

def load_cache(shared,execution,paths):
    for path in paths:
        if not path.exists():continue
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):continue
                r=json.loads(line)
                if r.get("execution","eager")!=execution:continue
                shared["texts"][r["sha256"]]=r["text"]
                if r.get("generated_tokens") is not None:
                    shared["lengths"][r["sha256"]]=(r["engine_input_tokens"],r["generated_tokens"])

def summarize(split,selection,folder,first=None):
    import air_benchmark_score as official_metric
    official_metric.initialize()
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    panels=load(R/"larger_panel_ids.json")
    summary={};rows=[]
    defs={}
    for tag,arms in selection.items():
        data={r["metadata"]["task_id"]:r for r in dataset(tag)}
        ids=set(data) if split=="full" else set(panels[tag][split][:first])
        ids={i for i in ids if (CACHE/(data[i]["metadata"]["repository"]+".pkl.gz")).is_file()}
        group=defaultdict(lambda:[0,0,0])
        dedup=set()
        with (folder/f"{tag}_{split}.jsonl").open() as stream:
            for r in map(json.loads,stream):
                a=r["arm"];i=r["id"]
                if i not in ids or a not in arms:continue
                if (a,i) in dedup:raise ValueError(("duplicate completion",a,i))
                dedup.add((a,i));d=data[i];m=d["metadata"];repo=m["repository"]
                options={"raw":r["text"]}
                if tag=="repoapi":
                    if repo not in defs:
                        names=defaultdict(set)
                        for f in source(repo,tag):
                            for item in DECL.findall(f["text"]):names[item].add(f["path"])
                        defs[repo]=names
                    options["repo_call"]=variants(r["text"],d["prompt"],m["file"],defs[repo],"",tok)["repo_call"]
                for policy,completion in options.items():
                    paper=int(score(d["groundtruth"],completion));bench=int(official_metric.evaluate((tag,i,completion)))
                    key=a+"/"+policy;v=group[key];v[0]+=1;v[1]+=paper;v[2]+=bench
                    rows.append(dict(tag=tag,id=i,repo=repo,arm=a,policy=policy,paper=paper,benchmark=bench,text=completion))
        assert len(dedup)==len(arms)*len(ids),(tag,len(dedup),len(ids),arms)
        summary[tag]={a:dict(n=n,paper=p,benchmark=b,paper_pct=round(100*p/n,4),benchmark_pct=round(100*b/n,4)) for a,(n,p,b) in group.items()}
    return summary,rows

def best(summary,baselines):
    out={};configs={}
    for t,v in summary.items():
        # Rank by both predeclared EM measures, breaking ties by the AIRCoder measure.
        name=max(v,key=lambda a:(v[a]["paper"]+v[a]["benchmark"],v[a]["paper"],a==baselines[t],a))
        out[t]=list(dict.fromkeys([baselines[t].split("/")[0],name.split("/")[0]]))
        configs[t]=name
    return out,configs

def main(previous,formal_pid,phase,include_official=False):
    from air_study import run
    TRIALS.mkdir(exist_ok=True)
    controls={"cceval":"source_native/raw","repoapi":"boundary/repo_call"}
    screen=load(R/"air_two_benchmark_trials.json")
    if phase=="dev":
        wait(previous)
        os.environ["AIR_EXECUTION"]="eager"
        shared={"engine":None,"texts":{},"lengths":{}}
        load_cache(shared,"eager",[*sorted((R/"air_predictions").glob("*_dev.jsonl")),R/"air_cursor_iteration/repoapi_dev.jsonl"])
        if include_official:
            import air_official_eval as publisher
            if not publisher.pack_ready():raise ValueError("Both official input packs must be complete")
            # Initialize with the longer context needed by the two paper-protocol runs as well.
            from vllm import LLM
            shared["engine"]=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,enforce_eager=True,
                                  gpu_memory_utilization=float(os.environ["AIR_GPU_FRACTION"]),max_num_seqs=int(os.environ["AIR_MAX_SEQS"]))
            publisher.generate("pilot",shared);publisher.score("pilot")
        # All delimiter experiments were also run on the same first 128 RepoEval IDs.
        screen["repoapi"]+=["air_newline","air_native_newline","boundary_indent","boundary_native","boundary_indent_native"]
        folder=TRIALS/"dev_eager"
        run("dev",screen,128,folder,shared=shared)
        s,rows=summarize("dev",screen,folder,128)
        write("pilot_scores.json",s)
        print("pilot",s,flush=True)
        expanded,sc=best(s,controls)
        for tag in screen:
            # Retain a second new prompt to protect against small-pilot selection noise.
            ranked=sorted(s[tag],key=lambda k:(s[tag][k]["paper"]+s[tag][k]["benchmark"],s[tag][k]["paper"]),reverse=True)
            alternatives=[k.split("/")[0] for k in ranked if k.split("/")[0] not in expanded[tag]]
            if alternatives:expanded[tag].append(alternatives[0])
        run("dev",expanded,output_dir=folder,shared=shared)
        scores,rows=summarize("dev",expanded,folder)
        write("development_scores.json",scores)
        winning,sc=best(scores,controls)
        write("selection.json",dict(choices=sc,arms=winning,selection="sum of publisher and AIRCoder EM on fixed development IDs",controls=controls))
        print("development choices",sc,scores,flush=True)
        if include_official:
            for phase in ("dev","full"):
                publisher.generate(phase,shared);publisher.score(phase)
    else:
        wait(formal_pid)
        while not (TRIALS/"selection.json").exists():time.sleep(15)
        sel=load(TRIALS/"selection.json")
        os.environ["AIR_EXECUTION"]="upstream"
        folder=TRIALS/"full_upstream"
        arms={t:list(dict.fromkeys(["air",*m])) for t,m in sel["arms"].items()}
        if phase=="full":
            shared={"engine":None,"texts":{},"lengths":{}}
            load_cache(shared,"upstream",sorted((R/"air_predictions").glob("*.jsonl")))
            run("full",arms,output_dir=folder,shared=shared)
        scores,rows=summarize("full",arms,folder)
        dest=TRIALS/"full_labels.jsonl"
        tmp=dest.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("w") as f:
            for r in rows:f.write(json.dumps(r)+"\n")
        tmp.replace(dest)
        write("full_scores.json",scores)
        print("full observed",scores,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["dev","full","score-full"]);p.add_argument("--previous",type=int);p.add_argument("--formal-pid",type=int)
    p.add_argument("--with-official",action="store_true")
    a=p.parse_args();main(a.previous,a.formal_pid,a.stage,a.with_official)
