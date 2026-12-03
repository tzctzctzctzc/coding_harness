"""Project the open AIRCoder-R retrieval method onto the publishers' short-context budgets."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace
from air_chunks import ROOT,STAGE,dataset
from air_compare import cluster_interval

R=ROOT/"results";O=R/"air_official_protocol";D=O/"air_rival"
def read(path):
    with path.open() as f:return [json.loads(l) for l in f if l.endswith("\n")]
def short_inputs():return read(O/"repocoder/official_cursors_1k.jsonl")
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def dependencies():
    import llm_dep_ext as dep
    dep.const.MODEL_DICT["Qwen3-8B"]="/dev/shm/air-models/Qwen3-8B"
    original=dep.VClient();dep.VClient=lambda:original
    dep.utils.tqdm=lambda x:x
    seen={}
    for p in ("air_df_dev","air_df_confirm","air_df_repoapi"):
        for r in read(R/(p+".jsonl")):seen[r["id"]]=r["pred_df"]
    raw={r["metadata"]["task_id"]:r["prompt"] for r in dataset("repoapi")}
    def prompt_hash(left):
        batch=[dict(metadata={},prompt=left)];captures=[]
        def capture(**x):
            captures.append(x["prompt"]);return SimpleNamespace(choices=[SimpleNamespace(text="")])
        original.client=SimpleNamespace(completions=SimpleNamespace(create=capture))
        dep.utils.load_data=lambda _:batch;dep.utils.save_jsonl=lambda *args:None
        dep.run("capture.jsonl","python")
        assert len(captures)==1
        return digest(captures[0])
    outfile=D/"df.jsonl"
    cached={r["id"] for r in read(outfile)} if outfile.exists() else set()
    counts=[0,0]
    with (D/"blind.tmp").open("w") as f,(D/"query_hashes.tmp").open("w") as hashes,outfile.open("a") as out:
        for r in short_inputs():
            i=r["id"];left=r["left"];stored=prompt_hash(raw[i]);new=stored if left==raw[i] else prompt_hash(left)
            exact=new==stored
            hashes.write(json.dumps(dict(id=i,short=new,original=stored,exact=exact))+"\n")
            if exact and i not in cached:
                out.write(json.dumps(dict(id=i,pred_df=seen[i],reuse_prompt_sha256=new))+"\n")
            m=dict(task_id=i,file="/".join(r["file"][1:]),repository=r["file"][0])
            f.write(json.dumps(dict(metadata=m,prompt=left))+"\n")
            counts[int(exact)]+=1
    (D/"blind.tmp").replace(D/"blind.jsonl");(D/"query_hashes.tmp").replace(D/"query_hashes.jsonl")
    print("new dependency queries, byte-identical cached queries",counts,flush=True)

def prepare_prompt(tok,files,left,path,budget,codegen=None):
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    head=encode("'''\n");tail=encode("\n'''\n# "+path+"\n")
    if budget<=len(head)+len(tail):return left
    pieces=[];remaining=budget-len(head)-len(tail)
    for f,ids in files:
        if remaining<12:break
        part=(encode("# "+f+"\n")+list(ids)+encode("\n\n"))[:remaining]
        pieces.append(part);remaining-=len(part)
    # Same quote-delimited ordering as the AIRCoder generator: strongest retrieval nearest the cursor.
    external=[i for p in reversed(pieces) for i in p]
    if codegen is not None:
        def count(v):return len(codegen.encode(tok.decode(head+v+tail),add_special_tokens=False).ids)
        while external and count(external)>1000:
            external=external[max(1,(count(external)-1000)//2):]
        assert count(external)<=1000
    return head+external+tail+left
def cross():
    from air_rank import get_tokenizer
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    raw={}
    with gzip.open(O/"official_cross_rg1_blind.jsonl.gz","rt") as f:
        for r in map(json.loads,f):raw[r["id"]]=r
    missing=set(json.loads((R/"air_source_validation.json").read_text())["missing_tasks"])
    out=D/"cceval_inputs.jsonl.gz";tmp=out.with_suffix(".tmp")
    seen=set()
    with gzip.open(tmp,"wt",compresslevel=2) as dest:
        for f in sorted((R/"air_rank_official").glob("cceval_full_*.jsonl.gz")):
            with gzip.open(f,"rt") as s:rs=list(map(json.loads,s))
            repo=rs[0]["repo"]
            with (ROOT/"cache/slices/Qwen2.5-Coder-7B-slice_size800"/(repo+".pkl")).open("rb") as handle:chunks=pickle.load(handle)
            for r in rs:
                i=r["id"];ref=raw[i];left=enc(ref["left"])[-(2048-512-50-100):]
                ranked=[chunks[j] for j in r["ranked"]]
                pairs=[(z["metadata"]["file"],z["input_ids"]) for z in ranked]
                seq=prepare_prompt(tok,pairs,left,ref["file"],512)
                assert len(seq)+50<=2048 and i not in seen
                dest.write(json.dumps(dict(id=i,repo=repo,ids=seq,output=50,source=digest(ref["left"]),fallback=False))+"\n");seen.add(i)
        assert set(raw)-seen==missing
        for f in O.glob("cceval_*.jsonl.gz"):
            with gzip.open(f,"rt") as s:
                for r in map(json.loads,s):
                    if r["id"] in missing:
                        dest.write(json.dumps(dict(id=r["id"],repo=r["repo"],ids=r["arms"]["rg1"],output=50,source=r["visible"],fallback=True))+"\n");seen.add(r["id"])
    assert set(raw)==seen;tmp.replace(out);print("same released CrossCodeEval queries",len(seen),"shared unavailable-source RG1 fallback",len(missing),flush=True)
def repo(smoke=False,partial=False):
    from air_chunks import use_chunk_parser
    use_chunk_parser()
    from air_rank import (get_tokenizer,load_snt_transformer,Database,StructRetriever,TARGETS,const,set_official_repo,torch)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.035)
    deps={r["id"]:r["pred_df"] for r in read(D/"df.jsonl")}
    inputs=short_inputs()
    if smoke:
        inputs=[r for r in inputs if r["id"] in deps][:2]
        assert inputs
    elif partial:inputs=[r for r in inputs if r["id"] in deps]
    elif len(deps)!=1600:raise ValueError(("incomplete short-input dependencies",len(deps)))
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"));enc=lambda s:tok.encode(s,add_special_tokens=False)
    from tokenizers import Tokenizer
    codegen=Tokenizer.from_file(str(O/"repocoder/codegen_tokenizer/tokenizer.json"))
    model=load_snt_transformer("/dev/shm/air-models/unixcoder-base");ret=StructRetriever(tok,model,TARGETS,"llm","python")
    const.REPOS_ROOT=str(STAGE/"air-repositories")
    db=Database(tok,model,800,use_cache=True,skelton=True,lang="python")
    groups=defaultdict(list)
    for r in inputs:groups[r["file"][0]].append(r)
    for name,rows in groups.items():
        prior=D/(name+"_exact_cached.gz")
        dest=prior if partial else D/(name+("_smoke.gz" if smoke else "_input_shard.gz"))
        if dest.exists():continue
        cached={}
        if prior.exists() and not partial:
            with gzip.open(prior,"rt") as f:cached={x["id"]:x for x in map(json.loads,f)}
        set_official_repo(db,name)
        tmp=dest.with_suffix(".tmp")
        with gzip.open(tmp,"wt",compresslevel=1) as out:
            for r in rows:
                i=r["id"];path="/".join(r["file"][1:]);m=dict(file=path,task_id=i,repository=name,pred_df=deps[i])
                if i in cached:
                    assert cached[i]["source"]==digest(r["left"])
                    out.write(json.dumps(cached[i])+"\n");continue
                s=dict(prompt=r["left"],metadata=m);db.update_infile_context(s,False,False)
                # The official sparse retriever allows earlier windows from the same file only up to the start of the released cursor.
                query_start=m["start_line_no"]+r["start"];query_end=m["end_line_no"]+r["start"]
                m["start_line_no"]=r["start"]
                allow=db.get_filtered_slices_by_sample(s)
                assert all(z["metadata"]["file"]!=path or z["metadata"]["end_line_no"]<=r["start"] for z in allow)
                m["start_line_no"],m["end_line_no"]=query_start,query_end
                ranked=ret.query(allow,s)[:10]
                pairs=[(z["metadata"]["file"],z["input_ids"]) for z in ranked]
                left=enc(r["left"])[-1948:];budget=min(1000,1948-len(left))
                seq=prepare_prompt(tok,pairs,left,path,budget,codegen)
                assert len(seq)+100<=2048
                out.write(json.dumps(dict(id=i,repo=name,ids=seq,output=100,source=digest(r["left"]),ranked=[z["id"] for z in ranked],fallback=False))+"\n")
        tmp.replace(dest);print("same released RepoEval queries",name,len(rows),flush=True)
    if smoke or partial:return
    tmp=D/"repoapi_inputs.tmp"
    with tmp.open("wb") as f:
        for p in sorted(D.glob("*_input_shard.gz")):
            with p.open("rb") as src:
                import shutil
                shutil.copyfileobj(src,f)
    tmp.replace(D/"repoapi_inputs.jsonl.gz")

def audit_inputs():
    from air_official_eval import get_rows
    report={}
    for tag,expected in (("cceval",2665),("repoapi",1600)):
        with gzip.open(D/(tag+"_inputs.jsonl.gz"),"rt") as f:
            incoming={r["id"]:r for r in map(json.loads,f)}
        lengths=defaultdict(list)
        for row in get_rows(tag):
            other=incoming.pop(row["id"])
            assert other["repo"]==row["repo"] and other["source"]==row["visible"]
            assert other["output"]==row["out"] and len(other["ids"])+row["out"]<=2048
            lengths["air_2k"].append(len(other["ids"]))
            for arm,ids in row["arms"].items():
                assert len(ids)+row["out"]<=2048
                lengths[arm].append(len(ids))
        assert not incoming and len(lengths["air_2k"])==expected
        report[tag]={"identical_released_queries":expected,
                     "input_tokens":{k:{"mean":round(sum(v)/len(v),2),"max":max(v)} for k,v in lengths.items()}}
    (D/"query_budget_audit.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

def generate(engine=None,phase="full"):
    from vllm import LLM,SamplingParams
    panel=json.loads((R/"larger_panel_ids.json").read_text()) if phase=="dev" else {}
    for tag in ("cceval","repoapi"):
        packed=D/(tag+"_inputs.jsonl.gz")
        while not packed.is_file():
            if (D/"ranking_failed").is_file():raise RuntimeError("official-input AIRCoder retriever failed")
            time.sleep(8)
        with gzip.open(packed,"rt") as f:rows=list(map(json.loads,f))
        dest=D/(tag+"_predictions.jsonl")
        done={r["id"] for r in read(dest)} if dest.exists() else set()
        assert len(rows)==(2665 if tag=="cceval" else 1600)
        if phase=="dev":
            keep=set(panel[tag]["dev"])
            rows=[r for r in rows if r["id"] in keep]
            assert {r["id"] for r in rows}==keep
        if tag=="cceval":
            rg1={r["id"]:r for r in read(O/"cceval_predictions.jsonl") if r["arm"]=="rg1"}
            with dest.open("a") as f:
                for r in rows:
                    if not r["fallback"] or r["id"] in done:continue
                    prior=rg1[r["id"]];h=digest(json.dumps(r["ids"],separators=(",",":")))
                    assert h==prior["sha256"] and prior["input_tokens"]==len(r["ids"]) and prior["max_output"]==r["output"]
                    f.write(json.dumps({k:prior[k] for k in ("id","repo","text","sha256","input_tokens","generated_tokens")})+"\n");done.add(r["id"])
        todo=[r for r in rows if r["id"] not in done]
        if todo and engine is None:
            engine=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,enforce_eager=True,gpu_memory_utilization=.39,max_num_seqs=20)
        with dest.open("a") as f:
            for j in range(0,len(todo),128):
                batch=todo[j:j+128];k=batch[0]["output"]
                preds=engine.generate([{"prompt_token_ids":r["ids"]} for r in batch],SamplingParams(temperature=0,max_tokens=k),use_tqdm=False)
                for x,r in zip(preds,batch):
                    assert x.prompt_token_ids==r["ids"] and len(x.prompt_token_ids)+k<=2048
                    p=x.outputs[0];sha=digest(json.dumps(r["ids"],separators=(",",":")))
                    f.write(json.dumps(dict(id=r["id"],repo=r["repo"],text=p.text,sha256=sha,input_tokens=len(x.prompt_token_ids),generated_tokens=len(p.token_ids)))+"\n")
                f.flush();print("matched AIRCoder",phase,tag,j+len(batch),len(todo),flush=True)
    return engine

def compare(phase="full"):
    import air_benchmark_score as metric
    from air_output_policy import variants,DECL
    from air_witness import source
    from tokenizers import Tokenizer
    import zipfile
    audit_inputs()
    metric.initialize()
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    local={r["id"]:r for r in short_inputs()};defs={}
    selected=json.loads((O/"selection.json").read_text())
    raw=list(map(json.loads,(O/(phase+"_labels.jsonl")).read_text().splitlines()))
    panel=json.loads((R/"larger_panel_ids.json").read_text())
    report={}
    paired_labels=[]
    for tag,arm in selected.items():
        keep=set(panel[tag]["dev"]) if phase=="dev" else None
        pred=[r for r in read(D/(tag+"_predictions.jsonl")) if keep is None or r["id"] in keep]
        N=len(keep) if keep is not None else (2665 if tag=="cceval" else 1600)
        assert len(pred)==len({r["id"] for r in pred})==N
        chosen={r["id"]:r for r in raw if r["tag"]==tag and r["arm"]==arm}
        ours={i:r["em"] for i,r in chosen.items()}
        assert set(ours)=={r["id"] for r in pred}
        lookup={r["id"]:r for r in pred};checked=set()
        with gzip.open(D/(tag+"_inputs.jsonl.gz"),"rt") as f:
            for r in map(json.loads,f):
                if keep is not None and r["id"] not in keep:continue
                i=r["id"];x=lookup[i];assert i not in checked;checked.add(i)
                assert digest(json.dumps(r["ids"],separators=(",",":")))==x["sha256"]
                assert x["input_tokens"]==len(r["ids"]) and x["input_tokens"]+r["output"]<=2048 and x["generated_tokens"]<=r["output"]
        assert checked==set(ours)
        count=defaultdict(lambda:[0,0]);same_count=defaultdict(lambda:[0,0])
        wins=losses=correct=common=same_wins=same_losses=0
        for r in pred:
            em=int(metric.evaluate((tag,r["id"],r["text"])));correct+=em
            if tag=="repoapi":
                repo=r["repo"];item=local[r["id"]];file="/".join(item["file"][1:])
                if repo not in defs:
                    names=defaultdict(set)
                    for s in source(repo,tag):
                        for n in DECL.findall(s["text"]):names[n].add(s["path"])
                    defs[repo]=names
                new=variants(r["text"],item["left"],file,defs[repo],"",tok)["repo_call"]
                same_em=int(metric.evaluate((tag,r["id"],new))) if arm.endswith("/repo_call") else em
            else:same_em=em
            common+=same_em
            i=r["id"];repo=r["repo"]
            paired_labels.append(dict(tag=tag,id=i,repo=repo,arm="ours/"+arm,text=chosen[i]["text"],em=ours[i]))
            paired_labels.append(dict(tag=tag,id=i,repo=repo,arm="air_2k/raw",text=r["text"],em=em))
            if tag=="repoapi" and arm.endswith("/repo_call"):
                paired_labels.append(dict(tag=tag,id=i,repo=repo,arm="air_2k/repo_call",text=new,em=same_em))
            delta=ours[r["id"]]-em;wins+=delta>0;losses+=delta<0
            c=count[r["repo"]];c[0]+=1;c[1]+=delta
            same_delta=ours[r["id"]]-same_em;same_wins+=same_delta>0;same_losses+=same_delta<0
            c=same_count[r["repo"]];c[0]+=1;c[1]+=same_delta
        report[tag]=dict(method=arm,phase=phase,n=N,ours=sum(ours.values()),air_2k=correct,air_with_same_call_extractor=common,wins=wins,losses=losses,delta_pp=100*(wins-losses)/N,interval=cluster_interval(list(count.values())),
                         same_extractor_gain_pp=100*(same_wins-same_losses)/N,same_extractor_wins=same_wins,same_extractor_losses=same_losses,same_extractor_interval=cluster_interval(list(same_count.values())))
        if phase=="full":report[tag]["full_n"]=N
    labels_file=D/(phase+"_paired_labels.jsonl")
    tmp=labels_file.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in paired_labels:stream.write(json.dumps(row)+"\n")
    tmp.replace(labels_file)
    name="dev_comparison.json" if phase=="dev" else "comparison.json"
    (D/name).write_text(json.dumps(report,indent=2));print(phase,report,flush=True)
    if phase=="dev":return
    zipout=R/"air_official_rival_evidence.zip";tmp=zipout.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as out:
        out.write(__file__,"air_official_rival.py");out.write(ROOT/"air_dependencies.py","air_dependencies.py")
        for f in ["comparison.json","full_paired_labels.jsonl","query_budget_audit.json","df.jsonl","query_hashes.jsonl","cceval_inputs.jsonl.gz","repoapi_inputs.jsonl.gz","cceval_predictions.jsonl","repoapi_predictions.jsonl"]:
            out.write(D/f,f,compress_type=zipfile.ZIP_STORED if f.endswith(".gz") else zipfile.ZIP_DEFLATED)
        if (D/"dev_comparison.json").exists():out.write(D/"dev_comparison.json","dev_comparison.json")
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(zipout)
def supervise(pid):
    while Path(f"/proc/{pid}").exists():time.sleep(12)
    assert (O/"full_scores.json").is_file()
    env=dict(os.environ,AIR_DEP_FRACTION=".39",AIR_DEP_SEQS="20")
    subprocess.run([sys.executable,"-u","air_dependencies.py",str(D/"blind.jsonl"),str(D/"df.jsonl")],check=True,cwd=ROOT,env=env)
    ranklog=(D/"ranking.log").open("a")
    rank=subprocess.Popen([sys.executable,"-u",__file__,"repo"],cwd=ROOT,env=env,stdout=ranklog,stderr=subprocess.STDOUT)
    generator=subprocess.Popen([sys.executable,"-u",__file__,"generate"],cwd=ROOT,env=env)
    if rank.wait():
        (D/"ranking_failed").touch();raise RuntimeError("ranking error")
    if generator.wait():raise RuntimeError("generation error")
    subprocess.run([sys.executable,"-u",__file__,"compare"],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=""),check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("cross","repo","dependencies","audit_inputs","generate","compare","supervise","rank_smoke","rank_cached"));p.add_argument("--after",type=int)
    a=p.parse_args();D.mkdir(exist_ok=True)
    if a.command=="supervise":supervise(a.after)
    elif a.command=="rank_smoke":repo(True)
    elif a.command=="rank_cached":repo(partial=True)
    else:globals()[a.command]()
