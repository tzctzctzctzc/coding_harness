"""Test compact repository prompts with equal source access and an empty completion suffix."""
import argparse
import gzip
import json
import pickle
from pathlib import Path
from collections import defaultdict
from air_chunks import ROOT,CACHE,dataset
from transformers import AutoTokenizer
from vllm import LLM,SamplingParams
import os

ARMS=("compact_plain_air","compact_plain_joint","compact_fim_air","compact_fim_joint")

def form(tok,candidates,extra,raw,repo,file,tag,arm):
    cap=2048
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    decode=lambda t:tok.decode(t,clean_up_tokenization_spaces=False)
    native="_fim_" in arm
    path=lambda name:("<|file_sep|>" if native else "# ")+name+"\n"
    prefix=("<|repo_name|>"+repo+"\n") if native else "'''\n"
    middle=("\n"+path(file)+"<|fim_prefix|>") if native else ("\n'''\n"+path(file))
    suffix="<|fim_suffix|><|fim_middle|>" if native else ""
    new_line="\n" if tag=="repoapi" else ""
    left=enc(raw+new_line)
    fixed=len(enc(prefix+middle+suffix))+5
    cross_budget=min(1200,max(400,cap-fixed-min(len(left),1350)))
    ev=""
    if arm.endswith("joint") and extra:
        ev=path("Repository context")+decode(enc(extra)[:338])+"\n"
    usable=max(0,cross_budget-len(enc(ev))-4)
    pieces=[]
    # Keep the leading code and its real path. Retain the strongest result nearest the query.
    for i,c in enumerate(candidates[:2]):
        start=path(c["metadata"]["file"]);length=min(usable,round(usable*.64)) if i==0 else usable
        content=decode(c["input_ids"][:max(0,length-len(enc(start))-3)])
        if content:
            item=start+content+"\n";pieces.append(item);usable-=len(enc(item))
    cross="".join(reversed(pieces))+ev
    available=cap-len(enc(prefix+cross+middle+suffix))-2
    prompt=prefix+cross+middle+decode(left[-max(1,available):])+suffix
    count=len(enc(prompt))
    if count>cap:raise ValueError(("compact budget",count))
    return prompt,count

def run():
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=["pilot","dev","confirm","full"])
    ap.add_argument("--arms",default=",".join(ARMS));ap.add_argument("--pack-only",action="store_true")
    ap.add_argument("--paired-air",action="store_true");a=ap.parse_args()
    arms=a.arms.split(",");assert all(k in ARMS for k in arms)
    plan=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    rank=ROOT/"results/air_rank_official"
    out=ROOT/"results/air_compact";out.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
    index={}
    for tag in ("cceval","repoapi"):
        raw={r["metadata"]["task_id"]:r for r in dataset(tag)}
        split="dev" if a.split=="pilot" else a.split
        wanted=set(plan[tag]["dev"][:128]) if a.split=="pilot" else set(plan[tag].get(split,raw))
        target=out/f"{tag}_{a.split}_inputs.jsonl.gz"
        if target.exists():continue
        tmp=target.with_suffix(".tmp");count=0
        with gzip.open(tmp,"wt",compresslevel=2) as f:
            for p in sorted(rank.glob(f"{tag}_{split}_*.jsonl.gz")):
                with gzip.open(p,"rt") as inp:rows=[r for r in map(json.loads,inp) if r["id"] in wanted]
                if not rows:continue
                repo=rows[0]["repo"]
                src=ROOT/"cache/slices/Qwen2.5-Coder-7B-slice_size800"/(repo+".pkl")
                with src.open("rb") as st:slices=pickle.load(st)
                for row in rows:
                    tid=row["id"];r=raw[tid];file=r["metadata"]["file"]
                    marker="\n'''\n# "+file+"\n"
                    before=row["arms"]["joint"].rsplit(marker,1)[0]
                    intro="# Repository context\n"
                    extra=before.rsplit(intro,1)[1] if intro in before else ""
                    cand=[slices[i] for i in row["ranked"]]
                    packed={}
                    for arm in ARMS:
                        prompt,n=form(tok,cand,extra,r["prompt"],repo,file,tag,arm)
                        packed[arm]={"text":prompt,"n":n}
                    f.write(json.dumps({"id":tid,"repo":repo,"arms":packed})+"\n");count+=1
        expected=sum((CACHE/(raw[i]["metadata"]["repository"]+".pkl.gz")).exists() for i in wanted)
        if count!=expected:raise ValueError(("incomplete parent retrieval",tag,count,expected))
        tmp.replace(target);print("compact pack",tag,a.split,count,flush=True)
    if a.pack_only:return
    import hashlib
    saved=out/f"{a.split}_predictions.jsonl"
    done=set();cached={}
    for p in (ROOT/"results/air_predictions").glob("*.jsonl"):
        for r in map(json.loads,p.read_text().splitlines()):cached[r["sha256"]]=r["text"]
    for p in out.glob("*_predictions.jsonl"):
        for r in map(json.loads,p.read_text().splitlines()):
            cached[r["sha256"]]=r["text"]
            if p==saved:done.add((r["id"],r["arm"]))
    data=defaultdict(list);prompts={}
    for tag in ("cceval","repoapi"):
        pilot_ids=set()
        with gzip.open(out/f"{tag}_{a.split}_inputs.jsonl.gz","rt") as f:
            for r in map(json.loads,f):
                pilot_ids.add(r["id"])
                for k in arms:
                    if (r["id"],k) in done:continue
                    text=r["arms"][k]["text"];h=hashlib.sha256(text.encode()).hexdigest();prompts[h]=text
                    data[h].append((tag,r["id"],r["repo"],k,r["arms"][k]["n"]))
        if a.paired_air:
            for p in sorted(rank.glob(f"{tag}_{'dev' if a.split=='pilot' else a.split}_*.jsonl.gz")):
                with gzip.open(p,"rt") as f:
                    for r in map(json.loads,f):
                        if r["id"] not in pilot_ids or (r["id"],"air") in done:continue
                        text=r["arms"]["air"];h=hashlib.sha256(text.encode()).hexdigest();prompts[h]=text
                        data[h].append((tag,r["id"],r["repo"],"air",r["meta"]["tokens"]["air"]))
    keys=sorted(data,key=lambda h:(h not in cached,data[h][0][2],data[h][0][1],data[h][0][3]))
    engine=None
    with saved.open("a") as f:
        for i in range(0,len(keys),128):
            batch=keys[i:i+128];new=[h for h in batch if h not in cached]
            if new:
                if engine is None:engine=LLM(str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,gpu_memory_utilization=.72,max_num_seqs=64,enforce_eager=True)
                ys=engine.generate([prompts[h] for h in new],SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
                for h,y in zip(new,ys):cached[h]=y.outputs[0].text
            for h in batch:
                for tag,tid,repo,k,n in data[h]:
                    f.write(json.dumps(dict(tag=tag,id=tid,repo=repo,arm=k,text=cached[h],sha256=h,input_tokens=n))+"\n")
            f.flush();print("compact predictions",min(len(keys),i+128),"/",len(keys),flush=True)
if __name__=="__main__":run()
