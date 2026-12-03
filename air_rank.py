"""Rank whole-repository chunks using upstream AIRCoder-R and build blinded paired prompts."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/"air_source"
sys.path.insert(0,str(STAGE/"AIRCoder/src"))
import const
import prompts
import utils_repo
from database import Database
from contextlib import contextmanager
import fcntl
from retriever import StructRetriever
from utils_transformer import get_tokenizer,load_snt_transformer,get_max_input_len
from air_chunks import CACHE,dataset
from api_context import catalog
from anchor import find
from pack_prompts import add_examples
import torch
import zipfile

TARGETS=["sparse","dense","file_es","file_dist","class_es","def_es","skelton","dataflow"]
OUT=ROOT/"results/air_rank_official"

def set_official_repo(db,repo):
    locks=OUT/"locks";locks.mkdir(parents=True,exist_ok=True)
    with (locks/(repo+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        db.set_repo(repo)
def lines(path):
    if not path.exists():return []
    with path.open() as f:return [json.loads(l) for l in f if l.endswith("\n")]
def repo_files(repo,tag):
    if tag=="cceval":
        base=STAGE/"air-repositories"/repo
        pairs=((p.relative_to(base).as_posix(),p.read_bytes()) for p in sorted(base.rglob("*.py")) if p.is_file() and not p.is_symlink())
    else:
        with zipfile.ZipFile(ROOT/"air_repoeval.zip") as z:
            pairs=[(n[len(repo)+1:],z.read(n)) for n in sorted(z.namelist()) if n.startswith(repo+"/") and n.endswith(".py")]
    result=[]
    for path,raw in pairs:
        try:content=raw.decode("utf8").replace("\r\n","\n").replace("\r","\n")
        except UnicodeDecodeError:continue
        if path.rsplit("/",1)[-1]!="config_batch_dict.py":result.append({"path":path,"text":content})
    return result

def embeddings(slices,tok,model,repo):
    import numpy as np
    folder=OUT/"emb";folder.mkdir(exist_ok=True)
    cap=get_max_input_len(model)//2;model.max_seq_length=cap
    path=folder/(repo+".npz")
    if path.exists():
        with np.load(path) as table:
            assert len(table["emb"])==len(slices)
            for k in ("emb","struct_emb"):
                for s,v in zip(slices,table[k]):s[k]=v
        return
    sources=[tok.decode(s["input_ids"][:cap]) for s in slices]
    structs=[str({"file":s["metadata"]["file"],"ancestors":s["metadata"]["ancestors"],
                  "local_definitions":s["metadata"]["struct_context"]}) for s in slices]
    arrays={}
    for key,texts in [("emb",sources),("struct_emb",structs)]:
        vec=model.encode(texts,batch_size=10,convert_to_tensor=True,show_progress_bar=False).cpu().numpy()
        arrays[key]=vec
        for s,v in zip(slices,vec):s[key]=v
    temp=path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(temp,**arrays);temp.replace(path)

def variants(tok,ranked,sample,raw,files,tag):
    local_ids=sample["prompt_input_ids"]
    original=dict(sample,rags=ranked)
    def pack(rags,prefix):
        if not rags:return tok.decode(prefix)
        return prompts.build_rag_prompt(dict(sample,rags=rags,prompt_input_ids=prefix),min(10,len(rags)),tok,8000)
    base=pack(ranked,local_ids)
    name=sample["metadata"]["file"]
    other=[f for f in files if f["path"]!=name]
    row={"left":raw,"right":""}
    heading,names=catalog(row,other)
    api=add_examples(row,other,heading,names,False) if heading else ""
    snaps,_=find(row,other,tag=="cceval")
    exemplars="\n\n".join("# "+p+"\n"+s for p,s in snaps)
    evidence="\n\n".join(x for x in (api,exemplars) if x)
    # A definition or call in the retrieved text is observable before generation.
    split_mark="\n'''\n# "+name+"\n"
    displayed=base.rsplit(split_mark,1)[0] if split_mark in base else ""
    distinct=list(dict.fromkeys(names))[:12]
    visible=sum(bool(re.search(r"\b"+re.escape(n)+r"\b",displayed)) for n in distinct)
    missing=bool(distinct) and visible*2<len(distinct)
    def augmented(text,prefix):
        if not text:return pack(ranked,prefix)
        ids=tok(text,add_special_tokens=False)["input_ids"][:800]
        block={"input_ids":ids,"metadata":{"file":"Repository context"}}
        # Top-ranked position is nearest the cursor in the authors' reversed prompt.
        return pack([block]+ranked[:9],prefix)
    # Retain original text at the prediction cursor; restore earlier visible lines
    # when structure-preserving chunk boundaries split a local binding from its use.
    expanded=tok(raw,add_special_tokens=False)["input_ids"][-2200:]
    arms={"air":base,"evidence":augmented(evidence,local_ids),
          "gate":augmented(api,local_ids) if missing else base,
          "local":pack(ranked,expanded),
          "joint":augmented(evidence,expanded)}
    if tag=="repoapi":
        # RepoEval supplies complete preceding lines. Preserve the newline that
        # separates that prefix from the next-line API invocation.
        arms["boundary"]=arms["joint"]+"\n"
        if len(tok(arms["boundary"])["input_ids"])>8000:arms["boundary"]=arms["joint"]
    else:arms["boundary"]=arms["joint"]
    counts={k:len(tok(v)["input_ids"]) for k,v in arms.items()}
    if max(counts.values())>8000:raise ValueError(("over 8k",counts))
    return arms,dict(tokens=counts,candidates=len(distinct),visible=visible,gate=missing,
                     local_tokens=len(local_ids),original_local=len(expanded),example_count=len(snaps))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("tag",choices=["repoapi","cceval"]);ap.add_argument("split",choices=["dev","confirm","full","demo"])
    ap.add_argument("--arms",default="air,evidence,gate,local,joint,boundary")
    ap.add_argument("--wait-df",action="store_true")
    a=ap.parse_args()
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    raw=dataset(a.tag);groups=defaultdict(list)
    ids=(json.loads((ROOT/"results/larger_panel_ids.json").read_text())[a.tag].get(a.split) if a.split in ("dev","confirm") else None)
    if a.split=="demo":ids=[r["metadata"]["task_id"] for r in raw[:10]]
    ids=set(ids) if ids is not None else None
    deps={r["id"]:r["pred_df"] for p in (ROOT/"results/air_df_dev.jsonl",ROOT/"results/air_df_confirm.jsonl",ROOT/f"results/air_df_{a.tag}.jsonl") for r in lines(p)}
    if a.tag=="cceval" and a.split=="demo":
        deps.update({r["metadata"]["task_id"]:r["metadata"]["pred_df"] for r in lines(STAGE/"AIRCoder/datasets/cceval/line_completion-pred_df.jsonl")})
    for r in raw:
        tid=r["metadata"]["task_id"]
        if ids is None or tid in ids:groups[r["metadata"]["repository"]].append(r)
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    emb=load_snt_transformer("/dev/shm/air-models/unixcoder-base")
    retr=StructRetriever(tok,emb,TARGETS,"llm","python")
    const.REPOS_ROOT=str(STAGE/"air-repositories")
    db=Database(tok,emb,800,use_cache=True,skelton=True,lang="python")
    saved=0
    for repo,rows in sorted(groups.items()):
        cache=CACHE/f"{repo}.pkl.gz";dest=OUT/f"{a.tag}_{a.split}_{repo}.jsonl.gz"
        if dest.exists():continue
        if not cache.exists():print("unavailable cache",repo,len(rows),flush=True);continue
        if a.wait_df:
            dfpaths=[ROOT/"results/air_df_confirm.jsonl",ROOT/f"results/air_df_{a.tag}.jsonl"]
            while any(r["metadata"]["task_id"] not in deps for r in rows):
                time.sleep(6)
                deps.update({r["id"]:r["pred_df"] for dfpath in dfpaths for r in lines(dfpath)})
        reused={}
        if a.split=="full":
            for oldsplit in ("dev","confirm"):
                existing=OUT/f"{a.tag}_{oldsplit}_{repo}.jsonl.gz"
                if existing.exists():
                    with gzip.open(existing,"rt") as previous:
                        for item in map(json.loads,previous):
                            if set(a.arms.split(","))<=set(item["arms"]):reused[item["id"]]=item
        set_official_repo(db,repo)
        files=repo_files(repo,a.tag)
        tmp=dest.with_suffix(".tmp")
        with gzip.open(tmp,"wt",compresslevel=2) as out:
            for r in rows:
                tid=r["metadata"]["task_id"]
                if tid in reused:
                    out.write(json.dumps(reused[tid])+"\n")
                    continue
                if tid not in deps:raise ValueError(("unavailable dependency",a.tag,tid))
                m={k:r["metadata"][k] for k in ("file","task_id","repository")}
                m["pred_df"]=deps[tid];s={"metadata":m,"prompt":r["prompt"]}
                db.update_infile_context(s,False,False)
                allow=db.get_filtered_slices_by_sample(s)
                if not allow:raise ValueError(("empty ranking",tid))
                ranked=retr.query(allow,s)[:10]
                arms,meta=variants(tok,ranked,s,r["prompt"],files,a.tag)
                keep={k:v for k,v in arms.items() if k in a.arms.split(",")}
                out.write(json.dumps(dict(id=tid,repo=repo,arms=keep,meta=meta,ranked=[c["id"] for c in ranked]))+"\n")
        tmp.replace(dest);saved+=len(rows)
        print("ranked",a.tag,a.split,repo,saved,flush=True)
if __name__=="__main__":main()
