"""Prepare official CrossCodeEval and RepoEval inputs with the same open 7B generator budget per pair."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import os
import sys
import zipfile
import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
OUT=R/"air_official_protocol"
ASSETS=OUT/"repocoder"
def records(path):
    with path.open(encoding="utf8") as f:return [json.loads(line) for line in f]
def token_setup():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
    return tok,lambda s:tok.encode(s,add_special_tokens=False),lambda s:tok.convert_tokens_to_ids("<|"+s+"|>")
def save(tag,repo,rows):
    out=OUT/f"{tag}_{repo}.jsonl.gz";tm=out.with_suffix(".tmp")
    with gzip.open(tm,"wt",compresslevel=2) as f:
        for row in rows:f.write(json.dumps(row,separators=(",",":"))+"\n")
    tm.replace(out)

def cross():
    # prepare_prompt and truncate from Amazon's vLLM entry point, using the documented greedy 2k length and 512-token retrieval budget.
    from air_native import source_windows
    from air_witness import source
    tok,enc,mark=token_setup()
    def trunc(s,n,side):
        toks=tok.tokenize(s)
        if len(toks)<=n:return s
        return tok.convert_tokens_to_string(toks[-n:] if side=="left" else toks[:n])
    groups=defaultdict(list)
    with gzip.open(OUT/"official_cross_rg1_blind.jsonl.gz","rt") as f:
        for r in map(json.loads,f):groups[r["repo"]].append(r)
    static={r["id"]:r["members"] for r in records(R/"air_static_full.jsonl")}
    for repo,rows in groups.items():
        if (OUT/f"cceval_{repo}.jsonl.gz").exists():continue
        files={f["path"]:f["text"] for f in source(repo,"cceval")}
        packed=[]
        for r in rows:
            left=trunc(r["left"],2048-50-512-100,"left")
            cc=trunc(r["retrieved"],512,"right")
            base=enc(cc+"\n"+left)
            known=static.get(r["id"],[])
            windows=source_windows(files,r["left"],r["file"],known)
            evidence=[]
            for p,body in windows[:3]:
                evidence+=([mark("file_sep")]+enc(p+"\n"+body+"\n")[:210])
            suffix=[mark("fim_suffix"),mark("fim_middle")]
            tail=[mark("fim_prefix")]+enc(left)+suffix
            budget=min(512,max(0,len(base)-len(tail)))
            add=evidence[:min(350,budget)]
            rg=enc(cc)
            head=rg[:budget-len(add)]+add
            arms={"rg1":base,"cursor_source":(head+tail)[-len(base):]}
            assert max(map(len,arms.values()))+50<=2048
            packed.append(dict(id=r["id"],repo=repo,arms=arms,paths=[x[0] for x in windows[:3]],out=50,visible=hashlib.sha256(r["left"].encode()).hexdigest()))
        save("cceval",repo,packed)
    print("finished CrossCodeEval official",sum(map(len,groups.values())),flush=True)

def setup_official():
    sys.path.insert(0,str(ASSETS/"upstream"))
    from utils import FilePathBuilder
    FilePathBuilder.repo_base_dir=str(ROOT/"air_source/air-repositories")
    from tiktoken_ext.openai_public import p50k_base
    import tiktoken
    cache=ASSETS/"tiktoken_cache";cache.mkdir(exist_ok=True)
    file=cache/hashlib.sha1(b"https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken").hexdigest()
    if not file.exists():
        import shutil
        shutil.copyfile(ASSETS/"p50k_base.tiktoken",file)
    os.environ["TIKTOKEN_CACHE_DIR"]=str(cache)
    return tiktoken.get_encoding("p50k_base")

def repo_one(job):
    repo,short,long=job
    if (OUT/f"repoapi_{repo}.jsonl.gz").exists():return repo,len(short)
    qwen,enc,mark=token_setup()
    ptok=setup_official()
    from make_window import RepoWindowMaker
    from build_prompt import PromptBuilder
    from utils import CONSTANTS
    from air_reachable_calls import for_repo
    maker=RepoWindowMaker(repo,20,2)
    windows=[]
    for path,code in sorted(maker.source_code_files.items()):
        windows.extend(maker._buid_windows_for_a_file(path,code))
    wins=maker._merge_windows_with_same_context(windows)
    # Exact one-gram Jaccard scores in a sparse matrix. Restore a deterministic file order for tied scores.
    ptr=[0];ids=[]
    for w in wins:
        ids.extend(sorted(set(ptok.encode_ordinary(w["context"]))));ptr.append(len(ids))
    mat=csr_matrix((np.ones(len(ids),dtype=np.int32),np.asarray(ids),np.asarray(ptr)),shape=(len(wins),ptok.n_vocab))
    lengths=np.diff(mat.indptr)
    tokenizer=Tokenizer.from_file(str(ASSETS/"codegen_tokenizer/tokenizer.json"))
    class CodeGenLengths:
        def tokenize(self,text):return tokenizer.encode(text,add_special_tokens=False).ids
    builder=PromptBuilder.__new__(PromptBuilder)
    builder.tokenizer=CodeGenLengths();builder.max_retrieval_length=1000;builder.max_examples=10;builder.seperator="# "+"-"*50
    # The same call evidence is computed exclusively from the shorter published RAG cursor.
    ranked_calls={r["id"]:r["choices"] for r in for_repo((repo,[(r["id"],"/".join(r["file"][1:]),r["left"]) for r in short]))}
    masks=defaultdict(list)
    for j,w in enumerate(wins):
        paths={tuple(m["fpath_tuple"]) for m in w["metadata"]}
        if len(paths)==1:masks[next(iter(paths))].append((j,min(m["end_line_no"] for m in w["metadata"])))
    packed=[]
    for r in short:
        place=tuple(r["file"]);lines=maker.source_code_files[place].splitlines()
        query="\n".join(lines[max(r["start"],r["line"]-20):r["line"]])
        keys=np.array(sorted(set(ptok.encode_ordinary(query))),dtype=np.int32)
        intersect=np.asarray(mat[:,keys].sum(axis=1)).ravel()
        scores=intersect/np.maximum(1,lengths+len(keys)-intersect)
        for j,end in masks[place]:
            if end>r["start"]:scores[j]=-1
        order=np.argsort(scores,kind="stable")[-20:]
        selected=[]
        for j in order:
            if scores[j]<0:continue
            w=wins[j];m=w["metadata"][0]
            if tuple(m["fpath_tuple"])==place and m["end_line_no"]+10>r["line"]:
                alternate=[v for v in w["metadata"] if tuple(v["fpath_tuple"])!=place or v["end_line_no"]+10<=r["line"]]
                if not alternate:continue
                w=dict(w,metadata=alternate)
            selected.append((w,float(scores[j])))
        prompt,chunks=builder._build_prompt(CONSTANTS.rg,r["left"],selected)
        maximum=2048-100
        baseline=enc(prompt)[-maximum:]
        current=enc(r["left"].rstrip("\n")+"\n")
        suffix=[mark("fim_suffix"),mark("fim_middle")]
        local=[mark("fim_prefix")]+current+suffix
        local=local[-min(len(baseline),maximum):]
        external=enc(prompt[:-len(r["left"])] if r["left"] else prompt)
        room=max(0,len(baseline)-len(local))
        hint=[]
        for c in ranked_calls[r["id"]][:3]:
            hint+=[mark("file_sep")]+enc(c["path"]+"\n"+c["signature"]+"\n"+c["previous"]+"\n"+c["statement"]+"\n")
        add=hint[:min(300,room//2)]
        left_room=room-len(add)
        inputs=dict(infile=enc(long[r["id"]]["left"])[-maximum:],rg1=baseline,cursor_rg1=external[-room:]+local if room else local,
                    cursor_calls=(external[-left_room:] if left_room else [])+add+local)
        assert all(len(x)+100<=2048 for x in inputs.values())
        packed.append(dict(id=r["id"],repo=repo,arms=inputs,out=100,visible=hashlib.sha256(r["left"].encode()).hexdigest(),
                           query_hash=hashlib.sha256(query.encode()).hexdigest(),chunks=len(chunks)))
    save("repoapi",repo,packed)
    return repo,len(packed)
def repo():
    groups=defaultdict(list)
    for r in records(ASSETS/"official_cursors_1k.jsonl"):groups[r["file"][0]].append(r)
    long={r["id"]:r for r in records(ASSETS/"official_cursors_2k.jsonl")}
    assert len(long)==sum(map(len,groups.values()))==1600
    with ProcessPoolExecutor(3) as pool:
        jobs=[(repo,rows,{r["id"]:long[r["id"]] for r in rows}) for repo,rows in groups.items()]
        for info in pool.map(repo_one,jobs):print("RepoEval 2k",info,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("cceval","repoapi"));a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    (cross if a.tag=="cceval" else repo)()
