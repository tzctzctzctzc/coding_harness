"""Build upstream 800-token AST chunks, leaving all completion labels outside the cache."""
import argparse
import gzip
import json
import os
import pickle
import sys
import warnings
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LOCAL=(ROOT/".staging/AIRCoder/src").is_dir()
STAGE=ROOT/(".staging" if LOCAL else "air_source")
sys.path.insert(0,str(STAGE/"AIRCoder/src"))
CACHE=ROOT/"results/air_chunks"

def use_chunk_parser():
    # The benchmark scorer and the repository chunker require different tree-sitter ABIs.
    runtime=Path(os.environ.get("AIR_AST_RUNTIME","/root/air-protocol/ast"))
    if (runtime/"tree_sitter_python").is_dir():sys.path.insert(0,str(runtime))

class CodeTokenizer:
    def __init__(self,filename):
        from tokenizers import Tokenizer
        self.impl=Tokenizer.from_file(str(filename))
    def __call__(self,text):
        return {"input_ids":self.impl.encode(text,add_special_tokens=True).ids}

def records(loc):
    return (json.loads(l) for l in loc.read_text(encoding="utf8").splitlines())

def dataset(tag):
    path=ROOT/"assets/test.jsonl" if tag=="cceval" else (STAGE/"air_repoeval_inputs.jsonl" if LOCAL else ROOT/"air_repoeval_inputs.jsonl")
    return list(records(path))

def init():
    global builder,tok
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    from astchunk.astchunk_builder import ASTChunkBuilder
    model=ROOT/"assets"/("Qwen2.5-Coder-1.5B" if LOCAL else "Qwen2.5-Coder-7B")
    tok=CodeTokenizer(model/"tokenizer.json")
    builder=ASTChunkBuilder(tok,max_chunk_size=800,language="python",metadata_template="default")

def chunks(code,name):
    cfg={**builder.configs,"repo_level_metadata":{"filepath":name}}
    result=[]
    for x in builder.chunkify(code,**cfg):
        ids=tok(x["content"])["input_ids"]
        meta=x["metadata"];meta["token_count"]=len(ids)
        result.append(dict(input_ids=ids,metadata=meta))
    return result

def build(arg):
    tag,repo,rows=arg
    dest=CACHE/f"{repo}.pkl.gz"
    if dest.exists():return repo,"cached"
    if tag=="cceval":
        directory=STAGE/"air-repositories"/repo
        if not (directory/".source.json").exists():return repo,"unavailable commit"
        files={p.relative_to(directory).as_posix():p.read_bytes() for p in sorted(directory.rglob("*.py")) if p.is_file() and not p.is_symlink()}
    else:
        archive=STAGE/"air_repoeval_official.zip" if LOCAL else ROOT/"air_repoeval.zip"
        with zipfile.ZipFile(archive) as z:
            files={n[len(repo)+1:]:z.read(n) for n in sorted(z.namelist()) if n.startswith(repo+"/") and n.endswith(".py")}
    slices=[];queries={}
    for name,raw in sorted(files.items()):
        try:text=raw.decode("utf8").replace("\r\n","\n").replace("\r","\n")
        except UnicodeDecodeError:continue  # same as upstream's text-mode read_file
        if name.rsplit("/",1)[-1]=="config_batch_dict.py" or not text.strip():continue
        slices.extend(chunks(text,name))
    for i,s in enumerate(slices):s["id"]=i
    for r in rows:
        m=r["metadata"];tid=m["task_id"];file=m["file"]
        if file not in files:raise ValueError(("target missing",repo,tid,file))
        local=chunks(r["prompt"],file)
        if not local:raise ValueError(("upstream empty prefix",tid))
        last=local[-1]
        queries[tid]={"metadata":{k:m[k] for k in ("task_id","file","repository")},
                      "prompt_input_ids":last["input_ids"]}
        for k in ("ancestors","struct_context","start_line_no","end_line_no"):
            queries[tid]["metadata"][k]=last["metadata"][k]
        cursor=m.get("groundtruth_start_lineno",m.get("line_no"))
        if last["metadata"]["start_line_no"]>cursor:raise ValueError(("unsafe current-file boundary",tid))
    tmp=dest.with_suffix(".tmp")
    with gzip.open(tmp,"wb",compresslevel=2) as f:pickle.dump((slices,queries),f,protocol=4)
    tmp.replace(dest)
    return repo,(len(slices),len(queries))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=4);ap.add_argument("--tag",default="both");a=ap.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    tasks=[]
    panels=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    for tag in (["repoapi","cceval"] if a.tag=="both" else [a.tag]):
        groups=defaultdict(list)
        for r in dataset(tag):
            groups[r["metadata"]["repository"]].append(r)
        dev=set(panels[tag]["dev"])
        for repo,rows in sorted(groups.items(),key=lambda x:not any(r["metadata"]["task_id"] in dev for r in x[1])):
            tasks.append((tag,repo,rows))
    with ProcessPoolExecutor(a.jobs,initializer=init) as pool:
        futures=[pool.submit(build,t) for t in tasks]
        from concurrent.futures import as_completed
        for f in as_completed(futures):
            repo,result=f.result();print(repo,result,flush=True)
if __name__=="__main__":main()
