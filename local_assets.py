"""Prepare the same public ranker and checkpoint for small parallel probes."""
import concurrent.futures as cf
import json,os,shutil,subprocess,zipfile
from pathlib import Path
from stage_deps import OUT,fetch,meta
from prepare import ASSETS

def guarded_link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        try:os.link(src,dst)
        except OSError:shutil.copy2(src,dst)
def hf_data():
    guarded_link(OUT/"test.parquet",ASSETS/"test.parquet")
    d=meta("https://hf-mirror.com/api/datasets/nov3630/Data4RLCoder/tree/main/cceval/python")
    x=next(x for x in d if x["path"].endswith("test.jsonl"));u="https://hf-mirror.com/datasets/nov3630/Data4RLCoder/resolve/main/"+x["path"]
    fetch("test.jsonl",x["size"],x["lfs"]["oid"],[u,u+"?download=true"])
    guarded_link(OUT/"test.jsonl",ASSETS/"test.jsonl")
def hf_model():
    base="https://hf-mirror.com/nov3630/RLRetriever/resolve/main/"
    d=meta("https://hf-mirror.com/api/models/nov3630/RLRetriever/tree/main")
    for x in d:
        n=x["path"]
        if not n.endswith((".bin",".json",".txt")):continue
        if n.endswith(".bin"):guarded_link(OUT/n,ASSETS/"RLRetriever"/n)
        else:
            nm="rr_"+n;u=base+n
            fetch(nm,x["size"],None,[u,u+"?download=true"])
            guarded_link(OUT/nm,ASSETS/"RLRetriever"/n)
def code():
    url="https://codeload.github.com/DeepSoftwareAnalytics/RLCoder/zip/refs/heads/main"
    p=OUT/"RLCoder.zip"
    subprocess.run(["curl.exe","-fsSL","--retry","3","--max-time","90",url,"-o",str(p)],check=True)
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.startswith("RLCoder-main/") and ".." not in Path(n).parts:z.extract(n,ASSETS)
def qwen():
    name="Qwen2.5-Coder-1.5B"
    xs=meta("https://www.modelscope.cn/api/v1/models/Qwen/"+name+"/repo/files?Revision=master&Recursive=true")["Data"]["Files"]
    def one(x):
        n=x["Path"]
        if "/" in n or not n.endswith((".safetensors",".json",".txt")):return
        u1="https://www.modelscope.cn/api/v1/models/Qwen/"+name+"/repo?Revision=master&FilePath="+n
        u2="https://hf-mirror.com/Qwen/"+name+"/resolve/main/"+n
        # Each file is validated against the published SHA-256 before use.
        alias="qwen15_"+n
        fetch(alias,x["Size"],x["Sha256"],[u2,u1,u2+"?download=true"])
        guarded_link(OUT/alias,ASSETS/name/n)
    with cf.ThreadPoolExecutor(5) as e:list(e.map(one,xs))
if __name__=="__main__":
    ASSETS.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(4) as e:
        for job in cf.as_completed([e.submit(f) for f in (hf_data,hf_model,code,qwen)]):
            try:job.result()
            except Exception as exc:print("ERROR",repr(exc),flush=True)
