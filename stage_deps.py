"""Stage verified public Linux wheels and experiment assets in the temporary directory."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

OUT=Path(__file__).resolve().parent/".staging"
OUT.mkdir(exist_ok=True)
def meta(url):
    return json.loads(subprocess.check_output(["curl.exe","-fsSL","--retry","2","--max-time","45",url],stderr=subprocess.DEVNULL))
def fetch(name,size,sha,urls):
    path=OUT/name
    if path.exists() and path.stat().st_size==size:return
    parts=OUT/(name+".parts");parts.mkdir(exist_ok=True)
    step=4*1024*1024
    def one(i):
        a=i*step;b=min(a+step,size)-1; dst=parts/str(i)
        if dst.exists() and dst.stat().st_size==b-a+1:return
        for attempt in range(9):
            u=urls[(i+attempt)%len(urls)]
            res=subprocess.run(["curl.exe","-fsSL","--connect-timeout","10","--max-time","55","--range",f"{a}-{b}","-o",str(dst),u],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if res.returncode==0 and dst.stat().st_size==b-a+1:return
        raise RuntimeError((name,i))
    n=(size+step-1)//step
    with cf.ThreadPoolExecutor(min(10,n)) as ex:list(ex.map(one,range(n)))
    h=hashlib.sha256();temp=OUT/(name+".verifying")
    with temp.open("wb") as f:
        for i in range(n):
            data=(parts/str(i)).read_bytes();h.update(data);f.write(data)
    if sha and h.hexdigest()!=sha:raise ValueError("checksum "+name)
    temp.replace(path)
    for i in range(n):(parts/str(i)).unlink()
    parts.rmdir()
    print("READY",name,size,flush=True)
def wheel(spec):
    n,v=spec.split(":");obj=meta(f"https://pypi.org/pypi/{n}/{v}/json")
    opts=[]
    for x in obj["urls"]:
        f=x["filename"]
        if not f.endswith(".whl"):continue
        if f.endswith("none-any.whl"):rank=4
        elif "manylinux" in f and "x86_64" in f and re.search("cp310-cp310|cp3[789]-abi3|cp310-abi3",f):rank=0
        else:continue
        opts.append((rank,f,x))
    _,f,x=min(opts)
    suffix=urlsplit(x["url"]).path
    fetch(f,x["size"],x["digests"]["sha256"],[base+suffix for base in ["https://pypi.tuna.tsinghua.edu.cn","https://mirrors.bfsu.edu.cn/pypi/web","https://files.pythonhosted.org"]])
def dataset():
    x=next(x for x in meta("https://hf-mirror.com/api/datasets/nov3630/Data4RLCoder/tree/main/cceval/python") if x["path"].endswith(".parquet"))
    base="https://hf-mirror.com/datasets/nov3630/Data4RLCoder/resolve/main/"+x["path"]
    fetch("test.parquet",x["size"],x["lfs"]["oid"],[base,base+"?download=true"])
def retriever():
    x=next(x for x in meta("https://hf-mirror.com/api/models/nov3630/RLRetriever/tree/main") if x["path"].endswith(".bin"))
    url="https://hf-mirror.com/nov3630/RLRetriever/resolve/main/pytorch_model.bin"
    fetch("pytorch_model.bin",x["size"],x["lfs"]["oid"],[url,url+"?download=true"])
def pytorch():
    filename="torch-2.0.1+cu118-cp310-cp310-linux_x86_64.whl"
    esc=filename.replace("+","%2B")
    page=subprocess.check_output(["curl.exe","-fsSL","--max-time","30","https://download.pytorch.org/whl/cu118/torch/"]).decode()
    match=re.search(re.escape(esc)+r"#sha256=([0-9a-f]{64})",page,re.I)
    if not match:raise RuntimeError("Missing official torch digest")
    fetch(filename,2267321259,match.group(1),[b+esc for b in ["https://mirrors.nju.edu.cn/pytorch/whl/cu118/","https://mirror.sjtu.edu.cn/pytorch-wheels/cu118/","https://download.pytorch.org/whl/cu118/"]])
if __name__=="__main__":
    print(OUT,flush=True)
    specs="pyarrow:16.1.0 pandas:2.1.4 tokenizers:0.21.4 transformers:4.48.3 huggingface-hub:0.28.1 numpy:1.26.4 sympy:1.13.1 networkx:3.2.1".split()
    with cf.ThreadPoolExecutor(7) as pool:
        jobs=[pool.submit(job) for job in (pytorch,dataset,retriever)]+[pool.submit(wheel,s) for s in specs]
        for job in cf.as_completed(jobs):
            try:job.result()
            except Exception as e:print("FAILED",repr(e),flush=True)
