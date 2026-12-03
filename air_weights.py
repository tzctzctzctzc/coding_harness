"""Fetch each public weight at its published revision and validate its SHA-256."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import requests

REPOS={"Qwen3-8B":"Qwen/Qwen3-8B","unixcoder-base":"microsoft/unixcoder-base"}

PART_SIZE=16<<20

def pending_ranges(fd,size,resume):
    starts=list(range(0,size,PART_SIZE))
    if not resume or not hasattr(os,"SEEK_HOLE"):
        return starts
    pending=[]
    for start in starts:
        try:
            end=min(start+PART_SIZE,size)
            if os.lseek(fd,start,os.SEEK_DATA)==start and os.lseek(fd,start,os.SEEK_HOLE)>=end:
                continue
        except OSError:
            pass
        pending.append(start)
    return pending

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def fetch(repo,entry,root,resume=True):
    name=entry["Path"]; size=entry["Size"]; dest=root/name
    if dest.exists() and digest(dest)==entry["Sha256"]:return
    url="https://www.modelscope.cn/api/v1/models/"+repo+"/repo"
    part=dest.with_suffix(dest.suffix+".part")
    fd=os.open(part,os.O_RDWR|os.O_CREAT,0o644)
    prior=os.fstat(fd).st_size
    os.ftruncate(fd,size)
    work=pending_ranges(fd,size,resume and prior==size)
    def one(start):
        end=min(start+PART_SIZE,size)-1
        for retry in range(8):
            try:
                params=dict(Revision=entry["Revision"],FilePath=name,piece=start,attempt=retry)
                with requests.get(url,params=params,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(25,90)) as resp:
                    resp.raise_for_status()
                    if resp.status_code!=206 and not (start==0 and end+1==size and resp.status_code==200):
                        raise ValueError(("invalid status",resp.status_code))
                    if resp.status_code==206 and resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                        raise ValueError("unexpected range")
                    offset=start
                    for buf in resp.iter_content(512<<10):
                        if os.pwrite(fd,buf,offset)!=len(buf):raise IOError("short write")
                        offset+=len(buf)
                    if offset!=end+1:raise IOError("short response")
                return
            except Exception:
                if retry==7:raise
                time.sleep(1+retry)
    try:
        if prior and len(work)<(size+PART_SIZE-1)//PART_SIZE:
            print("resuming",name,"with",len(work),"remaining ranges",flush=True)
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            list(pool.map(one,work))
    finally:os.close(fd)
    if digest(part)!=entry["Sha256"]:
        if resume and len(work)<(size+PART_SIZE-1)//PART_SIZE:
            print("retrying all ranges after partial file digest mismatch",name,flush=True)
            return fetch(repo,entry,root,resume=False)
        raise ValueError(name+" digest mismatch")
    part.replace(dest);print("verified",name,size,flush=True)

def main(name):
    repo=REPOS[name]; root=Path("/dev/shm/air-models")/name;root.mkdir(parents=True,exist_ok=True)
    res=requests.get("https://www.modelscope.cn/api/v1/models/"+repo+"/repo/files",params=dict(Revision="master",Recursive="true"),timeout=30)
    res.raise_for_status()
    files=[f for f in res.json()["Data"]["Files"] if "/" not in f["Path"] and (f["Path"].endswith((".json",".txt",".safetensors")) or f["Path"] in ("pytorch_model.bin","LICENSE"))]
    assert any(f["Path"].endswith((".bin",".safetensors")) for f in files)
    for f in files:fetch(repo,f,root)
    Path("results",name+"_air_files.json").write_text(json.dumps([{k:f[k] for k in ("Path","Revision","Size","Sha256")} for f in files],indent=2))
if __name__=="__main__": main(sys.argv[1])
