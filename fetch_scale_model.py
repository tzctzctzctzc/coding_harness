"""Download the open 32B base-model quantization by verified HTTP ranges on the experiment server."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import requests

NAME = "Qwen2.5-Coder-32B-Q4_K_M.gguf"
REPO = "bartowski/Qwen2.5-Coder-32B-GGUF"
REV = "a71081c21e797e16444eb3ca8300d26ccc000232"
SHA = "c989d124ba4273041a561a7b0908bc9d735ff117df60b28f51b8e75154c7cbea"
SIZE = 19851336480
CHUNK = 16 * 1024 * 1024


def main():
    d = Path("/root/rlcoder-experiment-assets")
    d.mkdir(exist_ok=True)
    dest = d / NAME
    part = dest.with_suffix(".partial")
    ledger = dest.with_suffix(".chunks")
    if dest.exists():
        if dest.stat().st_size != SIZE:
            raise ValueError("unexpected model size")
        return
    if not part.exists() and shutil.disk_usage(d).free < SIZE + 2**30:
        raise OSError("insufficient disk space")
    fd = os.open(part, os.O_RDWR|os.O_CREAT, 0o644)
    os.ftruncate(fd, SIZE)
    done = set(map(int,ledger.read_text().splitlines())) if ledger.exists() else set()
    def fetch(start):
        end = min(start+CHUNK,SIZE)-1
        for attempt in range(4):
            try:
                url = "https://www.modelscope.cn/api/v1/models/"+REPO+"/repo"
                with requests.get(url,params=dict(Revision=REV,FilePath=NAME,piece=start,attempt=attempt),
                        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(12,30)) as r:
                    if r.status_code!=206 or r.headers.get("Content-Range","")!=f"bytes {start}-{end}/{SIZE}":
                        raise ValueError(("invalid range",r.status_code,r.headers.get("Content-Range")))
                    pos=start
                    for chunk in r.iter_content(512*1024):
                        n=os.pwrite(fd,chunk,pos)
                        if n!=len(chunk):raise OSError("short write")
                        pos+=n
                    if pos!=end+1:raise OSError("truncated response")
                return start
            except (requests.RequestException,OSError,ValueError):
                if attempt==3:raise
                time.sleep(1+attempt)
    starts=[s for s in range(0,SIZE,CHUNK) if s not in done]
    try:
        with ledger.open("a",buffering=1) as log,concurrent.futures.ThreadPoolExecutor(16) as pool:
            for num,future in enumerate(concurrent.futures.as_completed([pool.submit(fetch,s) for s in starts]),1):
                log.write(str(future.result())+"\n")
                if num%64==0:print("chunks",len(done)+num,"/",(SIZE+CHUNK-1)//CHUNK,flush=True)
    finally:
        os.close(fd)
    dig=hashlib.sha256()
    with part.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):dig.update(chunk)
    if dig.hexdigest()!=SHA:raise ValueError("model checksum mismatch")
    part.replace(dest)
    Path("results/scale_model_provenance.json").write_text(json.dumps(dict(repository=REPO,revision=REV,filename=NAME,sha256=SHA,size=SIZE),indent=2))
    print("verified",dest,flush=True)


if __name__=="__main__":
    main()

