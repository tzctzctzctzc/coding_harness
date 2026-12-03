"""Fetch the pinned Linux wheels using range-validated mirror downloads and PyPI digests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
from urllib.parse import unquote

def one(w,root,workers):
    url=w["url"];fname=unquote(url.split("/")[-1]);dest=root/fname
    size=w["size"];wanted=w["hashes"]["sha256"]
    if dest.exists() and dest.stat().st_size==size and digest(dest)==wanted:return
    # Mirrors use PyPI's content-addressed package path. Digest checks cover the assembled artifact.
    prefix="https://files.pythonhosted.org"
    origins=[prefix] if os.name=="nt" else ["https://mirrors.huaweicloud.com/repository/pypi","https://pypi.tuna.tsinghua.edu.cn/packages/..",prefix]
    urls=[url.replace(prefix,base) for base in origins]
    if os.name!="nt":
        urls=[url.replace(prefix,"https://mirrors.tuna.tsinghua.edu.cn/pypi/web"),url,
              url.replace(prefix,"https://repo.huaweicloud.com/repository/pypi")]
    chunk=8<<20
    def fetch(i):
        start=i*chunk; end=min(start+chunk,size)-1
        part=root/(fname+".part-"+str(i))
        if part.exists() and part.stat().st_size==end-start+1:return part
        for retry in range(4):
            u=urls[retry%len(urls)]
            opts=["curl","-fsSL","--connect-timeout","12","--max-time","90","-H","Accept-Encoding: identity"]
            if size>chunk:opts+=["--range",f"{start}-{end}"]
            ret=subprocess.run(opts+["-o",str(part),u],capture_output=True)
            if ret.returncode==0 and part.stat().st_size==end-start+1:return part
        raise RuntimeError((fname,i,ret.stderr[-90:]))
    ranges=(size+chunk-1)//chunk
    with ThreadPoolExecutor(workers if ranges>1 else 1) as pool:
        parts=list(pool.map(fetch,range(ranges)))
    tmp=dest.with_suffix(".assembling")
    with tmp.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1<<20),b""):out.write(b)
            p.unlink()
    if digest(tmp)!=wanted:raise ValueError("digest mismatch "+fname)
    tmp.replace(dest)
    print("verified",fname,size,flush=True)
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2<<20),b""):h.update(chunk)
    return h.hexdigest()
def main():
    root=Path(sys.argv[2]);root.mkdir(parents=True,exist_ok=True)
    wheels=json.loads(Path(sys.argv[1]).read_text())
    jobs=sorted(wheels,key=lambda p:-p["size"])
    with ThreadPoolExecutor(5) as pool:
        futures=[pool.submit(one,w,root,6) for w in jobs]
        errors=[]
        for f in futures:
            try:f.result()
            except Exception as e:print("ERROR",str(e),flush=True);errors.append(str(e))
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
