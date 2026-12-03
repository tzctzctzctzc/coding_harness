"""Stage published tokenizer files early and reuse byte-identical files from existing weights."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

import requests

from air_weights import digest

BASE = Path("/dev/shm/air-models")
QWEN_PRIOR = Path("assets/Qwen2.5-Coder-7B")
MODELS = {
    "Qwen2.5-Coder-3B": "Qwen/Qwen2.5-Coder-3B",
    "unixcoder-base": "microsoft/unixcoder-base",
}


def metadata(model, repo):
    cached = Path("results")/(model+"_air_files.json")
    if cached.is_file():
        return json.loads(cached.read_text())
    source = "https://www.modelscope.cn/api/v1/models/"+repo+"/repo/files"
    for attempt in range(10):
        try:
            reply = requests.get(source,params={"Revision":"master","Recursive":"true","t":time.time_ns()},
                                 timeout=(8,15))
            reply.raise_for_status()
            return reply.json()["Data"]["Files"]
        except (ValueError,KeyError,requests.RequestException):
            if attempt==9:
                raise


def stage_file(model, repo, info):
    root = BASE/model
    name = info["Path"]
    dest = root/name
    expected = info["Sha256"]
    if dest.is_file() and digest(dest)==expected:
        return
    tmp = dest.with_suffix(dest.suffix+f".meta.{os.getpid()}.tmp")
    previous = QWEN_PRIOR/name
    if model.startswith("Qwen") and previous.is_file() and digest(previous)==expected:
        shutil.copyfile(previous,tmp)
        tmp.replace(dest)
        print(model,name,"reused verified file",flush=True)
        return
    direct = "https://www.modelscope.cn/models/"+repo+"/resolve/master/"+name
    api = "https://www.modelscope.cn/api/v1/models/"+repo+"/repo"
    size = info["Size"]
    for attempt in range(12):
        try:
            params = {"attempt":time.time_ns()}
            if attempt%2:
                params.update(Revision=info["Revision"],FilePath=name)
            url = api if attempt%2 else direct
            with requests.get(url,params=params,timeout=(10,25),stream=True,
                              headers={"Range":f"bytes=0-{size-1}","Accept-Encoding":"identity"}) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for data in response.iter_content(256<<10):
                        out.write(data)
            if tmp.stat().st_size!=size or digest(tmp)!=expected:
                raise ValueError("published checksum mismatch")
            tmp.replace(dest)
            print(model,name,"download verified",flush=True)
            return
        except (ValueError, OSError, requests.RequestException):
            if attempt==11:
                raise


def stage(entry):
    model,repo = entry
    base = BASE/model
    base.mkdir(parents=True,exist_ok=True)
    files = {x["Path"]:x for x in metadata(model,repo)}
    names = ["config.json","tokenizer_config.json","vocab.json","merges.txt"]
    if model.startswith("Qwen"):
        names.append("tokenizer.json")
    names += [k for k in ("special_tokens_map.json","generation_config.json","model.safetensors.index.json") if k in files]
    with ThreadPoolExecutor(5) as workers:
        list(workers.map(lambda name:stage_file(model,repo,files[name]),names))
    (base/"metadata.ready").touch()
    print(model,"metadata ready",flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(stage,MODELS.items()))
