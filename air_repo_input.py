"""Reconstruct full-prefix RepoEval inputs from the benchmark's original repository release."""
from pathlib import Path, PurePosixPath
import json
import sys
import zipfile
from collections import Counter

ROOT = Path(__file__).resolve().parent


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def main():
    archive = ROOT/".staging/air_repoeval_official.zip"
    raw = read(ROOT/"assets/repoeval_api/test.jsonl")
    demo = {r["metadata"]["task_id"]:r for r in read(ROOT/".staging/AIRCoder/datasets/repoeval/api.jsonl")}
    out = ROOT/".staging/air_repoeval_inputs.jsonl"
    checks = Counter()
    with zipfile.ZipFile(archive) as z, out.open("w",encoding="utf8") as f:
        names={n.replace("\\","/").split("line_and_api_level/")[-1].lstrip("/"):n for n in z.namelist() if n.endswith(".py")}
        for r in raw:
            m=r["metadata"].copy()
            repo,*path=m["fpath_tuple"]
            key="/".join([repo]+path)
            if key not in names:
                options=[n for p,n in names.items() if p.endswith("/"+key)]
                if len(options)!=1: raise ValueError((key,options))
                keyname=options[0]
            else: keyname=names[key]
            code=z.read(keyname).decode("utf8").replace("\r\n","\n")
            lines=code.split("\n")
            start=m["line_no"]
            gold=r["groundtruth"]
            if "\n".join(lines[start:start+len(gold.splitlines())]).strip()!=gold.strip():
                raise ValueError(("cursor",m["task_id"],start))
            prompt="\n".join(lines[:start])
            m.update(repository=repo,file="/".join(path))
            if m["task_id"] in demo:
                d=demo[m["task_id"]]
                checks["prefix"]+=prompt==d["prompt"]
                checks["trailing_lf"]+=prompt+"\n"==d["prompt"]
                checks["stripped_source"]+=prompt.strip()==d["prompt"]
                checks["compared"]+=1
            rec={"metadata":m,"prompt":prompt,"groundtruth":gold}
            f.write(json.dumps(rec)+"\n")
    print("rows",len(raw),"author sample matches",dict(checks))
    if checks["prefix"]!=len(demo): raise ValueError("resolve released prefix construction before use")


if __name__=="__main__": main()
