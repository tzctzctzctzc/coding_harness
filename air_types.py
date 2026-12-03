"""Resolve cursor members in a source-only checkout with the current file truncated at the cursor."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parent

def resolve_repo(task):
    import jedi
    from static_candidates import resolve
    name,rows=task
    scratch=ROOT/".staging/air_jedi"/str(os.getpid());scratch.mkdir(parents=True,exist_ok=True)
    jedi.settings.cache_directory=str(scratch/"parser_cache")
    local=ROOT/".staging/air-repositories"
    base=(local if local.is_dir() else ROOT/"air_source/air-repositories")/name
    if not (base/".source.json").exists():return []
    src={}
    for p in sorted(base.rglob("*.py")):
        if not p.is_file() or p.is_symlink() or p.name=="config_batch_dict.py":continue
        try:src[p.relative_to(base).as_posix()]=p.read_text(encoding="utf8")
        except UnicodeDecodeError:continue
    results=[]
    for tid,path,left in rows:
        files=[dict(path=n,text=s) for n,s in src.items() if n!=path]
        members=resolve(dict(path=path,left=left,files=files),scratch)
        results.append(dict(id=tid,repo=name,members=members))
    return results

def run(split):
    panels=json.loads((ROOT/"results/larger_panel_ids.json").read_text())["cceval"]
    raw=[json.loads(l) for l in (ROOT/"assets/test.jsonl").read_text(encoding="utf8").splitlines()]
    wanted=set(panels.get(split,[r["metadata"]["task_id"] for r in raw]))
    out=ROOT/f"results/air_static_{split}.jsonl"
    if split=="full" and not out.exists():
        reuse={}
        for other in ("dev","confirm"):
            previous=ROOT/f"results/air_static_{other}.jsonl"
            if previous.exists():
                for r in map(json.loads,previous.read_text().splitlines()):reuse[r["id"]]=r
        out.write_text("".join(json.dumps(r)+"\n" for r in reuse.values()))
    done={json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    groups=defaultdict(list)
    for r in raw:
        m=r["metadata"];tid=m["task_id"]
        if tid in wanted-done:groups[m["repository"]].append((tid,m["file"],r["prompt"]))
    with ProcessPoolExecutor(4) as pool,out.open("a",encoding="utf8") as f:
        for fut in as_completed([pool.submit(resolve_repo,t) for t in groups.items()]):
            for r in fut.result():
                f.write(json.dumps(r)+"\n");done.add(r["id"])
            f.flush()
    print("resolved or abstained",len(done),flush=True)
def audit():
    path=ROOT/"results/air_static_dev.jsonl"
    gt={r["metadata"]["task_id"]:r["groundtruth"] for r in map(json.loads,(ROOT/"assets/test.jsonl").read_text(encoding="utf8").splitlines())}
    groups=defaultdict(lambda:[0,0])
    for row in map(json.loads,path.read_text().splitlines()):
        names={m["name"] for m in row["members"]};match=re.match(r"\s*([A-Za-z_]\w*)",gt[row["id"]])
        for k in (4,12,32,128,99999):
            if 0<len(names)<=k:
                groups[k][0]+=1;groups[k][1]+=bool(match and match[1] in names)
    print("candidate coverage on accepted developer samples",dict(groups))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=["dev","confirm","full","audit"])
    a=ap.parse_args();audit() if a.split=="audit" else run(a.split)
