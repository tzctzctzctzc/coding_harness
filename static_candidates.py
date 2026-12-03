"""Resolve members at the visible cursor in an isolated projection of the permitted repository."""
import argparse
import gzip
import json
import re
import tempfile
from pathlib import Path,PurePosixPath
import jedi
from prepare import RESULTS

def relative_path(value):
    p=PurePosixPath(value.replace("\\","/"))
    if p.is_absolute() or not p.parts or ".." in p.parts or any(":" in t for t in p.parts):return None
    return Path(*p.parts)

def resolve(row,scratch):
    left=row["left"].rstrip(" \t")
    if not left.endswith("."):return []
    with tempfile.TemporaryDirectory(dir=scratch,prefix="case_") as work:
        root=Path(work).resolve();rel=relative_path(row["path"])
        if rel is None:return []
        target=root/rel;allowed={}
        for entry in row["files"]:
            name=relative_path(entry["path"])
            if name is not None and name!=rel and name.suffix in (".py",".pyi"):
                allowed[root/name]=entry["text"]
        allowed[target]=left
        for path,src in allowed.items():
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(src,encoding="utf8",errors="replace")
        roots=[root]+[root/s for s in ("src","lib","python") if (root/s).is_dir()]
        project=jedi.Project(root,smart_sys_path=False,sys_path=list(map(str,roots)),load_unsafe_extensions=False)
        answers={}
        for item in jedi.Script(code=left,path=target,project=project).complete():
            name=item.name;path=item.module_path
            if path not in allowed or not name.isidentifier() or name.startswith("__"):continue
            src=allowed[path].splitlines()
            ix=item.line
            if ix is None or not 0<ix<=len(src):continue
            line=src[ix-1].strip()
            # The declaration is drawn exclusively from visible source. Keep assignments compact.
            sig=line[:190] if item.type in ("function","class") else name
            answers[name]=dict(name=name,kind=item.type,file=path.relative_to(root).as_posix(),line=ix,decl=sig)
        return list(answers.values())

def main(split):
    from full_prepare import root_for
    plan=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]
    ids=set(plan[split]);dest=RESULTS/f"static_candidates_{split}.jsonl"
    already={json.loads(s)["id"] for s in dest.read_text().splitlines()} if dest.exists() else set()
    scratch=RESULTS/"static_workspace";scratch.mkdir(exist_ok=True)
    jedi.settings.cache_directory=str(scratch/"parser_cache")
    with dest.open("a",buffering=1) as out:
        for file in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
            with gzip.open(file,"rt",encoding="utf8") as stream:
                for r in map(json.loads,stream):
                    tid=r["id"]
                    if tid not in ids or tid in already:continue
                    r.pop("right",None)
                    members=resolve(r,scratch)
                    out.write(json.dumps(dict(id=tid,repo=r["repo"],members=members))+"\n");already.add(tid)
                    if len(already)%64==0:print(split,len(already),flush=True)
    assert already==ids
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

