"""Recover the benchmark's pinned Python sources, verifying paths and recording failed commits."""
import concurrent.futures
import io
import json
import subprocess
from pathlib import Path, PurePosixPath
import tarfile
import time

from prepare import ASSETS, RESULTS, load_jsonl

ROOT = ASSETS.parent / ".staging" / "air-repositories"


def fetch(pair):
    name, url = pair
    dest = ROOT/name
    rev = name.rsplit("-",1)[1]
    if (dest/".source.json").exists():
        return name, json.loads((dest/".source.json").read_text())
    for attempt in range(3):
        try:
            req = subprocess.run(["curl","-fLsS","--connect-timeout","12","--max-time","80",url],capture_output=True)
            if req.returncode:
                raise ValueError(req.stderr.decode(errors="replace").strip())
            with tarfile.open(fileobj=io.BytesIO(req.stdout),mode="r:gz") as archive:
                files = 0
                commit = archive.pax_headers.get("comment","")
                if commit and not commit.startswith(rev):
                    raise ValueError("archive revision mismatch")
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".py"):
                        continue
                    p = PurePosixPath(member.name)
                    if p.is_absolute() or ".." in p.parts or len(p.parts)<2:
                        raise ValueError("unsafe archive path")
                    target=dest.joinpath(*p.parts[1:])
                    if not target.resolve().is_relative_to(dest.resolve()):
                        raise ValueError("outside repository")
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(archive.extractfile(member).read())
                    files+=1
            if not files: raise ValueError("no source files")
            result=dict(url=url,revision=rev,archive_commit=commit,files=files)
            (dest/".source.json").write_text(json.dumps(result))
            return name,result
        except Exception as error:
            message=str(error)[:220]
            if "404" in message:break
            time.sleep(1+attempt)
    return name,dict(error=message,url=url)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    refs=load_jsonl(ASSETS/"test.jsonl")
    panels=json.loads((RESULTS/"larger_panel_ids.json").read_text())["cceval"]
    dev=set(panels["dev"])
    first={r["metadata"]["repository"] for r in refs if r["metadata"]["task_id"] in dev}
    with tarfile.open(ASSETS.parent/".staging/canonical_crosscodeeval_data.tar.xz","r|xz") as archive:
        for item in archive:
            if item.name=="LICENSES/project_license_map.txt":
                slugs=[s.split()[0] for s in archive.extractfile(item).read().decode().splitlines() if s.strip()]
                break
    names={slug.replace("/","-").lower():slug for slug in slugs}
    repos=sorted({r["metadata"]["repository"] for r in refs},key=lambda k:(k not in first,k))
    tasks=[];report={}
    for name in repos:
        base,rev=name.rsplit("-",1)
        slug=names.get(base.lower())
        if not slug:
            report[name]=dict(error="missing official repository mapping")
            continue
        tasks.append((name,f"https://codeload.github.com/{slug}/tar.gz/{rev}"))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for job in concurrent.futures.as_completed([pool.submit(fetch,p) for p in tasks]):
            name,result=job.result()
            report[name]=result
            if len(report)%25==0:print("processed",len(report),"valid",sum("error" not in x for x in report.values()),flush=True)
    (RESULTS/"air_snapshot_manifest.json").write_text(json.dumps(report,indent=2))
    print("complete",len(report),"valid",sum("error" not in x for x in report.values()),flush=True)


if __name__=="__main__":main()
