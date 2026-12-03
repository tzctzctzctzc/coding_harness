"""Recover deleted benchmark commits via Software Heritage's origin, revision and tree APIs."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
import hashlib
import gzip

ROOT=Path(__file__).resolve().parent
BASE="https://archive.softwareheritage.org/api/1/"
def request(url,raw=False):
    r=subprocess.run(["curl","-fsSL","--retry","2","--connect-timeout","10","--max-time","25","-H","Accept: "+("application/octet-stream" if raw else "application/json"),url],capture_output=True)
    if r.returncode:return None
    if raw:return r.stdout
    try:return json.loads(r.stdout)
    except ValueError:return None

def recover(pair):
    name,entry=pair;rev=name.rsplit("-",1)[1];slug=entry["url"].split("github.com/")[1].split("/tar.gz")[0]
    pushlog=ROOT/"results/air_push_revisions.json"
    from_event=json.loads(pushlog.read_text()).get(slug) if pushlog.exists() else None
    if from_event:return get_tree(name,from_event["commit"])
    targets=set()
    for orig in ("https://github.com/"+slug,"https://github.com/"+slug+".git"):
        visits=request(BASE+"origin/"+orig+"/visits/?per_page=100")
        if not isinstance(visits,list):continue
        for v in visits:
            if v.get("snapshot"):targets.add(v["snapshot"])
    if not targets:return name,None,"no archived visits"
    head={}
    for snap in targets:
        obj=request(BASE+"snapshot/"+snap+"/")
        if not obj:continue
        for ref,t in obj.get("branches",{}).items():
            if not t or t.get("target_type")!="revision":continue
            sha=t["target"]
            if sha.startswith(rev):head={sha:True};break
            head[sha]=False
        if any(head.values()):break
    full=next((sha for sha in head if sha.startswith(rev)),None)
    if full is None:
        for sha in list(head)[:20]:
            hist=request(BASE+f"revision/{sha}/log/?limit=1000")
            if not isinstance(hist,list):continue
            full=next((item["id"] for item in hist if item["id"].startswith(rev)),None)
            if full:break
    if not full:return name,None,("no matching revision",len(targets),len(head))
    return get_tree(name,full)

def get_tree(name,full):
    rev=name.rsplit("-",1)[1]
    if not full.startswith(rev):raise ValueError("revision mismatch")
    ver=request(BASE+"revision/"+full+"/")
    if not ver or ver.get("id")!=full:return name,None,"archive does not have the revision"
    folder=ROOT/".staging/air-repositories"/name
    def walk(directory,where):
        items=request(BASE+"directory/"+directory+"/")
        if not isinstance(items,list):items=request(BASE+"directory/"+directory+"/?with_data=false")
        if not isinstance(items,list):raise RuntimeError("unreadable tree "+directory)
        count=0
        for obj in items:
            n=obj["name"];p=PurePosixPath(n)
            if len(p.parts)!=1 or p in (PurePosixPath(".."),PurePosixPath(".")):raise ValueError(n)
            path=where/n
            if obj["type"]=="dir":count+=walk(obj["target"],path)
            if obj["type"]=="file" and n.endswith(".py") and obj["perms"] in (33188,33261):
                sha=obj["target"]
                if sha=="e69de29bb2d1d6434b8b29ae775ad8c2e48c5391":b=b""
                else:
                    raw_sha=obj["checksums"]["sha1"]
                    b=request("https://softwareheritage.s3.amazonaws.com/content/"+raw_sha,True)
                    if b and b.startswith(b"\x1f\x8b"):b=gzip.decompress(b)
                if b is None or hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=sha:raise ValueError("bad git blob "+sha)
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b);count+=1
        return count
    try:
        count=walk(ver["directory"],folder)
        info=dict(url=BASE+"revision/"+full+"/",archive_commit=full,revision=rev,files=count)
        (folder/".source.json").write_text(json.dumps(info));return name,info,"verified"
    except Exception as e:return name,None,str(e)
def main():
    path=ROOT/"results/air_snapshot_manifest.json";rows=json.loads(path.read_text(encoding="utf-8-sig"))
    with ThreadPoolExecutor(5) as pool:
        for name,info,status in pool.map(recover,[(k,v) for k,v in rows.items() if "error" in v]):
            print(name,status,flush=True)
            if info:rows[name]=info;path.write_text(json.dumps(rows,indent=1))
if __name__=="__main__":main()
