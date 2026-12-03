"""Read only matching public PushEvent commit IDs from the latest pre-collection GH Archive hours."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
def find(pair):
    slug,short,hours=pair
    for stamp in hours[:2]:
        date,hour=stamp.split();hour=int(hour[:2])
        url=f"https://data.gharchive.org/{date}-{hour}.json.gz"
        process=subprocess.Popen(["curl","-fsSL","--connect-timeout","15","--max-time","220",url],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        try:
            with gzip.GzipFile(fileobj=process.stdout) as g:
                for line in g:
                    if short.encode() not in line or slug.lower().encode() not in line.lower():continue
                    v=json.loads(line)
                    if v["repo"]["name"].lower()!=slug.lower() or v["type"]!="PushEvent":continue
                    data=v["payload"]
                    for sha in [data.get("head"),data.get("before")]+[c.get("sha") for c in data.get("commits",[])]:
                        if sha and len(sha)==40 and sha.startswith(short):return slug,dict(commit=sha,url=url,public_event=v["id"])
        except (OSError,EOFError):pass
        finally:
            process.stdout.close()
            if process.poll() is None:process.terminate()
            process.wait()
    return slug,None
def main():
    m=json.loads((ROOT/"results/air_snapshot_manifest.json").read_text())
    miss={v["url"].split("github.com/")[1].split("/tar.gz")[0]:k.rsplit("-",1)[1] for k,v in m.items() if "error" in v}
    ds=ROOT/"results/air_push_revisions.json"
    rows=json.loads(ds.read_text()) if ds.exists() else {}
    latest=[json.loads(l) for l in (ROOT/".staging/air_push_hours.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    jobs=[(r["repo_name"],miss[r["repo_name"]],r["hours"]) for r in latest if r["repo_name"] in miss and r["repo_name"] not in rows]
    with ThreadPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(find,x) for x in jobs]):
            slug,found=f.result()
            if found:rows[slug]=found;ds.write_text(json.dumps(rows,indent=1))
            print(slug,found,flush=True)
if __name__=="__main__":main()
