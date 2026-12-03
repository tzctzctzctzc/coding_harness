"""Resolve the stable GitHub repository IDs recorded in public events, including organization-owned forks."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import gzip
import json
import subprocess
from air_event_forks import query,ROOT
from air_recover import github

def inspect(event):
    repo=event["repo_name"];dt=datetime.fromisoformat(event["created_at"]);at=f"{dt:%Y-%m-%d}-{dt.hour}"
    p=subprocess.Popen(["curl","-fsSL","--max-time","650","https://data.gharchive.org/"+at+".json.gz"],stdout=subprocess.PIPE)
    try:
        with gzip.GzipFile(fileobj=p.stdout) as z:
            for line in z:
                if repo.encode() not in line:continue
                r=json.loads(line)
                if r["type"]!=event["event"] or r["repo"]["name"]!=repo:continue
                meta=r["payload"].get("forkee",{});stable=[r["repo"]["id"]]+([meta["id"]] if meta.get("id") else [])
                now=[github("repositories/"+str(i)).get("full_name") for i in stable]
                return dict(repo=repo,repo_ids=stable,now=now,historical_fork=meta.get("full_name"),archive=at)
    except (EOFError,OSError):
        return dict(repo=repo,archive=at,error="incomplete archive stream")
    finally:
        p.stdout.close()
        if p.poll() is None:p.terminate()
        p.wait()
def main():
    names=["ansys/pyaedt-toolkit-template","bswck/configzen","ml-opt-lab/sdmgrad","sauljabin/kayak","bytewax/rt-embed"]
    fnames=",".join("'"+v+"'" for v in names)
    forks=query("SELECT repo_name,created_at,'ForkEvent' AS event FROM github_events WHERE event_type='ForkEvent' AND repo_name IN ("+fnames+")")
    events=list(forks)
    lines=(ROOT/".staging/air_push_hours.jsonl").read_text(encoding="utf-8-sig").splitlines()
    pushes={r["repo_name"]:r for r in (json.loads(l) for l in lines if l.strip())}
    for slug in names:
        if any(r["repo_name"]==slug for r in forks):continue
        events.append(dict(repo_name=slug,created_at=pushes[slug]["hours"][0],event="PushEvent"))
    out=ROOT/"results/air_stable_repository_ids.json";rows=json.loads(out.read_text()) if out.exists() else []
    done={r["repo"] for r in rows if r and r.get("repo_ids")}
    with ThreadPoolExecutor(5) as pool:
        for fut in as_completed([pool.submit(inspect,e) for e in events if e["repo_name"] not in done]):
            row=fut.result()
            if row:
                rows=[r for r in rows if r["repo"]!=row["repo"]]+[row];out.write_text(json.dumps(rows,indent=2));print(row,flush=True)
if __name__=="__main__":main()
