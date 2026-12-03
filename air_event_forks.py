"""Find repository forks recorded by GH Archive and verify them at the benchmark revision."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from air_snapshots import fetch
ROOT=Path(__file__).resolve().parent
def query(sql):
    url="https://play.clickhouse.com/?"+urlencode({"user":"play","query":sql+" FORMAT JSONEachRow"})
    p=subprocess.run(["curl","-fsSL","--max-time","40",url],capture_output=True,check=True)
    return [json.loads(l) for l in p.stdout.splitlines()]
def main():
    dest=ROOT/"results/air_snapshot_manifest.json";manifest=json.loads(dest.read_text());lost={}
    for k,v in manifest.items():
        if "error" in v:lost[v["url"].split("github.com/")[1].split("/tar.gz")[0]]=k
    names=",".join("'"+n+"'" for n in lost)
    forks=query("SELECT DISTINCT repo_name,actor_login FROM github_events WHERE event_type='ForkEvent' AND repo_name IN ("+names+")")
    print("historical forks",len(forks),flush=True)
    jobs=[(lost[f["repo_name"]],f["actor_login"]+"/"+f["repo_name"].split("/")[1]) for f in forks]
    def probe(pair):
        name,slug=pair;rev=name.rsplit("-",1)[1];url="https://codeload.github.com/"+slug+"/tar.gz/"+rev
        p=subprocess.run(["curl","-fIsSL","--max-time","12",url],capture_output=True)
        return (name,url) if p.returncode==0 else None
    with ThreadPoolExecutor(10) as pool:
        hits=list(filter(None,pool.map(probe,jobs)))
    for name,url in hits:
        if "archive_commit" in manifest[name]:continue
        k,v=fetch((name,url))
        if len(v.get("archive_commit",""))==40:
            manifest=json.loads(dest.read_text())
            manifest[k]=v;dest.write_text(json.dumps(manifest,indent=1));print("recovered",k,url,flush=True)
if __name__=="__main__":main()
