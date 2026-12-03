"""Resolve short revisions by checking the actual benchmark prefix against public commit contents."""
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from air_snapshots import ROOT,fetch

def main():
    workspace=Path(__file__).resolve().parent; manifest=workspace/"results/air_snapshot_manifest.json"
    table=json.loads(manifest.read_text()); rows=defaultdict(list)
    for line in (workspace/"assets/test.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(line);rows[r["metadata"]["repository"]].append(r)
    def get(url,timeout=12):
        ret=subprocess.run(["curl","-fLsS","--max-time",str(timeout),url],capture_output=True)
        return ret.stdout if ret.returncode==0 else b""
    for repo,entry in list(table.items()):
        if "404" not in entry.get("error",""):continue
        rev=repo.rsplit("-",1)[1]
        query=quote("hash:"+rev+" committer-date:<2023-11-01")
        resp=get("https://api.github.com/search/commits?q="+query+"&per_page=100",20)
        if not resp:
            print(repo,"search unavailable",flush=True);continue
        candidates=json.loads(resp).get("items",[])
        queries=rows[repo]
        sample=max(queries,key=lambda r:len(r["prompt"]))
        def verify(hit):
            slug=hit["repository"]["full_name"];sha=hit["sha"]
            if not sha.startswith(rev):return
            path=quote(sample["metadata"]["file"],safe="/")
            b=get(f"https://raw.githubusercontent.com/{slug}/{sha}/{path}",10)
            if b and b.decode("utf8",errors="replace").replace("\r\n","\n").startswith(sample["prompt"]):
                return slug,sha
        with ThreadPoolExecutor(10) as pool:
            hits=[h for h in pool.map(verify,candidates) if h]
        if hits:
            slug,sha=hits[0];k,result=fetch((repo,"https://codeload.github.com/"+slug+"/tar.gz/"+sha))
            if result.get("archive_commit")==sha:
                table[k]=result;manifest.write_text(json.dumps(table,indent=2))
        print(repo,"candidates",len(candidates),"matched",hits[:1],flush=True)
if __name__=="__main__":main()
