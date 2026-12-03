"""Find verifiable copies of unavailable GitHub commits, including surviving forks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import json
import re
import time
from urllib.parse import quote
from air_snapshots import fetch,ROOT

def github(path):
    p=subprocess.run(["curl","-fLsS","--max-time","24", "-H","Accept: application/vnd.github+json","https://api.github.com/"+path],capture_output=True)
    if not p.returncode:return json.loads(p.stdout)
    return {}

def main():
    p=ROOT.parents[1]/"results/air_snapshot_manifest.json"
    base=json.loads(p.read_text())
    def recover(entry):
        repo,src=entry
        slug=src["url"].split("github.com/")[1].split("/tar.gz")[0];rev=repo.rsplit("-",1)[1]
        candidates=[]
        owner=github("repos/"+slug).get("full_name")
        if owner:candidates.append(owner)
        # Search commit messages is not a reliable hash lookup. Probe repository
        # names and forks at the exact benchmark SHA, and check Git's archive metadata.
        if slug=="diptanu/indexify":candidates.append("tensorlakeai/indexify")
        records=github("search/repositories?q="+quote(slug.split("/")[-1]+" in:name fork:true")+"&per_page=35")
        candidates.extend(i["full_name"] for i in records.get("items",[]))
        def probe(pair):
            i,other=pair
            if other.lower()==slug.lower():return
            uri="https://codeload.github.com/"+other+"/tar.gz/"+rev
            res=subprocess.run(["curl","-fsIL","--max-time","12",uri],capture_output=True)
            if res.returncode==0:return uri
        with ThreadPoolExecutor(8) as pool:
            good=next((x for x in pool.map(probe,enumerate(dict.fromkeys(candidates))) if x),None)
        if good:
            key,answer=fetch((repo,good))
            if "archive_commit" in answer and len(answer["archive_commit"])==40:return key,answer
        return repo,None
    with ThreadPoolExecutor(2) as pool:
        for k,new in pool.map(recover,[(k,v) for k,v in base.items() if "404" in v.get("error","")]):
            if new:
                base[k]=new;p.write_text(json.dumps(base,indent=2))
            print(k, new and new.get("archive_commit"),flush=True)
if __name__=="__main__":main()
