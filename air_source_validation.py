"""Verify the declared commit and every released prefix against the recovered source tree."""
from collections import defaultdict
import json
from pathlib import Path
from air_chunks import ROOT,STAGE,dataset
def main():
    manifest=json.loads((ROOT/"results/air_snapshot_manifest.json").read_text(encoding="utf-8-sig"))
    checked={};missing=[];wrong=[]
    for r in dataset("cceval"):
        m=r["metadata"];name=m["repository"];tid=m["task_id"]
        folder=STAGE/"air-repositories"/name
        if "error" in manifest[name] or not (folder/".source.json").exists():missing.append(tid);continue
        info=json.loads((folder/".source.json").read_text())
        assert info["archive_commit"]==manifest[name]["archive_commit"] and len(info["archive_commit"])==40
        assert info["archive_commit"].startswith(name.rsplit("-",1)[1])
        code=(folder/m["file"]).read_text(encoding="utf8")
        if not code.startswith(r["prompt"]):wrong.append(tid)
        checked[tid]=name
    result=dict(verified_repos=len(set(checked.values())),verified_tasks=len(checked),missing_tasks=missing,prefix_mismatches=wrong)
    (ROOT/"results/air_source_validation.json").write_text(json.dumps(result,indent=1))
    print(result)
    if wrong:raise ValueError("visible benchmark prefix differs from commit")
if __name__=="__main__":main()
